# Accuracy impact audit — every precision choice in the stack

**Owner rule (2026-11-19):** do not ruin accuracy. Non-bf16 KV is suspect;
the n-gram (PLE) table is "probably quite bad below Q6" (owner hypothesis,
under investigation). Policy: **no target-side precision reduction without
eval proof**; draft-side approximations are acceptable only because block
verification makes them output-lossless.

## Stack audit (verified on host 2026-11-19)

| component | running precision | origin | accuracy status |
|---|---|---|---|
| routed experts + attn/DeltaNet projections | W4A16 AutoRound g128 symmetric | checkpoint (ukisai Swift → AutoRound, 50 iters/block light tuning; manifest on host) | GATED — the checkpoint itself; verify vs published bf16 numbers with the eval battery |
| dense side-layers (GDN in/out proj, QSA q/k/v/o, shared experts) | block-FP8 (weight_scale_inv) | producer conversion (`fp8_convert.py`) + `VLLM_FP8_HYBRID=1` runtime cast | GATED — recipe runs GSM8K 99/100 with FP8 dense on the sibling checkpoint[1]; our checkpoint needs its own gate |
| **PLE n-gram table** | **FP8 e4m3, SINGLE PER-TENSOR scale** | extracted from official `Qwen/Qwen3.8-Flash-Next-FP8` (Qwen's own release format) | **VERIFIED 2026-11-20: provenance frozen (Swift-matched), Q5–Q6 fidelity class — see below** |
| in-model PLE weights (conv, projections) | bf16 (excluded from quant: `dynamic.-:.*\.ple\..*`) | checkpoint config | SAFE |
| lm_head (target) | bf16 | we unpacked the producer's int8 GPTQ head back to bf16 (P-09) | SAFE (higher precision than producer intent) |
| KV cache | bf16 | launch default | SAFE — keep (owner rule) |
| GDN recurrent state | fp32 | fork default | SAFE — keep |
| QSA indexer | bf16 | fork | SAFE |
| MTP drafter layer weights | bf16 | recipe checkpoint extra tensors | SAFE (draft-side anyway) |
| draft head | int4 RTN Marlin, 65k slice | our fix P-07 | LOSSLESS — target verifies; acceptance measured unchanged (33.4% vs 34.1% bf16) |
| drafter experts | FP8 per-tensor (TRITON) | our fix P-08 | LOSSLESS — draft-only |
| MTP/index sharing | draft-side approximation | fork feature | LOSSLESS — draft-only |

## PLE deep-dive (the owner's Q6 question)

Verified from shard headers + config + producer README:

- Structure: trigram hash → **16 rows × 160 dims = 2560-dim embedding**
  (`ple_embed_dim=2560`, `split_ngram_parts=128`, `heads_per_ngram=8`,
  `ngram_vocab_size_base=20M` × 16 = 320,001,536 rows, `ple_layer_ids=[2]`,
  dilated conv kernel 4). One token touches 16 rows × 160 B = 2.5 KB.
- Quantization: `F8_E4M3 [2500012,160]` × 128 shards with **one per-tensor
  BF16 `weight_scale[1]`** — not blockwise, not per-row.
- **Fidelity analysis (CORRECTED 2026-11-20 — earlier "~Q4-class" label was
  too pessimistic):** e4m3's float exponent makes a single global scale nearly
  harmless (unlike int8, where it would be fatal). Measured on REAL rows:
  **2.65% median row RMSE** (p99 3.11%, max 3.48%; 20k rows, shard_102) —
  **Q5–Q6 class** (Q6_K ≈ 1.9%, Q5_1 ≈ 3.8%, Q4-class ≈ 7.6–9.7%; simulation
  on Gaussian rows matching the paper's measured kurtosis 2.94–2.97 agrees:
  2.6%)[10][11]. ~3× better than Q4-class, ~4× noisier than Q8_0.
- **Provenance VERIFIED (2026-11-20, decisive test):** our table is Qwen-base
  FP8 while the body is Swift-finetuned — the risk was that Swift post-training
  changed the table (fluent-but-wrong embeddings). Downloaded Swift's own bf16
  PLE shard (`ukisai/Swift-1.5-Qwen3.8-Flash-Next-W4A16-AutoRound`,
  model-00028-of-00081, shards 102–105; public download, source rev f0892ab
  matches the body manifest) and compared 20,000 rows against our dequantized
  FP8: **median row RMSE 2.65% = exactly the FP8 rounding noise floor;
  requantizing Swift bf16 with our scale reproduces 97.64% of stored FP8 bytes**
  (remainder = rounding-tie cases). **The table was FROZEN through Swift
  post-training — our table is the correct one.** Script:
  `research/ple_provenance.py`; consistent with the GB10 repack's byte-identical
  MTP head finding.
- **Owner's Q6 hypothesis — verdict (full evidence: `research/accuracy-ple-ngram.md`,
  30 sources):** STRONG form ("collapse below ~Q6") **REFUTED** — arXiv
  2610.21810 measured this exact Qwen table family: NVFP4 (~3.6× worse row
  error than our FP8) keeps KL 0.0166 / top-1 95.5%; RTN 3-bit GSM8K 87.4 vs
  87.6, overall 75.5 vs 75.6; even 2-bit keeps overall 75.4. No cliff near Q6;
  table REMOVAL is the real catastrophe (PopQA −9.7)[10]. WEAK form ("FP8
  noisier than Q6/Q8") **SUPPORTED numerically** but end-to-end effect small.
  Exact FP8-vs-bf16 eval delta on OUR stack: still UNKNOWN (nobody published
  it; Qwen's FP8 card reuses the bf16 card's table verbatim) — the eval battery
  below would settle it.
- Counter-evidence so far: this is **Qwen's official FP8 release format**
  (presumably validated by Qwen), and the salient-data recipe reports
  **GSM8K 99/100** with the same 51.2 GB table on the sibling checkpoint[1].
  Reasoning benchmarks may not surface long-tail/multilingual/rare-n-gram
  degradation. The recipe's troubleshooting names a **"PLE scale trap"**
  (fluent but wrong answers) — scale-application bug class, distinct from
  quantization fidelity. **Verified CLOSED in our fork (2026-11-19):**
  `ple_layer.py::_dequantize_embeddings` (line ~626) multiplies gathered fp8
  rows by `weight_scale` (with `_offload_weight_scale` fallback for the mmap
  path) and RAISES if the scale is missing or on the wrong device; applied in
  forward at line ~1193. The recipe's own serve config additionally uses fp8
  KV (skip-layers 48) + bf16 GDN state — quality trades excluded here by the
  owner rule; we keep bf16 KV + fp32 state.
- **Candidate upgrade (O4): int8 per-row-scaled repack.** Same 51.2 GB
  footprint (int8 = 1 B/dim) + ~640 MB bf16 row scales → Q8-class fidelity
  (~4× lower row error than FP8), zero memory cost vs fp8. **Source verified
  available:** Swift-matched bf16 PLE shards download publicly from ukisai's
  W4A16 repo (31 files × 3.2 GB; provenance test above confirms they match our
  table). ~50–100 LOC patch to `vllm_ple_mmap.py` (I8 dtype + resident
  row-scale tensor + GPU dequant at gather); prior art: Facebook rowwise uint8
  production embeddings, llama.cpp Q8_0, unsloth's Q8_0 engram for this model.
  GATED behind the eval battery (B1–B4 + row-fidelity ≤0.008 RMSE). bf16 table
  drop-in is ALREADY supported by the fork (zero code) — feasible via demand
  paging (the "95 GiB infeasible" framing was too strong: it's a cache ceiling,
  not a commitment) but 2× IO / half cache coverage; use as the A/B reference
  arm, not production. Full plan: `research/accuracy-ple-ngram.md` §4.

## Why draft-side levers are accuracy-safe

Block rejection sampling with an exact target guarantees the output
distribution equals the target's regardless of draft quality (arxiv
2403.10444)[6]: a worse draft can only lower acceptance (speed), never change
outputs. This covers: int4/sliced draft head, FP8 drafter experts, index
sharing, confidence-stop, k changes. The boundary: anything that touches
TARGET compute or storage (KV dtype, GDN state dtype, dense/expert precision,
PLE table, indexer) is NOT covered by this argument and needs evals.

## Eval battery (gate for ANY target-side precision change)

Adapted from the recipe's published gates[1]:
1. **GSM8K fixed 100-problem subset** (temp 0.6, top-p 0.95, thinking on,
   max 3072) — gate ≥98/100 (recipe: 99/100).
2. **Arithmetic fixed checks** (12) — gate ≥11/12.
3. **Needle-in-haystack at 32k and 128k** — pass both (fp8-KV pre-fix
   collapse 91%→13% is the cautionary tale[9]).
4. **Ten-task format/length suite** — ≥9/10.
5. **Long-form perplexity** on a held-out corpus vs the current stack as
   reference (detects subtle drift benchmarks miss).
6. **Multilingual / rare-token probe** (PLE-specific: rare trigrams,
   non-English text — where a low-bit table would hurt first).
Run on the CURRENT stack first to establish the baseline, then A/B any
precision change. Never ship a target-side precision reduction that fails
any gate.

## Research landed (2026-11-20) — verdict summaries

Full cited reviews (61 sources combined, citation-verified):
`research/accuracy-kv-state.md` (KV/state/indexer precision) and
`research/accuracy-ple-ngram.md` (PLE deep-dive + upgrade plan).

| option | verdict | key evidence |
|---|---|---|
| KV fp8 e4m3 (calibrated or not) | **GATED** | recipe ships it (GSM8K 99/100 on this model) BUT FA3 accumulation bug collapsed NIAH 91%→13% (fixed→89%); QSA Triton path dequantizes to bf16 (no FA3) — needs FP32-accum kernel audit + full battery |
| KV fp8 e5m2 / fp4 / int4 | **AVOID** | e5m2: zero evidence; fp4/int4: QSA rejects non-bf16/fp8, and NVFP4 KV measured SLOWER (44.0 vs 56.8–58.6 tok/s on this model/GB10, −23.6%@32K) |
| GDN state bf16 | **GATED** | recipe+SGLang ship it, but no controlled fp32-vs-bf16 A/B at 128k+; sibling INT8-state collapse GSM8K 81%→41% (vllm#55196) proves delta-rule compounding risk |
| GDN state fp8/int8 live | **AVOID** | unsupported live dtypes; the paper's FP8 claim is a write-once gated-residual stream, NOT recurrent state |
| MTP-layer KV bf16 (current) | **SAFE** | recipe A/B: +7.5% greedy decode over fp8 across 68 prompts (NVIDIA forum 385463); enforced via skip-layers 48 |
| QSA indexer bf16 (current) | **SAFE** | discrete top-K selection makes metadata precision correctness-critical; patches 0002/0007 keep it exact |
| dense block-128 FP8 (current) | **SAFE** | eval-proven on exact model+scheme (99/100); verified W8A8 block-128 static-weight/dynamic-act scales from pinned source |
| per-tensor W8A8 dense | **AVOID** | outlier-heavy models degrade sharply (gemma-4 measured) |
| PLE FP8 (current) | **SAFE w/ scale check** | provenance verified frozen; Q5–Q6 class; scale trap guarded in both builds; known-answer canary every build |

Eval battery upgraded to B0–B6 in `research/accuracy-kv-state.md` (adds B0
kernel/config audit, B5 draft-side acceptance A/B, B6 state-resume/long-gen
drift; decision rule: target-side needs B0–B4+B6 on OUR build — existence
proofs elsewhere justify trying, never shipping).

## Sources

[1] https://github.com/salient-data/qwen38-next-dgx-recipe — salient-data Qwen3.8-Flash-Next DGX Spark recipe (14 patches, results, provenance)
[2] https://github.com/tonyd2wild/Qwen3.8-Flash-Next-NVFP4-DGX-Spark — tonyd2wild original recipe + mtp_draft_vocab.py + bench harness
[9] https://vllm.ai/blog/2026-04-22-fp8-kvcache — vLLM FP8 KV cache blog
[10] https://arxiv.org/abs/2610.21810 — n-gram table quantization study (measured on this exact Qwen table family: NVFP4/RTN-3/2-bit eval deltas)
[11] research/accuracy-ple-ngram.md — PLE audit (30 sources): fidelity simulation, provenance test, int8-repack plan
[12] research/accuracy-kv-state.md — KV/state precision review (31 sources): verdicts + B0–B6 eval battery
[13] https://github.com/vllm-project/vllm/issues/55196 — INT8 uniform GDN state collapse GSM8K 81%→41% (error-feedback recovers)
