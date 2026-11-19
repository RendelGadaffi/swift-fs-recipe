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
| **PLE n-gram table** | **FP8 e4m3, SINGLE PER-TENSOR scale** | extracted from official `Qwen/Qwen3.8-Flash-Next-FP8` (Qwen's own release format) | **UNDER INVESTIGATION — see below** |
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
- **Fidelity analysis:** e4m3 has a 3-bit mantissa (4 significant bits incl.
  implicit) ≈ Q4-class per-element precision, and a single global scale means
  small-norm rows lose relative precision while outliers set the scale.
  **This is below Q6 fidelity — the owner's hypothesis is mechanistically
  plausible.** Embedding errors feed directly into the residual stream at
  layer 2 and propagate through 48 layers; lookup tables have no redundancy
  to absorb error (unlike overparameterized weight matrices).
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
  footprint (int8 = 1 B/dim) + ~640 MB bf16 row scales → Q8-class fidelity,
  ABOVE the Q6 threshold, zero memory cost vs fp8. Requires the bf16 source
  table (official Qwen3.8-Flash-Next bf16 or ukisai Swift source) and a
  gather-time dequant in `vllm_ple_mmap` (int8 rows → bf16 on GPU after
  gather; row scales applied per row). Feasibility + prior art: research in
  flight. bf16 table outright = ~95 GiB page cache → infeasible in the
  121 GiB pool alongside weights+KV (see memory-budget.md).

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

## Pending (research in flight)

- KV/state precision evidence review (fp8/fp4 KV, GDN state dtypes, MTP-KV
  bf16 rationale, QSA indexer precision) → `research/accuracy-kv-state.md`.
- PLE/n-gram precision: Qwen FP8 model-card parity, Saren toolchain quality
  validation, the scale trap explained, int8-repack feasibility + prior art
  → `research/accuracy-ple-ngram.md`.

## Sources

[1] https://github.com/salient-data/qwen38-next-dgx-recipe — salient-data Qwen3.8-Flash-Next DGX Spark recipe (14 patches, results, provenance)
[2] https://github.com/tonyd2wild/Qwen3.8-Flash-Next-NVFP4-DGX-Spark — tonyd2wild original recipe + mtp_draft_vocab.py + bench harness
[9] https://vllm.ai/blog/2026-04-22-fp8-kvcache — vLLM FP8 KV cache blog
