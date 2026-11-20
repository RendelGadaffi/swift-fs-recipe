# Attribution: every tok/s gain of swift-fs over swift-prod

**Measured:** 2026-11-19, one DGX Spark (GB10, sm_121, 121 GiB unified). Same fixed
prompt suite (`bench/suite.py`), temperature 0, warm second runs, both engines on
the same checkpoint (`Swift-Qwen3.8-Flash-Next`, ukisai AutoRound W4A16, arch
`Qwen4ExpForConditionalGeneration`). Raw data: `bench/results/suite_results.jsonl`.

**Baseline (swift-prod):** DGX iter6d vLLM image, MTP k=3, block rejection,
**shared bf16 full-vocabulary draft head** (the drafter reuses the target's
1.27 GB lm_head every draft step). Counting decode: **57.6 tok/s**.

**Final (swift-fs):** FlashStates fork (vLLM v0.33.0 base + DGX model graft),
MTP k=3, block rejection, **private int4 Marlin draft head on a 65,536-row vocab
slice**, FP8 drafter experts, QSA index sharing. Counting decode: **75.9 tok/s**
(+32%). Full suite:

| workload | swift-prod | swift-fs | gain |
|---|---|---|---|
| counting (best-case) | 57.6 | 75.9 | +32% |
| code | 57.1 | 73.2 | +28% |
| prose | 32.4 | 44.1 | +36% |
| reasoning (thinking budget 200) | 101.1 | 105.4 | +4% (noisy case) |
| chat | 39.2 | 55.0 | +40% |
| 4-stream aggregate | 79.7 | 87.0 | +9% |

**+ P1 confidence-stop + k=6 (2026-11-19, warm 2nd run, same suite):**

| workload | run-1 (k=3) | + confidence-stop k=6 | delta |
|---|---|---|---|
| counting | 75.9 | **95.8** | **+26%** |
| code | 73.2 | **79.5** | **+8.6%** |
| prose | 44.1 | 38.4 | −13% (known recipe trade) |
| reasoning | 105.4 | **123.6** | **+17%** |
| chat | 55.0 | 49.2 | −10.5% (known recipe trade) |
| 4-stream aggregate | 87.0 | 87.0 | flat (fallback depth 3 by design) |

**+ P2 context-aware NVFP4 draft head (FINAL config, warm 2nd runs):**

| workload | swift-prod | FINAL swift-fs | total gain |
|---|---|---|---|
| counting | 57.6 | 93.9 | **+63%** |
| code | 57.1 | 78.3 | **+37%** |
| prose | 32.4 | 40.3 | **+24%** |
| reasoning | 101.1 | 151.3 | **+50%** |
| chat | 39.2 | 46.6 | **+19%** |
| 4-stream aggregate | 79.7 | 93.4 | **+17%** |
| Dutch prose (probe) | — | 33.1 | +19% vs P1 (27.7) |

Gates: arithmetic PASS (stream + non-stream), needles PASS @21,704 and
@100,904 prompt tokens. Run-to-run variance on chat/conc4 is ±10%; counting
and code are stable (±2%).

Gates: arithmetic PASS (non-stream + 3/3 stream), needle-in-haystack PASS at
21,704 prompt tokens (validates the widened QSA ring under speculation).
Early-stop mechanism confirmed live: per-position accepted-token counts decay
797/465/303/170/153/144 (rounds terminate early on low-confidence traffic).
Lossless: trimming only removes proposals; the target verifies every emitted
token; trimmed placeholders roll back via the scheduler's output-derived
rejection count. Prose/chat regressions are the recipe's documented trade
(per-step confidence readback serializes draft steps; short rounds on
low-acceptance text) — structured workloads, the ≥100 tok/s target, win big.

## Decomposition method

Cycle time = acceptance ÷ tok/s. Acceptance on the counting case is 3.99
(measured via `--per-request-spec-decode-metrics detailed`); prod's acceptance is
assumed ≈4.0 (same model, same k, and a full-vocab bf16 head drafts at least as
well as a sliced one) — prod was not instrumented, so this is the one assumed
input. Draft-head cost per step = head bytes ÷ 273 GB/s spec bandwidth; the
measured GB10 decode ruler is 230–245 GB/s.[3] The decomposition below reproduces
the independently measured intermediate stage (bf16 slice head, 67–68 tok/s,
benchmarked before the int4 fix existed), which is why it is trustworthy.

| stage | tok/s | cycle | head traffic/cycle | step gain |
|---|---|---|---|---|
| prod: shared bf16 full-vocab head | 57.6 | 69.3 ms | 3 × 1.27 GB ≈ 14.0 ms | — |
| + private bf16 65k-slice head | ~67.5 | 59.2 ms | 3 × 336 MB ≈ 3.7 ms | **+17%** |
| + int4 RTN Marlin quant of that head | 74.2 | 53.8 ms | 3 × 84 MB ≈ 0.9 ms | **+10%** |
| + FP8 drafter experts + QSA index sharing | 75.9 | 52.6 ms | (draft-layer cost ↓) | **+2%** |

Draft-head traffic alone explains 13.1 of the 16.7 ms cycle gap (**78%**).

## Gain 1 — private reduced-vocabulary draft head (+17%)

**Reason.** The MTP drafter's lm_head read dominates draft-step cost. Restricting
the draft head to a 65,536-row vocabulary slice cuts per-draft weight traffic from
1.27 GB to 336 MB (bf16), and a *private* head (built once at load, not shared
with the target) lets the slice be quantized independently of the target head.
Out-of-slice tokens get q=0 and can never be accepted — the slice is an acceptance
ceiling, but on this traffic the ceiling is not binding (see Negative results).

**Method source.** Reduced-vocabulary drafting originates in tonyd2wild's
`mtp_draft_vocab.py`[2] and is ported into the salient-data recipe as patch 0002
(`0002-fp8-dense-and-draft-vocab.patch`, reference copy in
`research/upstream-recipe/`); the recipe serves the 65,536 lowest token ids for
2–6 concurrent requests.[1] The fork's `nvidia/mtp.py` carries the same private
head mechanism (`_dv_build`, `VLLM_MTP_DRAFT_VOCAB=ids.npy`); our slice ids come
from an eval-corpus frequency list. The general technique is frequency-ranked
draft-vocabulary reduction for speculative decoding.[16]

**Evidence.** Measured 67–68 tok/s with the bf16 slice head (pre-int4 session
bench, 2026-11-19); roofline Δcycle 10.2 ms vs measured 10.1 ms.

## Gain 2 — int4 RTN Marlin quantization of the private head (+10%)

**Reason.** Quantizing the sliced draft head to int4 (RTN, group 128, Marlin
layout) cuts per-draft traffic a further 4× (336 → 84 MB). The **target lm_head
stays bf16 and exact**, and block rejection sampling guarantees the output
distribution is the target's regardless of draft quality[6] — so this is
lossless: it can only change acceptance, never correctness. Measured acceptance
was unchanged (33.4% int4 vs 34.1% bf16 on the probe), confirming precision is
not the bottleneck.

**Method source.** **Original fix.** The fork already had an int4 draft-head path
(`VLLM_MTP_DRAFT_HEAD=int4`) but it crashed at load: the call used a foreign
`marlin_quantize` signature (6-tuple return, bool 4th arg) while the fork's
helper returns `(w_ref, q_w, scales)` with `input_dtype` 4th. We corrected the
call in `nvidia/mtp.py` (diff in `recipe/patches/PROVENANCE.md`, fix P-07).
Prior art for quantized draft heads: the recipe's NVFP4 draft head (patch 0003,
upstream vllm#59973)[1][20] and the gb10-inference-wiki draft-head cost ladder
(int4 slice 0.32 ms/draft vs bf16 full 4.66 ms).[3]

**Evidence.** 74.2 tok/s stable across 3 runs; correctness gate (17+25=42 under
MTP) pass; suite `run1`/`final_fs_*` records.

## Gain 3 — FP8 drafter experts + QSA index sharing (+2% combined)

**Reason.** (a) The MTP drafter's 512 routed experts are bf16 (~5 GB resident);
casting them to per-tensor FP8 at load halves draft MoE traffic. Draft-only →
lossless under verification.[6] (b) `index_share_for_mtp_iteration=true` makes
draft steps 1..k−1 reuse step-0's QSA indexer top-k indices instead of re-running
the indexer — skips 2 indexer passes per cycle; draft-only approximation, target
verification unaffected.

**Method source.** FP8 dense/drafter casting: recipe patch 0002 ("cast BF16 dense
layers to FP8 block-128")[1]; our fork's switch is `VLLM_DRAFTER_EXPERTS_FP8` in
`vllm_fp8_hybrid.py`, which we repaired (constructor took `moe=layer.moe_config`,
not `layer=`; canonical pattern from the fork's online-quant base — fix P-08 in
`recipe/patches/PROVENANCE.md`). On sm_121 the FP8 MoE backend selector falls back
to TRITON (CUTLASS tensor-scaled FP8 MoE unavailable); the runtime log line
`Using TRITON Fp8 MoE backend` is the acceptance gate.[3][10] Index sharing is a
fork/DGX model feature (`config/speculative.py`, `mtp.py:set_skip_topk`), related
in spirit to the recipe's per-batch speculation settings (patch 0014).[1]

**Evidence.** Suite `run1_draftfp8_indexshare` vs the int4-only stage: 74.2 →
75.9 warm; conc4 83.2 vs 77.6 pre-sweep baseline (+7%).

## Gain 4 — confidence-stop + k=6 (P1: +26% counting, +8.6% code, +17% reasoning)

Port of recipe patch 0008 (upstream vllm#60068)[15], implemented 2026-11-19
(`recipe/patches/P-10_port_confidence_stop.py`, 9 files, md5-verified baked).
Mechanism: while ONE request decodes, draft up to k=6 but stop the round as
soon as the drafter's top-1 probability drops below 0.7 (log-domain compare,
first draft always kept); the verify step is trimmed to the drafts actually
produced. At batch ≥2, fixed fallback depth 3 (no per-step readback — it does
not pay off past one request). Why it wins: deterministic traffic (counting,
code, structured reasoning) keeps confidence ≥0.7 for all 6 drafts → ~7
tokens per verify cycle instead of ~4, and the skinny-GEMM row-fill enabler
(0009) keeps 2..7-row verify GEMMs on SM121 plans; low-confidence traffic
stops early instead of paying for 3 wasted drafts. Enabler 0007 widens the
QSA raw-key ring 12→16 rows (cr=4, k=6, block 1568) so rejected draft rows
never overwrite committed keys — needle @21.7k tokens passes. Sources:
recipe PROVENANCE 0008/0007/0009[4], upstream PR #60068[15], #54912 (ring).
Measured cost: prose −13%, chat −10.5% (per-step readback serialization +
short rounds) — the same trade the recipe reports; kept because the target
workloads (code/structured, ≥100 tok/s) gain 8.6–26% and quality is untouched.

## Gain 5 — context-aware NVFP4 draft head (P2: Dutch +19%, reasoning +22%, English structured −2%)

Port of recipe patches 0011 (upstream vllm#59740)[16] + 0014 (per-batch head
gate), implemented 2026-11-19 (`recipe/patches/P-11_port_context_head.py` +
`final/` kernel-drift fixes). Mechanism: the draft head computes exact logits
for 32,768 static rows (BPE-merge-order prefix 0..32765 + EOS, NVFP4
weight-only) plus 16,384 rows **picked per draft token by context**: a
rank-256 SVD-basis scorer (fp8, Triton scaled-mm) ranks all ~215k remaining
rows, the best 16,384 get exact NVFP4 gather-GEMV logits, scattered into a
full-vocab tensor that is −inf elsewhere. Batch ≥2 keeps the int4 65k slice
(0014 gate). Lossless: the target verifies with the full bf16 vocabulary.
Measured on this exact model upstream: +13.8% c1 (BF16 rows) / +23.3%
(NVFP4), multilingual draft recall 64.8→88.6%[24]. On our suite the English
structured gain did NOT materialize (acceptance already ~99% with k=6 +
confidence-stop — nothing left to buy; head cost ~0.5 ms/draft → −2%), but
**Dutch prose +19%, Dutch code +4%, reasoning +22%, prose +5%** — kept for
the owner's multilingual traffic. Three fork-drift kernel fixes were needed
(Humming fp8 import gap → forced Triton kernel; fp4-marlin 19-arg call site;
marlin workspace allocation) — documented in PROVENANCE P-11.

## Gain 6 — DFlash2 block drafter, opt-in structured mode (counting 114.0, code 99.9)

`incoai/Qwen3.8-Flash-Next-DFlash2`[25] — a 0.6B block-diffusion drafter trained
for THIS EXACT target (5 layers, hidden 2560, 2-tap dynamic conv + rank-256
path selector, target features = completed outputs of layers [5,15,25,35,45]
averaged over the 4 hyper-connection streams). Block drafting proposes k tokens
in ONE forward instead of k autoregressive steps[32]. The fork already shipped
the dflash2 speculator + model class; what was missing (ported 2026-11-19/20,
P-12): (1) target-feature capture in the Qwen4Exp forward (EagleModelMixin +
SupportsEagle3 + HC-stream-mean capture, semantics from incoai's SGLang capture
patch — delayed HC combine materialized at capture layers, the same equivalence
the deepstack branch uses); (2) the model-config method whitelist relaxed to
allow `dflash`; (3) frontier-checkpoint flags dropped for this mode (the frontier
manager rejects the drafter's SlidingWindowManager KV group; gds eviction +
leaf flags depend on frontier — all four dropped together). GDN-state rollback
without frontier verified lossless: needles PASS @21,704 and @100,904 tokens
(the dflash#172 HF-loop rollback bug[27] does not reproduce in this fork's
verify path). k sweep (warm): k=3 counting 67.6 → k=6 102.6 → **k=7 114.0**
(acceptance 7.94/8 = 99.3% on counting; block 8 = checkpoint max; k≥10 crashes
with prefix upstream[28] — stay ≤7). Code k=7: **99.9** (acc 6.85/8).
**Why it wins structured:** one block forward (~20 ms) replaces 6-7 sequential
MTP draft steps; acceptance holds near-ceiling on deterministic text.
**Why it loses prose/reason/conc4 (−15..−24% vs MTP mode):** the block commits
to full depth even when acceptance is low — no confidence early-stop — so
low-acceptance traffic pays for wasted drafts. Kept as an OPT-IN mode
(`recipe/serve-flashstates-dflash.sh`); MTP mode stays the boot default for
balanced/multilingual traffic. First vLLM serving of this checkpoint on GB10
(upstream quickstart is SGLang on GB300; their block-4 limit was SGLang's QSA,
not the checkpoint — our fork runs block 8).

## Enablers — bring-up surgery (0 direct tok/s, but nothing runs without them)

All **original work** (ported where noted from the prod iter6d reference image),
documented with diffs in `recipe/patches/PROVENANCE.md` and
`docs/troubleshooting.md`:

- **Marlin graft (P-01):** the DGX compiled `_C::marlin_gemm` adds act-order args
  (`g_idx/perm/is_k_full`, 19-arg schema) vs the v0.33 base; ported prod's
  `apply_gptq_marlin_linear` + `MPLinearKernel` plumbing + MoE wrapper slots.
  Without it: `Expected Optional[Tensor] for 'perm' but found int` (the int is
  `wtype.id` shifted into the perm slot).
- **moe_align_block_size 7-arg fix (P-02):** fork wrapper passed 8 args vs the
  compiled 7-arg schema; dropped `scatter_idx` with a loud guard.
- **QSA cache bind normalization (P-03/04):** fork's padded LBNHC pool views vs
  DGX QSA ops' dense `[B,N,1,C]` expectation; normalize only when block-dense,
  else raise (silent strided acceptance would corrupt attention).
- **GDN backend fix (P-05), frontier ring declarations (P-06):**
  `resume_catchup="decode"` + `compression_ratio` on QSA rings +
  `--mamba-cache-mode align` so frontier checkpoints and MTP coexist.
- **Breakable-cudagraph disable:** fork auto-mode forces whole-forward capture;
  PLE's CPU copies die inside capture → `VLLM_USE_BREAKABLE_CUDAGRAPH=0` restores
  production's piecewise mode.
- **lm_head config surgery (P-09):** checkpoint ships bf16 lm_head but
  `quantization_config` declared it quantized → prod died at 96% load; set
  `lm_head: false` + drop from `modules_in_block_to_quantize`.

## FlashStates' own features — +0 tok/s today (honest row)

The fork's signature feature, **frontier hybrid checkpoints** (GDN/QSA state
recovery for prefix reuse), contributes **zero** decode throughput: decode is
architecturally independent of it, and prefix reuse is currently blocked at 0%
hits — `HybridCheckpointManager.complete()` requires every mamba group to cache a
boundary state, and the dilated PLE short-conv declares
`supports_update_block_table=False`, vetoing all recovery units. Its payoff is
multi-turn TTFT (4.3 s → ~0.2 s projected), which is the next engineering
project. The fork's value today is as the vehicle for the draft-side levers above
and the 100+ roadmap (`docs/roadmap-150.md`).

## Negative results (measured — do not retry blindly)

- **k=2 vs k=3:** worse single-stream on 4/5 cases (counting 62.5 vs 74.1);
  slightly better prose (+5%) and conc4 (+6%). k=3 stays for single-stream.
  Optimal k depends on draft-step cost; with cheap drafts, deeper k wins.[5][11]
- **Full-vocab int4 head (no slice):** net negative everywhere (counting 69.3 vs
  74.1): coverage gain on this traffic < the +2.65 ms/cycle head-cost break-even
  (~5% acceptance). The 65k slice is sufficient; coverage is not the bottleneck.
- **Stacked infra flags (seqs 32 + async-scheduling + dynamic-K +
  expandable_segments + 64 PLE workers):** OOM-killed the container mid
  weight-load (`OOMKilled=true`, exit 137). Infra flags go in one at a time with
  memory watched. See `docs/troubleshooting.md`.
- **FLy rejection sampling** (fork `fly.py`): +4–12% at K=3 but **lossy**
  (quality retention 96.3–97.9%)[7] — excluded by the lossless-only rule.

## Background: MTP itself

Without speculation the same fork serves 30.2 tok/s; native MTP (Qwen3-Next-style
multi-token prediction heads served as the drafter)[5] takes it to 67–76. Both
engines have MTP, so this is not a gain *vs prod* — it is the substrate the
draft-head levers act on.

## Sources

[1] https://github.com/salient-data/qwen38-next-dgx-recipe — salient-data Qwen3.8-Flash-Next DGX Spark recipe (14 patches, results, provenance)
[2] https://github.com/tonyd2wild/Qwen3.8-Flash-Next-NVFP4-DGX-Spark — tonyd2wild original recipe + mtp_draft_vocab.py + bench harness
[3] https://github.com/sovereignbrah/gb10-inference-wiki/blob/main/05-decode-optimization.md — gb10-inference-wiki decode optimization (GB10 ruler, Marlin efficiency, draft-head ladder)
[4] https://forums.developer.nvidia.com/t/six-weeks-optimizing-qwen3-8-flash-next-on-one-dgx-spark/385463 — NVIDIA forum: six weeks optimizing Qwen3.8-Flash-Next on one DGX Spark
[5] https://docs.vllm.ai/en/stable/features/speculative_decoding — vLLM speculative decoding docs
[6] https://arxiv.org/abs/2403.10444 — Block verification for speculative decoding (lossless, >= standard)
[7] https://arxiv.org/abs/2511.22972 — FLy: training-free lossy speculative verification
[10] https://docs.sglang.io/cookbook/autoregressive/Qwen/Qwen3.8-Flash-Next.md — SGLang cookbook Qwen3.8-Flash-Next (sm120 GDN, mamba slots)
[11] https://github.com/vllm-project/vllm/pull/35387 — vLLM #35387 MTP regression + cudagraph downgrade analysis
[15] https://github.com/vllm-project/vllm/pull/60068 — vLLM #60068 adaptive drafter early-stop (confidence stop)
[16] https://github.com/vllm-project/vllm/pull/59740 — vLLM #59740 FR-Spec context-aware sparse draft head
[20] https://github.com/vllm-project/vllm/pull/59973 — vLLM #59973 NVFP4 draft lm_head
[24] https://github.com/vllm-project/vllm/issues/67220 — vLLM #67220 context-aware sparse head MEASURED on Qwen3.8-Flash-Next+MTP on DGX Spark
[25] https://huggingface.co/incoai/Qwen3.8-Flash-Next-DFlash2 — incoai DFlash2 trained drafter for Qwen3.8-Flash-Next (exact target)
[27] https://github.com/z-lab/dflash/issues/172 — dflash #172 GDN recurrent-state rollback not lossless in HF loop
[28] https://github.com/vllm-project/vllm/issues/42084 — vLLM #42084 DFlash Spark crash k>=10 + prefix
[32] https://arxiv.org/abs/2602.06036 — DFlash paper (parallel block drafting)
