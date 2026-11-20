# Roadmap to 100 / 150 tok/s single-stream

Status 2026-11-19: **75.9 tok/s** best-case (counting), 44 prose, cycle ~53 ms,
acceptance ~4.0 counting / ~2.2 prose. Roofline: ~5.6–6 GB weight traffic per
verify forward; GB10 measured decode ruler 230–245 GB/s → floor ~23–26 ms/cycle.
**100 needs cycle ≤40 ms or acceptance ×1.32; 150 needs cycle ≤25 ms + acceptance
≥3.75** (or cycle 30 + acc 4.5). Absolute ceiling ~223–228 tok/s.

**Verdict (deep research, `research/roadmap-150-research.md`): 150 is reachable
on counting/code/structured workloads (projected 127–220); NOT on open prose
(80–120 — best published hybrid prose acceptance is τ=2.83[25], and 150 would
need +35–60% beyond that).** The binding constraint is the cycle, not the
weights.

Full porting specs: `research/recipe-patches-spec.md` (10 patches, verbatim
hunks), `research/upstream-guard-specs.md` (guards + enablement sequence).

## Phase 1 — recipe levers (lossless, draft-side)

- **0008 confidence-stop + k=6**[15] — **DONE 2026-11-19 (P-10), KEPT.**
  Measured (warm 2nd run): counting 75.9→**95.8** (+26%), code 73.2→**79.5**
  (+8.6%), reasoning 105.4→**123.6** (+17%), conc4 flat 87.0; prose −13% /
  chat −10.5% (the recipe's documented trade). Gates: arithmetic + needle
  @21.7k tokens PASS; early-stop confirmed via per-position acceptance decay.
  Port was near-verbatim: new
  `v1/worker/gpu/spec_decode/confidence_stop.py`, hooks in `speculator.py
  sample_draft` (line ~444; `draft_token_confidence_probs` already tracked),
  propose loop, verify-trim, scheduler stats. Algorithm: keep drafting while
  top-1 prob ≥ 0.7 (log-domain compare), first draft always kept,
  fallback_depth=3. **Hard exclusivity:** disable `enable_adaptive_verification`
  and `num_speculative_tokens_per_batch_size` (we use neither). Compatible with
  index sharing + probabilistic draft + block rejection.
  **Enablers required for k=6:** 0009 skinny-GEMM row plans (our fork has NO
  `low_latency_gemm.py` — 7-row verify would fall back to slow cuBLAS paths;
  implement or find the fork's equivalent) and 0007 QSA raw-ring widening
  (`qsa_ring_capacity()`, span=compress_ratio+k; cr=4 fits via widening ≤2×).
- **0011 context-aware sparse head**[16] — **DONE 2026-11-19 (P-11), KEPT.**
  Measured: Dutch prose +19%, reasoning +22%, prose +5%, English structured
  −2% (acceptance already ~99% there — the recall gain has nothing to buy;
  kept for the owner's multilingual traffic). NVFP4 rows + fp8 Triton scorer;
  three fork-drift kernel fixes (PROVENANCE P-11). Needles PASS @21.7k/100.9k.
  Upstream measurement on this exact model +
  MTP on a DGX Spark: +13.8% c1 (BF16 rows), +23.3% (NVFP4 rows); draft recall
  94.7→99.2%, multilingual 64.8→88.6%**[24]. Mechanism: static 32,766 ids
  (literally 0..32765, BPE-merge-order prefix, +EOS → 32,768 rows) + 16,384
  rows/token picked by a rank-256 SVD-basis scorer over the remaining ~215k
  candidates, exact logits for picked rows. Port: new
  `model_executor/layers/draft_vocab.py` (649 lines) + `mtp.py compute_logits`
  hook reusing our `_dv_build` row-rebuild machinery. Cost ~128 MB/draft
  (~0.52 ms) vs our int4 slice ~0.35 ms — the acceptance lift pays for it.
- **0014 per-batch head switch** — small gate: batch 1 → context head + k=6;
  batch ≥2 → int4 65k slice + k=3 (we already keep both head paths).
- **0010 RecoverSSM**[17] — P3, large hand-port (5 files) + PLE-conv adaptation;
  fp32 replay record at k=6 = 12.4 MB/block × 36 layers — re-profile memory.
  Enables bit-exact state commit/rollback for deep speculation.
- **0001 PLE gather pool** — our `vllm_ple_mmap.py` already has the architecture;
  port the 64-worker preadv pool + fadvise WILLNEED + unique-id dedup (cold
  prefill 89 s → 13 s on GB10 in the recipe). **Scale trap verified CLOSED in
  our fork:** `ple_layer.py::_dequantize_embeddings` multiplies gathered fp8
  rows by `weight_scale` and raises loudly if missing (see accuracy-impact.md).

Expected: acceptance 2.2 → ~2.8–3.2 mixed, draft cost ↓ → **85–100**.

## Phase 2 — FULL cudagraphs (the cycle-time lever, corrected picture)

Research corrections to earlier assumptions (`research/upstream-guard-specs.md`):

- **#51008 is closed/superseded — nothing to port.** Uniform FULL steps already
  have ~0 eager GDN invocations; the MTP head does NOT re-run GDN. The real
  structural lever: **PIECEWISE re-runs every splitting-op break in Python on
  every replay** — that is our 53-vs-23 ms gap. (The 15.4 ms/48-layer eager-GDN
  microbench is standalone cost, ~11.5 ms scaled to our 36 layers, paid only on
  non-uniform/mixed steps ~4.5%.) torch.compile on GDN is 1.7× SLOWER — keep
  splitting_ops[12].
- **#53051 dispatch guard ALREADY in our base** at both MRV2 call sites.
  Missing: #55123-style replay-side assert before `run_fullgraph` + builder-side
  GDN/PLE-conv buffer invalidation on prefill builds. Exact code in the spec[13].
- **#49010 masked-XQA spec-as-decode route, persistent mask cache,
  UNIFORM_BATCH support, capture clamp: ALL already in base.** Remaining hunks
  (isolated-stream perf, fp8 dtype) deferred — KV is bf16[14].

**The crux is PLE capture-safe staging** (biggest risk in the whole project):
- consume-only mode inside FULL (miss = raise, never sync-gather);
- **FIXED-ADDRESS pinned `graph_rows` buffer** — double-buffered prefetch slots
  bake the capture-time source address into the replayed H2D → the graph
  forever reads the wrong slot (silent corruption). One fixed staging address;
- dummy/capture pre-staged zero rows; padded-token shape contract; no
  `.item()`/host-waits/pageable copies in the captured region.
- Gate: **byte-equivalence** (PLE rows are exact lookups) + acceptance + miss≈0.

Enablement sequence: G1–G5 guards + trap suite on PIECEWISE (4-token trap
prompt, state checksums, golden outputs) → PLE staging → GDN/PLE-conv audit →
QSA indexer audit → flip `cudagraph_mode=FULL_AND_PIECEWISE` **removing nothing
from splitting_ops initially** (mixed steps stay PIECEWISE; all four backends
already declare ≥UNIFORM_BATCH) → capture sizes n×(k+1), watch KV pool shrink.
**Rollback = one flag back to PIECEWISE.** Cycle 53 → ~25–35 ms → **100–130**.

## Phase 3 — acceptance headroom (toward 150)

- **DFlash2 — DONE 2026-11-20 (P-12), shipped as opt-in structured mode.**
  `incoai/Qwen3.8-Flash-Next-DFlash2` (Apache-2.0)[25][26], k=7 (block 8):
  **counting 114.0 (≥100 MET), code 99.9**, acceptance 7.94/8 counting.
  k sweep: k3 67.6 → k6 102.6 → k7 114.0. Prose/reason/conc4 −15..−24% vs MTP
  mode (full-block cost, no confidence early-stop) → MTP stays boot default.
  Ported: target-feature capture (HC-stream mean at layers 5/15/25/35/45),
  method whitelist, frontier/gds/leaf flag cluster dropped. Needles PASS
  @21.7k/100.9k — dflash#172 rollback bug[27] does not reproduce here. k≥10
  crash risk[28] — stay ≤7. Original claim below for reference:
  At k=3 it beats native MTP on every task: τ 2.50→2.83 MT-Bench, 2.52→2.94
  HumanEval, 3.08→3.26 GSM8K; **+13–24% tok/s at c=1**. The #41190 hybrid
  acceptance collapse was a drafter-porting artifact, since fixed[33]; healthy
  hybrid τ published (DFlash paper Table 11: 6.0/7.2/3.9 math/code/MT-Bench on
  the sibling)[32]. **Our fork already ships `v1/worker/gpu/spec_decode/dflash2/
  speculator.py`** — port = checkpoint loading + wiring audit, not from scratch.
  Risks to audit first: GDN recurrent-state rollback not lossless in the HF
  loop (dflash#172 — check our fork's path)[27], DFlash2+vLLM prefix hits→0
  (#165), Spark crash k≥10+prefix (#42084 — stay k≤6)[28], quantized-drafter
  acceptance collapses. Block drafting = k tokens in ONE forward → draft cost
  collapses; with FULL graphs this is the 150 path on structured text.
- **EAGLE-3 trained head — demoted to A/B fallback.** Training on the Spark is
  feasible overnight (SpecForge Qwen3-Next preset[30]; ModelOpt offline/online/
  streaming capture[31]; ~6–8 GB trainer fits the serving headroom; feature
  cache 210–630 GB on NVMe; capture ~1.7–5 h + 6 epochs ~8–14 h). BUT expected
  lift vs native MTP is uncertain/modest: sibling hybrid MT-Bench speedup only
  1.18×[8], and NVIDIA rates EAGLE-3 "lower acceptance length than MTP" for
  larger models. Aux hidden states must come from the 12 full-attn layers (GDN
  recurrent states unusable). Train as a candidate, not the primary plan.
- Adaptive verification exists in the fork; needs FULL-graph cost samples
  (Phase 2 unlocks it) — and is mutually exclusive with confidence-stop.

## Original methods — prior-art verdicts

- **O1 — PLE-driven draft-vocab selection: PARTIALLY ANTICIPATED, narrow real
  novelty.** The context-aware head (#59740/#67220) already does per-context
  row picking via rank-256 scoring[16][24]; nearest art also SpecVocab,
  DynaSpec, FR-Spec, SAM-Decoding/REST, patents WO2025227352A1,
  US20250245430A1. **Novel remainder: using PLE trigram-table hits as the
  selection signal** — zero extra scoring compute + retrieval-grounded
  rare/multilingual tail coverage; not found in papers/repos/patents searched.
  Caveat: PLE gives embeddings, not next-token distributions — A/B as
  union/override of the rank-256 scorer.
- **O2 — Verification-logit head calibration: STRONGLY ANTICIPATED.** OSD
  (ICML 2024)[29], DVI, ReSpec, AdaSPEC + ModelOpt streaming tooling; patents
  incl. Huawei US20250384043A1 (pending — avoid claiming draft-selection-policy
  training). Value = engineering integration (zero-overhead verify-path logging
  + periodic LoRA calibration on this GDN+PLE box) and distribution-shift
  insurance, NOT a novel method and not a 150 lever.
- **O3 — Confidence-gated k:** effectively the recipe's confidence-stop (port,
  not original).
- **O4 — PLE int8 per-row repack (accuracy upgrade, zero memory cost).** The
  running PLE table is fp8 e4m3 with a single per-tensor scale (~Q4-class
  fidelity — below the owner's Q6 threshold). Repack from the bf16 source to
  int8 + per-row bf16 scales: same 51.2 GB footprint + ~640 MB scales, Q8-class
  fidelity, dequant at gather time. Quality lever, not speed — gated on the
  eval battery in `docs/accuracy-impact.md`.

## Recipe settings we deliberately do NOT copy (accuracy rule)

The recipe's own serve config uses `--kv-cache-dtype fp8_e4m3
--kv-cache-dtype-skip-layers 48`, `--mamba-ssm-cache-dtype bfloat16`,
`--gpu-memory-utilization 0.80`, V2 model runner + FULL_DECODE_ONLY. The fp8-KV
and bf16-state choices are quality trades excluded by the owner's accuracy-first
rule (see `docs/accuracy-impact.md`); our lossless variant keeps bf16 KV + fp32
GDN state and targets FULL_AND_PIECEWISE on the MRV2 path we already run.

## What NOT to do (verified dead ends on this hardware/model)

W4→NVFP4 expert requant (FP4 GEMM slower than Marlin at M≤256)[3]; flashinfer
autotune / trtllm-gen expectations (no sm_121 cubins; TRT-LLM QSA path corrupts
long-ctx on SM121)[3][10]; GDN decode kernel swaps (CuTe SM100-only; cuDNN frost
declines hidden 2560)[10]; torch.compile on GDN (1.7× slower)[12]; clock locking
(firmware power cap); raising KV budget (steals PLE cache); 4-bit KV; fp8
full-vocab draft head; FLy (lossy)[7]; backporting vllm#49757 (harmful on this
base, per guard spec).

## Measurement discipline

nsys/torch-profiler C1 trace to attribute the cycle gap before ranking kernel
work; per-request acceptance histograms per workload class; vocab-coverage
histogram of real traffic; pgmajfault + iostat during batch decode; greedy
equivalence + trap suite after ANY graph/state change; bench twice, keep the
second. Lossless invariant: greedy token-by-token identity vs no-speculation.

## Sources

[3] https://github.com/sovereignbrah/gb10-inference-wiki/blob/main/05-decode-optimization.md — gb10-inference-wiki decode optimization (GB10 ruler, Marlin efficiency, draft-head ladder)
[7] https://arxiv.org/abs/2511.22972 — FLy: training-free lossy speculative verification
[8] https://huggingface.co/blog/lujangusface/tw-eagle3-qwen3-coder-next — EAGLE-3 trained draft head for Qwen3-Coder-Next (sibling hybrid)
[10] https://docs.sglang.io/cookbook/autoregressive/Qwen/Qwen3.8-Flash-Next.md — SGLang cookbook Qwen3.8-Flash-Next (sm120 GDN, mamba slots)
[12] https://github.com/vllm-project/vllm/pull/51008 — vLLM #51008 uniform FULL capture eliminates eager GDN
[13] https://github.com/vllm-project/vllm/issues/53051 — vLLM #53051 prefill misdispatch into spec FULL graph skips GDN state writes
[14] https://github.com/vllm-project/vllm/issues/49010 — vLLM #49010 FULL+MTP GDN state corruption via XQA sm120
[15] https://github.com/vllm-project/vllm/pull/60068 — vLLM #60068 adaptive drafter early-stop (confidence stop)
[16] https://github.com/vllm-project/vllm/pull/59740 — vLLM #59740 FR-Spec context-aware sparse draft head
[17] https://github.com/vllm-project/vllm/pull/58863 — vLLM #58863 RecoverSSM GDN+PLE conv rollback
[24] https://github.com/vllm-project/vllm/issues/67220 — vLLM #67220 context-aware sparse head MEASURED on Qwen3.8-Flash-Next+MTP on DGX Spark
[25] https://huggingface.co/incoai/Qwen3.8-Flash-Next-DFlash2 — incoai DFlash2 trained drafter for Qwen3.8-Flash-Next (exact target)
[26] https://inco.ai/blog/dflash2 — inco.ai DFlash2 blog
[27] https://github.com/z-lab/dflash/issues/172 — dflash #172 GDN recurrent-state rollback not lossless in HF loop
[28] https://github.com/vllm-project/vllm/issues/42084 — vLLM #42084 DFlash Spark crash k>=10 + prefix
[29] https://arxiv.org/abs/2310.07177 — OSD: online speculative decoding (verify-logit draft calibration, ICML 2024)
[30] https://github.com/sgl-project/SpecForge — SpecForge EAGLE-3 training (Qwen3-Next preset)
[31] https://github.com/NVIDIA/Model-Optimizer/tree/main/examples/speculative_decoding — ModelOpt speculative decoding training/capture examples
[32] https://arxiv.org/abs/2602.06036 — DFlash paper (parallel block drafting)
[33] https://github.com/vllm-project/vllm/issues/41190 — vLLM #41190 DFlash hybrid acceptance collapse (porting artifact, since fixed)
