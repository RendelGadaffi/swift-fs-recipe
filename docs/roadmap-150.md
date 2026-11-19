# Roadmap to 100 / 150 tok/s single-stream

Status 2026-11-19: **75.9 tok/s** best-case (counting), 44 prose, cycle ~53 ms,
acceptance ~4.0 counting / ~2.2 prose. Roofline: ~5.6–6 GB weight traffic per
verify forward; GB10 measured decode ruler 230–245 GB/s → floor ~23–26 ms/cycle.
**100 needs cycle ~30 ms + acceptance ~3.0; 150 needs cycle ≤25 ms + acceptance
≥3.75** (or cycle 30 + acc 4.5). Both are physically inside the floor; the gap
is software overhead, not bandwidth.

## Phase 1 — recipe levers (lossless, draft-side)

The upstream recipe's single-stream settings: draft up to **k=6 with
confidence-stop** (stop when drafter top-1 prob < 0.7; k=3 at batch ≥2), plus a
**context-aware sparse draft head** (32,766 fixed ids + 16,384 rows chosen per
context). Patches vendored in `research/upstream-recipe/`:

- **0008 confidence-stop**[15] (upstream vllm#60068): early-stop the draft loop
  on low confidence — deeper k on easy positions, no wasted drafts on hard ones.
  Our fork lacks it; the speculator already tracks `draft_token_confidence_probs`
  (the hook exists). Port spec: `research/recipe-patches-spec.md` (in progress).
- **0011 context-aware sparse head**[16] (vllm#59740): per-context row selection
  lifts acceptance on real text beyond a static slice. Our fork has only the
  static 65k slice.
- **0014 draft-head-per-batch**: k and head variant switch with batch size
  (single-stream k=6 + sparse head; batch k=3 + 65k slice).
- **0010 RecoverSSM for Qwen GDN**[17] (vllm#58863): conv/state rollback for
  rejected drafts — enables deeper speculation without state-corruption cost.
  Fork has RecoverSSM for kimi_k3/glm5next only; port needed.
- **0009 skinny-gemm-rows**: tuned GEMV launch tables; bf16 cuBLAS GEMV runs at
  64% of nominal at batch 1 on GB10 (86% at batch 2–4)[3] — the lm_head alone is
  ~25–30% of verify traffic.

Expected: acceptance 2.2 → ~2.8–3.2 on mixed text, draft cost ↓ → **85–100**.

## Phase 2 — FULL cudagraphs (the cycle-time lever)

Our fork runs PIECEWISE with GDN/QSA/PLE as splitting_ops → **eager every step**
(48 eager GDN calls ≈ 15.4 ms CPU/pass in upstream microbenchmarks)[12].
FULL_AND_PIECEWISE captures uniform spec-decode steps (query_len = k+1) whole;
upstream fit +23.7 ms per spec token after FULL→PIECEWISE downgrade on a sibling
model[11], and drafter-chain FULL capture is worth ~15–18% of step time[18].
Cycle 53 → ~25–35 ms plausible → **100–130**.

Blockers mapped in our fork:
- `config/compilation.py:~1431`: `splitting_ops_contain_attention()` forces
  PIECEWISE — PLE/GDN/QSA must become capture-safe to leave the list.
- `~1449`: spec-decode FULL needs backend `AttentionCGSupport ≥ UNIFORM_BATCH`.
- PLE sync gather (np→np, CPU copies) is the capture blocker; the fork's async
  pinned staging class (prefetch D2H → worker preadv → consume→GPU) is the
  graph-safe path to enable.
- **Guards FIRST** (silent-corruption class): #53051 prefill misdispatched into
  the spec FULL graph skips GDN state writes (acceptance 12% vs 79%)[13];
  #49010 FULL+MTP corrupts GDN recurrent state via XQA on sm120[14]. Backport
  both, then greedy-equivalence + acceptance probes after every capture change.
  Guard code: `research/upstream-guard-specs.md` (in progress).

## Phase 3 — acceptance headroom (toward 150)

- **Trained EAGLE-3 draft head**: a sibling hybrid (Qwen3-Coder-Next, same
  36 GDN+12 attn/512-expert class) has a 278 MB trained head giving 1.37× vs
  no-spec[8]; no Qwen4Exp head exists — train via SpecForge/ModelOpt on aux
  hidden states from the 12 attention layers. Feasibility on the Spark itself:
  `research/roadmap-150-research.md` (in progress). Acceptance 3.0–3.5 at similar
  draft cost would add +35–60%.
- **DFlash** (parallel block drafting, k tokens in one forward): paper claims
  beats native MTP, but the hybrid-GDN port collapsed acceptance to 0.13–0.15
  vs MTP 0.667 (vllm#41190) — research spike only.
- Adaptive verification exists in the fork but needs FULL-graph cost samples
  (Phase 2 unlocks it).

## Original method proposals (prior-art check in progress)

- **O1 — PLE-driven context-aware draft vocab.** The PLE trigram table already
  encodes corpus n-gram statistics and is looked up every step for embeddings.
  Use the current context's trigram hits to select the per-context 16k draft-head
  rows (instead of prompt-token frequency): the same table that feeds embeddings
  feeds draft-vocab selection. Novel synergy if prior art is clean.
- **O2 — Verification-logit head calibration.** Target logits are computed
  anyway during verification. Log (context, target top-k) pairs as free training
  signal; periodically calibrate the int4 head's scales or refresh a small
  adapter — a self-improving draft head with zero extra inference cost.
- **O4 — PLE int8 per-row repack (accuracy upgrade, zero memory cost).** The
  running PLE table is fp8 e4m3 with a single per-tensor scale (~Q4-class
  fidelity — below the owner's Q6 threshold). Repack from the bf16 source to
  int8 + per-row bf16 scales: same 51.2 GB footprint + ~640 MB scales, Q8-class
  fidelity, dequant at gather time. Quality lever, not speed — gated on the
  eval battery in `docs/accuracy-impact.md`.
- **O3 — Confidence-gated per-step k without FULL graphs.** The fork's
  `OnlineAcceptanceEstimator` + `draft_token_confidence_probs` can drive a
  per-request k choice now (the full adaptive-verification cost tables need
  Phase 2, but a confidence-threshold policy does not).

## What NOT to do (verified dead ends on this hardware/model)

W4→NVFP4 expert requant (FP4 GEMM slower than Marlin at M≤256)[3]; flashinfer
autotune / trtllm-gen expectations (no sm_121 cubins; TRT-LLM QSA path corrupts
long-ctx on SM121)[3][10]; GDN decode kernel swaps (CuTe SM100-only; cuDNN frost
declines hidden 2560)[10]; clock locking (firmware power cap); raising KV budget
(steals PLE cache); 4-bit KV; fp8 full-vocab draft head; FLy (lossy)[7].

## Measurement discipline

nsys/torch-profiler C1 trace to attribute the cycle gap before ranking kernel
work; per-request acceptance histograms per workload class; vocab-coverage
histogram of real traffic; pgmajfault + iostat during batch decode; greedy
equivalence after ANY graph/state change; bench twice, keep the second.

## Sources

[3] https://github.com/sovereignbrah/gb10-inference-wiki/blob/main/05-decode-optimization.md — gb10-inference-wiki decode optimization (GB10 ruler, Marlin efficiency, draft-head ladder)
[7] https://arxiv.org/abs/2511.22972 — FLy: training-free lossy speculative verification
[8] https://huggingface.co/blog/lujangusface/tw-eagle3-qwen3-coder-next — EAGLE-3 trained draft head for Qwen3-Coder-Next (sibling hybrid)
[10] https://docs.sglang.io/cookbook/autoregressive/Qwen/Qwen3.8-Flash-Next.md — SGLang cookbook Qwen3.8-Flash-Next (sm120 GDN, mamba slots)
[11] https://github.com/vllm-project/vllm/pull/35387 — vLLM #35387 MTP regression + cudagraph downgrade analysis
[12] https://github.com/vllm-project/vllm/pull/51008 — vLLM #51008 uniform FULL capture eliminates eager GDN
[13] https://github.com/vllm-project/vllm/issues/53051 — vLLM #53051 prefill misdispatch into spec FULL graph skips GDN state writes
[14] https://github.com/vllm-project/vllm/issues/49010 — vLLM #49010 FULL+MTP GDN state corruption via XQA sm120
[15] https://github.com/vllm-project/vllm/pull/60068 — vLLM #60068 adaptive drafter early-stop (confidence stop)
[16] https://github.com/vllm-project/vllm/pull/59740 — vLLM #59740 FR-Spec context-aware sparse draft head
[17] https://github.com/vllm-project/vllm/pull/58863 — vLLM #58863 RecoverSSM GDN+PLE conv rollback
[18] https://github.com/vllm-project/vllm/pull/45258 — vLLM #45258 drafter-chain FULL capture RFC
