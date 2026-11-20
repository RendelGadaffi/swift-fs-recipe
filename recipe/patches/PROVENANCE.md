# Patch provenance — swift-fs bring-up surgery

All fixes target the FlashStates fork tree
`~/flashstates-research/work/serve_tree/vllm/` (vLLM v0.33.0 base + DGX
Qwen4Exp model graft) on the DGX Spark. Each was applied to source, baked via
`Dockerfile.fs`, and md5-verified inside the image before relaunch. Scripts are
host-specific surgery logs (paths `/home/rendel`, image `flashstates-spark:dev`);
adapt paths when reusing. **Original** = written for this port; **ported** =
adapted from the prod iter6d reference image or upstream.

| id | script | what | origin |
|---|---|---|---|
| P-01 | `fix_marlin_graft.py` | 14-file marlin graft: prod-style `apply_gptq_marlin_linear` (g_idx/perm/is_k_full), 4-tuple `_get_weight_params` + `has_g_idx` in `MPLinearKernel` (all sibling kernels updated), `marlin_is_k_full/make_empty_g_idx/sort_g_idx`, MoE wrapper trailing `g_idx/perm/is_full_k` at compiled slots, `register_fake` signatures matched. Non-act-order convention: numel-0 int32 g_idx/perm, is_k_full=True. | ported (prod iter6d reference) + original glue |
| P-02 | `fix_align.py` | `_custom_ops.py::moe_align_block_size` passed 8 args vs compiled 7-arg schema; drop `scatter_idx`, raise NotImplementedError if ever supplied (fork EP feature needs fork kernel). | original |
| P-03 | `fix_qsa_bind.py` | QSA raw-cache bind: normalize `[B,H,N,C]→[B,N,1,C]` only when H==1 and the squeezed view is block-dense; else raise. Padded LBNHC page strides would corrupt flat slot indexing. | original |
| P-04 | `fix_qsa_bind3.py` | Same normalization for the compressed-cache bind (its page IS the shared page; contiguity asserted, never silently strided). | original |
| P-05 | `fix_gdn_backend.py` | GDN backend fix in `model_executor/layers/mamba/gdn/qwen_gdn_linear_attn.py` (decode dispatch / state-write path for the grafted backend). | original |
| P-06 | `fix_catchup.py`, `fix_kv_spec.py`, `fix_mtp_enable.py` | Frontier+MTP coexistence: QSA ring specs declare `resume_catchup="decode"` + `compression_ratio=self.compress_ratio` (group_size stays the ratio when capacity grows with lookahead); KV spec `storage_block_size`/`compress_ratio` properties the base lacks; `--mamba-cache-mode align`; MTP enable path. `layout_groups` refuses frontier+MTP unless all rings decode-only. | original |
| P-07 | inline (diff below) | int4 private draft head: fork `marlin_quantize` returns 3 values with `input_dtype` 4th arg, not 6 with bool. | original fix of a fork path |
| P-08 | inline (diff below) | FP8 drafter-experts arm: online MoE methods take `moe=layer.moe_config` (canonical: online-quant base `quant_method_cls(moe=layer.moe_config)`), not `layer=`. **Patch BOTH copies** — work-root `vllm_fp8_hybrid.py` (what Dockerfile COPYs to dist-packages root) and `serve_tree/vllm/vllm_fp8_hybrid.py`; the tree copy alone is a decoy. | original fix of a fork path |
| P-09 | `fix_lm_head.py` + config surgery | Checkpoint ships bf16 `lm_head.weight` but `quantization_config` declared `lm_head: true` + listed it in `modules_in_block_to_quantize` → prod builds a quantized ParallelLMHead, dies at 96% load. Set `lm_head: false`, drop the entry (backup `config.json.bak-20261119`). Also removed prod's `VLLM_MTP_DRAFT_VOCAB` hook (requires int8 qweight head). | original |

## P-07 exact diff (`models/qwen3_8_flash_next/nvidia/mtp.py`, ~line 500-525)

```diff
-_, qw, s, _, _, _ = _mq(wt, _st.uint4b8, 128, False)
+_, qw, s = _mq(wt, _st.uint4b8, 128)
```

Backup: `mtp.py.bak-20261119-dvint4`. Verified: image sha256
`fb1f840c4ad35711b6ad2e797049abfd6c7a2db0c2a5eeafc6e0f8cf2eb22ffd`, healthy
boot, 74.2 tok/s stable ×3, acceptance unchanged vs bf16 head.

## P-08 exact diff (`vllm_fp8_hybrid.py`, both copies)

```diff
-Fp8PerBlockOnlineMoEMethod(layer=layer)
+Fp8PerBlockOnlineMoEMethod(moe=layer.moe_config)
-Fp8PerTensorOnlineMoEMethod(layer=layer)
+Fp8PerTensorOnlineMoEMethod(moe=layer.moe_config)
```

Backups: `.bak-20261119-moeinit` (tree), `.bak-20261119` (root). Acceptance gate:
runtime log `Using TRITON Fp8 MoE backend` on sm_121 (CUTLASS tensor-scaled FP8
MoE unavailable; a slower fallback would eat the gain — A/B kept it).

## Launch-config fixes (no script)

- `VLLM_USE_BREAKABLE_CUDAGRAPH=0` in `serve-flashstates.sh`: fork auto-mode
  forces CompilationMode.NONE + whole-forward capture; PLE mmap lookup does CPU
  copies and dies inside capture. Disabling restores piecewise VLLM_COMPILE
  (splitting_ops keep PLE/GDN/QSA outside graphs) — production's mode.
- `--mamba-spec-state-layout compact` rejected for Qwen4Exp → dropped.
- SPEC=1 branch: `{"method":"mtp","num_speculative_tokens":3,
  "rejection_sample_method":"block","draft_sample_method":"probabilistic",
  "truncate_acceptance_at_stop":true,"disable_eagle_block_drop":true,
  "index_share_for_mtp_iteration":true}` + `--per-request-spec-decode-metrics
  detailed` + `VLLM_MTP_DRAFT_HEAD=int4` +
  `VLLM_MTP_DRAFT_VOCAB=/draft-vocab/ids.npy` + `VLLM_DRAFTER_EXPERTS_FP8=1`.

## Rollback

`restore_run1.sh` rebuilds the verified run-1 winner from
`serve-flashstates.sh.bak-prethroughput` (preserves the failed config as
`.bak-run4-hung`). Verified config = the one in `recipe/serve-flashstates.sh`.

## P-10 — confidence-stop + k=6 port (recipe patch 0008, vllm#60068) — 2026-11-19

`P-10_port_confidence_stop.py` (RECON/APPLY modes) + `P-10b_fix_ring_insert.py`
(decorator-aware re-insert of the ring function after the first pass landed it
between a decorator and its class). Ports, lossless by construction (trimming
only removes proposals; the target verifies every emitted token):

- new `v1/worker/gpu/spec_decode/confidence_stop.py` (DraftConfidenceStop,
  graph-safe alive-chain + pinned readback, per-slot verifiable-draft counts);
- `config/speculative.py`: `draft_confidence_threshold` /
  `draft_confidence_fallback_depth` fields; `config/vllm.py`:
  `_verify_draft_confidence_threshold` validator (SM121 + MRV2 + method gates,
  exclusivity with adaptive verification / dynamic-K / local-argmax /
  parallel drafting);
- base speculator: ctor + `sample_draft` confidence update (before sampling
  scales logits); AR speculator (`target_dependent_ar`): round decision
  (single req → early-stop; >1 req → fallback depth; structured output → full
  depth), per-step `should_continue`/`step_launched`/`end_round`, fused decode
  path disabled under confidence-stop;
- `model_runner.py`: verify-trim of scheduled drafts to the last round's
  verifiable count. Trimmed placeholders roll back via the scheduler's
  output-derived `num_rejected = num_draft_tokens - num_accepted`
  (scheduler.py ~2567) — verified, no extra plumbing needed. Metrics caveat:
  aggregate acceptance is reported vs scheduled drafts (lower bound when
  early-stop fires); per-position detailed histograms still show the trim;
- `cudagraph_utils.py`: capture per-length single-request decode graphs
  (2..k+1), fallback+1 and max captured for all batch sizes;
- enablers: 0007 `qsa_ring_capacity` widening (cr=4, k=6, bs=1568: 12→16 rows,
  scheduler LCM unchanged) and 0009 skinny-GEMM row-gap fill
  (`QWEN38NEXT_GEMM_PLANS`, `QWEN38_SKINNY_FILL=0` escape hatch) so 2..7-row
  verify GEMMs keep SM121 plans instead of cuBLAS fallback.

All 9 files md5-verified inside image `flashstates-spark:dev`
(sha256:18890ba3…) at the exact COPY destination. Launcher:
`serve-flashstates.sh.bak-pre-cs` is the rollback (k=3 run-1 config).

## P-11 — context-aware sparse draft head (recipe 0011/0014, vllm#59740) — 2026-11-19

`P-11_port_context_head.py` installs `draft_vocab.py` (649 lines extracted
verbatim from the recipe patch) + 4 config fields + validator + `mtp.py`
token-map branch with the 0014 batch gate (rows==1 → context head; larger
batches/prefill drafting → int4 65k slice) + `draft_token_map_head()` BF16-copy
hook + load hook in `load_eagle_model`. Static map = recipe
`draft-token-maps.json` (ids 0..32765, +EOS → 32,768 rows), shipped at
`/models/swift-1.5-gb10/draft-token-map-32k.json`. Config: dynamic_rows=16384,
rank=256, quantization=nvfp4.

**Three fork-drift kernel fixes were required** (final patched modules in
`final/`, apply over the port script's output):
1. `draft_vocab.py` `_Rows` fp8 branch: the W8A16 selector picks the Humming
   kernel, whose `prepare_and_transform_humming_tensors` import is absent in
   this fork → force `TritonFP8ScaledMMLinearKernel` (self-contained, supports
   per-channel weights + per-tensor dynamic activations). Scorer stays fp8
   per the recipe (ranking survives fp8; a bf16 scorer variant was measured
   first: +55 MB/draft cost, worse chat/reason).
2. `marlin_utils_fp4.py::apply_fp4_marlin_linear`: base-v0.33 call site missed
   the DGX 19-arg `marlin_gemm` schema → add empty numel-0 int32 `g_idx`/`perm`
   after `b_zeros` + `is_k_full=True` (same convention as the P-02 graft).
3. `kernels/linear/nvfp4/marlin.py`: base kernel passed `workspace=None`; the
   DGX-compiled marlin requires ≥48 elems → allocate
   `marlin_make_workspace_new(device)` once in `process_weights_after_loading`,
   pass it in `apply_weights`.

**Measured (warm 2nd runs):** vs P1 (k=6+confidence-stop, int4 slice):
counting 93.9 vs 95.8 (−2%), code 78.3 vs 79.5 (−1.5%), prose 40.3 vs 38.4
(+5%), reason 151.3 vs 123.6 (+22%), chat 46.6 vs 49.2/44.0 (within run
variance), conc4 93.4 vs 87.0/81.3 (variance). **Multilingual (the reason it
was kept): Dutch prose 33.1 vs 27.7 (+19%), Dutch code 41.3 vs 39.7 (+4%),
Spanish flat** — consistent with #67220's multilingual recall 64.8→88.6% on
this exact model. English structured acceptance was already ~99% (counting
acc 6.92/7), so the head's recall gain has nothing left to buy there; the
~0.5 ms/draft head cost shows up as −2%. KEPT for the multilingual + reasoning
wins (owner is a Dutch speaker); lossless either way. Gates: arithmetic PASS,
needles PASS @21,704 and @100,904 prompt tokens. Rollback:
`serve-flashstates.sh.bak-pre-dv` (P1 config; code stays baked, dormant
without the config fields).

## P-12 — DFlash2 target-feature capture + enablement (opt-in structured mode) — 2026-11-20

`P-12_port_dflash_capture.py` ports incoai's SGLang capture patch semantics
(`patches/qwen38-dflash2-capture.patch` in the checkpoint repo) into the fork's
Qwen4Exp model: inner model gains `EagleModelMixin`, outer classes gain
`SupportsEagle3`; the forward materializes the delayed HC combine at capture
layers [5,15,25,35,45] and appends the hc-stream-mean hidden state
(features = 5×2560 = 12800, the drafter's training input); returns
`(hidden, aux)` when capture is enabled (MRV2's generic eagle3/dflash machinery
consumes the tuple — no runner changes needed). Lossless: capture only reads
states; early combine is the documented delayed-combine equivalence (the
deepstack branch already relies on it).

Enablement chain (each crash → fix, all config-level except the capture port):
1. `model_executor/models/config.py` Qwen4Exp method whitelist {mtp, ngram,
   ngram_gpu} → add `dflash` (the "re-checked in Qwen4ExpModelState" comment is
   stale — no such class exists; single guard).
2. `mamba_frontier_checkpoint supports ... group 73 is SlidingWindowManager` →
   drop `--mamba-frontier-checkpoint` + `--mamba-cache-mode align` for this mode
   (frontier contributes 0 tok/s anyway — PLE conv prefix veto).
3. `prefix_cache_eviction="gds" requires mamba_frontier_checkpoint` → drop gds.
4. `prefix_cache_leaf_last requires gds` → drop the three leaf/retention flags.
GDN rollback without frontier: needles PASS @21,704 + @100,904, arithmetic
gates PASS — the fork's verify path handles state rollback natively.

Checkpoint: `download_dflash2.py` fetches config.json + model.safetensors
(1.2 GB) to `/models/dflash2-qwen38` (mounted `/dflash2`);
`switch_dflash_config.py` shows the spec-JSON switch. k sweep: k3 counting
67.6 / k6 102.6 / **k7 114.0** (acc 7.94/8), code k7 99.9; prose/reason/conc4
regress vs MTP mode (no early-stop on full blocks) → shipped as opt-in
`serve-flashstates-dflash.sh`; MTP mode restored as boot default
(`serve-flashstates.sh` = `.bak-pre-dflash`). QSA ring auto-widened 12→16 at
k=7 (attention block 1648 = 16×103, scheduler LCM intact).

## P-13 — DFlash2 context-aware head (2026-11-20, subagent-authored, parent-verified)

`P-13_dflash_contexthead.py` (plan: `P-13-plan.md`) ports the proven P-11
DraftVocab to the DFlash2 drafter: validator allows method=dflash; loader hook
after lm_head sharing; the REAL head call site is `compute_candidates →
get_top_k_tokens` (not compute_logits — DFlash2 flattens (num_reqs, k) mask
rows into one call, so the batch gate is rows==1 or rows==k; batches ≥2 keep
the shared bf16 head). Candidate-lp scale/softcap applied to selected top-k
values (monotonic → same selection). One path fix at apply time: the script
targeted models/qwen3_dflash2.py; actual location model_executor/models/.
Measured (warm): counting 114.0 → **120.6** (+5.8%, acc 7.85/8 vs 7.94),
code ~100 flat, reason 148–181, needles PASS @21.7k/100.9k. KEPT for the
opt-in structured mode; MTP boot default untouched. Rollback: remove the 4
draft_token_map* fields from serve-flashstates-dflash.sh (.bak-pre-dvdf).

## P-18 — DFlash2 per-batch-size k (dynamic SD, draft-side) — 2026-11-20 — UNMEASURED

`P-18_dflash_dynamic_k.py` makes the DFlash/DFlash2 block width follow the
scheduler's per-batch-size k (`num_speculative_tokens_per_batch_size`,
inclusive `(start, end, k)` ranges). Motivation: k7/block-8 counting 114.0
solo but conc4 71.3; static k3 conc4 83.5 — full blocks waste draft+verify
on batched low-acceptance traffic.

Fork facts (snapshot `~/research/fork-snapshot/`): on Model Runner V2 the
scheduler's k already reaches `propose` and the runner truncates drafts
centrally (`gpu/model_runner.py:2364-2381`), and the generic CudaGraphManager
already captures per-k tiers (`gpu/cudagraph_utils.py:276-300`) — but
`DFlashSpeculator.propose` ignored k except `== 0`, so the drafter always
paid block-8 (config-only dynamic SD = verify-side half of the win). V1
disables dynamic SD for dflash outright (`config/vllm.py:1156`); we serve V2.

Port (22 edits, 4 files): propose runs prepare/CG-dispatch/attn-metadata at
`nq = 1+k`; `_generate_draft` (dflash + dflash2) recovers the tier k from the
uniform block width; DFlash2's Triton walk runs `num_steps=k` with a fixed K
`tokens_stride` (draft_tokens is `[max_reqs, K]` — compacted stores would
corrupt rows) and a K-strided `cache_stride` (stable per-(req,step) slots
across k changes); per-k sample columns; DSpark/XPress opt out
(`_dynamic_k_supported = False`, own sampling loops); dynamic k +
`enable_adaptive_verification` raises at init. Gated on
`uses_dynamic_speculative_decoding()` — static launches keep identical
indexing. FULL-graph context step stays max-width (PAD-slot semantics make
extra rows harmless). Lossless: rejection sampling untouched; k-width block
= the already-gated static-k arm of the same width.

Launcher: `serve-flashstates-dflash.sh` gains opt-in `DYNAMIC_K=1` (default
spec JSON byte-identical): schedule `[[1,1,7],[2,10,3]]` (batch 1 -> k7,
batch >=2 -> k3; `num_speculative_tokens` stays 7 = max/ring/clamp),
overridable via `DYNAMIC_K_SCHEDULE`. Works without P-18 baked (arm A:
verify-only truncation on V2); with P-18, draft narrows too (arm B).

Composes with P-13 (context head, KEPT): its gate is rows==1 or
rows==num_speculative_tokens (static 7) on the flattened (num_reqs, k) head
call. Batch-1 k7 -> rows 7 -> context head stays active (solo 120.6
preserved); batch >=2 k3 -> rows != 7 -> shared bf16 head, exactly P-13's
measured design. Rows are fixed per captured tier graph, so no
capture/replay branch flip. (ID note: this port was briefly committed as a
second P-13 in 6bbcccc; I2 renamed it P-14, then the parent renamed it
P-18 on 2026-11-20 because the fp8-drafter port already held P-14.)

Offline verification (sandbox, stdlib only): port applied to a snapshot copy
— `--check` + apply + idempotent rerun OK, `ast.parse`/`py_compile` pass;
42 layout/schedule simulation checks PASS (walk/cache striding, per-k
columns, tier derivation, dense-lookup clamp/carry-forward, static-path
index equality); launcher `bash -n` + JSON generation tests PASS. Full
analysis + bench plan: `docs/dflash2-dynamic-k.md`.

NOT yet applied to the serve tree, NOT baked, NOT launched, NOT measured.
Next: apply -> rebuild -> md5 bake-check -> gates (17+25, needles
@21.7k/100.9k) -> `suite.py dflash2_dynk_1/2` (keep second) vs
`dflash2_k7_ctxhead_2` (120.6 / 65.2, current baked), `dflash2_k7_2`
(114.0 / 71.3) and static-k3 (83.5). Keep only measured wins; batch-2/3
crossover unmeasured (sweep `DYNAMIC_K_SCHEDULE` if batch-2 regresses).

## P-14 — fp8 DFlash2 drafter (2026-11-20, lossless draft-side)

`P-14_dflash_fp8_convert.py`: offline per-tensor fp8 (e4m3, scale=amax/448)
conversion of the 0.6B drafter's 46 Linear weights (475 MB/block saved);
codebooks/norms/conv base kernels stay bf16. CRITICAL: the model code pins
`candidate_selector.hidden_projection` to quant_config=None
(qwen3_dflash2.py:332) — quantizing it crashes the loader ("no module or
parameter named ...weight_scale"); keep that one tensor bf16 (1.3 MB).
Draft ModelConfig auto-detects fp8 from the converted config.json's
quantization_config (CPU probe: P-14_draft_quant_probe.py) — no spec
"quantization" field needed. Measured (warm, vs bf16 drafter + P-13):
counting 120.6 → **124.2**, code 103.7, acceptance IDENTICAL 7.943/8,
needles PASS @21.7k/100.9k, gate PASS. KEPT. Rollback: spec model back to
/dflash2 (.bak-pre-fp8 launcher). Lesson: checkpoint conversion must respect
per-module quant eligibility hardcoded in model constructors — inventory
quant_config=None sites before choosing the tensor set.

## P-15/P-15b — PLE capture-safe staging + FULL_AND_PIECEWISE (2026-11-20)

The 150-path project (R1 verdict: research/opt150-gate-evidence.md). P-15
(env-gated VLLM_PLE_MMAP_CAPTURE_SAFE=1, requires PREFETCH=1): single
fixed-address pinned graph_rows buffer (the alternating prefetch slots bake
capture-time addresses into replayed H2D = silent stale rows); capture branch
copies zeros at dummy runs; the prepare_inputs hook stages ready rows BEFORE
every replay; miss raises at staging (outside graph), never sync-gathers in a
captured region. P-15b fixes the double-gather: staging takes the pending job,
so the eager op must read the staged buffer one-shot (_graph_fresh), not
consume() again (was 50% miss + re-gather). PLE op cost 46 ms/op (sync path's
blocking D2H drained the GPU pipeline every cycle) -> 0.15 ms/op; steady-state
pf miss ~0. Flip: -cc.cudagraph_mode=FULL_AND_PIECEWISE + capture sizes
[8..80] (n x block-8), splitting_ops intact (mixed/prefill stay PIECEWISE),
breakable=0. Captured 10 FULL + 10 PIECEWISE + 10 drafter graphs in 9 s.
GATE: golden byte-equivalence PASS (counting/code/arith/needle21k vs
PIECEWISE golden; bench/golden_gate.py — code/prose/dutch are non-strict:
temp-0 argmax near-ties flip run-to-run even on identical configs, proven by
same-config A/B; Marlin atomic-add reduction order is the likely source).
Measured: counting 124.2 -> 125.7, prose 33.5 -> 35.6, reason 134-182.
KEPT (dflash mode). Rollback: .bak-pre-full launcher (one flag).
CORRECTED ROOFLINE: batch-8 verify reads ~74 unique experts/layer x 2.46 MB
x 48 layers = 8.7 GB + bf16 head 1.27 GB + dense ~= 10.3 GB -> ~43 ms at
240 GB/s (the old 5.6-6 GB estimate was batch-1 active params; expert reads
barely amortize at 8 tokens: 74 unique of 80 slots). Measured cycle 63.2 ms
= verify ~45-48 + draft ~15: we are GPU-bandwidth-bound, within ~20% of the
batch-8 roofline. FULL graphs removed the Python overhead that remained;
the rest of the 150 gap is GPU work: fp8 target head (-2.7 ms, GATED),
draft-block cost (-3-5 ms), kernel efficiency (nsys next).

## P-16 — fp8 TARGET lm_head hook (2026-11-20, baked build24, env OFF)

opt150/fp8-target-head-spec.md (22-source ledger): the "never quantize the
lm_head" folklore is half-true — sub-8-bit is fragile, but FP8 e4m3 with
per-channel-or-finer scales is measured loss-neutral on this exact model +
silicon by two independent builds, and NVIDIA ships an fp8 target head in a
released checkpoint. Hook reuses the fork's quantized_lm_head_copy (eagle
precedent, direction flipped): per-row weight scales + dynamic per-token acts
(W8A8 PTPC), TritonFP8ScaledMMLinearKernel FORCED (P-11 Humming lesson),
swap AFTER drafter load so draft/P-13/batch>=2 fallback keep bf16. Env
VLLM_TARGET_HEAD_FP8=ptpc; off = exact baseline. Expected -2.65 ms/cycle.
GATE (owner 99% rule): GSM8K-100 >=98 vs baseline + >=99% byte-identical
completions + needles (bench/gsm8k_battery.py, dataset cached on spark).
NOT YET MEASURED — awaiting GPU window (parallel router session contention).

## nsys cycle attribution (2026-11-20, counting-only trace)

GPU kernels ~34 ms of the 63 ms counting cycle => ~29 ms GPU IDLE per cycle
(the earlier "GPU-bandwidth-bound" read was wrong — MoE Marlin measures
13.1 ms/forward, not the 36 ms expert-union estimate). Dominant gap:
CatArrayBatchedCopy -> triton_poi_fused_repeat_0, avg 4.3 ms, once per cycle
(verify->draft transition CPU work); plus hc_combine->mul ~0.9 ms x111,
silu->quant ~1 ms x68, 3452 gaps of 100-200 us. Async scheduling already
auto-enabled (MRV2); rejection .tolist() only in the unused logprobs path.
py-spy sampling of the live EngineCore queued (restore_watchdog.sh) to name
the Python. GDN agent report: verify writes state per-token (rollback
checkpoints) => 1019 MB/forward, 4.25 ms floor @B1, kernel at 1.08x floor;
lever #1 deferred state commit (ReplaySSM-style, bitwise-lossless, ~-2.3 ms),
lever #2 bf16 state (gated; recipe ships it GSM8K 99/100). 150 path now:
gap fix (-4..-9 ms) + fp8 head (-2.65, gated) + deferred commit (-2.3)
+ bf16 state (-2.5, gated) => 63 -> ~50 ms => ~155 tok/s.

## G1 — replay-side uniform-batch guard (2026-11-20, baked build25)

Closes R1 recommended_path step 1 (the last open item; steps 2-6 shipped as
P-15/P-15b + the FULL_AND_PIECEWISE flip). run_fullgraph asserted mode +
membership only; a misdispatched mixed/prefill batch would replay baked
decode shapes on wrong data (vllm#53051/#55123 class, silent corruption).
G1 adds the uniform-batch invariant at the replay boundary:
num_tokens % num_reqs == 0 (uniform decode = num_reqs x query_len; the
1-token-extension exception is uniform q=1 and passes). One integer mod per
replay. Base dispatch gate (model_runner.py:1399-1411) remains the first
line; G1 is the loud backstop. R1's projected 150-from-the-flip did not
materialize (+1.5% measured): nsys showed the residual overhead is the
INTER-PHASE CPU gap (4.3 ms verify->draft), not intra-forward Python —
the flip removed the latter. The 150 path continues via the gap fix +
P-16 (gated) + P-17 (deferred GDN commit, designed).

## Verification pattern (every fix)

1. `ast.parse` + `py_compile` the edited file.
2. Rebuild `Dockerfile.fs`; md5-compare edited file **inside the image** at the
   exact destination the COPY writes (root overlay ≠ tree path).
3. Relaunch; poll `GET /v1/models` ≥600 s (HTTP 200 is the only success signal).
4. Correctness gate (17+25=42 under MTP) + suite A/B; keep only measured wins.
