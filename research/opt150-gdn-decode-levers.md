# GDN decode-kernel efficiency on GB10/sm_121 — ranked lossless speedup levers

**Task:** batch-1..8 spec-verify (T=8 query tokens, fp32 state, 36 GDN layers) for
Swift-Qwen3.8-Flash-Next (Qwen4Exp) on DGX Spark GB10, FlashStates vLLM v0.33 fork.
**Date:** 2026-11-20. **Web budget used:** 5 searches + 3 extracts (rest local code + prior ledgers).
**Evidence labels:** `[M]` measured (published or nsys), `[C]` computed (arithmetic shown), `[S]` speculated (needs measurement).
**Owner rule:** no swap that removes correctness protections; identical-math faster kernels OK behind a byte-equivalence gate.

---

## 0. Headline finding — the 0.94 ms floor is the WRONG floor for spec-verify

The brief's floor (226 MB / 240 GB/s ≈ 0.94 ms) counts **one state read + one state write per
forward** — correct for single-token decode only. The fork's verify kernel writes the full
recurrent state **after every one of the 8 verify tokens** (per-token rollback checkpoints;
kernel code §2, FlashInfer block contract [4], Triton-port docstring [L2]). True traffic:

```
state/layer/req (fp32) = 48 heads x 128 x 128 x 4 B = 3.146 MB            [C]
verify traffic/req     = 36 layers x 3.146 MB x (1 read + 8 writes)
                       = 1019.2 MB/forward                                [C]
floor @240 GB/s        = 1019.2 / 240 = 4.25 ms/forward (118 us/layer)   [C]
single-token floor     = 36 x 3.146 x 2 / 240 = 0.94 ms  (the brief's number) [C]
```

**The kernel is NOT far from bandwidth-bound — it is near the checkpoint-write floor:**

| cross-check | floor | measured | ratio |
|---|---|---|---|
| GB10 fork kernel, nsys median 510 us/layer, T=8 → implied B≈4.3 | 472 us/layer @B=4 `[C]` | 510 us `[M, brief nsys]` | **1.08x** |
| cuDNN frost verify, RTX 5090, T=6, B=4, cold L2 | 49.2 us/layer `[C]` | 65.5–71.7 us `[M, 4]` | 1.33–1.46x |
| cuDNN frost_fe verify, GB200, T=6, B=1 | 2.76 us/layer `[C]` | 12.77 us `[M, 4]` | 4.6x (latency-bound there — HBM too fast) |

nsys avg 366 us < median 510 us is consistent with a mix of B=1–2 calls (~118–240 us floor)
and B≥4 calls; 8244 instances / 36 layers = 229 pure-spec forwards in 45 s (≈197 ms/forward,
loaded mixed window — NOT the batch-1 counting cycle). `[C]`
Batch-1 realized GDN time is unmeasured; bracket **≈4.6–6.0 ms/forward (1.08–1.4x floor)** `[S]`.

**Consequence:** micro-optimizing the recurrence buys at most the above-floor fraction
(~0–40%). The dominant levers **cut state-write traffic** (deferred commit, bf16 state).
Batch scaling of the current design: B=2 → 8.5 ms, B=4 → 17.0 ms, B=8 → **34.0 ms/forward**
floor from state alone `[C]` — at B=8 that is ~44% of the whole-forward bandwidth floor
(weights ≈10.3 GB → 43 ms, prior opt150 math), so traffic levers are also the biggest
concurrency lever.

---

## 1. Ranked lever table

ms saved per forward vs current fp32 per-token-checkpoint design (1019 MB, 4.25 ms floor @B=1).
"floor Δ" = computed bandwidth-floor delta (upper bound); "net est" = speculated realized saving
after overheads, assuming the kernel runs at 1.08–1.4x floor. B=8 numbers scale ~linearly.

| # | lever | expected ms saved / forward (arithmetic) | accuracy risk | impl effort | citations |
|---|-------|------------------------------------------|---------------|-------------|-----------|
| 1 | **Deferred state commit (ReplaySSM-style) using the fork's own CUDA kernel**: verify writes NO per-token states; after acceptance, replay accepted prefix (≤8 tok) from frontier with the same kernel, write only the accepted state | floor Δ **−2.79 ms** @B=1: 1019→349 MB (verify 1r=113.2 + commit 1r1w=226.5 + raw windows 9.7 MB r+w) → 1.46 ms; replay compute +0.16–0.53 ms (1.59 GFLOP @3–10 TFLOP/s eff) + 36 extra launches ~0.1–0.2 ms ⇒ **net ≈ −2.1…−2.6 ms** `[C+S]`; @B=8 floor Δ −22.3 ms | **Bitwise-lossless by construction**: replay re-runs the identical fp32 token-loop ops in identical order on identical post-conv inputs → state bit-equal to per-token checkpoint. Gate: greedy byte-equivalence eager A/B + acceptance=0/8 edge cases | **Medium**: ~20-line kernel change (separate source slot from write slots / write-disable flag), keep post-conv q/k/v+a/b windows (5.9 MB/req), spec-worker replay call after sampling, slot alloc 8→2. Design validated upstream on SM120 [1][2][3] | [1][2][3][4][L1] |
| 2 | **bf16 recurrent state** (`--mamba-ssm-cache-dtype bfloat16`; CUDA kernel already templated for it) | floor Δ **−2.12 ms** @B=1: 1019→510 MB → 2.12 ms; net ≈ −2.3…−3.0 ms if above-floor `[C+S]`; @B=8 floor Δ −17.0 ms; **+2x state slots** (0.109→0.055 GiB/slot [5]) | **GATED** — not lossless-vs-fp32 by construction. Recipe ships bf16 state on this exact model (GSM8K 99/100, ~131K needle pass [6]); SGLang ships it (GSM8K 96.9–97.7 [5]); INT8 collapse 81→41% GSM8K was SUB-bf16, bf16 was the baseline [7]; no controlled fp32-vs-bf16 A/B at 128k+ exists → battery B1–B4+B6 (local accuracy review §3.3) | **Trivial code** (flag; kernel dispatch exists [L1:564-578]) + full battery | [5][6][7][8][L1] |
| 3 | **Stride-4 checkpoints + ≤3-token replay** (conservative stepping-stone to #1: write s4,s8 only; replay accepted prefix from nearest checkpoint) | expected traffic 446 MB (peaked acceptance dist, τ≈7.98) → 1.86 ms floor; floor Δ −2.39 ms, replay ≤3 tok ≈ +0.05–0.2 ms ⇒ **net ≈ −2.2…−2.4 ms** @B=1 `[C+S]` | Bitwise-lossless (same argument as #1) | Medium (same machinery as #1, plus stride logic). **Strictly dominated by #1** — do only if full deferral is blocked | [1][L1] |
| 4 | **Occupancy retune of CUDA kernel, bitwise-safe variant**: widen block 256→512 threads (kRowsPerWarp 4→2). Per-row dot reduction order (4 local FMAs + 5-step xor tree) is independent of rows/warp → bit-identical outputs | B=1 grid=48 blocks = 1 block/SM, 8 warps/SM (16.7% of 48-warp max); 512-thread variant → 16 warps/SM. Saves only the above-floor fraction: **0–1.5 ms @B=1–2, ~0 @B≥4** (already BW-bound) `[S]` | None if reduction order preserved (audit norm epilogue + register pressure ≤64 regs/thread at launch_bounds(512,2)) | Low–medium (kernel constant change + recompile + byte-gate) | [L1:87-91,151,250-321][9] |
| 5 | **`VLLM_GDN_DECODE_KERNEL=triton` A/B** (existing env switch → 2-launch Triton port, V-tiled: B=1 → BV=64, grid 96 programs x 4 warps) | Sign unknown; diagnostic for above-floor headroom at B=1. Port tuned on MI300X/MI350X, not GB10 `[M, L2 comment]` | **Byte-gate risk**: Triton `tl.sum` reduction order ≠ CUDA xor-tree → fp32 last-ulp diffs; bf16 rounding usually absorbs but not guaranteed | **Trivial** (env flag) + byte-equivalence gate | [L2][L3] |
| 6 | **Fuse causal_conv1d_update into the MTP kernel** (conv is the only unfused step left in the spec path) | launch gap 36 x 3–8 us = 0.11–0.29 ms + conv-state R+W 4.42 MB = 0.018 ms ⇒ **~0.1–0.3 ms** `[C+S]` | Identical math achievable; audit conv kernel's fp32/bf16 rounding order + rollback (num_accepted_tokens) semantics before fusion | Medium (conv history shift + multi-token rollback inside token loop) | [L4][L1][4] |
| 7 | **Make GDN decode cudagraph-capturable** (remove `qwen_gdn_attention_core*` from splitting_ops; state-index buffers are fixed-address) | 2–3 eager launches/layer x 36 x 3–8 us = **0.2–0.6 ms** launch gaps (partially hidden by async) `[C+S]` | None if capture-safe (fixed buffer addresses; bit-compare eager vs replayed per P-15 gate) | Medium (capture-safety audit; dynamic accepted-count replay of #1 needs padded capture or stays eager) | [L5][skill P-15] |
| 8 | **Swap to flashinfer `gated_delta_rule_mtp` (default per-token mode)** | **~0 expected**: same 1r+8w traffic; SGLang measured flashinfer-vs-Triton GDN decode parity on GB10 (TPOT ±0.3 ms) [5]; fork kernel already ~1.08x floor | fp32 reduction order differs → byte-gate risk for zero gain | Medium (integration) — **REJECT as speed lever** | [1][2][5][L1] |
| 9 | **flashinfer ReplaySSM verify+commit (upstream implementation of #1)** | same traffic as #1 (349 MB → 1.46 ms floor) | **TF32 gate risk**: SM120 specialization (warp mma.sync TF32) auto-selected at B*HV≤128 or T≥7 → B=1,T=8 hits it; "outputs need not be bitwise equal" [1][2]. Commit is FP32 SIMT on SM120 (state exact). Also needs flashinfer ≥0.7.4 (SM120 ReplaySSM [3]); fork pins **0.7.2.post1** [L6] and box is offline | Medium-high + version bump — **defer; port the design into the fork kernel instead (#1)** | [1][2][3][L6] |
| 10 | **fla `chunk_gated_delta_rule` for the 8-token verify** | **~0 / negative**: chunked WY formulation is the prefill/training path; fla guidance: decode / q_len≤64 → `fused_recurrent_*` [10]; GB200 chunk benchmarks are T≥512 prefill shapes [11]; T=8 chunk utilization poor | WY chunk math ≠ sequential recurrence fp32 order → byte-gate fails | — **REJECT** | [10][11][L7] |
| 11 | **HC-combine fusion / overlap** (`_hc_combine_norm_kernel`) | traffic ~7.9 MB/forward = 0.03 ms; kernel already fuses combine+RMSNorm and uses PDL (gdc_wait/gdc_launch_dependents) → residual lever ≤0.1 ms launch overlap `[C+S]` | rounding boundary deliberately matches unfused path (comment in source) — keep | Low priority | [L8] |
| 12 | fp16 state | (same traffic as bf16) | **AVOID for now**: upstream pairs fp16 state with stochastic rounding; `cvt.rs` SR needs CC 10.0, unavailable on GB10 (12.1); RNE on a read-modify-write loop is biased; no fp16-state evidence on this model. Only if bf16 fails battery, + range check | — | [7][8, local review §3.4] |
| 13 | int8/fp8 live state | (4x less traffic) | **AVOID**: INT8 uniform GDN state collapses GSM8K 81→41% on sibling Qwen3.5-4B; only error-feedback recovers (research prototype, not in any serving path); vLLM live-state dtypes = auto/f32/f16/bf16 only | — | [7] |

**Stacking:** #1 + #2 → 179.5 MB/forward (windows stay bf16/fp32) → 0.75 ms floor @B=1
(floor Δ −3.50 ms; net ≈ −2.8…−3.3 ms `[C+S]`), and @B=8 floor Δ −28.0 ms. #1 is the only big
lever that is **provably bitwise-lossless**; #2 is the cheapest big lever but spends
accuracy-gate budget. Do #1 first, #2 behind the battery.

---

## 2. The fork's `gdn_decode_post_conv_mtp_kernel` — anatomy (item 3)

**Source FOUND** (not just compiled ops): full fork tree at
`/home/sandbox/flashstates-research/merge/fork/` (the snapshot at
`/home/sandbox/research/fork-snapshot/` carries only model/runner code; its
`qwen3_8_flash_next/nvidia/model.py:15-17` imports the layer from
`vllm.model_executor.layers.mamba.gdn.qwen_gdn_linear_attn`).

- **CUDA kernel:** `fork/csrc/gdn/fused_gdn_decode_kernel.cu` (597 lines). nsys signature
  `<float,3,1>` = template `<StateT=float, ValueHeadsPerKeyHead=3 (48/16), SigmoidGate=true>`
  (dispatch :564-596). `[M+L1]`
- **Grid/occupancy:** `grid(num_requests, num_value_heads)` (:400), 256 threads = 8 warps,
  `__launch_bounds__(256,2)` (:151). B=1 → 48 blocks on 48 SMs (GB10: 48 SMs, 24 MiB L2,
  2.4 GHz boost [9]) = 1 block/SM, 8 warps/SM. B=8 → 384 blocks ≈ 4 waves of 96. `[L1+9]`
- **Sequential over tokens? YES, but already multi-token-fused:** one kernel pass handles all
  T≤8 tokens (`kMaxMtpTokens=8`, :92); state lives in registers (`h[kRowsPerWarp][4]`) across
  the token loop (:277-337); chunk loop (4 x 32 v-rows) is OUTER, token loop INNER. So item-5's
  "process 8 tokens in one recurrent pass" is **already implemented** — no per-token kernel launches. `[L1]`
- **State read:** once per (req,head): 64 KB fp32 via `cp.async.cg` 16B copies, 4 chunks,
  double-buffered smem (:35-48, :202-203, :258-264). `[L1]`
- **State write — the traffic bomb:** after EVERY token t, if `state_indices[req,t] > 0`,
  the full updated 128x128 chunk-state is stored to that token's slot (:323-336). All 8 slots
  are pre-allocated: `spec_state_indices_tensor = block_table[:, :num_spec+1]`
  (`gdn_attn.py:548-550`), `MambaSpec` reserves `1 + num_speculative_blocks` pages
  (`kv_cache_interface.py:1154-1157`), serve config `num_speculative_tokens=7`
  (`serve-flashstates-dflash.sh:60`). ⇒ **8 full-state writes/head/layer/req.** `[L1+L4]`
- **Fusion scope:** recurrence + gated RMSNorm (sigmoid) + output write fused (:341-373);
  q/k L2-norm in-kernel (:225-235); decay/beta from a/b + A_log/dt_bias in-kernel (:236-246).
  **Conv NOT fused** — separate `causal_conv1d_update` launch with multi-token rollback
  (`qwen_gdn_linear_attn.py:2211-2222`); HC-combine is a separate per-layer op (§6). `[L1+L4]`
- **fp32 traffic pattern:** state fp32 in/out; compute fp32; q/k/v/bf16 inputs; per-token
  per-warp: 2 dot products x 2 row-pairs x 5-step `shfl_xor` reduction = 40 shuffles/token
  (:292-311) — the latency chain, but at B≥1 on GB10 the write bandwidth dominates (§0). `[L1+C]`
- **bf16 state already supported:** `store_state4<__nv_bfloat16>` RNE (:76-83), dispatch on
  `state.scalar_type()` (:564-578), `FUSED_GDN_STATE_DTYPES=(float32,bfloat16)` (:111).
  No error feedback / stochastic rounding anywhere. `[L1]`
- **Triton sibling:** `fork/vllm/third_party/flash_linear_attention/ops/fused_gdn_decode_post_conv_mtp.py`
  — 2 launches (update + gated-RMSNorm epilogue), V-tiled (BV=32/64/128 by occupancy, tuned on
  MI300X/MI350X), same per-token state stores, rounds output to bf16 before sumsq "like the
  unfused path". Selected by `VLLM_GDN_DECODE_KERNEL=triton` (`envs.py:133`, default cuda). `[L2+L3]`
- **Non-spec decode path** (mixed batches reclassify 1-token decodes to prefill,
  `gdn_attn.py:524-532`): `causal_conv1d_update` + fla
  `fused_recurrent_gated_delta_rule_packed_decode` (BV=32, num_warps=1, stages=3, grid
  (NV=4, B*HV); the BV=4/8 small-batch tuning is **sm100-family-only**, not applied on sm121)
  + separate gated RMSNorm. `[L7:437-452]`

## 3. fla paths (item 1) — published latencies, state-dtype effects

- **Guidance:** decode / q_len ≤ 64 → `fused_recurrent_*`; training / long prefill →
  `chunk_gated_delta_rule` [10]. The fork follows this exactly (§2).
- **H100 kernel-arena (B=1, T=1, H=4, HV=8, K=V=128, k-last state)** `[M, 12]`:
  fla `fused_recurrent_gated_delta_rule` = **0.1506 ms** (12.68x vs 1.9096 ms PyTorch ref);
  FlashInfer CuTe baseline = 33.03–35.16x vs same ref ⇒ **0.054–0.058 ms** (~2.6x faster than fla).
  The 0.15 ms fla number is overhead/latency-dominated (state traffic there is only ~1 MB →
  ~0.3 us at H100 BW) — do NOT transfer it as a bandwidth figure. MLSys'26 winning hybrid
  (Triton recurrent, 1-warp/3-stage for B≤8 + vendored CuTe for larger B) averages **6.2 us**
  across the 54-workload batch sweep [13] — launch-config tuning at small batch is worth orders
  of magnitude vs untuned fla defaults on H100.
- **GB10, this model** `[M, 5]`: SGLang runs the Triton GDN kernel for BOTH fp32 and bf16 state
  on SM120/GB10; forcing FlashInfer GDN decode measured **the same TPOT (±0.3 ms) and accuracy**.
  No published GB10 fla-vs-flashinfer GDN decode latency split beyond this parity result.
- **State-dtype effect:** bf16 halves state bytes (0.109→0.055 GiB/slot [5]); fla kernels compute
  fp32 in registers and store in the pool's native dtype (fork's packed decode:
  `b_h.to(p_ht.dtype.element_ty)` [L7:340]) — same mechanism as the fork CUDA kernel.
- **GB200 chunk prefill reference** (NOT decode): chunk_gated_delta_rule fwd B=1 T=8192 H=96
  D=128 = 1.268 ms [11] — irrelevant to T=8 verify except to show chunk kernels are built for long T.

## 4. flashinfer GDN decode (item 2) — backends, sm121 support

API surface (0.7.5 docs) [1][2]: `gated_delta_rule_decode` (K-major),
`gated_delta_rule_decode_pretranspose` (V-major, T=1; **dispatches into a BF16 MTP kernel for
T>1 when K=V=128** — the bf16-state fast path), `gated_delta_rule_mtp` (T>1 verify),
`gated_delta_rule_replayssm_commit`.
- `gated_delta_rule_mtp`: fp32 pool required at this entry; `ssm_state_indices[B,T]` per-token
  scatter = the fork's exact design; `disable_state_update=True` frozen-verify mode;
  `cache_replayssm=True` + 4 raw windows (rawk pre-normalization bf16, rawv bf16, g/beta fp32)
  = ReplaySSM. **ReplaySSM: SM100/SM103/SM120 only, fp32 checkpoints, K=V=128, T≥3.** `[2]`
- **backend= options:** decode_pretranspose: `auto|rubin|flashinfer` (Rubin/SM107 bf16 tuned
  kernel, bitwise-equal to generic [1]); commit: `auto|simt|tcgen05` — **on SM120 commit is
  always FP32 SIMT** (`tcgen05` rejected) [1]; mtp verify: no explicit backend knob — SM120
  warp-MMA **TF32** specialization auto-selected when `B*HV<=128 or T>=7` (our B=1,T=8 hits it),
  "TF32 changes reduction precision; outputs need not be bitwise equal to the fallback" [1][2].
  Prefill `chunk_gated_delta_rule` backend= selector: fork passes `backend="flashinfer"`
  (`qwen_gdn_linear_attn.py:362`); `backend="cudnn"` exists on SM100 [14].
- **sm121 status:** SM120-class (12.x) paths apply; ReplaySSM-on-SM120 validated on RTX PRO 6000
  (cc 12.0, Qwen3.5-397B geometry) in **v0.7.4** [3]; GB10 (cc 12.1) not separately validated.
  Fork pins **flashinfer-python==0.7.2.post1** (`requirements/cuda.txt:13`) — predates SM120
  ReplaySSM; vendored wrapper covers prefill only (`third_party/flashinfer_gdn/gdn_prefill.py`).
  Offline box ⇒ no version bump now; hence lever #1 (port the design) over #9 (swap).
- **cuDNN frost** [4]: fuses BA-proj + conv + SiLU + Q/K scales + recurrence + gated RMSNorm +
  FP8 out-quant + conv shift in ONE CuTe-DSL launch; **still writes every token's state to its
  own slot** (same traffic design); geometry gate `d_model % 1024 == 0` → **hidden 2560 declined**;
  cc 12.1 "admitted ... without a run of its own"; assumes FP8 QKVZ projection + per-tensor FP8
  out-quant (our scheme is block-128 W8A8). GB200 B=1: decode 4.90 us, verify T=6 12.77 us
  (bitwise-equal to flashinfer frost backend). **Not a usable swap on this model**; its
  RTX 5090 numbers are the cross-check in §0.

## 5. State dtype (item 4) — evidence summary

Full review with 31-source ledger already exists:
`/home/sandbox/dev/swift-fs-recipe/research/accuracy-kv-state.md` (§3, verdicts 3a–3d) +
`accuracy-kv-state-ledger.json`. Key points:
- **fp32 (current): SAFE** baseline. **bf16: GATED** — recipe ships it on this exact model
  (GSM8K 99/100 Wilson 94.55–99.82, arith 12/12, ~131K needle pass [6]); SGLang cookbook cells
  96.9–97.7% [5]; upstream Qwen3-Next guidance frames bf16 as size/accuracy trade, default fp32
  [15]. **No controlled fp32-vs-bf16 A/B at 128k+ anywhere** → battery B1–B4 + B6 (state-resume
  equivalence + 32k+ drift probe) required by owner rule.
- **The cautionary case correctly read** [7]: vLLM#55196 INT8 uniform state on sibling
  Qwen3.5-4B collapsed GSM8K **81→41%**; **error feedback recovered all 40 points to 81% —
  matching the bf16 baseline** (bf16 was the reference, not the failure); INT8+int4 residual
  carry = 1.28x memory vs bf16 at zero detectable cost (37/50 vs 38/50). Mechanism: delta-rule
  state is read-modify-write every token → storage rounding re-injected and compounded;
  L2-normalized q/k bound the update, not accumulated storage error.
- **fp16:** upstream Nemotron-hybrid pairs fp16 state with **stochastic rounding**; SR
  (`cvt.rs`) requires CC 10.0 / gfx950 — **unavailable on GB10 (12.1)**; without SR, RNE on the
  RMW loop is biased. No fp16-state evidence on this model. Second-choice only.
- **fp8/int8 live state: AVOID** — unsupported live-state dtypes (auto/f32/f16/bf16 only [7]);
  error-feedback recovery exists only as a research prototype (carrykernel), not in any serving
  path; the Qwen3.8-Next paper's "FP8 residual state" claim is the gated-residual stream,
  NOT the delta-rule state — do not transfer.
- **Error-feedback bf16:** not implemented in fork CUDA kernel (plain RNE, :76-83), fla, or
  flashinfer serving paths; adding it changes math → still a gated accuracy lever, not lossless.

## 6. Fusion status (item 5)

- **8-token single-pass recurrence: DONE** (§2). No per-token launches to remove.
- **conv:** separate `causal_conv1d_update` (Triton, multi-token + num_accepted_tokens rollback)
  → lever #6 (~0.1–0.3 ms).
- **norm+gate:** already fused into the CUDA kernel epilogue.
- **HC-combine:** `_hc_combine_norm_kernel`
  (`fork-snapshot/qwen3_8_flash_next/nvidia/ops/hc.py:267-330`) already fuses combine+RMSNorm,
  keeps the unfused-path bf16 rounding boundary deliberately, and uses **PDL**
  (`gdc_wait`/`gdc_launch_dependents`) on supported archs. Traffic ~7.9 MB/forward ≈ 0.03 ms →
  lever #11, low priority.
- **Launch gaps:** GDN ops are splitting_ops (outside cudagraphs) in the serve config
  (`serve-flashstates-dflash.sh:35`) even with FULL_AND_PIECEWISE live → levers #5/#7.

## 7. Measurement plan (cheap first)

1. **Batch-resolved nsys** of the counting cycle (B=1, DFlash2 k=7): get actual per-layer
   `gdn_decode_post_conv_mtp_kernel` time at B=1 vs the 118 us floor → fixes the 1.08–1.4x
   bracket and sizes levers #4/#5. `[S→M]`
2. **`VLLM_GDN_DECODE_KERNEL=triton` A/B** (zero code): structured-prompt greedy byte-equivalence
   + tok/s. If not byte-equal, reject per owner rule but keep the timing as headroom evidence.
3. **Lever #1 prototype gate**: same-kernel replay bit-compare — verify-with-writes vs
   verify-no-writes+replay must produce **bit-identical state tensors** (torch.equal on all 36
   layers' accepted slots) on fixed prompts, plus acceptance=0 and =8 edges, before any tok/s run.
4. **Lever #2 battery**: B1–B4 + B6 per accuracy-kv-state.md §7 (GSM8K ≥98/100 + CI overlap,
   arith ≥11/12, needle 32k/128k 100%, ΔPPL ≤1%, state-resume equivalence, 32k+ drift probe).
5. Throughput A/B discipline per skill: structured prompts only for byte-gates (Marlin
   atomic-order near-ties flip open-ended argmax run-to-run); benchmark twice, keep second.

## 8. Sources

Web (fetched this task unless noted):
- [1] https://docs.flashinfer.ai/api/gdn_decode.html (extracted; ReplaySSM SM100/103/SM120, TF32 caveat, backend= semantics, Rubin bf16)
- [2] https://docs.flashinfer.ai/generated/flashinfer.gdn_decode.gated_delta_rule_mtp.html (extracted; full API incl. cache_replayssm windows, bf16-via-pretranspose)
- [3] https://github.com/flashinfer-ai/flashinfer/releases/tag/v0.7.4 (search snippet; ReplaySSM reaches SM120, RTX PRO 6000, Qwen3.5-397B geometry)
- [4] https://docs.nvidia.com/cudnn/latest/operations/LinearAttention/gdn_decode_flashinfer_backend (extracted; frost fusion scope, per-token slot contract, d_model%1024 gate, cc12.1 admitted-unvalidated, GB200/RTX5090 numbers)
- [5] https://docs.sglang.io/cookbook/autoregressive/Qwen/Qwen3.8-Flash-Next.md (via local ledger sm121-levers-ledger.json [31] / accuracy ledger [15], fetched 2026-11-19: SM120 GDN→triton, flashinfer parity ±0.3 ms, 0.109/0.055 GiB slots)
- [6] https://github.com/salient-data/qwen38-next-dgx-recipe (serve.args `--mamba-ssm-cache-dtype bfloat16`; results/2026-10-22-8e2beaa3/quality.json 99/100; via local clone /home/sandbox/research/recipe-src/)
- [7] https://github.com/vllm-project/vllm/issues/55196 (via accuracy-kv-state-ledger.json [18], verbatim quotes: INT8 81→41, error-feedback recovery, dtype options)
- [8] https://raw.githubusercontent.com/vllm-project/vllm/main/vllm/config/mamba.py (SR gate CC10.0; via local review §3.4)
- [9] https://www.nvidia.com/content/dam/en-zz/Solutions/dgx-spark/nvidia-gb10-superchip-whitepaper.pdf (search snippet: 48 SMs, 24 MiB L2, 2.4 GHz boost, 6144 cores); corroborated by deviceQuery readings in https://github.com/kubesimplify/website/blob/main/content/blog/day-3-the-dgx-spark-unpacked-gb10-unified-memory-sm-121-and-the-one-reason-this-hardware-exists.md and https://github.com/midagedev/bloomery/blob/main/docs/contrib/dgx-spark.md
- [10] https://github.com/llm-infra-atlas/llm-infra-atlas.github.io/blob/main/docs/attention/fa/06_flash_linear_attention.md (search snippet: decode/q_len≤64 → fused_recurrent)
- [11] https://github.com/fla-org/flash-linear-attention/blob/1fe52b5d/benchmarks/ops/run.py (search snippet: GB200 chunk fwd numbers)
- [12] https://huggingface.co/datasets/MengYuNV/flashinfer-trace/commit/1e040769680ae006d3b7ddc01d539ba28fe3651c (search snippets: B=1 workload axes, fla 0.15056 ms / ref 1.9096 ms / FI 33.03–35.16x, H100 PCIe/NVL)
- [13] https://github.com/syhya/mlsys26-flashinfer-solution-gated-delta-net (search snippet: 0.00620 ms avg, B≤8 1-warp/3-stage hybrid)
- [14] https://flashinfer.ai/releases/ (search snippet: chunk_gated_delta_rule backend="cudnn" SM100; gdn_paged)
- [15] https://docs.sglang.io/cookbook/autoregressive/Qwen/Qwen3-Next (via local review [16]: bf16 size vs fp32 accuracy guidance)
- GB10 bandwidth ruler 230–245 GB/s measured-effective: https://github.com/sovereignbrah/gb10-inference-wiki/blob/main/05-decode-optimization.md (via local ledger [19])

Local code (primary = full fork tree; snapshot = model/runner only):
- [L1] /home/sandbox/flashstates-research/merge/fork/csrc/gdn/fused_gdn_decode_kernel.cu (:87-92 consts, :151 launch_bounds, :174-178 source slot, :202-264 cp.async state read, :277-337 token loop + per-token writes, :341-373 norm+gate, :400 grid, :564-596 dtype/ratio/gate dispatch)
- [L2] .../fork/vllm/third_party/flash_linear_attention/ops/fused_gdn_decode_post_conv_mtp.py (docstring :1-15; BV tiling + 2-launch grid :181-228)
- [L3] .../fork/vllm/envs.py:133,1235-1240 (VLLM_GDN_DECODE_KERNEL cuda|triton, default cuda)
- [L4] .../fork/vllm/model_executor/layers/mamba/gdn/qwen_gdn_linear_attn.py (:110-124 impl select, :781-804 env/kernel gate, :2161-2183 non-spec path, :2211-2222 conv spec launch, :2249-2265 fused MTP call, :2299-2314 eligibility, :362 backend="flashinfer"); .../fork/vllm/v1/attention/backends/gdn_attn.py:524-532,548-550; .../fork/vllm/v1/kv_cache_interface.py:1154-1157
- [L5] /home/sandbox/research/fork-snapshot/serve-flashstates-dflash.sh:35 (splitting_ops incl. qwen_gdn_attention_core*), :60 (num_speculative_tokens=7)
- [L6] .../fork/requirements/cuda.txt:13 (flashinfer-python==0.7.2.post1)
- [L7] .../fork/vllm/third_party/flash_linear_attention/ops/fused_recurrent.py (:256-342 packed decode kernel, :437-452 BV=32 + sm100-only BV=4/8 tuning, num_warps=1/stages=3)
- [L8] /home/sandbox/research/fork-snapshot/qwen3_8_flash_next/nvidia/ops/hc.py:267-330 (_hc_combine_norm_kernel, PDL, rounding-boundary comment)
- Prior research: /home/sandbox/dev/swift-fs-recipe/research/{accuracy-kv-state.md, precision-ms-gains.md, accuracy-kv-state-ledger.json}; /home/sandbox/research/{sm121-decode-levers-evidence.md, sm121-levers-ledger.json}; skill flashstates-spark-port (P-15 FULL_AND_PIECEWISE gates, byte-equivalence protocol).

**Correction to prior local math:** precision-ms-gains.md priced bf16 GDN state at 0.47 ms
(226.5→113.2 MB, single-token assumption). For T=8 spec-verify the correct figure is
1019→510 MB = **2.12 ms floor saving @B=1** (4.5x larger), because 8 checkpoint writes dominate.
