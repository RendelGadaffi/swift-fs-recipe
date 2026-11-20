> **STATUS UPDATE (parent, 2026-11-20 post-landing):** lever #1 (FULL_AND_PIECEWISE
> + graph-safe PLE staging) SHIPPED as P-15/P-15b — byte-equivalence PASS, but
> counting gained only +1.5% (124.2->125.7), NOT the projected 157-195: nsys
> counting-only trace shows GPU kernels ~34 ms of the 63 ms cycle with ~29 ms
> GPU IDLE — the residual overhead is the INTER-PHASE CPU gap (4.3 ms
> verify->draft, once per cycle), not intra-forward Python (which FULL removed).
> The 150 path now runs through lever #5 (sync elimination / fused graph region
> for rejection+post_update+commit+prepare), #3 (HybridSpec-style accepted-state
> reconstruction = P-17 deferred commit, designed), and the gated fp8 head
> (P-16, baked). async_scheduling verified auto-enabled on MRV2. Tree verification
> confirmed dead for counting (<=0.76% headroom). PDL (#2) = candidate for the
> 100-200us inter-kernel gaps, sm_121 support unverified.

# Async overlap / launch-overhead / tree-verification levers — research dossier

Date: 2026-11-20 · Box: DGX Spark GB10 (sm_121, 121 GiB unified LPDDR5x, 230–245 GB/s measured decode ruler)
Model: Swift-Qwen3.8-Flash-Next (125B MoE top-10 ~6B active + 51B PLE disk-mmap; 36 GDN + 12 QSA; hidden 2560)
Serving: FlashStates vLLM v0.33 fork, MRV2, PIECEWISE. Current: DFlash2 k=7/block-8 counting 114.0 tok/s, τ=7.94/8, cycle ≈69.6 ms (computed 7.94/114). MTP k=6+confidence-stop 93.9 tok/s.
Goal: 150 tok/s single-stream structured, ≥99% accuracy, lossless.

## Verdicts

1. **Async draft/verify overlap: YES for latency, NO for bandwidth.** Both phases stream weights from the SAME LPDDR5x pool; overlap cannot create bandwidth — total bytes/BW is invariant. What actually overlaps: CPU scheduler/metadata/PLE staging under GPU weight-streaming; launch gaps and latency-bound small kernels (selector-walk, sampling, GDN commit) under bandwidth-bound phases; and the verify→draft serialization via DPara-style acceptance-boundary precompute. Net estimate: 5–10 ms/cycle while draft is eager, 1–3 ms after FULL graphs (computed). Multi-GPU async systems (SwiftSpec 2506.11309, AMUSD 2410.17375) are NOT applicable to one Spark.
2. **Launch/sync overhead is THE lever.** ~32–37 ms of the 69.6 ms cycle is above the combined bandwidth floor (~33–38 ms est. for 8-row verify + 0.6B draft). PIECEWISE re-runs Python at every splitting-op break (12 ops, serve-flashstates-dflash.sh:35) and **DFlash draft runs EAGER** under PIECEWISE (dflash/speculator.py:156-160: "PIECEWISE cudagraphs are not supported for dflash" → FULL or NONE). FULL_AND_PIECEWISE + graph-safe PLE staging projects cycle 40.6–50.6 ms → **157–195 tok/s at τ=7.94** (computed from roadmap Phase-2 absolute cut). 150 needs cycle ≤52.9 ms (−24%) at today's τ — reachable by overhead cuts alone.
3. **Tree verification is NOT weight-read-free on this MoE.** Dense/shared/GDN-proj/lm_head weights read once per forward regardless of rows (premise holds there), but routed-expert UNION grows with candidate rows → extra weight reads (EVICT 2605.00342, EcoSpec 2607.12696, SpecFit 2610.15417, AcceptMoE 2608.02989, Bounding 2609.22156; local sibling wide-tree B=32 regression 0.89×; HybridSpec: verify time +71% length 4→16 on GDN-MoE vs +4–6% dense). Computed marginal: +1 layer-avg unique expert ≈ +0.53–0.56 ms (5.09M params/expert ≈2.7 MB W4A16 × 48 layers). Plus per-row GDN state updates, PLE disk lookups, QSA KV reads. On counting τ=7.94/8 the max tree headroom is **+0.76%** — not worth any union cost. Trees only pay on lower-acceptance traffic, with cost-aware narrow selection (SpecFit submodular, EVICT truncation).

## Key local evidence (file:line)

- docs/roadmap-150.md:3-7 — ruler 230–245 GB/s, 5.6–6 GB/verify → floor 23–26 ms (verified: 22.9–26.1 ms computed); :64-96 Phase 2: PIECEWISE Python re-execution is the 53-vs-23 ms gap; PLE capture-safe staging (FIXED-ADDRESS pinned graph_rows; double-buffered prefetch bakes wrong source address → silent corruption); cycle 53→25–35 ms → 100–130; :100-119 DFlash2 shipped: counting 114.0, k-sweep 67.6/102.6/114.0, prose −15..−24% (full-block, no early stop), k≥10 crash risk.
- research/roadmap-150-research.md:24 — lm_head 1.27 GB = 25–30% of verify traffic; :236 verify2/verify1=1.79× (#35387).
- research/spec-decode-throughput-levers.json — rank1: ~10–20 ms/cycle eager dispatch; rank4: wide-tree MoE dispatch regression + adaptive-verification needs FULL graphs; rank8: GB10 accepted-tokens event hang + D2H sync bubble; math: expert union 15–30/layer at 4 rows (estimate).
- fork gpu/spec_decode/confidence_stop.py:27,59,62 — pinned `_alive_cpu` + `_alive_ready.synchronize()` per draft step; target_dependent_ar/speculator.py:526-571 — wait AFTER metadata build, per-step graphs; fused multi-step decode DISABLED when confidence-stop on (recipe-patches-spec.md:230). **MTP path only — DFlash2 mode has no confidence-stop.**
- fork gpu/spec_decode/dflash/speculator.py:96-108 fixed-address `_aux_staging` for FULL graph; :190-206 `_prepare_graph_forward` captured inside FULL; :425-432 anchor prep "must not sync with the host"; :473-476 query padded to include rejected positions so CPU never learns num_rejected → **graph-safe acceptance plumbing already exists**.
- fork gpu/spec_decode/dflash2/speculator.py:15-75 — selector-walk + gumbel sampling already ONE fused Triton kernel; :206-251 one `_run_model` per block + candidate scoring + walk.
- fork gpu/model_runner.py:2325-2391 — serial order: rejection sample → AsyncOutput (D2H on copy_stream) → postprocess_sampled → speculator.propose (draft n+1) — all same stream, draft strictly after verify sampling; :2291-2296 + async_utils.py:116-175 — output D2H already async (side stream + blocking event).
- fork config/scheduler.py:211-239 + config/vllm.py:1766-1800 — async scheduling AUTO-ENABLED unless incompatible (MRV2 supported, vllm.py:592-594) → CPU scheduler likely already runs ahead; verify at runtime.
- fork gpu/model_states/mamba_hybrid.py:285-291 — accepted counts consumed on-device (no host sync there).
- recipe/serve-flashstates-dflash.sh:34-35,93-97 — PIECEWISE + 12 splitting_ops incl. ple_mmap_lookup; breakable-cudagraph opted out because PLE does CPU copies.

## Published anchors (arXiv, open access)

- **HybridSpec 2611.04055** (closest match: GDN-MoE + DFlash): GPU-side verify-length selection via **conditional CUDA graph nodes** (no CPU readback); two-stage verify — run length+1 up to FIRST MoE router, routing correction decides keep/drop BEFORE experts run; block-parallel GDN kernels 1.54–4.04× (verify len 4–16 incl. accepted-state reconstruction); 1.30–1.33× over DFlash on 3 GDN-MoE targets; verify time +71% len 4→16 vs 4–6% dense.
- **DPara 2609.27396**: guaranteed backbone–verify overlap — diffusion backbone precomputes draft representations for EVERY acceptance boundary during verify (bonus unspecified); tiny AR head combines revealed outcome + matching representation. DPara-single: two CUDA streams, ONE CUDA graph, one GPU. 3.21×/3.52× vs AR (Qwen3-8B/14B, H800-class).
- **PEARL 2408.11850** (ICLR'25): pre-verify/post-verify remove mutual waiting; ≤1.50× vs vanilla SD. On a bandwidth-bound box the useful variant is adaptive LENGTH (≈HybridSpec), not literal parallel phases.
- **EVICT 2605.00342**: expert-union growth kills tree gains on MoE; lossless tree truncation → −26.6% verify latency, 1.21× over EAGLE-3. **EcoSpec 2607.12696**: cost-aware draft selection by predicted marginal expert cost (99.3→88.1 GB/step on Qwen3-235B). **SpecFit 2610.15417**: union = monotone submodular coverage; exact subtree selection; +21.6%. **Bounding 2609.22156**: unique-expert count predicts round latency; ~constant α per extra expert (≈0.23 ms at 2 TB/s → ≈1.9 ms at 240 GB/s for their 9.4 MB expert; ours 2.7 MB → 0.53–0.56 ms computed).
- **Meta 2508.08192**: removing CPU–GPU sync points → 8–12% TTIT; CPU run-ahead; whole draft+validate captured in CUDA graphs. **TRT-LLM PR #19816**: cut host work between SD steps; D2H on side stream, device-side waits; `dflash_copy_skip` test.
- **Megakernels**: ForgeMegakernel 2609.12379 (280–448 launches/token on H100; launch overhead 1.06–1.45× vs persistent at equal bytes; 158/280 launches are tiny RMSNorm/RoPE/KV-store; intermediate HBM round-trips ≈1/5 of latency); MPK 2512.22219 (Qwen3-8B A100 14.5→12.5 ms vs ~10 ms floor; scheduler inside kernel); Fleet 2604.15379 (MI350 1.3–1.5× vs vLLM bs1–8, L2 reuse); attribution 2611.00495 (**PDL between separate kernels recovers most persistent-kernel gain**, −5.7% TK; ordering costs can reverse it); 2610.35336 (where to cut megakernels).
- **DA-MoE 2607.23099**: conditional CUDA graphs (CUDA 12.8) device-side SWITCH → ~8 µs dispatch, zero CPU–GPU sync. **DominoTree 2607.08642**: graphed per-node chain correction; data-dependent heap pops still force one sync each.

## Ranked plan (structured-150 path)

1. **FULL_AND_PIECEWISE + graph-safe PLE staging** (roadmap Phase 2; fixed-address pinned buffer, consume-only, guards #53051/#49010, byte-equivalence + greedy-identity + needle gates). Projects 157–195 tok/s. Includes DFlash draft FULL capture (currently eager).
2. **PDL (programmatic dependent launch) between verify/sample/draft graph nodes** — cheap approximation of megakernel overlap; sm_121 support to verify on-box (CUDA 12.8+; parametric med-high).
3. **HybridSpec-style verify-side cuts**: GPU-side adaptive verify length (conditional nodes), router-stage keep/drop correction, block-parallel GDN verify + one-launch accepted-state reconstruction (RecoverSSM P-10 port is the state half). Attacks the 28–32 ms est. 8-row verify.
4. **DPara-style overlap**: precompute DFlash2 block representations per acceptance boundary during verify (non-causal drafter + aux features at all k+1 positions already exist), selector-walk picks branch after acceptance; two streams in one graph. Net 5–10 ms pre-FULL, 1–3 ms post-FULL.
5. **Sync elimination (MTP path)**: conditional-node confidence-stop or device-side stop + single deferred readback; fuse rejection-sample + post_update + GDN/PLE commit + next-input prepare into one graph region (device-side accepted counts).
6. **Cost-aware narrow trees** — only for prose/code traffic; NOT a structured-150 lever (counting headroom ≤0.76%).
7. **Persistent-kernel decode core** — research spike after 1–5; PLE disk lookups can never live inside a megakernel.

## Issues / caveats

- Given MTP pair (93.9 tok/s, ~84 ms) implies τ=7.89 > k+1=7 max — inconsistent; either cycle ≈74.5 ms at τ=7 or τ≈6.6 at 84 ms. DFlash2 pair is consistent.
- verify(8) floor 28.3–32.3 ms is an interpolation of HybridSpec's 4→16 scaling onto our 5.6–6 GB k=3 floor — estimate, not measured here.
- Expert size 5.09M params assumes 125B spread uniformly over 512×48 experts; W4A16 4.25 bpw. Active-expert cross-check: 480×5.09M=2.44B + dense ≈ 6B active ✓.
- async_scheduling runtime state, sm_121 PDL/conditional-node support, and HybridSpec/DPara transfer magnitudes all need on-box verification (no service access this session).
- Web budget: 5 searches + 2 extract calls (4 URLs). All external numbers are published-on-other-hardware unless labeled computed.
