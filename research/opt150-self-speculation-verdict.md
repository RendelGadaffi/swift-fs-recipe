# Self-speculation (target drafts itself) vs separate drafter — verdict dossier

**Date:** 2026-11-20 · **Task:** could the TARGET draft itself (reduced-expert top-4, early-exit ~L24, layer-skip) cheaper than a separate drafter on Swift-Qwen3.8-Flash-Next / FlashStates fork / DGX Spark, given GDN state rollback + PLE dilated-conv checkpoint limits?
**Evidence labels:** `[measured]` = local Spark measurements cited from recipe docs; `[computed]` = arithmetic here (assumptions stated); `[published]` = arXiv/open source; `[speculated]` = inference, low confidence.

## VERDICT

**No — target self-drafting is structurally inferior to the trained block drafter (DFlash2) on this model, and cannot reach 150 tok/s.** Even with PERFECT acceptance and FULL cudagraphs, top-4 self-spec computes to ~103 tok/s vs DFlash2's measured 114; at realistic untrained acceptance it is 24–60 tok/s. The rollback problem is real but **already solved losslessly in the fork for verify-side speculation** (GDN per-position columns + PLE extended-window conv rollback); it is NOT the binding constraint — draft economics are. Self-spec would additionally introduce draft-side GDN/PLE state mutation that the current metadata cadence does not support.

## 1. What the fork already has (state rollback) `[measured/code]`

- **GDN verify rollback = per-position state columns, not replay.** `mamba_spec_state_layout="per_position"` (default): "the verify step writes the state after every draft position … one more state block per draft token in every Mamba group" — `fork-snapshot/config/cache.py:367-372`. Acceptance selects the column; rejected columns are simply not used. Frontier docstring spells out the column math — `fork-snapshot/hybrid_checkpoint/speculative.py:1-22`.
- **PLE dilated short-conv ALREADY has a lossless spec-rollback path**: `_short_conv_dilated_spec_batched` — `fork-snapshot/qwen3_8_flash_next/nvidia/ple_layer.py:878-1010`. Mechanism: keep ALL candidate inputs in an extended state window (`state_capacity = conv_state_len + max_len - 1`, :986-991); on the NEXT forward, roll back by `num_accepted_tokens - 1` via a gather (`rollback_offsets`, :944-958). Conv state is a finite shift-register of raw inputs (len 9 = (kernel 4 − 1) × dilation 3, :559-561; channels = hidden×hc_count = 10240, `config.py:184-186`), so any acceptance point is reconstructible — no boundary snapshots needed. Graph-safe (fixed packing width, no host syncs, dummy-sink padding). This is why MTP/DFlash2 production modes are lossless today (needles PASS @21.7k/100.9k, `docs/roadmap-150.md` Phase 3).
- **The "PLE cannot checkpoint boundary states" limit is about FRONTIER PREFIX REUSE, not spec rollback.** `PleShortConvAttentionMetadataBuilder.supports_update_block_table=False` → `HybridCheckpointManager.complete()` never builds recovery units → 0% frontier hits (skill `flashstates-spark-port`, confirmed 2026-11-19; gate consumer at `fork-snapshot/gpu/attn_utils.py:553`; launcher comment `fork-snapshot/serve-flashstates.sh:46-48`). Orthogonal to self-spec correctness.
- **State cost is large:** GDN fp32 state ≈ **113 MB/slot** (all 36 layers) `[measured via SGLang cookbook citation, research/sm121-decode-levers-evidence.md:14,32]`; R+W ≈ 0.94 ms per M=1 step `[computed @240 GB/s]`. Per-position layout at k=7 holds **~0.90 GB/request** and verify writes ~4.2 ms of state traffic `[computed]`. This is what TreeWY/RecoverSSM remove (§4).
- **RecoverSSM is in the fork but KDA-only, not enabled for us:** `gpu/model_states/recoverssm.py` + wiring `gpu/model_states/mamba_hybrid.py:102-103,362-363,394-395`; gate `use_kda_recoverssm` requires compact layout + supporting model (`config/cache.py:390-393`). Qwen GDN + PLE-conv adaptation = upstream PR #58863, hand-port spec exists (`research/upstream-recipe/0010-vllm58863-recoverssm-for-qwen-gdn-and.patch`, header: "RecoverSSM for Qwen GDN and the PLE short conv"), roadmap status **P3, unported** (`docs/roadmap-150.md` Phase 1: fp32 replay record k=6 = 12.4 MB/block × 36 layers).
- **No self-spec method exists in the fork:** registry = ngram / draft_model / mtp / eagle(3) / dflash(xpress,lilicorr,dflash2) / dspark / gemma4 / multi_module_mtp / extract_hidden_states (`gpu/spec_decode/__init__.py:14-105`; `config/speculative.py:74-82`). All are separate drafters. Native MTP drafter = **1 full-attention layer, no GDN** (`nvidia/mtp.py:166-167,203`), consumes the target's pre-final-mixer multi-stream hidden via zero-copy buffer (`nvidia/model.py:567-572`) — that is why today's draft side mutates NO target recurrent state.

## 2. Why self-drafting loses: the economics `[computed]`

Assumptions: ruler 240 GB/s (measured 230–245); expert = 3×2560×640 params W4 + 8% g128 overhead = **2.65 MB**; 48 MoE layers; shared experts FP8 0.236 GB; attn/GDN/HC/dense ≈ 0.35 GB (assumption); lm_head bf16 1.271 GB `[measured, sm121-decode-levers-evidence.md:8]`; int4 65k draft slice ≈ 83 MB; verify M=8 traffic 5.6–6 GB `[measured, docs/roadmap-150.md]` → 24.2 ms floor.

| Forward | Traffic | Roofline |
|---|---|---|
| M=1 full target (plain decode) | 3.13 GB | 13.0 ms (→ ~77 tok/s ceiling) |
| M=1 top-4 self-draft + int4 slice head | 1.18 GB | 4.9 ms |
| Early-exit L24 (top-10) + slice head | 1.01 GB | 4.2 ms |
| Early-exit L24 + full bf16 head | 2.20 GB | 9.2 ms |
| **DFlash2 block draft: 0.6B bf16, ONE pass for all k=7** | 1.20 GB | 5.0 ms |
| Verify M=8 | 5.8 GB `[measured]` | 24.2 ms |

Cycle scenarios (k=6 drafts + verify + GDN state R+W per draft; overhead 12 ms PIECEWISE / 4 ms FULL `[speculated overheads, anchored to roadmap 53-vs-23 ms PIECEWISE gap]`):

| Scenario | α=0.6 | α=0.8 | α=0.95 | α=1.0 (perfect) |
|---|---|---|---|---|
| top-4, PIECEWISE (draft ≈ 2× roofline) | 24 | 39 | 60 | **69 tok/s** |
| top-4, FULL graphs | 36 | 58 | 89 | **103 tok/s** |
| early-exit L24 slice, FULL graphs | 39 | 63 | 96 | **111 tok/s** |
| **DFlash2 measured (k=7, τ=7.94/8)** | — | — | — | **114 tok/s** `[measured]` |

- **Break-even is physically unreachable:** to match 114 tok/s at PERFECT τ=7, cycle ≤ 61.4 ms → per-draft budget **4.60 ms < top-4 roofline 4.9 ms**. Expert reduction cannot win even before acceptance losses.
- **Structural reason:** k sequential M=1 passes each re-pay the non-expert floor (shared experts + attn/GDN + head + 0.94 ms state R+W ≈ 2.8 ms/pass); a block drafter pays it ONCE for all k tokens. Top-4 saves only ~0.76 GB/pass of routed-expert bytes — less than the floor it repeats. MoE speculation gains come from amortizing the expert UNION across verified positions in one forward (verify 5.8 GB at M=8 vs 3.1 GB at M=1), not from cheaper drafts.
- **Acceptance reality:** untrained top-4 renormalizes router mass over 4/10 experts on a 512-expert model; early-exit at L24 of 48 with 4-stream hyper-connections is off-distribution (exit would need the HC combine — machinery exists, `nvidia/model.py:533-549` P-12 aux capture materializes mid-stack stream-means at 5/15/25/35/45 — but no calibrated exit head exists; LayerSkip requires layer-dropout + early-exit-loss TRAINING [published 2404.16710]).
- **Published sequential-hybrid evidence is damning:** Component-Aware Self-Spec (arXiv 2605.01106) — isolating the SSM/linear-attn subgraph as internal draft gives **α=0.038 at k=2 on sequential hybrids (Qwen3.5, same interleaved layout as ours)** vs α=0.68 on parallel hybrids (Falcon-H1); 18× gap; generic LayerSkip only 12× better (≈0.45); perplexity-degradation ratio 81.96× predicts α=0.019 at k=4. Composition pattern, not component presence, determines viability.
- **Self-spec MoE prior art works only in a different regime:** S2-MoE (arXiv 2608.15018, llama.cpp edge) avg ~2× / max 5.3× vs plain AR with routing-aware expansion + reuse-aware expert gating; SpecMoE (arXiv 2604.10152, DAC'26) up to 4.30× on CPU-OFFLOADED MoE. Both beat *unspeculated, expert-load-dominated* baselines — our baseline is already 114 tok/s spec-decoded with W4A16 resident weights. No published self-spec result approaches a trained block drafter at parity hardware. `[published]`
- Layer-skip classics: Draft & Verify (arXiv 2309.08168, Bayesian layer-drop selection), SWIFT (arXiv 2410.06916, ICLR'25 training-free adaptive skip) — dense-model results; a recent rigor-matched audit (arXiv 2608.28846, ConfLayers vs SWIFT) disputes periodic-skip gains `[published, search-level only]`. Skipping MoE FFNs ≈ reduced-expert economics above; skipping GDN layers additionally desyncs recurrent state catch-up.

## 3. Extra engineering cost if attempted anyway `[code/speculated]`

1. **New state-mutation cadence:** today only the verify forward touches target GDN/PLE state. Self-spec draft forwards would mutate it k extra times. The PLE spec path rolls back by the PREVIOUS step's `num_accepted_tokens` on EVERY spec forward (`ple_layer.py:944-958`) — consecutive draft forwards would re-apply a stale rollback → corruption. Needs a draft-mode that appends candidates without rollback, plus GDN spec-row metadata rework (`gpu/model_states/mamba_hybrid.py:287-308` treats every decode row as a spec row).
2. Verify re-runs all 48 layers over k+1 tokens and overwrites draft-position states, so rejected-token cleanup is implicit — but only if draft writes land in spec-position columns/extended windows (capacity exists: k+1 columns; PLE window 9+7=16).
3. New cudagraph captures for M=1 top-4 / early-exit shapes; under PIECEWISE each extra forward pays the Python splitting-op overhead (the 53-vs-23 ms gap, `docs/roadmap-150.md` Phase 2) — fatal until FULL graphs land.
4. Early-exit head training/calibration (LayerSkip-style) = new training pipeline; HC stream-combine semantics must match the final mixer (`nvidia/model.py:562-566`).

## 4. Better levers in the same problem area (recommendations)

1. **Keep DFlash2 (structured) + MTP (default).** Self-spec: deprioritize to "not on the 150 path".
2. **TreeWY-style snapshot-free GDN verification** (arXiv 2608.20961): tree-structured WY transform of the gated delta rule — one triangular solve for all draft nodes, reconstruct only the accepted state on commit, store a small pseudo-value matrix instead of per-node states; validated on Qwen3.5 35B/397B hybrids at essentially identical acceptance. Removes the ~0.9 GB/request per-position state and ~4 ms/verify state traffic `[computed savings]`; enables deeper k / wider trees. Alternative: port RecoverSSM compact (0010 patch, covers GDN + PLE conv; roadmap P3). Lossless.
3. **Verify-side expert-union reduction** is where MoE-spec literature actually pays on this box: MoE-Spec expert budgeting (arXiv 2602.16052, +10–30% vs EAGLE-3) and S2-MoE reuse-aware gating target the verify expert union (the 5.8 GB driver). **Lossy variants are gated by the owner's accuracy-first rule** — present as opt-in only with the eval battery (`docs/accuracy-impact.md`).
4. If a zero-drafter fallback is ever wanted (no checkpoint available), ngram/PLE-hit drafting (fork has ngram; recipe idea O1) is cheaper to build than target self-drafting and mutates no state.

## Sources

Local (file:line above): fork-snapshot/{config/cache.py, config/speculative.py, gpu/spec_decode/__init__.py, gpu/model_states/mamba_hybrid.py, gpu/model_states/recoverssm.py, gpu/attn_utils.py, hybrid_checkpoint/speculative.py, qwen3_8_flash_next/config.py, qwen3_8_flash_next/nvidia/{model.py,mtp.py,ple_layer.py}, serve-flashstates.sh, serve-flashstates-dflash.sh}; swift-fs-recipe/{docs/roadmap-150.md, research/roadmap-150-research.md, research/roadmap-150-numbers.json, research/sm121-decode-levers-evidence.md, research/upstream-recipe/0010-*.patch}; skill flashstates-spark-port (frontier/PLE block, measured draft-head costs).
Web (all arXiv/open): 2605.01106, 2608.15018, 2604.10152, 2608.20961, 2602.16052, 2404.16710, 2410.06916, 2309.08168, 2608.28846 (search-level), 2602.06036 (DFlash, local copy in research/opt150/sources/), huggingface.co/incoai/Qwen3.8-Flash-Next-DFlash2 (local copy).
Cost model numbers: research/opt150/self-spec-cost-model.json.
