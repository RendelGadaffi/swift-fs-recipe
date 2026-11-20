# DFlash2 cycle attribution: where the ~25 ms/cycle non-weight overhead goes

**Date:** 2026-01-20 (analysis of 2026-11-19/20 measurements) · **Box:** DGX Spark GB10 (sm_121, 121 GiB unified LPDDR5x, measured decode ruler 230–245 GB/s) · **Mode:** `serve-flashstates-dflash.sh`, dflash k=7 (block 8), PIECEWISE cudagraphs, counting 114.0 tok/s, acceptance 7.94/8.
**Method:** fork-source read (`research/fork-snapshot/`) + suite-metric regression (`bench/results/suite_results.jsonl`) + local research docs + 2 open-web extracts (HF drafter config, gb10-inference-wiki). Every number labeled **[measured]**, **[computed]**, or **[speculated]**. No service changes, no installs, no SSH.

---

## 1. The measured cycle and its shape-dependence

Cycle = acceptance ÷ decode_tps (identity; cross-checked against wall_s ÷ num_spec_steps). From `suite_results.jsonl` (warm 2nd runs) **[measured inputs, computed cycles]**:

| mode | count cycle | reason cycle | code | prose | chat |
|---|---|---|---|---|---|
| MTP k3 (final_fs_2) | 52.6 ms | 29.0 ms | — | — | — |
| MTP k3 (run1_draftfp8) | 53.9 ms | 22.4 ms | — | — | — |
| dflash k3 (k3_2) | 59.1 ms | 25.2 ms | 56.7 | 57.0 | 55.9 |
| dflash k6 (k6_2) | 67.5 ms | 37.4 ms | 67.2 | 66.7 | 65.4 |
| dflash k7 (k7_2) | **69.7 ms** | **39.3 ms** (k7_1: 31.5) | 68.5 | 69.0 | 66.2 |

Three structural facts:

1. **k-slope is small:** count k3→k7 adds 4 verify rows + 4 draft rows for +10.6 ms → **2.65 ms per extra row-pair** [computed]. Verify weight traffic is nearly flat in M (Marlin M≤8 half-height tile, expert-union grows slowly); the cycle is dominated by fixed costs, exactly as the sibling-model control shows (wiki: DFlash2 k=7 verify step 138±3 ms flat across acceptance 1.55–7.95 — "bytes set the step, not acceptance").
2. **The count↔reason dichotomy is the biggest clue:** identical batch shapes (per_step_drafted = 7 in every round of every case), identical kernels, yet reason cycles are **31–38 ms shorter** — and the same dichotomy exists in MTP mode (53.9 vs 22.4 at k3). The only cycle component that is *content-addressed* (depends on which tokens, not how many) is the **PLE n-gram table lookup from NVMe**. Expert-union, QSA-context and GDN-state effects all have the wrong sign or are <1 ms at these context lengths (~620–715 tokens) [computed]. Suite order confounds (count runs first, reason after prose/code warm common trigrams) — flagged, testable (§5).
3. **Parent's split (verify ~45–50 ms + block draft ~20 ms) is consistent** with the k-regression intercept (k=0 extrapolation ≈ 51 ms for count) and with the draft-side budget below. The fork already instruments the split: `StepTimingCollector.drafter_start()/drafter_end()` (`gpu/model_runner.py:966,1002`) — read it out before any nsys work.

## 2. Verify forward (~45–50 ms on counting): decomposition

Idealized floor quoted in the roadmap: 5.6–6 GB ÷ 240 GB/s = 23–26 ms. That floor is optimistic in two ways and incomplete in three:

| component | ms/verify | basis | evidence |
|---|---|---|---|
| Weight traffic, union-corrected: FP8 dense 2.4 GB + bf16 shared/gates/indexer 0.8 GB + lm_head 1.27 GB + routed W4 ~0.17 GB (U(8)≈74 of 512 experts, not the full 1.2 GB) | **19.4** ideal | [computed] | traffic split: `docs/throughput-research.md` §2 [measured-elsewhere decomposition]; U(8) [computed]; lm_head 248320×2560×2 B |
| bf16 cuBLAS GEMV at 64% of ruler on the 2.07 GB bf16 portion (lm_head + shared/gates/indexer) | **+4.9** | [computed from cited measured efficiency] | gb10-inference-wiki §4 (64% at batch 1, 86% at 2–4); SGLang Flash-Next profile 52% GPU time in bf16 GEMV (sglang#36558) |
| FP8 block-128 dense on TRITON (sm121 fallback, no CUTLASS tensor-scaled) at assumed 85% | **+1.8** (0.7–2.9 range) | [speculated efficiency, computed penalty] | `ATTRIBUTION.md` Gain 3 (TRITON Fp8 MoE backend gate); wiki FP8-block dispatch |
| GDN fp32 recurrent state read+write: 48 v-heads×128×128×4 B = 3.15 MB/layer ×36 = 108 MiB; 226.5 MB r+w, chunked over the 8-token block | **+0.94** | [computed] | dims: checkpoint config (`linear_num_value_heads=48`, 128/128, fp32 state per accuracy rule); chunked `chunk_gated_delta_rule` per task context. **Audit item:** if the spec path falls back to per-token `fused_recurrent`, this is ×8 ≈ 7.5 ms (`qwen_gdn_linear_attn.py` not in snapshot; roadmap A3 warns about exactly this) |
| PLE key/value projections (2×2560×10240 bf16 = 105 MB) + KV read @ctx700 (17.6 MB) + HC/norms/routing activations | **+1.1** | [computed] | `ple_layer.py:1173-1210`; `qsa.py` KV 24.6 KB/token (throughput-research A2); HC fused triton `ops/hc.py` |
| **GPU-side subtotal** | **≈28** | [computed] | vs 23–26 "floor": the floor itself under-counts by ~2–5 ms because bf16 GEMV doesn't run at the ruler |
| Eager splitting-op orchestration: PIECEWISE re-executes every break in Python on every replay — 36 GDN cores + 12 indexer + 12 QSA + 1 PLE conv + 1 PLE lookup + attention ≈ 62 breaks, ~63 graph launches. Upstream microbench: 15.4 ms CPU per 48-layer eager GDN pass (96 triton launches 8.2 ms + Python 5.5 ms + aten 1.76 ms) → ~11.5 ms scaled to 36 layers; at B1 partially hidden behind the ~28 ms GPU work, net exposed ≈ 3–8 ms, **fully exposed at the PLE sync point** | **+3–8** net (11.5 CPU) | [measured-elsewhere microbench, scaled; net exposure speculated] | `serve-flashstates-dflash.sh:34-35`; `research/upstream-guard-specs.md` §3.2 (vllm#51008 instrumentation); `docs/roadmap-150.md` Phase 2 ("PIECEWISE re-runs every splitting-op break in Python on every replay — that is our 53-vs-23 ms gap") |
| **PLE mmap lookup = hard mid-forward sync + CPU gather + NVMe faults.** `ids.detach().to("cpu", non_blocking=False)` drains the GPU pipeline; `np.unique`; gather 128 rows (8 tokens × 16 n-gram heads) from 51.2 GB mmap; `MADV_RANDOM=1` → one 4 KB page per miss; page cache holds only ~20–29 GiB of the 51.2 GB table (weights+KV reserve the rest) → ~40–60% miss on novel trigrams; `PREFETCH=0` (the async hider exists but is off); `FAST_ROWS=16` < 128 → thread-pool path (32 workers, chunk 8). If faults serialize (GIL / fault path), 51–77 faults × 150–300 µs = **7.7–23 ms**; if truly parallel, ~0.3–0.7 ms. Plus the D2H drain bubble (~1–2 ms) either way. | **+2–23** (traffic-dependent) | mechanism [code-verified]; magnitude [speculated — UNMEASURED, the single biggest open number] | `vllm_ple_mmap.py:414-428` (blocking D2H + gather + pinned H2D), `:136-145` (MADV_RANDOM), `:166-180` (fast path), `:238-245` (prefetch experimental), `:550-575` (op); `serve-flashstates-dflash.sh:74-83`; precedent: wiki §8 host-stall lever (~10 ms of a 55 ms ds4 step; ~11 ms/step NFS Engram waits) and wiki open issue §412 (Flash-Next `ple_offload.wait_d2h` kits 21–28 vs 45–53 tok/s — CPU-offload variant, mechanism unproven there) |
| QSA indexer + sparse attention GPU work (score ctx/4 compressed keys, persistent_topk, split-K triton GQA over ≤2048 selected tokens) + PLE dilated spec-conv (F.conv1d groups=10240, dilation=3, rollback by num_accepted−1) | **+0.5–1.5** | [computed GPU; eager launches counted above] | `indexer_qsa.py:194-356`; `ops/qsa.py:744-828` ("without host synchronization"); `ple_layer.py:878-1010` |
| Per-cycle CPU batch/metadata prep + rejection sampling + scheduler round-trip (no `--async-scheduling`; accepted counts scattered on GPU, read back per step) | **+1–3** | [speculated] | `mamba_hybrid.py:368-420`; serve script (no async flag); throughput-research quick-win #3 |
| **Verify total (counting)** | **≈35–55, central ≈45–50** ✓ | | matches parent's measured split |

**Answer to "where does the ~25 ms go":** roughly **half is not truly non-weight** — it's weight traffic executed below the ruler (bf16 GEMV 64%: +4.9 ms; FP8-triton: +1.8 ms) plus state/KV/PLE-projection bytes the 5.6 GB floor omits (~2 ms). The genuinely non-weight half is **eager PIECEWISE orchestration (~3–8 ms net exposed)** + **the PLE synchronous disk lookup (~2–23 ms, traffic-dependent)** + **~1–3 ms scheduler/sampling/metadata**. On counting, the PLE stall is the leading hypothesis for the ~30 ms count↔reason gap; on reason-like traffic the verify collapses toward ~22–28 ms (measured MTP k3 reason cycle 22.4 ms including 3 draft steps — i.e. near the GPU-side floor).

## 3. Block draft (~20 ms): decomposition

Drafter config **[measured, open web]**: https://huggingface.co/incoai/Qwen3.8-Flash-Next-DFlash2/resolve/main/config.json — 5 layers, hidden 2560, intermediate 7680, 32q/8kv heads, head_dim 128, sliding_window 2048, non-causal, vocab 248320, untied; `dflash_config`: block_size 8, conv 2-tap group-16, selector_rank 256, **selector_top_k 16**, target_layer_ids [5,15,25,35,45]. Checkpoint 1.2 GB bf16 ≈ 600 M params = layers+fc+codebooks only; **embed_tokens and lm_head are shared with the target** (`gpu/spec_decode/dflash/utils.py:60,66-73` — `maybe_share_target_embed`, `dflash_model.lm_head = target_lm_head` since `has_own_lm_head` is absent) [code-verified].

| component | ms/draft | basis |
|---|---|---|
| Weight traffic ≈ **2.28 GB**: 5 bf16 layers 885 MB + fc 66 MB + context-KV fused projection 52 MB + **shared target bf16 lm_head 1.27 GB** (full-vocab `get_top_k_tokens` for the 7 mask positions, `qwen3_dflash2.py:408-413`) + codebook *gathers* (~0.1 MB; the 254 MB codebooks are gathered by 112 candidate ids, not streamed) | 9.5 ideal → **14.8 at 64% GEMV** | [computed] |
| **Runs fully EAGER — no cudagraphs at all.** `init_cudagraph_manager`: "PIECEWISE cudagraphs are not supported for dflash" → with global `cudagraph_mode=PIECEWISE` the query manager gets `CUDAGraphMode.NONE` (`dflash/speculator.py:143-160`). Every block forward pays Python dispatch + ~100–130 kernel launches (5 layers × ~15 ops incl. 4 triton grouped-conv calls/layer, 5 windowed attentions, context-KV precompute ~15 eager ops outside any graph, selector einsum, fp64 gumbel walk, logits-cache scatter) | **+4–8** net | [code-verified mechanism; magnitude speculated] |
| Context-KV re-projection each cycle: 8 verified tokens × 5 layers fused GEMM + RMSNorm + RoPE + 5 cache inserts (`qwen3_dflash.py:633-708`, called from `propose` eager path) | included above (~0.5) | [code-verified] |
| **Draft total** | **≈15–22 ✓ (~20)** | orchestration-dominated (~half), then the shared bf16 head |

Note: the MTP-mode levers `VLLM_MTP_DRAFT_HEAD=int4` / `VLLM_MTP_DRAFT_VOCAB` are set in the dflash serve script but hook `mtp.py` only — **the DFlash2 path does not use them**; it reads the full 1.27 GB bf16 target head every block.

## 4. Ranked levers toward 150 tok/s (need cycle ≤52.9 ms at acc 7.94 → cut ~17 ms)

All draft-side levers are lossless under block rejection (target verifies every token; only acceptance can move). Target-side precision changes stay excluded by the accuracy-first rule.

1. **Measure + kill the PLE sync stall (expected −5–20 ms on counting; the count↔reason gap says the prize is ~30 ms).** First: `VLLM_PLE_MMAP_STATS_SEC=10` (op_ms/gather_ms already instrumented, `vllm_ple_mmap.py:519-547`) + `pgmajfault`/iostat deltas during count vs reason. Then A/B: `VLLM_PLE_MMAP_PREFETCH=1` (async gather hidden behind layer-0, exists, "lightly tested"), `FAST_ROWS=256` (inline path, no pool dispatch), workers 32→64, and the roadmap Phase-2 capture-safe fixed-address staging (consume-only inside FULL). Also rebalance page cache (lower KV budget 21g→14–16g returns ~5–7 GiB to PLE; throughput-research A2/A5). Beware suite-order confound: bench count twice / reason first.
2. **Private quantized draft head for DFlash2 (expected −5–7.7 ms/cycle).** Port the MTP int4-65k-slice machinery (or NVFP4 full-vocab head) into `compute_candidates`: 1.27 GB → ~84 MB. Proven lever on this exact model: wiki draft-vocab screen +10–23% single-node (MTP4); acceptance ceiling risk measurable via out-of-slice mass (counting acc 99.3% suggests low risk, probe first). Lossless.
3. **FULL_AND_PIECEWISE (expected −8–15 ms/cycle combined verify+draft).** Uniform spec steps are shape-constant (M=8, query=8) → target FULL graph removes all 62 eager breaks; dflash query manager already supports FULL_DECODE_ONLY (`dflash/speculator.py:143-160`, `dflash/cudagraph.py`) but only activates when global decode_mode==FULL. Blocker = PLE capture-safe staging (lever 1's endgame) + guards #53051/#49010 (already in base per guard-specs). Roadmap Phase 2 projects cycle 53→25–35 ms for MTP; with DFlash2's single block draft the same move attacks both segments. Rollback = one flag.
4. **bf16 GEMV audit (expected −2–5 ms).** lm_head + dense bf16 at 64% of ruler; `QWEN38NEXT_LOW_LATENCY_GEMM=1` is already set — audit which M≤8 linears still hit cuBLAS; tuned split-K GEMV reaches 85–90% (wiki). Lossless (FP reassociation).
5. **`--async-scheduling` (expected −1–3 ms).** Exists in fork; hides CPU batch prep behind GPU. Add alone (stacked infra flags OOM-killed a previous launch — ATTRIBUTION negative results).
6. **Audit the GDN spec scan is chunked, not per-token recurrent** (0.94 vs 7.5 ms/verify). `qwen_gdn_linear_attn.py` is outside the snapshot — read it on the box; the packed-decode precedent exists (`_forward_core_decode_non_spec`, guard-specs §3.2). Cross-layer batching of GDN decode kernels is the upstream ceiling (~15→1–2 ms) if eager breaks must remain.
7. Acceptance is already 99.3% on counting — **no headroom there**; prose/reason regressions of DFlash2 are the full-block cost (no confidence stop), orthogonal to this attribution.

Stack 1+2+5 alone (no graph surgery): 69.7 − (5..20) − (5..7.7) − (1..3) ≈ **39–59 ms → 135–200 tok/s** on counting [computed projection, speculated magnitudes]. With lever 3 the 28 ms GPU-side verify + ~10 ms graphed draft ≈ 38–42 ms floor-ish → 150 is reachable as the roadmap claims; the binding constraint is the PLE stall and the eager breaks, not the weights.

## 5. Decisive measurement plan (cheap → expensive)

1. `VLLM_PLE_MMAP_STATS_SEC=10` at next launch → per-op `op_ms`/`gather_ms` split (hash+D2H+H2D vs disk). **Separates the sync bubble from NVMe faults directly.**
2. `grep pgmajfault /proc/vmstat` deltas + `iostat -x 1` during a count run vs a reason run → miss rate × fault latency. If count ≫ reason, hypothesis confirmed.
3. Suite-order control: run count twice back-to-back and reason-first; if the gap collapses, page-cache warmth (not novelty) dominates → cache-residency lever wins.
4. Read `StepTimingCollector` output (drafter_start/end already wired, `model_runner.py:966,1002`) → verify/draft split per step without nsys.
5. nsys/torch-profiler C1 trace (roadmap Phase 0) → rank eager-break CPU vs GPU idle gaps; py-spy the engine core during count (wiki's `ple_offload.wait_d2h` signature is the precedent).
6. After any change: greedy token-by-token equivalence + needle @21.7k/100.9k + acceptance histogram (the fork's silent-corruption guard discipline).

## 6. Sources

Local (file:line cited inline): `research/fork-snapshot/{serve-flashstates-dflash.sh, vllm_ple_mmap.py, qwen3_dflash2.py, qwen3_dflash.py, gpu/spec_decode/dflash/{speculator,cudagraph,utils}.py, gpu/spec_decode/dflash2/speculator.py, gpu/model_runner.py, gpu/model_states/mamba_hybrid.py, qwen3_8_flash_next/nvidia/{model,ple_layer,indexer_qsa,qsa}.py, qwen3_8_flash_next/nvidia/ops/qsa.py}`; `dev/swift-fs-recipe/{ATTRIBUTION.md, docs/roadmap-150.md, docs/throughput-research.md, research/upstream-guard-specs.md, bench/results/suite_results.jsonl, recipe/patches/PROVENANCE.md}`.
Web (2 extracts, open access):
- https://huggingface.co/incoai/Qwen3.8-Flash-Next-DFlash2/resolve/main/config.json (drafter dims, selector_top_k=16, block_size=8)
- https://github.com/sovereignbrah/gb10-inference-wiki/blob/main/05-decode-optimization.md (ruler 230–245 GB/s; bf16 GEMV 64%/86%; host-stall lever §8; Flash-Next ple_offload D2H issue; draft-vocab +10–23%; DFlash2 verify flat in acceptance)
Referenced via local docs (not re-fetched): vllm#51008 (15.4 ms eager-GDN microbench), #53051/#49010 (FULL guards), sglang#36558 (52% bf16 GEMV profile), arxiv 2403.10444 (block verification losslessness), arxiv 2602.06036 (DFlash).

**Open items:** PLE stall magnitude unmeasured (biggest single number); GDN spec scan chunked-vs-recurrent unverified (file outside snapshot); FP8-triton dense efficiency assumed 85%; `VLLM_PLE_MMAP_FAST_PATH`/`FAST_MAX_ROWS` envs are not consumed by the snapshotted `vllm_ple_mmap.py` (dead knobs or consumed elsewhere — verify on box); reason-case TTFT ~4 s anomaly (parser buffering vs prefill — unexplained, does not affect decode-cycle math).
