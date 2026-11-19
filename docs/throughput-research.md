# Swift-fs Throughput Research: Path to 100 tok/s single / 400 tok/s aggregate
**Date:** 2026-11-19 · **Box:** DGX Spark GB10 (sm_121, 121 GiB unified LPDDR5x) · **Model:** Swift-Qwen3.8-Flash-Next W4A16 AutoRound (Qwen4Exp: 36 GDN + 12 full-attn, 512-expert MoE top-10, PLE 47.7 GiB trigram table, native MTP)
**Method:** 4 parallel research streams (Spark benchmarks, spec-decode, sm_121 kernels, batch scaling) + local roofline math + fork source verification. ~30 sources; key ones extracted in full. All gains labeled measured-on-GB10 / measured-elsewhere / computed / estimate.

---

## 1. Executive verdict

| Target | Verdict | Conditions |
|---|---|---|
| **100 tok/s single stream** | **Physically reachable, best-case/structured workloads only** | Needs cycle 54→~28-30 ms (full CUDA graphs + cheaper drafts) AND acceptance 2.2→~2.8-3.0 (vocab coverage fix). Bandwidth floor is ~16-23 ms/cycle → 96-138 tok/s at today's acceptance. Mixed-chat median will land ~70-85; prose ~60-80. |
| **400 tok/s aggregate** | **Reachable at batch ~64-96, with a per-stream tradeoff** | Calibrated roofline: 355 @B64, 483 @B96 (220 GB/s, 8k ctx, acc 2.2, MTP3, fp8 KV + bf16 GDN state). Derate 20-30% → ~340-480. **But 400 @B96 = ~4.2 tok/s per stream.** If every stream must stay ≥10 tok/s, one Spark caps at ~150-260 aggregate. 400-while-fast needs a second Spark (TP2 reference: 253 @96 on SGLang). |

**Context:** our 74 tok/s best-case is already at/above the published frontier for this exact model on one Spark (salient-data recipe: 69.3 median, 70-74 code, 77-80 JSON/HTML; SGLang cookbook single-Spark ~27.5 tok/s end-to-end). The hardware is not the wall — **software overheads are**: we run ~2-3× off the bandwidth roofline.

---

## 2. Where the time goes (measured + computed)

- Weight traffic ≈ 5.6-6 GB/verify forward (FP8-corrected: routed experts W4 1.2 GB, GDN/attn projections FP8 ~2.4 GB, shared experts/gates/indexer bf16 ~0.8 GB, **lm_head bf16 1.27 GB = ~25-30% of traffic**).
- Roofline: 20.7 ms @273 GB/s spec; **230-245 GB/s is the measured GB10 decode ruler** (gb10-inference-wiki) → ~23-26 ms. Measured cycle: **53.9 ms** (74.2 tok/s ÷ acceptance 4.0, incl. 3 draft steps).
- Gap attribution (hypotheses until an nsys/torch-profiler C1 trace is taken):
  1. **Eager splitting ops every step**: our fork runs PIECEWISE with GDN core / QSA indexer / PLE lookup *outside* graphs (PLE does CPU copies → capture blocker). Upstream microbench: 48 eager GDN calls ≈ **15.4 ms CPU per pass** (vllm#51008); #35387 fit +23.7 ms per spec token after FULL→PIECEWISE downgrade on Qwen3.8-27B.
  2. **bf16 cuBLAS GEMV inefficiency**: 64% of nominal at batch 1 on GB10 (86% at batch 2-4). SGLang Flash-Next TP2 profile: **52% of GPU time in bf16 GEMV on non-expert weights** (sglang#36558). lm_head alone: 7.3 ms at 64% → 5.2 ms at 90%.
  3. **Draft steps**: roofline ~0.6-1 ms each, implied actual ~8-10 ms → launch/Python-overhead dominated (MTP layer bf16, 3 sequential forwards).
  4. **PLE page-cache oversubscription**: 66 weights + 21 KV + 48 PLE = 135 GiB > 121 → PLE cache squeezed → NVMe misses at ~100 µs each; serial gather would add 0.4-0.8 ms/token at large batch. Kits with PLE D2H stalls ran 21-28 vs 45-53 tok/s clean (gb10 wiki).
- **Marlin W4A16 MoE is already at 91-96% of the bandwidth ruler** (M=8-256). The expert kernels are NOT the problem. Do not chase faster W4 kernels — none exist on consumer Blackwell today (ideal FP4 GEMM is 1.03-1.07× *slower* than Marlin at M≤256; FP4 overtakes only from M≈1024).

---

## 3. Single-stream 100: ranked levers

### L1. Full CUDA-graph capture of uniform spec-decode steps — biggest lever (engineering)
Cycle 54 → ~25-35 ms plausible (1.5-2×). Upstream FULL_AND_PIECEWISE runs uniform decode (query_len = k+1 constant) with **zero eager GDN invocations**; drafter-chain FULL capture worth ~15-18% of step time (RFC #45258).
**Why we don't have it:** PLE mmap lookup does CPU copies → dies in capture → fork forces PIECEWISE + splitting_ops. Fix = graph-safe PLE staging (pre-copy rows before capture / capturable memcpy) or per-op subgraph capture of GDN cores, then FULL for uniform decode.
**Mandatory guards (backport first):** vllm#53051 (prefill misdispatched into spec FULL graph skips GDN state writes → garbage, acceptance 12% vs 79%) and #49010 (FULL+MTP corrupts GDN recurrent state via XQA on sm120). Validate greedy output equivalence + acceptance probes after enabling. Capture sizes n×(k+1); watch capture memory vs the unified pool (#44740 negative-memory estimate bug).
*Confidence: mechanism medium-high (upstream instrumented), magnitude on GB10 medium (Grace dispatch cost differs from Xeon/5090 boxes measured upstream). Note: child-3's "0-5% over piecewise" estimate assumes GDN already captured — NOT our case; our splitting ops run eager every step.*

### L2. Draft-vocab coverage fix — acceptance ceiling (low effort)
The 65,536-row slice (26.4% of vocab, ids from an old eval corpus) is a **hard ceiling**: out-of-slice tokens get q=0 (−inf scatter) and can never be accepted. int4 precision is NOT the bottleneck (measured identical to bf16: 33.4% vs 34.1%).
- Measure out-of-slice mass on real traffic first (token histogram vs ids file; `--per-request-spec-decode-metrics detailed` exists in fork).
- If mass >3-5%: rebuild **frequency-ranked 131,072-row int4 slice** (+0.31 ms/draft; Zipf top-65k-by-frequency covers ~99% of natural text) or full-vocab int4 (+2.65 ms/cycle = +4.9%; pays if acceptance gain >5%). Built-in alternative: `draft_lm_head_quantization: "nvfp4"` (full-vocab W4A16 copy, 0.35 GiB, MRV2).
- Published on this exact model: draft-vocab trim gave **+10-23% single-node** (MTP4+FP8-KV stack, gb10 wiki) — coverage cuts both ways; measure.
*Confidence: mechanism high (code read), magnitude medium (unmeasured on our traffic).*

### L3. Cheaper draft steps (low effort, lossless)
- `VLLM_DRAFTER_EXPERTS_FP8=1` — switch already in our fp8_hybrid patch; casts MTP's 512 bf16 experts (~5 GB resident) to FP8. Draft-only → outputs unchanged.
- `index_share_for_mtp_iteration: true` in --speculative-config — draft steps 1..k-1 skip QSA indexer top-k, reuse step-0 indices (implemented for this model; absent in checkpoint → default False). Saves (k-1) indexer runs/cycle; est 1-3 ms/draft at long ctx. Small late-position acceptance risk (that's what the flag trades).
- W4-quantize the MTP layer itself (checkpoint rebuild): 174→43 MB/draft, ~1.4 ms/cycle. Known loader traps (perm-slot/int2) — CPU quant probe first.
*Combined est: −2-5 ms/cycle.*

### L4. K sweep + dynamic-K (low effort)
Optimal K depends on draft-step cost D: with per-position acceptance 0.6/0.3/0.17, **k=3 optimal only if D≤3-4 ms; if D≥6 ms, k=2 or even k=1 wins** (+3-9%). Our D is unmeasured (~8-10 ms est) → **k=2 may already beat k=3 on real traffic**. k=5-6 only helps near-deterministic text (counting k=6 → 90-117). Hybrid verify cost grows with k (#35387: verify2/verify1 = 1.79×). Add `num_speculative_tokens_per_batch_size` schedule for concurrency (fork docs; MTP "may or may not work out of the box" — smoke-test). Adaptive verification (online estimator) is NOT usable on Qwen4Exp today (requires full cudagraphs + AttentionCGSupport.ALWAYS backends; QSA/GDN/PLE fail gates).

### L5. lm_head + dense GEMV audit (medium effort, profile first)
- Tuned split-K bf16 GEMV for lm_head (48-SM-aware launch table): 64%→85-90% of ruler → −0.2-2.1 ms/cycle. INT8 Triton GEMV already reaches 85-88% on GB10, proving bandwidth is reachable. Lossless (FP reassociation only).
- Audit which non-expert linears still fall back to bf16 cuBLAS at M≤8; route to Marlin W4A16 / W4A8-FP8 (SM12x-supported) / b12x dense. Check cuBLAS version: a 13.2.2.2 overlay made decode-shaped bf16 GEMMs ~28% slower than 13.0.
- **int8 target head** (restore from .int8head.bak): measured **+6.8% c1** on vLLM 0.27.1 elsewhere — but NOT lossless (changes logits). Only with a quality gate. (Our bf16 unpack was itself an approximation of the original int8 head, so "original quality" arguably means int8.)
*Prerequisite: nsys/torch-profiler C1 trace to rank precisely.*

### L6. Trained draft heads (research, medium-term)
- **EAGLE-3**: exists for the sibling Qwen3-Coder-Next (same 36 GDN+12 attn/512-expert class): 1.37× vs NO-spec, SWEBench 1.52×; 278 MB head. No Qwen4Exp head exists — train via SpecForge/ModelOpt on aux hidden states from the 12 attention layers (fork ships extract_hidden_states + eagle3 serving). If acceptance 2.2→3.0-3.5 at similar draft cost: +35-60%. Native MTP is multi-step-trained and strong — A/B mandatory.
- **DFlash** (parallel block drafting, k tokens in ONE forward): paper claims > native MTP; fork has dflash.py/LiLiCorr. BUT hybrid-GDN DFlash port collapsed acceptance to 0.13-0.15 vs MTP 0.667 on Qwen3.6 (#41190). Research spike only.
- **FLy** (fork fly.py, arxiv 2511.22972): training-free LOSSY verification, +4-12% at K=3 on sibling Qwen3.8-27B (fork-validated), quality retention 96.3-97.9%. Opt-in per deployment with quality eval; not for lossless contracts.

### Keep as-is (verified correct today)
block rejection + probabilistic draft (block provably ≥ standard, +5-8%, arxiv 2403.10444); Marlin W4A16 fused MoE + atomic-add; Triton fused GDN decode (flashinfer CuTe GDN is SM100-only; cuDNN frost declines hidden 2560); flashinfer autotune DISABLED (no decode win on sm_121, regression risk; trtllm-gen cubins SM100/103 only — NVIDIA confirmed no SM120/121 plans; TRT-LLM QSA path silently corrupts long-ctx on SM121).

---

## 4. Aggregate 400: ranked levers

**Why batch scaling looks flat today (77.6 @4 streams):** MTP verification routes B×(k+1) tokens through 512 experts → expert-union weight reads grow ~4× faster than batch (U(4)=39 experts @B1 vs U(137) @B4 with k=3). MTP gain dips to ~1.0-1.4× at B10-32, then **rises to 1.8-2.3× at B≥64** once the union saturates. Plus PLE page-cache oversubscription. This is structural, not a kernel bug — **do not judge MTP at mid-batch, do not disable it**.

Calibrated roofline (model reproduces measured 77.6@4 and 27-40@1; 220 GB/s, 8k ctx, acc 2.2):

| Config | B32 | B64 | B96 | B128 |
|---|---|---|---|---|
| MTP3, fp32 state, bf16 KV (today's dtypes) | 191 | 307 | 398 | 469 |
| MTP3, bf16 state, fp8 KV | 209 | 355 | **483** | 592 |
| MTP3, per-token GDN scan (trap) | 182 | 284 | 361 | — |
| No MTP | 154 | 198 | 237 | 274 |

Per-stream = aggregate/B: **400 @B96 ≈ 4.2 tok/s/stream**. ≥10 tok/s/stream ⇒ B≲16-32 ⇒ ~150-260 aggregate. State the tradeoff to users explicitly.

### A1. Fix hybrid prefix caching (the conv-group veto) — biggest multi-turn lever
complete() requires ALL mamba groups; the dilated PLE short-conv (supports_update_block_table=False) never caches boundary states → zero recovery units → every turn re-prefills full history (4.3 s TTFT, ~27× more prefill work than needed).
- **Path A (upstream precedent):** exclude the conv group from complete()'s all-groups requirement; reconstruct its state on resume by replaying the last (k−1)×dilation+1 tokens (k=4, d≤5 → ≤16 tokens — fits FlashInfer ReplaySSM ring; triton path uncapped). Keep conv inputs in a small per-request replay ring. Upstream already does exactly this pattern for sliding-window KV.
- **Path B:** paged conv-state pool with copy-based block-table updates (FlashInfer gdn_paged pattern); conv state is KB-scale/layer → copies cheap.
- **Path C:** host-side sidecar (pinned CPU memory keyed by prefix hash, async H2D restore, GDS eviction manages it).
- Also: `--enable-mamba-shared-prefix-checkpoint` + `--prefix-match-unit 64` for hits at the shared-prefix junction; port acceptance-aware boundary save so MTP3 + prefix hits coexist.
- Gain: TTFT 4.3→~0.2 s; illustrative chat mix (300 new + 400 out, 8k history): 6.38→1.34 GPU-s/turn ≈ **4.8× system capacity** combined with B32. Prerequisite for stable high batch (2×Spark case: seats 8→16 without headroom collapsed hits 73%→11%).
- Verify resumed-state logits == full re-prefill before trusting hits.

### A2. Batch + scheduler sizing (config)
- max_num_seqs 10→32 now (9.8 GiB KV+state @8k fits 21g), →64 next, →96-128 only after A3+A4.
- **max_num_batched_tokens 8192→2048-4096**: a full 8192 prefill chunk is a ~4.8 s step stalling ALL co-batched decode; 2048 caps the stall at ~1.2 s. After A1, turn prefills are ~300 tokens (~0.18 s) → interference mostly vanishes.
- KV math: 26.1 KB/token bf16 (24.6 attn + ~1.5 indexer), 13.8 fp8. 21 GiB = 864k tokens bf16 / 1.63M fp8. B96@8k fp8+bf16-state = 15.2 GiB ✓; B64@32k = 30.4 GiB ✗.
- **Do NOT raise kv-cache-memory-bytes to buy batch — it steals PLE page cache.** Shrink footprint (A3+A4), then consider LOWERING to ~14-16g and gpu-mem-util 0.9→0.85, returning 10-15 GiB to PLE.

### A3. bf16 GDN state + chunked MTP verification scan
- `--mamba-ssm-cache-dtype bfloat16` (+ stochastic rounding upstream combo for Nemotron hybrid): state tax 226.5→113.2 MB/token; 108→54 MiB/seq; ~0.46 ms/step; doubles mamba-slot capacity. fp32 accumulation inside kernels, cast at boundary (GDN-2 discipline). Gate on long-context evals (delta-rule rounding drift at 32k+).
- **MTP verify must advance GDN state with a CHUNKED scan** (state read/written once per 4-token chunk). Per-draft-token fused_recurrent multiplies state traffic ×4: B96 drops 483→361. Audit the fork's verify path.

### A4. FP8 KV cache
- `--kv-cache-dtype fp8`: capacity ×1.84 @32k; decode ITL slope 54-68% of bf16 at long ctx (break-even ~4-7k); ~neutral at short ctx on this model (measured SGLang A/B).
- **head_dim=256 caveat: ~1.6× TTFT regression** (two-level accumulation register pressure) — acceptable AFTER A1 removes most prefill; else keep bf16 for prefill-heavy mixes.
- Quality: 1-2 pts decode-heavy uncalibrated; calibrate scales (llm-compressor); ensure fork carries the FA3 accumulation fix (pre-fix NIAH-128k collapsed 91%→13%). QSA-indexer × fp8-KV on sm_121 unverified — probe. Never 4-bit KV (measured 44.0 vs 56.8-58.6 fp8 on this model).

### A5. PLE serving at batch
- Restore page-cache residency (A2 budget rebalance); confirm via /proc/vmstat pgmajfault + iostat during decode.
- Batch the gather: all B×(k+1) tokens' rows per step in one vectorized gather (io_uring depth≥64 / pinned staging + async copy): serial 78 ms → ~2.4 ms @50% miss @B96. Workers 32→64 (recipe uses 64).
- Prefetch: trigram keys are functions of known token ids — prefill keys known ahead, draft keys known before verification → WILLNEED/readahead overlapped with current forward. Hot-subset pinning (Zipf) / hugepages (4K-page fault amplification ~25× per 160B row).

### A6. Keep MTP3 at large batch; dynamic-K only if measured TPOT regresses
Acceptance is per-sequence (doesn't inherently collapse at batch>8). The mid-batch dip is the union tax and reverses at B≥64. MTP is what makes 400 reachable at B~96 instead of B~256.

---

## 5. Quick wins (config-level, one restart each, A/B on real prompts)

1. `VLLM_DRAFTER_EXPERTS_FP8=1` (FP8 MTP experts; switch exists)
2. `index_share_for_mtp_iteration: true` (spec-config override)
3. `--async-scheduling` (exists in fork; official Spark blog lever)
4. `max_num_batched_tokens` 8192→2048 (kills 4.8 s decode stalls)
5. `max_num_seqs` 10→32
6. `PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True`
7. PLE workers 32→64
8. `--per-request-spec-decode-metrics detailed` (measurement; derive D by regressing cycle vs k)
9. k=2 vs k=3 A/B; full-vocab int4 draft head A/B (coverage break-even +4.9%)
10. `--kv-cache-dtype fp8` + `--mamba-ssm-cache-dtype bfloat16` (quality-gated)

## 6. Do NOT do (verified dead ends on this hardware/model)
- W4→NVFP4 requant of experts (FP4 GEMM slower than Marlin at M≤256; quality risk; NVFP4 MoE on GB10 needs explicit flashinfer_cutlass and still loses: 65.0 vs 86.9 tok/s ladder).
- flashinfer autotune / trtllm-gen expectations (no SM121 cubins; autotune lottery regressions 31→22 tok/s measured).
- GDN decode kernel swaps (CuTe SM100-only; cuDNN frost geometry gate declines hidden 2560; Triton == flashinfer within 0.3 ms measured).
- Clock locking to 3003 MHz (2392 is the normal firmware power cap; single-digit % at best; decode is bandwidth-bound). Do sanity-check for the ~513 MHz stuck-state pathology.
- Raising KV budget to buy batch (steals PLE page cache).
- 4-bit KV; fp8 full-vocab draft head (+6 ms/cycle, net-negative).
- Adaptive verification on Qwen4Exp before full graphs exist (backend gates reject).

## 7. Measurement plan (before/after every change)
1. nsys or torch-profiler C1 trace → attribute the 3× roofline gap (eager dispatch vs GEMV vs PLE stalls). Prerequisite for ranking L1/L5 work.
2. Per-request spec metrics detailed → acceptance_histogram per workload class; derive draft cost D; K-sweep.
3. Offline vocab-coverage histogram of real traffic vs ids file (L2 go/no-go).
4. pgmajfault + iostat during batch decode (PLE miss rate).
5. Greedy equivalence + acceptance probes after ANY graph/state-dtype change (#53051/#49010 class bugs are silent).
6. Bench twice, keep second (first-batch-after-boot is slow: 76.6 vs 96-101 warm).

## 8. Staged roadmap
- **Phase 0 (measure):** profiler trace + per-request metrics + coverage histogram. ~1 session.
- **Phase 1 (config quick wins §5):** expect single 74→80-90 best-case, real 27-40→35-50; aggregate 77.6→120-180 @B8-16. ~1 restart window per A/B batch.
- **Phase 2 (engineering):** full cudagraphs w/ guards + graph-safe PLE (L1), conv-group prefix fix (A1), chunked MTP state scan (A3). Expect single 90-110 structured / 70-85 mixed; aggregate 250-350 @B32-64 with prefix hits. Multi-week.
- **Phase 3 (reach):** B96 + fp8 KV + bf16 state + PLE residency → 340-480 aggregate (4-5 tok/s/stream); trained EAGLE-3 head for acceptance margin; optional second Spark for 400-while-fast.

## 9. Key sources
- NVIDIA forum 385463 "Six weeks optimizing Qwen3.8-Flash-Next on one DGX Spark" + github.com/salient-data/qwen38-next-dgx-recipe (exact model, raw data)
- github.com/sovereignbrah/gb10-inference-wiki 05-decode-optimization (GB10 ruler 230-245 GB/s, Marlin 91-96%, lm_head 64%/86%, draft-vocab +10-23% this model, QSA sm121 corruption, autotune lottery)
- docs.sglang.io cookbook Qwen3.8-Flash-Next (this model: SM120 GDN triton==flashinfer ±0.3 ms; mamba slots 113/55 MB; TP2 253@96)
- vllm issues: #35387 (MTP 76% regression, cudagraph downgrade), #51008 (uniform FULL capture, 15.4 ms eager GDN), #53051/#49010 (FULL+hybrid corruption guards), #45258 (drafter-chain FULL), #49547 (FlashInfer+spec PIECEWISE downgrade), #55196 (hybrid fp8-KV page pinning), #44740 (unified-memory graph estimate)
- arxiv 2403.10444 (block verification), 2511.22972 (FLy), 2602.06036 (DFlash); vllm.ai/blog/2026-04-22-fp8-kvcache; vllm.ai/blog/2026-06-01-vllm-dgx-spark
- huggingface.co/blog/lujangusface/tw-eagle3-qwen3-coder-next (EAGLE3 sibling 1.37×)
- Fork source verified locally: speculative.py (index_share, head quant, adaptive gates), llm_base_proposer.py (skip_topk), mtp.py private head (−inf scatter), vllm_fp8_hybrid.py (drafter-experts switch), short_conv_attn.py (supports_update_block_table=False), hybrid_checkpoint/manager.py (complete() all-groups)
- Full child reports: spec-decode-throughput-levers.json, research/sm121-decode-levers-evidence.md + ledger, research_400toks_aggregate_levers.json, delegation summaries (Spark benchmarks)
