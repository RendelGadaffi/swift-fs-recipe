# Verified gate & PLE-staging evidence (subagent re-verification, 2026-11-20)

All paths relative to /home/sandbox/research/fork-snapshot/ unless noted.
Re-verified against source this session; supersedes nothing in
/home/sandbox/dev/swift-fs-recipe/research/upstream-guard-specs.md (997 lines) —
confirms it and adds exact line anchors + two new findings.

## 1. The two PIECEWISE-forcing gates (context's "~1430-1465 / ~1960-2020")

### config/compilation.py — resolve_cudagraph_mode_and_sizes (1572-line file)
- :1395-1419 mixed FULL + min_cg_support != ALWAYS → FULL_AND_PIECEWISE
  (if splitting_ops_contain_attention) else FULL_DECODE_ONLY; NEVER → raise.
- :1422-1447 decode FULL + support NEVER → PIECEWISE (if attention piecewise)
  else NONE.
- :1449-1468 **spec-decode gate**: decode FULL + uniform_decode_query_len > 1
  + min_cg_support.value < AttentionCGSupport.UNIFORM_BATCH.value (:1452-1453)
  → PIECEWISE (:1460-1462, splitting ops contain attention) else NONE.
  THIS is the gate that decides our k=7 (query_len 8) uniform decode fate.
- :1469-1480 requires_piecewise_compilation + not piecewise_capture_available
  → without_piecewise() fallback.
- :1483-1494 post-downgrade FULL + NEVER → raise.
- :1503-1509 MRV1-only size adjustment (MRV2 exempt, per #45953 comment).
- :1517-1530 Mamba FULL-decode block-count check (max_num_seqs ≤ num_blocks).

### config/vllm.py (3777-line file) — the real gates are NOT at 1960-2020
- :100-109 DEFAULT_BREAKABLE_CUDAGRAPH_ARCHITECTURES includes
  "Qwen4ExpForConditionalGeneration" (our arch) and "Qwen4ExpMTP".
- :113-130 default_breakable_cudagraph_architectures(); ROCm carve-out comment
  documents FULL_AND_PIECEWISE capture-death for UNIFORM_BATCH-only backends.
- :842-860 _maybe_enable_breakable_cudagraph: auto-sets
  VLLM_USE_BREAKABLE_CUDAGRAPH=1 for default archs unless env already set.
- :1137-1154 _maybe_override_dynamic_sd_cudagraph_mode → PIECEWISE for dynamic
  SD on MRV1 ONLY (we run MRV2 — not our gate).
- :1197-1218 _normalize_piecewise_cudagraph_mode: piecewise-requiring mode +
  compilation != VLLM_COMPILE + not breakable → without_piecewise().
- :1848-1849 enforce_eager → mode NONE + cudagraph NONE.
- :1875 breakable_cudagraph_enabled = self._maybe_enable_breakable_cudagraph()
- :2015-2017 _normalize_piecewise_cudagraph_mode(breakable_cudagraph_enabled=...)
  (the context's "~1960-2020" region is HiSparse/kv-transfer checks; the
  cudagraph-relevant call is at :2015).
- Launcher override: serve-flashstates-dflash.sh sets
  -e VLLM_USE_BREAKABLE_CUDAGRAPH=0 with comment: breakable auto-mode forces
  compilation NONE + whole-forward capture; PLE mmap CPU copies must stay
  outside graphs via splitting_ops. Also -cc.cudagraph_mode=PIECEWISE and the
  12-entry splitting_ops list incl. vllm::ple_mmap_lookup.

## 2. PLE fixed-address staging crux — precisely located

vllm_ple_mmap.py (739 lines):
- :238-247 PrefetchingMmapTable (VLLM_PLE_MMAP_PREFETCH=1, EXPERIMENTAL, off
  in production launcher). Docstring: dummy/capture runs bypass the hook and
  fall back to sync gather.
- :249 _SLOT = 1<<17 = 131072 rows (8192-token chunk × 16 heads).
- :257-260 rows_t/ids_t: FIXED pinned allocations at init, 2×_SLOT (addresses
  stable for process lifetime — good; the trap is WHICH slot is read).
- :272-293 prefetch(): slot = self._slot; **:279 self._slot ^= 1**; pinned ids
  copy + CUDA event; job queue to worker.
- :295-308 _worker: ev.synchronize() then inner._gather into
  rows_np[base:base+n] (CPU preadv gather, outside graph).
- :310-320 consume(): returns rows_t[job.base:job.base+n].to(device,
  non_blocking=True) — **the H2D source address alternates between two slot
  bases. Captured once → replay forever reads the capture-time slot = silent
  wrong rows.** Miss → None → sync fallback.
- :384-394 _pinned_buf: persistent grow-only pinned staging (sync path).
- :396-430 sync forward: ids.detach().to("cpu", non_blocking=False) (blocking
  D2H) + np.unique dedup + table.gather + pinned copy + async H2D + inverse
  gather. Data-dependent shapes (U unique rows) — uncapturable as-is.
- :550-575 _lookup_impl (the vllm::ple_mmap_lookup custom op): consume() if
  available else layer._ple_mmap_orig_forward_impl sync path; output.copy_.
  Runs EAGER between PIECEWISE graph segments on EVERY replay.
- :710 prefetch enabled only if VLLM_PLE_MMAP_PREFETCH=1.

Fix spec (upstream-guard-specs.md Phase 1 P1-P5, confirmed against code):
consume-only inside FULL (miss=raise), single fixed-address pinned graph_rows
staged OUTSIDE the graph at prepare_inputs, double-buffering stays upstream,
no np.unique in captured path (gather all n rows in token order — prefetch
path already does), dummy zero rows pre-staged for capture, padded-token
shape contract (prefetch on num_tokens_after_padding × 16 heads), no
.item()/host-waits/pageable copies in captured region.

## 3. New findings this session (beyond existing docs)

a) ple_layer.py:366-383 — the two .item() calls in forward_impl (:374, :379)
   are INSIDE `if is_offload_process():` (CPU-offload subprocess, never
   captured). The GPU path uses static max-width padded_buffer (:381-383) —
   capture-safe by design. :673 "Profiling / CUDA graph capture only; conv
   state is not updated"; :690 FULL-graph padded rows use NULL_BLOCK_ID remap;
   :898 comment: path kept safe for full capture/replay. PLE short-conv is
   further along than assumed — audit, not rewrite.
b) MRV2 #53051-class guard confirmed in base: model_runner.py:1399-1411
   decode_graph_eligible = not has_prefill (1-token-extension exception via
   prefill_runs_as_decode_np), threaded to dispatch at :1424-1428 and dummy
   path :1348; consumed by speculators (target_dependent_ar/speculator.py:258,
   multi_module_mtp/speculator.py:202). Missing piece per guard-specs: the
   #55123-style replay-side assert before run_fullgraph (cudagraph_utils.py
   :573-586 currently asserts only mode+membership, not batch classification).
c) QSA declares UNIFORM_BATCH: common/qsa_cache.py:621, nvidia/qsa.py:63,
   amd/qsa.py:63. GDN/PLE-conv/FlashInfer backend declarations live outside
   the snapshot (vllm/v1/attention/backends/*); guard-specs Phase 4 asserts
   all four ≥ UNIFORM_BATCH — re-verify on the live tree before the flip.
d) breakable_cudagraph.py (vllm.compilation.breakable_cudagraph, imported at
   gpu/model_runner.py:33 and gpu/cudagraph_utils.py:16) is NOT in the
   snapshot — the fork's whole-forward capture wrapper cannot be audited
   locally. Breakable route stays rejected for production anyway (launcher
   comment + PLE CPU copies).
e) run_fullgraph (cudagraph_utils.py:573-586) already syncs the offloader
   (get_offloader().sync_prev_onload()) before replay — eager→FULL transition
   copy hazard handled.
f) DFlash2 cycle math: with τ≈7.94 tokens/cycle (measured 114.0 tok/s),
   150 tok/s needs cycle ≤ 52.9 ms — only −16.7 ms (−24%) vs current ~69.6 ms.
   The roadmap's "150 needs cycle ≤25 ms" applies to MTP-class τ=3.75, NOT to
   DFlash2. FULL_AND_PIECEWISE removing eager-break Python (est. 17–25 ms:
   GDN orch ~11.5 ms + QSA×12 + PLE-conv×12 + attn×12 breaks) lands 150–178.
g) MTP number discrepancy: context says 93.9 tok/s @ ~84 ms cycle, but
   τ=4.09 (+1 bonus = 5.09 tokens/cycle) implies 54.2 ms — matches roadmap's
   ~53 ms. The 84 ms figure is unverified/likely a different metric; resolve
   with nsys before quoting. DFlash2 114.0 × 69.6 ms = 7.94 ✓ self-consistent.
