# DFlash2 per-batch-size k (dynamic speculative decoding) — P-14

Status: **PORTED, UNMEASURED** (2026-11-20). Config arm ships behind
`DYNAMIC_K=1` in `recipe/serve-flashstates-dflash.sh`; draft-side arm is
`recipe/patches/P-18_dflash_dynamic_k.py` (apply to the serve tree, rebuild,
then bench). Default launches are unchanged.

## The problem (measured, P-12)

DFlash2 block drafting at k=7/block-8: counting **114.0 tok/s solo**, code
99.9, but **conc4 71.3 agg tok/s**. Static k=3: counting 67.6 solo, **conc4
83.5**. With the P-13 context head baked (current best): solo counting
**120.6** (`dflash2_k7_ctxhead_2`), conc4 **65.2** (batched rows miss the
head's rows==7 gate; open-ended workload variance is ±10%). Block drafting
has no confidence early-stop — every step pays the full block depth in both
draft and verify, and batched low-acceptance traffic wastes most of it. The
fix is to keep k=7 for batch 1 and drop to k=3 when requests share the batch.

## What the fork already provides (snapshot evidence)

Fork snapshot: `/home/sandbox/research/fork-snapshot/` (paths below relative
to it; serve-tree paths are `vllm/v1/worker/gpu/...` for `gpu/...`).

1. **Config field** — `config/speculative.py:533`:
   `num_speculative_tokens_per_batch_size: list[tuple[int, int, int]] | None`.
   Each entry is `(range_start, range_end, num_speculative_tokens)` with an
   **inclusive** batch-size range. `uses_dynamic_speculative_decoding()`
   (line 2201) = field is not None. The dense lookup
   `vllm.v1.spec_decode.dynamic.utils.build_dynamic_sd_schedule_lookup`
   (not in snapshot; referenced by `config/vllm.py:2593` and
   `gpu/cudagraph_utils.py:44`) clamps k to `num_speculative_tokens` and
   carries forward through gaps and the tail; invalid schedules raise
   ValueError (the cudagraph tier builder then keeps the single-tier default).
2. **Scheduler -> runner** — the scheduler picks k per batch size into
   `scheduler_output.num_spec_tokens_to_schedule`; the V2 runner reads it
   (`gpu/model_runner.py:2209`), passes it to `propose` as
   `num_speculative_tokens` (line 2364), then **truncates drafts centrally,
   method-agnostically**: `draft_tokens[:, num_spec_tokens:] = -1`
   (2368-2369) and `set_draft_tokens(input_batch, draft_tokens[:,
   :num_spec_tokens])` (2381). So on V2, *verify width* follows the schedule
   even for dflash, with zero code changes.
3. **V1 vs V2** — `config/vllm.py:1156 _maybe_disable_dynamic_sd_for_v1`:
   on Model Runner V1, dynamic SD is disabled (warning + field=None) for
   methods `ngram, eagle, eagle3, mtp, draft_model, dflash` — "V2 truncates
   drafts centrally. V1 requires proposer support." dflash serves on V2
   (P-12 capture port uses MRV2's machinery; dflash is not in
   `_get_v2_model_runner_unsupported_features`, `config/vllm.py:3136`), so
   the schedule stays live. If an image ever runs V1
   (`VLLM_USE_V2_MODEL_RUNNER=0`), the schedule silently no-ops -> static k7.
4. **Cudagraph tiers already exist** — generic
   `gpu/cudagraph_utils.py:276-300 _init_candidates`: with dynamic SD and
   `decode_query_len > num_speculative_tokens` it reads the dense schedule
   and captures one uniform-decode tier per distinct k (query len k+1).
   `DFlashCudaGraphManager` inherits this (decode_query_len=8 > 7 -> tiers
   {4, 8} for our schedule). Target-side capture sizes are tiered too
   (`config/vllm.py:2580-2625`). Dispatch matches exact token count +
   `uniform_token_count` (`_is_compatible`, `gpu/cudagraph_utils.py`).
5. **Validators** — `_verify_draft_confidence_threshold`
   (`config/vllm.py:1093`) rejects combining `draft_confidence_threshold`
   with dynamic SD; irrelevant to dflash (block drafter, no confidence
   threshold configured). `_maybe_disable_dynamic_sd_for_data_parallel`
   (DP>1) — we run DP=1. `_maybe_override_dynamic_sd_cudagraph_mode`
   (FULL->PIECEWISE) is V1-only; dflash forces FULL_DECODE_ONLY or eager
   anyway (`dflash/speculator.py init_cudagraph_manager`).

## What was missing: the dflash draft path ignored k

`DFlashSpeculator.propose` (`gpu/spec_decode/dflash/speculator.py:435`)
accepts `num_speculative_tokens` but only handles `== 0` (skip drafts, keep
context K/V in sync). For any nonzero value it always runs the static block:
`num_query_per_req = 1 + num_speculative_steps` (8) feeds prepare inputs, DP
sync, CG dispatch (`uniform_token_count=8`), attention metadata, and
`_generate_draft`. `DFlash2Speculator._generate_draft` samples
`num_reqs * 7` candidates through `CandidateSampler` (Triton walk,
`num_steps` constexpr). Net effect of config-only dynamic SD: **verify
narrows, draft still pays block-8** — a partial win (the k=3 conc4 83.5
measurement had *both* sides at block-4).

The MTP reference (`gpu/spec_decode/target_dependent_ar/speculator.py`)
shows the intended pattern: `propose` defaults `num_speculative_tokens` to
the static depth and uses it at runtime; capture passes
`specialize_spec_tokens=...uses_dynamic_speculative_decoding()` (line 162).

## P-14: make the block width follow the scheduler's k

`recipe/patches/P-18_dflash_dynamic_k.py` (22 edits, 4 files, stdlib-only,
idempotent, `.bak-20261120-dynk` backups, `ast.parse` + `py_compile`):

- `dflash/speculator.py` — `propose` derives `k = clamp(num_speculative_tokens,
  0, K)` (None -> K) and runs everything at `nq = 1+k`: query tokens,
  `draft_max_seq_len`, `prepare_dflash_inputs(nq, k)` (runtime kernel scalars,
  not constexpr), DP sync, CG dispatch `uniform_token_count=nq` (picks the
  captured tier), eager attention metadata. `_generate_draft` recovers the
  tier's k from the uniform block width (`num_tokens // num_reqs - 1`;
  capture descs and eager dflash batches are exact multiples) and samples /
  views at k with per-k sample columns (`arange(k)` per request — the legacy
  K-strided `sample_col` would misindex request >= 1 at k<K).
- `dflash2/speculator.py` — the Triton candidate walk runs `num_steps=k`
  (one JIT variant per k) but stores tokens with a fixed **K row stride**
  (`tokens_stride`): `draft_tokens` is `[max_reqs, K]`, and a compacted
  `row*k+step` store would corrupt every request after the first. The
  realized-candidate cache stays **K-strided** (`cache_stride`) so
  per-(request, step) slots are stable when k changes between steps; slots
  >= k keep older proposals masked (intended semantics). `_score_candidates`
  reads anchors every `nq` tokens. `CandidateSampler.sample/_cache_draft_logits`
  take per-call `num_steps` (None -> static K).
- `dspark/speculator.py`, `xpress/speculator.py` — `_dynamic_k_supported =
  False`: they inherit the k-aware propose but keep their own non-k-aware
  sampling loops; they stay at static width under a schedule. LiLiCorr
  inherits the DFlash2 walk and is k-aware automatically.
- Guard: dynamic k + `enable_adaptive_verification` raises at init (the
  acceptance estimator reads K-strided candidate scores; the walk's score
  scratch is compacted per-k). Not configured in our mode.

**Gating:** everything activates only when
`uses_dynamic_speculative_decoding()` is true. Static launches: k=K,
`tokens_stride == num_steps`, `cache_stride == K` -> identical indexing
(verified by simulation, see below). The runner's central truncation still
applies on top (belt and suspenders).

**FULL-graph context step stays max-width (K+1 rows):** rows past the batch's
real target tokens are PAD-slot-filled by `_prepare_graph_replay`, so no
stale K/V is written (documented PAD semantics). Narrow tiers pay a little
extra combine/precompute on padding rows; correctness unaffected. Making
the context step tier-width is a follow-up optimization, not required.

**Lossless argument:** k changes only how many mask positions are drafted
and verified; rejection sampling is untouched. A k-step walk at width k sees
the same per-step inputs as a static-k launch of the same width (the static
k=3 arm already passed gates/needles in the P-12 sweep). Acceptance differs
from k=7 because the block forward's mask context differs — that is the
intended static-k3-vs-k7 trade, not a correctness change.

## Offline verification done (sandbox, no host)

- Port script applied to a scratch copy of the snapshot: `--check` OK,
  22 edits applied, `ast.parse` + `py_compile` pass, rerun skips (idempotent).
- 42 stdlib simulation checks PASS (`scratch/p14-verify/verify_p14.py`):
  walk store row/col landing at k=1/3/7, static k=K index equality, cache
  slot stability across k switches (7->3->7->3) + bounds, per-k sample
  columns, tier-k derivation for all batch sizes, dense-schedule semantics
  (inclusive ranges, clamp, gap/tail carry-forward), propose clamp/None
  handling, and AST-level presence of every edit.
- Launcher: `bash -n` OK; default spec JSON **byte-identical** to pre-P-14;
  `DYNAMIC_K=1` and `DYNAMIC_K_SCHEDULE` overrides produce valid JSON
  (json.loads + range checks).

Not done here (needs the host): rebuild, bake-check, launch, suite A/B.

## Arms and expectations

| Arm | What runs | Expected conc4 | Risk |
|---|---|---|---|
| static k7 (default) | block-8 draft + verify | 71.3 (measured) | none |
| A: `DYNAMIC_K=1`, no P-14 | block-8 draft, verify truncated to k3 on V2 | between 71.3 and 83.5 (verify waste removed, draft waste remains) | low; config-only |
| B: `DYNAMIC_K=1` + P-14 baked | block-(1+k) draft + verify | near static-k3's 83.5, solo k7 preserved | port unmeasured |

Batch-1 stays k7 in both arms -> solo counting preserved (114.0 without the
P-13 context head, 120.6 with it — see interaction below). The
batch-2/3 crossover is unmeasured; the default schedule `[[1,1,7],[2,10,3]]`
is the conservative reading of "k7 solo, k3 batched". Sweep with
`DYNAMIC_K_SCHEDULE` if batch-2 counting regresses.

## Interaction with P-13 (DFlash2 context head, KEPT)

P-13 gates the NVFP4 DraftVocab head on `rows == 1 or rows ==
num_speculative_tokens` (static 7) over the flattened `(num_reqs, k)` mask
rows of `compute_candidates`. Under P-14:

- batch 1, k7 -> rows 7 -> context head active: solo 120.6 preserved;
- batch >=2, k3 -> rows = num_reqs*3 != 7 -> shared bf16 head — exactly
  P-13's measured design (batches >=2 keep the shared head);
- rows are fixed per captured tier graph, so the head branch is baked
  consistently at capture and replay (no flip);
- a schedule that gives batch 1 k<7 would fall back to the shared head
  (correct, slower) — another reason to keep batch 1 at k7.

The two ports touch disjoint code (P-13: validator + dflash2 loader/head;
P-14: speculator propose/walk) and compose without conflict.

## Bench plan (on Spark, later session)

1. Apply P-14 to the serve tree; rebuild `Dockerfile.fs`; md5-verify the four
   edited files **inside the image** at the exact COPY destinations.
2. Launch arm B: `SPEC=1 DYNAMIC_K=1 bash serve-flashstates-dflash.sh CONFIRM=1`
   (stop swift-prod/nemotron first, per the script's guard). Poll
   `GET /v1/models` >= 600 s.
3. Gates: 17+25=42; needles @21.7k/100.9k; counting text exact.
4. `python3 suite.py dflash2_dynk_1` then `dflash2_dynk_2` (keep the second;
   first-batch-after-boot is slow). Compare vs `dflash2_k7_ctxhead_2`
   (count 120.6 / conc4 65.2, current baked config), `dflash2_k7_2`
   (114.0 / 71.3, no context head) and the static-k3 arm (conc4 83.5).
   Acceptance metrics: `spec_metrics.speculative_decoding.num_spec_tokens`
   should read 7 solo and 3 in the conc4 stories (per-request metrics).
5. Optional arm A (schedule only, image without P-14) to split the
   verify-side vs draft-side gain; optional batch-2 crossover sweep.
6. Keep only measured wins; update PROVENANCE P-14 with numbers; if conc4
   does not beat 71.3 by > noise (structured workloads repeat within ±2%),
   revert the launcher default (it is opt-in already) and record the verdict.

## Known limits / follow-ups

- k <= 7 stays enforced (block-8 checkpoint max; upstream k>=10+prefix crash
  vllm#42084). The schedule's k values are clamped to `num_speculative_tokens`.
- QSA ring width / attention block size stay sized for max K=7 (12->16 ring,
  block 1648) — narrower tiers use less, never more; scheduler LCM intact.
- DSpark/XPress under a schedule keep static width (opt-out). LiLiCorr is
  k-aware but untested here.
- Context-step max-width padding work on narrow tiers (optimization above).
- The dense-lookup implementation lives outside the snapshot
  (`vllm/v1/spec_decode/dynamic/utils.py`); semantics taken from its two
  in-snapshot call sites and their comments. An invalid schedule fails loud
  at config time (ValueError) or falls back to single-tier capture.
