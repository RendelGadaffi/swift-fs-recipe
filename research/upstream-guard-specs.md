# Upstream Guard & Feature Specs — FlashStates fork (vLLM v0.33.0 base, MRV2)

Target: Qwen4Exp (`qwen4_exp` → `Qwen4ExpConfig`, model code in `models/qwen3_8_flash_next/`),
36 GDN + 12 full-attn QSA layers, PLE trigram lookup via NVMe mmap overlay, native MTP k=3
(`decode_query_len = 1 + k = 4`). Today: `PIECEWISE` + `VLLM_USE_BREAKABLE_CUDAGRAPH=0`,
cycle 53 ms vs 23 ms roofline. Goal: `FULL_AND_PIECEWISE` uniform-decode FULL graphs,
lossless, guards FIRST, every change gated by greedy-equivalence + acceptance.

Fork tree audited for this spec: `/home/sandbox/flashstates-research/merge/vllm/`
(line numbers below refer to that tree). Launch reference:
`/home/sandbox/flashstates-research/serve-flashstates.sh`.
PLE overlay: `/home/sandbox/scratch/vllm_ple_mmap.py` (1002 lines; root-overlay module,
installed by appending `_ple_mmap_apply(Qwen3_8FlashNextNGramEmbedding)` to
`models/qwen3_8_flash_next/nvidia/ple_layer.py` — already present at lines 1248–1249).

Source inventory caveat: `pr49010.diff`, `pr51008.diff`, `pr53051.diff`, `pr49918.diff`
in `upstream-diffs/` are **HTML issue pages, not diffs** (the numbers are issues; the
PR JSONs are 404). Real fix hunks come from `pr46324.diff`, `pr47123.diff`,
`pr53059.diff`, `pr55123.diff`, `pr53543.diff`, plus the MRV2 fix **commit message
2a01671f** ("[Bugfix][V2] Require all requests to be decoding for uniform-decode
dispatch", embedded in the #49918 HTML page). Issue bodies/comments were read from
the `.md` files and re-extracted from the HTML where no `.md` existed (#49918).

---

## 0. Fork baseline audit — what is ALREADY in the base vs what is missing

Verified by reading the fork tree (not assumed):

| Upstream fix | Fork status | Evidence (file:line) |
|---|---|---|
| MRV2 dispatch guard (`has_prefill` gate in `get_uniform_decode_token_count`) | **PRESENT** | `v1/worker/utils.py:613–628`; `v1/worker/gpu/model_runner.py:1135–1184` (`gather_batch_req_state`: `is_prefilling_np = num_computed_prefill_tokens_np < prefill_len_np`, `has_prefill=bool(is_prefilling_np.any())`); dummy runs pass `has_prefill=False` (1147–1149) |
| Second MRV2 call site (drafter prefill graph) guarded | **PRESENT** | `v1/worker/gpu/spec_decode/autoregressive/speculator.py:274–280` passes `input_batch.has_prefill` |
| #55123 replay-side assert (no prefill in FULL replay) | **MISSING** | FULL replay path `gpu/model_runner.py:1728–1734` (`run_fullgraph`) has no all-decoding check |
| GDN builder defense-in-depth (prefill build never leaves reusable stale persistent buffers) | **MISSING** | `gdn_attn.py:631–697` refresh gated on `num_prefills == 0`; prefill builds simply don't touch buffers |
| #46324 capture-size alignment for spec decode | **STRUCTURAL in MRV2** | `gpu/cudagraph_utils.py:237–262`: `rounded_num_tokens = round_up(num_tokens, decode_query_len)`; `config/compilation.py:1477–1492` skips the MRV1 adjustment for v2 (PR #45953) |
| #49010 masked-XQA spec-as-decode route (sm12x) | **PRESENT** | `flashinfer.py:851–863` (`use_dedicated_xqa`, `supports_spec_as_decode`, `_init_reorder_batch_threshold`), `737–738` + `1093–1117` (persistent `_decode_mask_cache`), `2391–2414` (`flashinfer_xqa_batch_decode_with_kv_cache` with `q_len_per_req` + `mask` + `q_cu_seq_lens`) |
| #49010 scalar-baking mitigation (capture with worst-case `max_seq_len`) | **PRESENT** | `model_states/default.py:151–155` and `model_states/mamba_hybrid.py:264–267`: `if for_capture: max_seq_len = self.max_model_len` ("Capture with worst-case max_seq_len so the graph is valid at any replay") |
| #53543 NVFP4 XQA query-dtype ordering fix | **NOT APPLIED (order is pre-fix)**, irrelevant while KV=bf16/auto | `flashinfer.py:814–819` computes `q_data_type_*` BEFORE decode-kernel selection; no `cache_dtype.startswith("nvfp4") and ... use_xqa` branch in `get_q_data_type` |
| #49010 isolated-stream XQA workspace fix (opt-in) | **MISSING** | no isolated/side-stream code in `flashinfer.py` (grep clean) |
| GDN / PLE-short-conv / QSA `AttentionCGSupport.UNIFORM_BATCH` | **PRESENT** | `gdn_attn.py:210`, `short_conv_attn.py:108`, `models/qwen3_8_flash_next/nvidia/qsa.py:60–62` |
| FlashInfer sm12x `UNIFORM_BATCH` | **PRESENT (conditional)** | `flashinfer.py:977–1025`: UNIFORM_BATCH iff `can_use_trtllm_attention` for the specs and not DCP; else UNIFORM_SINGLE_TOKEN_DECODE |
| PLE capture-safe staging | **PARTIAL — sync fallback is the capture blocker** | overlay `PrefetchingMmapTable` (438–535) + `_lookup_impl` (813–838): consume-hit path is capture-compatible; miss/dummy/capture path falls back to sync gather (CPU + pageable D2H + `ev.synchronize()`), which cannot live inside a capture |
| Warmup anti-aliasing padding (`decode_query_len + 1`) | **PRESENT** | `gpu/warmup.py:227–231` (redundant with the dispatch guard, harmless — keep) |

Consequence: the fork is **not** exposed to the classic #53051 dispatch bug on the MRV2
path (both call sites are guarded), but it has **no loud failure** if a future change
re-introduces the aliasing, and the PLE sync path makes FULL capture impossible today.
The enablement work is therefore: guards → PLE staging → capture-safety audit → flip.

---

## 1. Issue #53051 — prefill misdispatched into spec-decode FULL graph (GDN state loss)

Related: #49918 (independent root-cause, same bug), #47123 (V1 fix via
`force_uniform_decode`), #53059 (V1 fix at the classification source), #55123
(replay-side assert), MRV2 commit `2a01671f` (the fix our fork's base already carries).

### 1.1 Exact bug mechanism

1. `GPUModelRunner._is_uniform_decode` (V1) is a **pure shape check**:
   `max_num_scheduled_tokens == uniform_decode_query_len and num_tokens ==
   max_num_scheduled_tokens * num_reqs`. With MTP k, `uniform_decode_query_len = 1+k`.
   A prefill of exactly `1+k` tokens per request (any fresh prompt that tokenizes to
   `1+k`, N equal-length such prompts batched, or — per marolinik's comment — the
   **last chunk of a chunked prefill in mamba `align` mode** when a block boundary sits
   exactly `1+k` tokens before prompt end) aliases the uniform-decode shape.
2. The batch dispatches `uniform_decode=True` → FULL spec-verify graph replay.
3. The GDN metadata builder still classifies the step as prefill (`num_prefills > 0`;
   in MRV2, `MambaHybridModelState.prepare_attn` passes `is_prefilling` and a −1 draft
   count for the chunk). **Both persistent-buffer refresh blocks are gated on
   `num_prefills == 0`**, so neither runs.
4. The replayed graph reads capture-time indices: `spec_state_indices_tensor` full of
   `0 == NULL_BLOCK_ID` (from `build_for_cudagraph_capture` dummy block tables) — or
   stale indices from the last uniform decode batch.
5. FLA kernels (`fused_recurrent`, `fused_sigmoid_gating_delta_rule_update`) and
   `causal_conv1d_update` have null-block guards (`state_idx <= 0`) that **silently skip
   the state read AND store**. The prompt's conv/SSM state is never created; every later
   step computes from zero state → deterministic garbage from token 1, drafter state
   equally poisoned → acceptance collapse.
6. The gate is **per batch, not per request**: genuine decodes sharing a batch with a
   colliding chunk lose their refresh too (all rows of `spec_state_indices_tensor` stay
   stale). Dense models survive the same misdispatch (spec-verify attention over a fresh
   sequence ≡ prefill attention); only recurrent-state models lose state.

Fork anchor — the exact gated refresh blocks (`v1/attention/backends/gdn_attn.py:631–643`
and `678–689`, verbatim):

```python
        if (
            self.use_full_cuda_graph
            and num_prefills == 0
            and num_decodes == 0
            and num_spec_decodes <= self.decode_cudagraph_max_bs
            and num_spec_decode_tokens <= self.decode_cudagraph_max_bs
        ):
            assert spec_sequence_masks is not None
            self.spec_state_indices_tensor[:num_spec_decodes].copy_(
                spec_state_indices_tensor, non_blocking=True
            )
            spec_state_indices_tensor = self.spec_state_indices_tensor[:batch_size]
            spec_state_indices_tensor[num_spec_decodes:].fill_(NULL_BLOCK_ID)
```

```python
        if (
            self.use_full_cuda_graph
            and num_prefills == 0
            and num_spec_decodes == 0
            and num_decodes <= self.decode_cudagraph_max_bs
        ):
            self.non_spec_state_indices_tensor[:num_decodes].copy_(
                non_spec_state_indices_tensor, non_blocking=True
            )
            non_spec_state_indices_tensor = self.non_spec_state_indices_tensor[
                :batch_size
            ]
            non_spec_state_indices_tensor[num_decodes:].fill_(NULL_BLOCK_ID)
```

(`PLE short_conv` has the same pattern: `short_conv_attn.py:181–203, 452–459`, gated on
`metadata.num_prefills == 0`. Same invariant, same exposure.)

### 1.2 Exact guard/fix hunks (verbatim)

**(a) #53059 — V1 dispatch-side fix** (`pr53059.diff`, `vllm/v1/worker/gpu_model_runner.py`;
`@staticmethod` removed, `self` added):

```python
    def _is_uniform_decode(
        self,
        max_num_scheduled_tokens: int,
        uniform_decode_query_len: int,
        num_tokens: int,
        num_reqs: int,
        force_uniform_decode: bool | None = None,
    ) -> bool:
        """
        Checks if it's a decode batch with same amount scheduled tokens
        across all requests.
        """
        if force_uniform_decode is not None:
            return force_uniform_decode
        if not (
            max_num_scheduled_tokens == uniform_decode_query_len
            and num_tokens == max_num_scheduled_tokens * num_reqs
        ):
            return False
        # The shape check alone can misclassify prefills: with spec decode
        # (uniform_decode_query_len = 1 + num_spec_tokens), any batch of
        # prompts scheduled with exactly uniform_decode_query_len tokens per
        # request aliases the uniform-decode shape. Dispatching such a
        # prefill into a cudagraph captured for uniform decode replays stale
        # capture-time metadata for backends with persistent buffers (e.g.
        # GDN), silently skipping prefill state writes and corrupting output
        # (https://github.com/vllm-project/vllm/issues/53051). A batch is
        # only uniform decode if every request is already past its prompt.
        input_batch = self.input_batch
        return bool(
            (
                input_batch.num_computed_tokens_cpu[:num_reqs]
                >= input_batch.num_prompt_tokens[:num_reqs]
            ).all()
        )
```

**(b) #55123 — V1 replay-side defense-in-depth** (`pr55123.diff`, same file):

```python
    def _is_all_decoding(self, num_reqs: int) -> bool:
        """Whether every scheduled request has finished its prompt.

        A request is decoding once ``num_computed_tokens >= num_prompt_tokens``
        (it has computed all prompt tokens). This is the same predicate the
        dispatch side uses to keep shape-aliased prefills out of uniform-decode
        batches (vllm-project/vllm#53051); it is factored out so the replay-side
        guard in ``execute_model`` can reuse it for the FULL cudagraph check.
        """
        input_batch = self.input_batch
        return bool(
            (
                input_batch.num_computed_tokens_cpu[:num_reqs]
                >= input_batch.num_prompt_tokens[:num_reqs]
            ).all()
        )
```

and in `execute_model`, right after `pad_attn = cudagraph_mode == CUDAGraphMode.FULL`:

```python
            if pad_attn:
                # Defense in depth for vllm-project/vllm#53051: a FULL decode
                # cudagraph replay must never contain a prefill. Backends with
                # persistent capture-time buffers (e.g. GDN) only refresh them
                # in their num_prefills == 0 metadata branch, so a prefill that
                # reaches a FULL replay would reuse stale indices and the
                # null-block guards would silently drop the state writes. The
                # dispatch-side fix rejects shape-aliased prefills; assert it
                # still holds here so any regression fails loudly instead of
                # corrupting output. This path is real forwards only (capture
                # and warmup run through _dummy_run), so legitimate PIECEWISE
                # prefill batches never reach this check.
                assert self._is_all_decoding(num_reqs), (
                    "A FULL cudagraph replay was dispatched for a batch that "
                    "still contains prefill(s) "
                    "(vllm-project/vllm#53051). This would silently reuse "
                    "stale capture-time GDN state indices and drop prefill "
                    "state writes. See the dispatch-side fix in "
                    "_is_uniform_decode."
                )
```

**(c) #47123 — V1 alternative via `force_uniform_decode`** (`pr47123.diff`):

```python
    @staticmethod
    def _compute_force_uniform_decode(
        scheduler_output: "SchedulerOutput",
        is_hybrid: bool,
    ) -> bool | None:
        """
        Compute `force_uniform_decode` for the current iteration.

        For hybrid models, a batch that still contains any context (prefill)
        request must not be classified as a uniform decode batch, otherwise the
        prefill tokens would be misclassified as decode tokens. Non-hybrid models
        defer to the default heuristic.
        """
        if not is_hybrid:
            return None
        iteration_details = compute_iteration_details(scheduler_output)
        if iteration_details.num_ctx_requests > 0:
            return False
        return None
```

wired in `execute_model`:

```python
            force_uniform_decode = self._compute_force_uniform_decode(
                scheduler_output, self.model_config.is_hybrid
            )
```

passed as `force_uniform_decode=force_uniform_decode` into
`_determine_batch_execution_and_padding`. Semantics of `num_ctx_requests` (from the
PR's unit tests): new requests are context requests; cached requests with
`num_output_tokens == 0` (chunked prefill) are context requests; a mixed
prefill+decode batch still forces False; decode-only batches defer to the heuristic
(None).

**(d) MRV2 fix (commit `2a01671f`, the one our fork base carries)** — single source of
truth in `vllm/v1/worker/utils.py` (fork verbatim, `utils.py:613–628`):

```python
def is_uniform_query_len(num_reqs: int, num_tokens: int, max_query_len: int) -> bool:
    """Whether every request in the batch has the same query length.

    Shape test only; use ``get_uniform_decode_token_count`` to classify a
    scheduled batch, since a prompt chunk can have a decode batch's shape.
    """
    return num_reqs > 0 and num_tokens == max_query_len * num_reqs


def get_uniform_decode_token_count(
    num_reqs: int, num_tokens: int, max_query_len: int, has_prefill: bool
) -> int | None:
    """Per-request token count of a uniform decode batch, or None."""
    if not has_prefill and is_uniform_query_len(num_reqs, num_tokens, max_query_len):
        return max_query_len
    return None
```

Commit-message design rules (verbatim intent, paraphrased where quoted): both v2 call
sites use it — the target model in `execute_model` and the draft prefill graph in
`AutoRegressiveSpeculator.propose`; **capture paths keep the shape-only test** (dummy
batches are uniform by construction; `InputBatch.make_dummy` marks every dummy request
as not prefilling — fork: `gpu/input_batch.py:221 has_prefill=False`); the v1 site was
deliberately left to #47123/#53059; `warmup.py`'s `decode_query_len + 1` prompt padding
is a now-redundant but harmless workaround. Added cost: per-step `np.fromiter` over
scheduled req ids + gather of two int32 numpy views, **no CPU–GPU sync**. Regression
tests named in the commit: `test_prompt_chunks_shaped_like_spec_decode_miss_the_full_graph`,
`test_prompt_chunk_of_decode_query_len_is_not_uniform_decode`.

**(e) #49918's independently validated minimal guard** (v0.25.1 fork, in
`_determine_batch_execution_and_padding`, when `force_uniform_decode is None`):

```python
if uniform_decode:
    uniform_decode = bool(
        (input_batch.num_computed_tokens_cpu[:num_reqs]
         >= input_batch.num_prompt_tokens[:num_reqs]).all()
    )
```

### 1.3 Invariant protected

> **A FULL decode-graph replay may only ever see a batch in which every request is
> past its prompt (`num_computed_tokens >= num_prompt_tokens`), with uniform per-request
> query length. Equivalently: any batch with `num_prefills > 0` must never reach a
> backend's persistent-buffer FULL-replay path, because those buffers are refreshed
> only in `num_prefills == 0` builds.**

Corollaries: (i) shape-only classification is never sufficient for dispatch;
(ii) capture/dummy paths are exempt by construction, not by the predicate;
(iii) the guard must exist at BOTH the dispatch site and the replay site — the
classification rule "existed twice and drifted" upstream (V1 vs MRV2), which is why
fixing one runner left the other broken.

### 1.4 Porting checklist (fork files)

1. `v1/worker/gpu/model_runner.py` — **verify, don't re-port**: `gather_batch_req_state`
   (1135–1184) already computes `has_prefill` from `num_computed_prefill_tokens <
   prefill_len` and feeds `get_uniform_decode_token_count`. Confirm no other dispatch
   path computes uniformity from shape alone (grep `is_uniform_query_len` callers —
   it must only be used inside the guarded helper or for capture).
2. `v1/worker/gpu/spec_decode/autoregressive/speculator.py:274–280` — verify the drafter
   prefill-graph dispatch passes `input_batch.has_prefill` (it does). Check the MTP
   speculator (`gpu/spec_decode/mtp/speculator.py`) for any separate uniform dispatch.
3. **PORT #55123-equivalent replay assert** into `gpu/model_runner.py` at the FULL
   replay branch (~1728, before `self.cudagraph_manager.run_fullgraph(batch_desc)`).
   MRV2 already carries the predicate on `InputBatch` (`has_prefill`,
   `is_prefilling_np`), so the guard is:

   ```python
   if batch_desc.cg_mode == CUDAGraphMode.FULL and not dummy_run:
       assert not input_batch.has_prefill, (
           "FULL cudagraph replay dispatched for a batch containing prefill(s) "
           "(vllm#53051 class). Persistent-buffer backends (GDN, PLE short-conv) "
           "would silently reuse stale capture-time state indices."
       )
   ```

   Real forwards only — capture/warmup go through `_dummy_run` (which passes
   `has_prefill=False` by construction), so legitimate capture is unaffected.
4. **Builder-side defense-in-depth** (allenzz-dev addendum on #53051): in
   `gdn_attn.py build()` and `short_conv_attn.py build()`, when a build sees
   `num_prefills > 0` while `use_full_cuda_graph` is set, **invalidate** the persistent
   buffers (`spec_state_indices_tensor.fill_(NULL_BLOCK_ID)`, same for non-spec /
   short-conv state indices). This converts "stale indices from an old decode batch
   get reused" into "null indices → kernels skip writes" — still wrong output if the
   runner assert is ever bypassed, but deterministic and probe-detectable (zero-state
   checksum) instead of cross-request state bleed. The runner assert (step 3) is the
   loud failure; this is the backstop. Do NOT make prefill builds refresh the buffers
   with prefill indices — the captured spec kernels expect spec-layout indices.
5. `config/compilation.py` — no change needed for this guard; keep the
   `UNIFORM_BATCH` gate at 1445–1464 intact (it is what downgrades to PIECEWISE when a
   backend can't do spec FULL).
6. Unit tests: port #53059's `test_is_uniform_decode_rejects_shape_aliased_prefill`
   cases onto `get_uniform_decode_token_count` (aliased prefill `[0]/[3]` at q=3 →
   None; past-prompt `[5]/[3]` → 3; chunked tail `[5]/[8]` → None; mixed `[5,0]/[3,3]`
   → None; 1-token prompt at k=0 → None; dummy `has_prefill=False` → shape-only) and
   #55123's `test_is_all_decoding` boundary cases (`computed == prompt` counts as
   decoding).

### 1.5 Verification probes (detect the bug)

- **Trap prompt (primary)**: with k=3, send a prompt that tokenizes to **exactly 4
  tokens** (`1+k`; verify with `/tokenize`), temp 0, `max_tokens=24`. Bug: deterministic
  garbage from token 1, byte-identical across reboots. Fixed/PIECEWISE/eager: coherent.
  Controls at 3 and 5 tokens must be clean in both arms. (Upstream k=2 evidence:
  `中国的首都是` = 3 tokens.)
- **Acceptance collapse**: mixed-probe draft acceptance **12% (bug) vs 79%
  (fixed/piecewise/eager)** — the headline number from #53051. Acceptance is a cheap
  proxy: the target verifies drafts against corrupted attention/state.
- **State-pool checksums** (the root-cause probe): instrument `execute_model` with
  `torch.cuda.synchronize` + per-block checksums of the GDN conv/SSM pools after the
  prefill step. Healthy PIECEWISE: target blocks `{1,4,7}` (the request's block-table
  rows) + draft `{10}` written. Bug: **only `{10}`** (draft runs piecewise); target
  blocks all-zero. Weight checksums identical across boots; pools all-zero before the
  first real step in both arms.
- **Chunk-tail variant (align mode)** (marolinik): mamba cache mode `align`, prompt
  whose last chunk is exactly `1+k` tokens (e.g. 1604-token prompt, block 800, mnbt 24 →
  final chunk [1600,1604) = 4 tokens at k=3). `max_tokens=1, temperature=0, logprobs=20`
  after `/reset_prefix_cache`; reference = same prompt batched with a 7-token-longer
  prompt so no step aliases. Bug: top-20 logit gap **13.5** and different argmax;
  fixed: gap < 2, same argmax. This variant has an initial state, so it corrupts
  visibly even when the short-prompt variant doesn't reproduce on a given build.
- **Batch-aliasing variant**: N concurrent fresh prompts of exactly `1+k` tokens each
  (e.g. 2×4 at k=3) — all garble identically; also verifies the per-batch gate (add one
  genuine decode to the batch and check its state refresh isn't lost).
- **Dispatch log probe**: log `reqs/toks/uniform_token_count/cg_mode` per step. Bug
  signature: `reqs=1 toks=4 uniform_token_count=4 -> FULL` on a **prefill** step.
  Fixed: that step dispatches PIECEWISE; genuine verify steps still replay FULL
  (`uniform_token_count=4`), drafter steps `uniform_token_count=1`.
- **Greedy-equivalence gate**: byte-exact vs PIECEWISE golden on ≥8-token prompts
  (3–4-token prompts hit near-tie nondeterminism, upstream #54521 — for those use the
  logit-gap < 2 / same-argmax criterion instead of byte equality).
- Note (dentity007, GB10): on some builds the failure is **engine-state-dependent**
  (warm engine garbles, freshly-idle engine clean, same config). Always run the trap
  probe on a production-warm engine, not only after a fresh boot.

---

## 2. Issue #49010 — FULL+MTP corruption on sm120 XQA (hybrid GDN, fp8/nvfp4 KV)

Related: #46324 (PIECEWISE+spec capture-size crash, prerequisite workaround),
#53543 (current-main masked-XQA NVFP4 enablement + dtype fix), #49757 (**harmful
backport warning**).

### 2.1 Exact bug mechanism (final attribution — the diagnosis evolved twice)

- Round 1 (issue body): XQA decode + FULL capture corrupts attention (needle 0/4,
  acceptance 5–71%); suspects: shape/scalar baking (`max_seq_len` python int,
  block-table shapes baked at capture with small dummy seqs) and workspace reuse
  (XQA multi-CTA semaphore + scratch sliced from the head of the shared trtllm
  workspace, touched by eager prefill between replays).
- Round 2 (comment 1): **FULL without MTP is clean (4/4)**; only FULL+MTP corrupts.
  GDN recurrent state suspected; PDL ruled out.
- Round 3 (comments 2–3, the final localization): the corruption is **not XQA kernel
  math and not GDN FULL replay itself**. Stock vLLM only advertises
  `supports_spec_as_decode` for TRTLLM-GEN, **not XQA**, so `reorder_batch_threshold
  == 1` and q_len=4 verification traffic is not routed as XQA decode at all (the XQA
  path raises for q_len>1). The missing route is **masked XQA speculative decode**:
  FlashInfer's XQA API supports uniform multi-token decode when given
  `q_len_per_req` + a uint16 bit-packed causal mask. With the route unwired, the
  spec-uniform capture/replay path dereferences metadata staged for a different
  shape; GDN is where the bad result becomes visible (illegal-access stack through
  `qwen_gdn_attention_core` under graph replay), not the primary source.
- The fix (comment 3, landed via #53543 for NVFP4): advertise selected SM12x XQA as
  spec-as-decode capable; build/cache a **stable** bit-packed causal mask keyed by
  (padded request count, q_len); store it in decode metadata; pass it to the XQA
  call; remove the q_len>1 `NotImplementedError`. Red/green: stock
  `reorder_batch_threshold == 1` (needs 4 at n=3); patched: all requests XQA decode,
  mask rows `1, 3, 7, 15`.
- Residual **performance** mechanism (comment 4): shared-workspace contention —
  standalone XQA 0.053–0.072 ms/call, integrated FULL graph **1.437 ms/call**, same
  path on an **isolated stream 0.278 ms/call**. #53543 adds an opt-in isolated-stream
  fork/join fix (capture-safe ordering). Correctness is restored by the masked route;
  the stream fix recovers the perf.
- Separate crash bug on the workaround path: **PIECEWISE + spec decode dies with
  `cudaErrorIllegalAddress`** without #46324, because
  `adjust_cudagraph_sizes_for_spec_decode()` was gated on `decode_mode() == FULL`;
  a partial-acceptance step then dispatches to a graph keyed on a size that is not a
  multiple of `uniform_decode_query_len` and reads `slot_mapping`/`positions` at
  another graph's offsets.
- **Backport warning (comment 2)**: #49757 (dummy runs writing mamba/GDN state through
  stale block-table rows) applies cleanly on 0.25.1 but is **harmful there** — it
  converts silent corruption into a hard crash by re-staging state from zeroed dummy
  block tables on every FULL replay. It targets current main. Do not backport it to
  the fork base expecting a fix.

### 2.2 Exact guard/fix hunks (verbatim)

**(a) #46324 — capture-size alignment for ALL non-NONE modes** (`pr46324.diff`,
`vllm/config/compilation.py`, complete):

```python
        # Apply for any non-NONE cudagraph mode, not just FULL. PIECEWISE decode
        # graphs are captured at the same sizes; with spec-decode
        # (uniform_decode_query_len > 1) a partial-acceptance step dispatches to a
        # graph keyed on a size that is not a multiple of uniform_decode_query_len,
        # so slot_mapping/positions are read at offsets from the wrong graph ->
        # cudaErrorIllegalAddress mid-decode. See issue #28207.
        if (
            not use_v2_model_runner
            and cudagraph_mode != CUDAGraphMode.NONE
            and uniform_decode_query_len > 1
        ):
            self.adjust_cudagraph_sizes_for_spec_decode(
```

(replacing `and cudagraph_mode.decode_mode() == CUDAGraphMode.FULL`).
**MRV2 note**: our fork skips this block entirely for v2
(`compilation.py:1477–1492`); the invariant is instead enforced structurally in
`gpu/cudagraph_utils.py:_init_candidates` — uniform decode descriptors are built at
`round_up(num_tokens, decode_query_len)` with `uniform_token_count=decode_query_len`.
The port obligation is an **audit/assert**, not the MRV1 hunk (see 2.4).

**(b) #53543 — FlashInfer NVFP4 XQA dtype resolution** (`pr53543.diff`,
`vllm/v1/attention/backends/flashinfer.py`; the diff excerpt ends mid-hunk, these two
hunks are complete as fetched):

Hunk 1 — move per-phase Q-dtype resolution AFTER decode-kernel selection/fallbacks
(remove at old site ~line 983):

```python
-        # Compute per-phase Q dtype.  On SM90 (XQA decode), the prefill and
-        # decode phases require different Q dtypes when the KV cache is FP8
-        # (FP8-Q for the FI native prefill, BF16/FP16-Q for XQA decode),
-        # so both values must be tracked independently.
-        self.q_data_type_prefill = self.get_q_data_type(is_prefill=True)
-        self.q_data_type_decode = self.get_q_data_type(is_prefill=False)
-
```

re-insert after `self.use_xqa` is resolved (~line 1033):

```python
         self.use_xqa = (
             self.flashinfer_trtllm_api_decode_kernel == FlashInferDecodeKernel.XQA
         )
+        # Resolve per-phase query dtypes after all decode fallbacks.
+        self.q_data_type_prefill = self.get_q_data_type(is_prefill=True)
+        self.q_data_type_decode = self.get_q_data_type(is_prefill=False)
```

Hunk 2 — NVFP4 XQA requires matching query/output dtypes (`get_q_data_type`):

```python
+        # NVFP4 XQA requires matching query/output dtypes. Native decode keeps
+        # the dtype required by its FA2 or TRTLLM path after fallbacks.
+        if cache_dtype.startswith("nvfp4") and not is_prefill and self.use_xqa:
+            return self.model_config.dtype
+
```

**(c) Masked-XQA route (already in fork base — reference code, verbatim from
`flashinfer.py`)**:

Capability gate + reorder threshold (`flashinfer.py:851–863`):

```python
        self.use_dedicated_xqa = (
            current_platform.is_device_capability_family(120)
            and self.flashinfer_trtllm_api_decode_kernel == FlashInferDecodeKernel.XQA
        )
        supports_spec_as_decode = (
            self.flashinfer_trtllm_api_decode_kernel
            == FlashInferDecodeKernel.TRTLLM_GEN
            or self.use_dedicated_xqa
        )
        self._init_reorder_batch_threshold(
            1,
            supports_spec_as_decode=supports_spec_as_decode,
```

Persistent mask cache (`flashinfer.py:737–738`, `1093–1117`):

```python
        # Persistent uniform masks keep stable addresses for CUDA graphs.
        self._decode_mask_cache: dict[tuple[int, bool], torch.Tensor] = {}
```

```python
    def _get_decode_mask(
        self,
        q_len_per_req: int,
        ragged_q_lens: list[int] | None,
        num_decodes: int,
        causal: bool,
    ) -> torch.Tensor | None:
        """Return the packed XQA draft mask for speculative decode."""
        if q_len_per_req <= 1:
            return None

        if ragged_q_lens is None:
            key = (q_len_per_req, causal)
            buf = self._decode_mask_cache.get(key)
            if buf is None:
                per_req = _make_xqa_draft_block_mask(q_len_per_req, causal, self.device)
                buf = (
                    per_req.unsqueeze(0).expand(self.max_num_reqs, -1, -1).contiguous()
                )
                self._decode_mask_cache[key] = buf
            return buf[:num_decodes]
```

The legacy guard that must stay until the dedicated route is confirmed
(`flashinfer.py:2443–2446`):

```python
                if decode_with_xqa and q_len_per_req > 1:
                    raise NotImplementedError(
                        "FlashInfer XQA speculative decode is not wired in vLLM yet."
                    )
```

**(d) #53543 test — mask construction + XQA spec-decode kernel oracle** (verbatim core):

```python
    mask_u32 = ((1 << torch.arange(1, q_len + 1)) - 1).to(torch.uint32)
    mask = mask_u32.view(torch.uint16).reshape(q_len, 2)
    mask = mask.unsqueeze(0).expand(batch_size, -1, -1).contiguous()
    ...
    flashinfer.decode.xqa_batch_decode_with_kv_cache(
        query=query, kv_cache=kv_cache, workspace_buffer=workspace,
        block_tables=block_tables, seq_lens=seq_lens,
        max_seq_len=int(seq_lens.max()),
        bmm1_scale=kv_scale * sm_scale, bmm2_scale=kv_scale, out=output,
        kv_layout="HND", q_len_per_req=q_len, mask=mask, kv_cache_sf=kv_cache_sf,
    )
    torch.testing.assert_close(reference, output, atol=0.5, rtol=0.5)
```

(at q_len=4 the causal mask rows are 1, 3, 7, 15; reference = FA2 prefill wrapper over
the dequantized KV.)

### 2.3 Invariants protected

1. **Decode kernel selection is static for FULL capture** ("The decode kernel must be
   selected statically for FULL cudagraph capture" — fork comment at the selection
   site). A backend may only advertise spec-as-decode (`reorder_batch_threshold = 1+k`)
   if its decode kernel actually supports q_len=1+k with the right mask; otherwise
   spec verification must take the prefill/varlen path.
2. **Anything a captured XQA/trtllm kernel reads must have a stable address and
   replay-valid content**: persistent mask buffers sized to `max_num_reqs` (sliced,
   never reallocated per step), persistent `seq_lens`/`block_tables` buffers, and
   scalars baked at capture must be worst-case (`max_seq_len = max_model_len` at
   capture — fork already does this in both model_states).
3. **Capture sizes for spec decode are multiples of `1+k`** in every non-NONE mode
   (#46324 / MRV2 `round_up`), so partial-acceptance steps never read another graph's
   offsets.
4. **Workspace hygiene**: the XQA semaphore/scratch region must not be clobbered by
   eager prefill calls between replays (isolated-stream fix; opt-in upstream).

### 2.4 Porting checklist (fork files)

1. `v1/attention/backends/flashinfer.py` — masked route is present; **verify at
   runtime** on sm121: `use_dedicated_xqa=True`, `supports_spec_as_decode=True`,
   `reorder_batch_threshold == 4` with k=3 (log line / probe). If the 12 full-attn
   layers resolve to the QSA backend instead (they do in the merged QSA owner —
   `Qwen3_8FlashNextQSAFlashAttentionBackend`), FlashInfer may not be instantiated at
   all; then this item reduces to "don't accidentally select FLASHINFER for QSA
   layers". Check which backends actually get built before porting anything.
2. **Do NOT port #46324's MRV1 hunk** into the v2 path. Instead add a startup audit in
   `gpu/cudagraph_utils.py:_init_candidates` (or a unit test): every descriptor with
   `uniform_token_count == decode_query_len` satisfies
   `num_tokens % decode_query_len == 0` and `num_reqs == num_tokens // decode_query_len`;
   log the uniform decode capture sizes (expect 4, 8, …, 40 at max_num_seqs=10, k=3).
3. `get_cudagraph_support` (flashinfer.py:977–1025): keep the DCP downgrade
   (UNIFORM_SINGLE_TOKEN_DECODE) — XQA returns no LSE. Our run is DCP=1, so sm12x +
   `can_use_trtllm_attention` → UNIFORM_BATCH. If any full-attn layer's spec fails
   `can_use_trtllm_attention` (head geometry), the min-support gate in
   `compilation.py:1445–1464` downgrades spec FULL to PIECEWISE — that downgrade is a
   guard, do not bypass it.
4. NVFP4 dtype hunks (2.2b): **defer** — fork runs `--kv-cache-dtype auto` (bf16 QSA
   requirement: `Qwen3_8FlashNextQSAFlashAttentionImpl` raises for non-bf16 KV). Port
   only if/when nvfp4 KV is attempted, and port the ordering hunk with it (the fork's
   current order is the pre-fix one).
5. Isolated-stream workspace fix: not in base. Treat as a **perf feature, phase 2+**:
   only after correctness gates pass, A/B the XQA call latency (integrated vs
   isolated stream); upstream measured 1.437 → 0.278 ms/call. Requires capture-safe
   stream fork/join ordering (record/wait events inside the capture).
6. **Never backport #49757** to this base (harmful-backport warning, §2.1).
7. Keep the legacy `NotImplementedError` for non-dedicated XQA q_len>1 as a guard.

### 2.5 Verification probes

- **Needle-in-haystack**: planted codeword at 2.5K/10K/16K/49K (and one ≥100K for our
  262144 context), temp 0. Bug: 0/4, neighborhood retrieved but content garbled
  ("MOONWEASEL-7" → "MOON-XP-1429"). Healthy: 4/4 exact. Run with MTP ON — FULL
  without MTP passing proves nothing (round-2 lesson).
- **Acceptance tracks correctness**: upstream working arm 57.8% → 65.8% (accept length
  2.74 → 2.97) after the fix; bug arms 5–27% (nvfp4) / ~50–71% (fp8). Use acceptance
  as the cheap continuous proxy, needle as the oracle.
- **Mask red/green**: assert `reorder_batch_threshold == 1+k` and dump the packed mask
  rows for q_len=4 → `1, 3, 7, 15`. Stock-red signature: threshold==1 with spec on.
- **Kernel oracle** (port of #53543 test): standalone XQA vs FA2 reference at our head
  geometry, q_len=4 and 8, cosine ≈ 1.0 (bf16 KV). Then the same tensors through the
  integrated FULL graph — standalone-clean + integrated-dirty localizes to capture/
  replay, not kernel math.
- **GDN replay control**: direct fused-recurrent / causal-conv / combined GDN
  CUDA-graph replays must be bit-for-bit clean (upstream control that exonerated GDN).
- **PIECEWISE+spec crash probe** (#46324): partial-acceptance steps under load must not
  raise `cudaErrorIllegalAddress`; on MRV2 verify via the capture-size audit + a
  forced partial-acceptance run (draft tokens that get rejected mid-batch).
- **Latency probe** (workspace contention): time the XQA call standalone vs inside the
  integrated FULL graph (nsys or CUDA events around the op). >5× inflation ⇒ semaphore/
  workspace contention ⇒ candidate for the isolated-stream feature.

---

## 3. Issue #51008 — "uniform FULL capture eliminates eager GDN" (CLOSED, superseded)

This issue was closed by its author after two instrumentation rounds overturned the
original diagnosis. It is relevant as **negative knowledge + the cost model for our
PIECEWISE→FULL move**, not as a bug to port.

### 3.1 What was overturned (do NOT act on these)

- "MTP makes per-seq query_len non-uniform {2,3,4} so FULL almost never hits" — FALSE.
  `query_len == 1 + num_spec` is **constant** on every pure spec-decode step (accepted
  count advances state, not this step's query_len).
- "The MTP proposer re-runs the 48-layer GDN eager every step" — FALSE. `use_eagle()`
  covers `"mtp"`; the proposer is `EagleProposer` with
  `pass_hidden_states_to_model=True` — it runs the MTP head on the main forward's
  hidden states and **does not execute the GDN model at all**. "Let the proposer hit
  FULL" is a dead end.
- "~16 ms/step GDN CPU orchestration is the p50 bottleneck" — the cited profiler trace
  was a **non-uniform/mixed step** (65 `cudaGraphLaunch` + 48 eager GDN), not p50.
  Uniform FULL steps ≈ 1 launch, **0 eager GDN invocations** (100k+ builds, delta=0).

### 3.2 What still stands (the actionable cost model)

1. **Uniform decode steps FULL-capture the GDN layers**: the main forward's GDN is
   inside the FULL graph and replays at zero Python cost. Eager GDN occurs **only on
   non-uniform/mixed steps** (~4.5% of steps in the measured window: 5859 of ~130k
   builds; `(0, nonuniform)`=4324 prefill, `(1, nonuniform)`=1535 mixed).
2. **Eager GDN cost floor** (standalone microbench, real Triton kernels, 48 layers,
   num_reqs=30, q=4): **15.4 ms/step CPU** — 96 Triton launches 8.2 ms (53%), Python
   orchestration 5.5 ms (35%), mock-kernel aten ops 1.76 ms (11%). Per-step GPU sync ≈
   no sync → pure CPU-bound. Scaled to our 36 GDN layers: ~11.5 ms of host orchestration
   per eager pass — a plausible major component of our 53 ms vs 23 ms gap, since
   **PIECEWISE re-executes every splitting-op eager break in Python on every replay**
   (GDN ×36 + QSA ×12 + PLE-short-conv ×12 + PLE lookup ×1 + attention ×12).
3. **torch.compile on GDN is a net loss**: 24.8 ms compiled vs 15.4 ms baseline
   (~1.7× slower). The two opaque Triton kernels per layer (`causal_conv1d_update` +
   `fused_sigmoid_gating_delta_rule_update`) break the graph naturally; Inductor adds
   overhead without fusion. **This is why GDN stays in `splitting_ops` for PIECEWISE —
   do not "fix" it with torch.compile.**
4. Orthogonal levers (feature specs, phase 2+): **cross-layer batching** — stack the
   GDN layers' decode states/weights along a leading dim, 96 launches → 2 batched
   kernels (~15 ms → ~1–2 ms/step ceiling); precedent
   `fused_recurrent_gated_delta_rule_packed_decode` already used by
   `_forward_core_decode_non_spec` (fork: `qwen_gdn_linear_attn.py:1898`). And
   **remove per-step `.item()` CPU syncs in GDN metadata build** (GPU-side reduction +
   async readback). Fork note: the builder's `.item()` calls are on **CPU** tensors
   (`query_start_loc_cpu`, `num_decode_draft_tokens_cpu`) — no GPU sync; the only
   `.cpu()` is in `build_for_cudagraph_capture` (`gdn_attn.py:750`, capture-time only).
   So this lever is mostly already realized in our base; re-verify before spending
   effort.

### 3.3 Invariant / design rule

> On uniform spec-decode batches the whole main forward (GDN included) belongs in ONE
> FULL graph; eager GDN breaks are acceptable only on the non-uniform/mixed minority.
> PIECEWISE pays the eager-break Python cost on **every** replay — that is the
> structural reason our uniform steps are slow, and the reason FULL_AND_PIECEWISE
> (not torch.compile, not proposer changes) is the lever.

### 3.4 Porting checklist

Nothing to port (issue closed, no fix PR). Instead:
1. Instrument our fork the same way before/after the flip: per-step counters in
   `gdn_attn.build()` (shape `(num_reqs, num_actual_tokens)`), the cudagraph dispatch
   decision, and an eager counter in `_forward_core`. Expectation after flip: uniform
   steps show **delta=0** eager GDN and ~1 `cudaGraphLaunch`; mixed steps unchanged.
2. Keep `qwen_gdn_attention_core*` in `splitting_ops` for the PIECEWISE mixed path
   (torch.compile verdict above).
3. Queue cross-layer packed decode as a separate lossless feature (it changes kernel
   launch structure, not math — still needs greedy-equivalence + acceptance gates).

### 3.5 Verification probes

- Per-step eager-counter attribution (the probe that overturned the issue): pair each
  `gdn_build` shape with the eager counter delta; uniform (`na == nr×4`) must be 0
  after the flip.
- `py-spy dump` on the worker under load: `_forward_core` must disappear from the
  main-thread stack on uniform steps.
- `nvidia-smi dmon --gpm-metrics 2,3,5,10` (smutil/smocc/mmaact/dram) — `nvidia-smi`
  SM% is misleading (upstream: SM 100% reported while SM activity 29%, occupancy 3%).
- Step-wall composition: p50 cycle 53 ms → target ≈23 ms roofline; measure uniform-step
  p50 separately from mixed-step p50 (do not attribute mixed-step cost to p50).

---

## 4. Relevance verdicts for the auxiliary PRs

| PR | Verdict for our fork |
|---|---|
| **#46324** | Relevant as an **invariant**, not a hunk: spec-decode capture sizes must be multiples of `1+k` in every non-NONE mode. MRV2 satisfies it structurally (`round_up` in `cudagraph_utils.py`); port the audit/assert + partial-acceptance crash probe (§2.4–2.5). The MRV1 one-line gate change does not apply to v2. |
| **#47123** | V1-runner alternative fix for #53051 (`force_uniform_decode` from `num_ctx_requests`). Our MRV2 base already has the equivalent guard at both call sites; **do not port** (it targets `gpu_model_runner.py` V1). Keep its unit-test semantics (chunked-prefill cached req with `num_output_tokens==0` is a context request) as test cases for our guard. |
| **#49918** | Independent documentation of #53051 + the **MRV2 fix commit message** (our base's guard design) + the minimal-guard variant (§1.2e). Its trigger matrix (garbles iff `prompt_tokens == K+1`, clean at every other K∈[2,15]; ngram reproduces without a draft head; dense immune; chat templates effectively immune) is the probe design source. |
| **#53059 / #55123** | The V1 dispatch fix and replay assert. #55123's assert **ports conceptually** to MRV2 (§1.4 step 3) — this is our main missing guard. |
| **#53543** | Masked-XQA NVFP4 enablement; route already in base, dtype hunks deferred (bf16 KV). Isolated-stream perf fix is a phase-2+ candidate. |
| **#59740 / #60068** (also in dir) | MRV2 spec-decode perf features (Context-Aware Sparse LM Head; confidence stop for autoregressive drafting, +2.7–4.7% decode at c=1 on SM121 Qwen3.8-Flash-Next NVFP4+MTP). **Not guards; out of scope** for the enablement sequence. Revisit after FULL graphs land; both are open draft PRs, not merge-ready. |

---

## 5. FULL_AND_PIECEWISE enablement sequence (guards FIRST)

End state: uniform spec-decode batches (n requests × 4 tokens) replay ONE FULL graph
containing all 36 GDN cores, 12 QSA transactions, 12 PLE short-convs and the PLE
lookup; mixed/prefill batches keep today's PIECEWISE path with the same splitting ops.
Rollback at every phase = `-cc.cudagraph_mode=PIECEWISE` (one flag).

### Phase 0 — Guards (no behavior change on the healthy path; land before any capture work)

- **G1 (port #55123-equivalent)**: replay-side assert in `gpu/model_runner.py` before
  `run_fullgraph` (§1.4 step 3, exact code there). Uses `input_batch.has_prefill`,
  skips dummy runs. This is the loud failure for the whole #53051 class.
- **G2 (builder backstop)**: prefill builds invalidate GDN + PLE-short-conv persistent
  index buffers (§1.4 step 4). No-op on correct dispatch.
- **G3 (dispatch audit)**: unit tests for `get_uniform_decode_token_count` +
  `gather_batch_req_state` covering aliased prefill / chunk tail / mixed batch / 1-token
  prompt / dummy exemption (§1.4 step 6). Verify the speculator call site stays guarded.
- **G4 (capture-size audit, #46324 invariant)**: assert uniform decode descriptors are
  `n*(k+1)` (§2.4 step 2); verify `decode_cudagraph_max_bs = max_num_seqs*(k+1) = 40`
  (gdn_attn.py:276–283) and Mamba blocks ≥ max_num_seqs (compilation.py:1500–1520
  raises otherwise — with frontier/compact layout, check the GDN+PLE block pools).
- **G5 (XQA capability gate)**: log/assert `reorder_batch_threshold == 4` and
  `supports_spec_as_decode` when spec+FULL on sm12x; keep the legacy NotImplementedError
  and the compilation.py UNIFORM_BATCH downgrade intact.
- **Gate to exit Phase 0**: trap-prompt suite (§1.5) clean on PIECEWISE (it already
  should be — this establishes the golden baseline), all unit tests green, greedy
  golden outputs recorded for the A/B harness.

### Phase 1 — PLE staging becomes capture-safe (the critical path)

Today `vllm::ple_mmap_lookup` is a splitting op whose sync path does: pageable/pinned
D2H of ids + `ev.synchronize()` + `np.unique` + CPU preadv gather + data-dependent H2D
+ GPU inverse-index gather. **None of the sync path can live inside a FULL capture.**
The `PrefetchingMmapTable` pipeline (overlay 438–535) is the right skeleton:
`prefetch(ids)` at `prepare_inputs` time (pinned D2H + CUDA event) → `_worker` preadv
gather into pinned `rows_t` → `consume(want_rows, device)` → pinned H2D. Required work:

- **P1 — consume-only mode** (`VLLM_PLE_MMAP_CAPTURE_SAFE=1`): `_lookup_impl` must
  NEVER fall back to the sync gather when the step will be FULL-captured. On a consume
  miss: **raise loudly** (a missed prefetch is a scheduling bug, not a reason to do
  CPU work inside a graph). Keep sync fallback only for PIECEWISE/eager steps.
- **P2 — fixed-address graph staging buffer (the subtle killer)**: the prefetch
  pipeline double-buffers (`_slot ^= 1`), but a captured H2D copy **bakes the source
  address** — replay would forever read the capture-time slot. Add a single persistent
  pinned `graph_rows` buffer: `prepare_inputs` (outside the graph) copies the ready
  rows into it; the captured op's H2D reads ONLY that fixed buffer. Double-buffering
  stays upstream of it. Same rule for any ids/inverse tensors the op touches: the
  consume-only path must have **no data-dependent shapes** (no `np.unique` dedup —
  gather all n rows in token order, which the prefetch path already does).
- **P3 — capture/dummy path**: dummy runs bypass the `prepare_inputs` hook, so at
  capture time there is no prefetch job. Pre-stage deterministic dummy rows (zeros)
  into `graph_rows` at init; the captured op copies them (fixed-shape pinned H2D —
  capture-safe). Never let capture hit the sync gather. Verify the n-gram hash itself
  at capture time is GPU-only or precomputed (the hook runs
  `_ple_mmap_orig_forward_impl(None, ids, qsl, ctx)`; for dummy runs use precomputed
  dummy ids).
- **P4 — shape/capacity contract**: `consume(want_rows)` must match the **padded**
  token count × 16 heads at every capture size (prefetch on
  `num_tokens_after_padding`, not `num_tokens`); `_SLOT = 131072` rows covers the
  8192-token prefill chunk × 16 exactly; decode sizes ≤ 40×16 = 640 rows. Miss-match
  today returns None → sync fallback; in capture-safe mode it must raise (P1).
- **P5 — event ordering**: `prefetch` records its event after the pinned ids copy on
  the compute stream; the worker's `ev.synchronize()` and `done.wait()` happen outside
  any capture; the in-graph work is only `output.copy_(staged.view(dtype).reshape(...))`
  from the fixed pinned buffer. No `.item()`, no host waits, no pageable copies inside
  the op's captured region.
- **Gate**: (a) capture succeeds at all decode sizes; (b) greedy byte-equivalence vs
  PIECEWISE golden on a prompt suite (PLE rows are exact table lookups — any staging
  bug shows as token divergence); (c) acceptance unchanged (±noise); (d)
  `pf_hit`/`pf_miss` stats: miss rate ~0 on uniform decode steps; (e) forced-miss probe
  raises instead of silently gathering.

### Phase 2 — GDN core + PLE short-conv capture-safety audit (mostly verification)

Both already declare `UNIFORM_BATCH` and have persistent-buffer machinery; the FULL
capture path exists (`build_for_cudagraph_capture`, gdn_attn.py:729–752, asserts
decode-only and derives `num_decode_draft_tokens_cpu = diff(query_start_loc) - 1`).

- Verify the **capture-time branch** of `_forward_core` matches every uniform replay:
  with k=3, capture builds spec metadata (`spec_sequence_masks is not None`,
  `num_prefills == 0`, `num_decodes == 0`) → the spec branch is baked. G1 guarantees
  replay batches have the same classification. The non-spec packed path
  (`_forward_core_decode_non_spec`) is only for k=0 FULL graphs.
- Verify no host sync inside the captured region: builder `.item()`s are on CPU
  tensors (outside the graph); `num_accepted_tokens` refresh is a persistent-buffer
  copy; conv/ssm state pools are bound once.
- PLE short-conv: `supports_update_block_table=False` (single per-request state slot,
  block-table column 0) — the persistent refresh at short_conv_attn.py:452–459 must be
  exercised by the same uniform steps; add it to G2's invalidation.
- Frontier interaction: `--mamba-frontier-checkpoint` + MTP is constrained (layout
  groups refuse frontier+MTP unless all rings are decode-only; QSA rings declare
  prefill). Confirm what the SPEC=1 launch actually resolves to; if frontier state
  copies execute inside the decode forward, audit them for capture-safety too
  (block copies are GPU ops, but any host-side claim/complete logic must stay outside
  the graph).
- **Gate**: GDN/PLE-state checksum probes (§1.5) after FULL replay == PIECEWISE golden;
  greedy equivalence; acceptance unchanged.

### Phase 3 — QSA indexer + full-attn transaction capture-safety

- QSA backend declares `UNIFORM_BATCH` (`Qwen3_8FlashNextQSAMetadataBuilder`). The op
  `vllm::qwen3_8_flash_next_qsa_with_output` wraps `layer._run_qsa` (state update +
  attend transaction). Audit `_run_qsa` + `QSAIndexer.forward` for: host syncs (none
  found in `indexer_qsa.py` — re-verify under the FULL path), persistent
  `topk_indices_buffer` (layer attribute; `skip_topk` reuses step-0 indices across MTP
  steps — that reuse must be graph-compatible: fixed buffer, no reallocation),
  `qsa_pre_indexer` / `qsa_compress_groups_with_ratio` / `qsa_select_paged_tokens`
  GPU-only, ring/block-table contiguity asserts at bind (fork convention: never accept
  a strided view silently).
- The indexer's `_metadata()` returns None on some steps → fixed-width −1 fill path;
  ensure the branch taken at capture is the one uniform replays hit (same class of
  baked-branch invariant as GDN).
- **Gate**: needle-at-depth (QSA is the long-range recall path — the #49010 symptom
  class), greedy equivalence, acceptance.

### Phase 4 — the config flip

- `-cc.cudagraph_mode=FULL_AND_PIECEWISE` (replaces `PIECEWISE`).
- **splitting_ops: remove NOTHING initially.** In FULL_AND_PIECEWISE the uniform
  decode path captures the whole forward (splitting ops are irrelevant to it); the
  mixed/prefill path stays PIECEWISE and still needs every current break, especially
  `vllm::ple_mmap_lookup` (mixed steps may legitimately use the sync path) and
  `vllm::unified_attention_with_output` (FlashInfer/FA prefill wrapper `plan()` is
  host-side). Keep `splitting_ops_contain_attention() == True` so the automatic
  downgrades in compilation.py resolve to PIECEWISE (safe) rather than
  FULL_DECODE_ONLY/NONE if any backend's support is insufficient.
  **Later, optional**: once Phases 1–3 are proven, removing
  `qwen_gdn_attention_core*` / `qwen3_8_flash_next_qsa_with_output` /
  `qwen3_8_flash_next_ple_short_conv` from splitting_ops reduces eager breaks on
  MIXED steps (the ~4.5% minority from #51008) — each removal is its own gated change
  (mixed-batch greedy equivalence + acceptance), and `ple_mmap_lookup` stays a
  splitting op until the staging path covers mixed steps too.
- **AttentionCGSupport**: required level for spec-decode FULL is
  `>= UNIFORM_BATCH` (compilation.py:1445–1464). All four relevant backends already
  declare it (GDN, PLE short-conv, QSA, FlashInfer-sm12x-non-DCP). **No backend needs
  ALWAYS** — ALWAYS is only required for FULL *mixed* graphs, which FULL_AND_PIECEWISE
  does not use. Do not raise declarations to force the mode; the declaration must
  reflect verified capture-safety (Phases 1–3 are what make the declarations honest).
- **Capture sizes n*(k+1)**: MRV2 rounds automatically; with max_num_seqs=10, k=3
  expect uniform decode graphs at 4, 8, 12, …, 40 tokens (num_reqs 1…10). Ensure
  `max_cudagraph_capture_size >= 40` and the PIECEWISE mixed sizes still cover mnbt
  8192. `decode_cudagraph_max_bs = 40` bounds the GDN persistent buffers.
- Keep `VLLM_USE_BREAKABLE_CUDAGRAPH=0` (breakable mode forces whole-forward capture
  with compilation NONE and dies on the PLE CPU copies — the original bring-up trap).
- Keep `--no-enable-flashinfer-autotune` (autotune during capture is unsafe).
- **Gate**: full probe suite (§6) + perf measurement. Expect uniform-step p50 toward
  the 23 ms roofline (one graph launch, zero eager GDN/PLE/QSA breaks); mixed steps
  unchanged. Watch graph memory: FULL graphs at 10 sizes × the whole 48-layer forward
  add capture memory — re-check the KV pool after flip (upstream #50780 class: profiler
  mischarging graph memory cost hybrid models 18–24% of KV pool; verify our pool size
  didn't silently shrink).

### Phase 5 — optional perf features (each independently gated)

1. XQA isolated-stream workspace fix (§2.4 step 5) — only if the latency probe shows
   contention; capture-safe fork/join ordering.
2. GDN cross-layer packed decode (#51008 lever 3) — 36 layers' launches → batched;
   lossless math, but re-verify greedy + acceptance.
3. #59740/#60068-class drafter features — after everything above, not before.

### Biggest risk (ranked)

1. **PLE lookup inside FULL capture** — the sync-gather fallback and the
   double-buffered staging addresses. A capture that silently records the sync path
   fails at capture time (best case) or bakes a stale slot address / data-dependent
   shape that replays wrong rows (worst case: silent corruption that looks like a
   model bug). Mitigation: P1–P5 with consume-only + fixed-address staging + loud
   miss, gated by byte-equivalence (PLE rows are exact lookups, so divergence is
   detectable immediately).
2. **Persistent-buffer staleness class** (GDN + PLE short-conv) if any prefill ever
   leaks into a FULL replay — silent state loss, acceptance collapse. Mitigation:
   guards FIRST (G1–G3), which is exactly the upstream lesson (#53051 burned days
   because the failure was silent).
3. **Baked-branch / baked-scalar drift** — capture-time metadata branch ≠ replay
   classification (GDN spec vs non-spec branch, indexer None-metadata branch,
   `max_seq_len`). Base already clamps `max_seq_len` to `max_model_len` at capture;
   G1 keeps classifications aligned; the audit probes (§1.5, §2.5) detect drift.
4. XQA workspace contention — perf-only after the masked route (1.437 vs 0.278
   ms/call upstream); do not confuse it with corruption.

---

## 6. Consolidated verification harness (run after EVERY change)

1. **Greedy equivalence**: temp 0, fixed suite (≥8-token prompts for byte-exact
   comparison; short prompts use logit-gap < 2 / same-argmax per #54521 near-tie
   caveat), FULL arm vs PIECEWISE golden, byte-compare token ids. Any divergence =
   reject the change.
2. **Acceptance**: mixed probes (narrative + code + multilingual), report acceptance
   rate + accept length. Regression signature: 79% → 12% (#53051 class) or
   65.8% → 57.8% (#49010 class). Threshold: within noise of the PIECEWISE baseline.
3. **Trap prompts**: exactly `1+k = 4` tokens (verify via `/tokenize`), plus 3/5-token
   controls, plus N×4 concurrent, plus the align-mode chunk-tail variant; on a
   production-warm engine.
4. **State checksums**: per-block GDN conv/SSM pool checksums after prefill and after
   uniform FULL replays; target blocks written, no all-zero rows for live requests.
5. **Needle**: codeword at 2.5K/16K/49K/100K+, MTP ON, exact recovery.
6. **Dispatch attribution**: per-step log of `(num_reqs, num_tokens,
   uniform_token_count, cg_mode)` + eager-GDN counter; uniform steps must be FULL with
   0 eager; prefill steps must be PIECEWISE.
7. **Crash probes**: partial-acceptance under load (no illegal address), capture at
   all sizes, forced PLE prefetch miss (loud raise), compute-sanitizer on a short run
   after the flip.
8. **Perf**: uniform-step p50 cycle (target ≈23 ms roofline vs 53 ms today),
   `cudaGraphLaunch` count ≈1 per uniform step, GPM counters (not nvidia-smi SM%),
   KV pool size before/after (graph-memory accounting).

---

## 7. Source index (local files only)

- Issue bodies: `issue49010_body.md`, `issue51008_body.md`, `issue53051_body.md`;
  #49918 body re-extracted from `pr49918.diff` (HTML) →
  `/home/sandbox/.hermes/cache/scratch/pr49918_body_extracted.md`.
- Comments: `issue49010_comments.md` (4 comments incl. the final masked-XQA
  localization + #53543 follow-up), `issue53051_comments.md` (8 comments incl.
  builder-guard addendum, MRV2-immunity note, align-mode chunk-tail trigger),
  `issue51008_comments.md` (closing summary), `comments*.json`, `timeline53051.json`
  (cross-refs: 53059, 55123, 47123, vllm-ascend#434/#45).
- Real diffs: `pr46324.diff` (complete), `pr47123.diff` (complete),
  `pr53059.diff` (complete), `pr55123.diff` (complete), `pr53543.diff`
  (partial — ends mid-hunk in `get_q_data_type`; the two quoted hunks are complete).
- MRV2 fix commit message `2a01671f` embedded in `pr49918.diff` HTML →
  `/home/sandbox/.hermes/cache/scratch/mrv2_pr_body.txt`.
- HTML issue pages (not diffs): `pr49010.diff`, `pr51008.diff`, `pr53051.diff`,
  `pr49918.diff`; `pr49010.json`/`pr51008.json`/`pr53051.json` are 404s.
- Out-of-scope extras: `pr59740.diff/.json` (sparse LM head, open draft),
  `pr60068.diff/.json` (confidence stop, open).
- Fork tree audited: `/home/sandbox/flashstates-research/merge/vllm/` —
  `v1/worker/utils.py`, `v1/worker/gpu/{model_runner,cudagraph_utils,warmup,input_batch,attn_utils}.py`,
  `v1/worker/gpu/model_states/{default,mamba_hybrid}.py`,
  `v1/worker/gpu/spec_decode/autoregressive/speculator.py`,
  `v1/attention/backends/{gdn_attn,short_conv_attn,flashinfer}.py`,
  `model_executor/layers/mamba/gdn/qwen_gdn_linear_attn.py`,
  `models/qwen3_8_flash_next/nvidia/{qsa,indexer_qsa,ple_layer,model_state}.py`,
  `config/compilation.py`; overlay `/home/sandbox/scratch/vllm_ple_mmap.py`;
  launch `/home/sandbox/flashstates-research/serve-flashstates.sh`.
