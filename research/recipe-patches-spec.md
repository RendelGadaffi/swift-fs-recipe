# Recipe → FlashStates porting spec: speed levers

- **Source (local, read-only):** `/home/sandbox/research/recipe-src/` — salient-data/qwen38-next-dgx-recipe (Apache-2.0), build `2026-10-22-8e2beaa3`, base vLLM nightly `8e2beaa3bff595577a069d49d96bde9074294ec2` (`0.32.1rc1.dev197`), patches `recipe/patches/0001..0014` + `series` + `PROVENANCE.md`. All 10 requested `.patch` files were read in full; hunks below are verbatim (diff `+` prefixes stripped).
- **Target:** FlashStates vLLM **v0.33.0** fork at `spark:~/flashstates-research/work/serve_tree/vllm/` (no ssh from this session; mapping is from the local `base-vllm/` reference files + patch context + `pr-head/` speculator copies). Model package: `vllm/models/qwen3_8_flash_next/` (NOT `qwen4_exp`).
- **Hardware/constraints:** sm_121 (GB10, DGX Spark), TP1, **lossless only** — every lever below is draft-side or state-management; the target verifies every emitted token over the full vocabulary. No kernel swaps that remove protections.
- **Fork state (given):** FP8 dense cast `VLLM_FP8_HYBRID=1`; FP8 drafter experts `VLLM_DRAFTER_EXPERTS_FP8=1` (TRITON backend, sm121); int4 slice draft head `VLLM_MTP_DRAFT_HEAD=int4` + `VLLM_MTP_DRAFT_VOCAB=ids.npy` (static 65k slice, `marlin_quantize` 3-tuple fix) built by `_dv_build` in `models/qwen3_8_flash_next/nvidia/mtp.py`; k=3; block rejection + probabilistic draft; proposer `v1/spec_decode/llm_base_proposer.py`; speculator `v1/worker/gpu/spec_decode/speculator.py` (has `draft_token_confidence_probs` + `OnlineAcceptanceEstimator`); `adaptive_verification.py` present (needs full_cudagraph cost samples); `config/speculative.py` has `index_share_for_mtp_iteration` (enabled), `enable_adaptive_verification`, `num_speculative_tokens_per_batch_size`; GDN at `model_executor/layers/mamba/gdn/qwen_gdn_linear_attn.py`; QSA at `models/qwen3_8_flash_next/nvidia/indexer_qsa.py` + `common/qsa_cache.py`; PLE overlay `serve_tree/vllm_ple_mmap.py` (sync gather np→np in forward + async pinned staging class with prefetch/consume/prepare_inputs hooks).
- **Current perf:** 75.9 tok/s counting, 44 prose, cycle ≈53 ms → ≈4.0 committed tokens/cycle. **≥100 tok/s needs ≤40.2 ms/cycle at today's acceptance, or ×1.32 acceptance at today's cycle** (computed). Recipe headline for reference: 69.3 tok/s median 1-stream / 41.0 prose / 91.9 aggregate-6 on *their* harness (`bench_categories.py`, temp 0, thinking off, max 900) — different metric/host state than ours; we are already ahead of that headline, so treat recipe numbers as attribution evidence, not a target.

## Port-status legend

- **(a) already present** — fork has an equivalent; audit only.
- **(b) portable** — apply with path/name adaptations; exact targets given.
- **(c) new implementation** — sketch given.

## Priority plan (single stream ≥100 tok/s)

| Order | Lever | Patches | Why |
|---|---|---|---|
| P1 | confidence-stop + k=6 | 0008 (+0009, 0007 enablers) | Cuts wasted draft steps on low-confidence chains; k=6 raises accepted/cycle when chains are confident. Needs verify-row GEMM plans (0009) and QSA ring headroom (0007). |
| P2 | context-aware sparse draft head + per-batch head switch | 0011 + 0014 | Recovers acceptance on traffic the static 65k slice misses (other languages, rare tokens) via 16,384 context-picked rows; keeps the cheap int4 head for batch>1. |
| P3 | RecoverSSM for GDN (+PLE conv) | 0010 | Makes k=6 verify cheap: one checkpoint + small fp32 replay record instead of per-draft state snapshots; enables uniform FULL cudagraphs. |
| P4 | enablers/hygiene | 0009, 0007, 0013, 0001(pool), 0002/0003 audits | 7-row verify GEMM plans; ring divisibility at k=6; prefix-cache boundary fix; PLE prefill pool; FP8/int4 head audits. |

**Hard exclusivity (from 0008's validator):** confidence-stop requires `enable_adaptive_verification=False` and `num_speculative_tokens_per_batch_size=None`. Our `adaptive_verification.py` line of work is an *alternative* to confidence-stop, not a complement — pick one. `index_share_for_mtp_iteration` is NOT excluded and stays on. Probabilistic draft sampling + block rejection are NOT excluded (the PR head wires `confidence_stop.update` into the gumbel/probabilistic `sample_draft` path — see `pr-head/base_speculator.py`).

---

## P1 — Patch 0008: confidence-stop for autoregressive drafting (vllm#60068)

**Status: (b) portable, near-verbatim.** The PR-head files in `recipe-src/pr-head/` (`base_speculator.py` = `v1/worker/gpu/spec_decode/speculator.py`, `speculator.py` = `v1/worker/gpu/spec_decode/target_dependent_ar/speculator.py`) match our fork's speculator structure (`draft_token_confidence_probs`, `OnlineAcceptanceEstimator`, probabilistic `draft_logits` cache all present), so the integration points below map 1:1.

### Mechanism

While exactly one request decodes, the drafter's top-1 probability is folded into a per-round "alive" chain on-device after every draft step (graph-safe). A pinned-memory copy + CUDA event of the alive flag is read back *only between steps, after the next step's metadata is built*; when the chain dies, drafting stops and the slot records how many drafts are verifiable (`max(1, steps_launched-1)` — the low-confidence draft itself is dropped, the first draft is always kept). The model runner then trims the scheduled verify tokens to that count, and the scheduler rolls the trimmed placeholders back like rejected tokens. With >1 decoding request (or structured output), a fixed fallback depth is used instead — the per-step readback only pays off where a draft step is long (SM121-gated in the recipe). `num_speculative_tokens` becomes a *maximum* depth (k=6), not a fixed cost.

### Key hunks (verbatim)

New file `vllm/v1/worker/gpu/spec_decode/confidence_stop.py` (complete, 84 lines):

```python
# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
import math

import numpy as np
import torch

from vllm.utils.gpu_sync_debug import gpu_sync_allowed


class DraftConfidenceStop:
    """Ends a single request's draft round once a draft's top-1 probability
    falls below the threshold; the first draft is always kept."""

    def __init__(
        self,
        threshold: float,
        fallback_depth: int,
        max_num_reqs: int,
        num_steps: int,
        device: torch.device,
    ):
        self.fallback_depth = fallback_depth
        self.num_steps = num_steps
        self.log_threshold = math.log(threshold)
        self.alive = torch.ones(1, dtype=torch.bool, device=device)
        self._alive_cpu = torch.ones(1, dtype=torch.bool, pin_memory=True)
        self._alive_ready = torch.cuda.Event()
        # Verifiable drafts per request-state slot, from its last draft round.
        self._num_drafts_np = np.full(max_num_reqs, num_steps, dtype=np.int32)
        self._slot: int | None = None
        # A round that ran every step; its last step is read when next needed.
        self._pending_slot: int | None = None
        self._steps_launched = 0

    def update(self, logits: torch.Tensor, draft_step: torch.Tensor) -> None:
        """Fold the first row's draft confidence into the chain (graph-safe)."""
        row = logits[:1].float()
        confident = (row.amax(-1) - row.logsumexp(-1)) >= self.log_threshold
        self.alive.copy_(confident & (self.alive | (draft_step == 0)))

    def begin_round(self, slot: int) -> None:
        self._resolve_pending()
        self._slot = slot
        self._steps_launched = 0

    def fixed_round(self, slots: np.ndarray, num_drafts: int) -> None:
        self._resolve_pending()
        self._num_drafts_np[slots] = num_drafts
        self._slot = None

    def step_launched(self) -> None:
        self._steps_launched += 1
        self._alive_cpu.copy_(self.alive, non_blocking=True)
        self._alive_ready.record()

    def _read_alive(self) -> bool:
        with gpu_sync_allowed():
            self._alive_ready.synchronize()
        return bool(self._alive_cpu[0])

    def should_continue(self) -> bool:
        """Whether the chain survived the last launched step. Waits for it."""
        if self._read_alive():
            return True
        assert self._slot is not None
        self._num_drafts_np[self._slot] = max(1, self._steps_launched - 1)
        self._slot = None
        return False

    def end_round(self) -> None:
        """Close a round that launched every step, without waiting for it."""
        self._pending_slot, self._slot = self._slot, None

    def _resolve_pending(self) -> None:
        if self._pending_slot is not None:
            survived = self._read_alive()
            self._num_drafts_np[self._pending_slot] = self.num_steps - (not survived)
            self._pending_slot = None

    def num_verifiable_drafts(self, slots: np.ndarray) -> np.ndarray:
        """Drafts each request may verify, from its slot's last draft round."""
        self._resolve_pending()
        return self._num_drafts_np[slots]
```

Config fields (`vllm/config/speculative.py`):

```python
    draft_confidence_threshold: float | None = Field(default=None, gt=0.0, le=1.0)
    """While a single request is decoding, stop autoregressive drafting once its
    drafter top-1 probability falls below this threshold, treating
    num_speculative_tokens as the maximum depth. Requires
    draft_confidence_fallback_depth. SM121 GPUs, Model Runner V2 and methods
    'mtp', 'eagle' and 'eagle3' only."""

    draft_confidence_fallback_depth: int | None = Field(default=None, ge=1)
    """Fixed number of draft tokens used, without the confidence stop, whenever
    more than one request is decoding. Required with
    draft_confidence_threshold; usually the best fixed depth for the model."""
```

Validator (`vllm/config/vllm.py`, called from `__post_init__` after the dynamic-SD normalizers):

```python
    def _verify_draft_confidence_threshold(self) -> None:
        spec = self.speculative_config
        if spec is None or spec.draft_confidence_threshold is None:
            if spec is not None and spec.draft_confidence_fallback_depth is not None:
                raise ValueError("draft_confidence_fallback_depth needs a threshold.")
            return
        from vllm.platforms import current_platform

        fallback = spec.draft_confidence_fallback_depth
        error = None
        if spec.method not in ("mtp", "eagle", "eagle3"):
            error = f"requires method 'mtp', 'eagle' or 'eagle3', got {spec.method!r}"
        elif spec.use_multi_module_mtp() or spec.use_gemma4_mtp():
            error = "does not support multi-module or Gemma 4 MTP drafters"
        elif fallback is None or not 1 <= fallback < spec.num_speculative_tokens:
            error = (
                "needs draft_confidence_fallback_depth in [1, num_speculative_tokens)"
            )
        elif not self.use_v2_model_runner:
            error = "requires Model Runner V2"
        elif self.parallel_config.data_parallel_size > 1:
            error = "does not support data parallelism"
        elif spec.uses_dynamic_speculative_decoding():
            error = "is not compatible with num_speculative_tokens_per_batch_size"
        elif spec.enable_adaptive_verification:
            error = "is not compatible with enable_adaptive_verification"
        elif spec.use_local_argmax_reduction:
            error = "is not compatible with use_local_argmax_reduction"
        elif spec.parallel_drafting:
            error = "is not compatible with parallel_drafting"
        elif not (
            current_platform.is_cuda() and current_platform.is_device_capability(121)
        ):
            # The per-step readback only pays off where a draft step is long.
            error = "is only supported on SM121 GPUs"
        if error:
            raise ValueError(f"draft_confidence_threshold {error}.")
```

Update call site — `DraftModelSpeculator.sample_draft` (`v1/worker/gpu/spec_decode/speculator.py`), **before sampling, which may scale logits in place** (this is exactly our probabilistic/gumbel path):

```python
        logits = self.compute_draft_logits(hidden_states, spec_step_idx)
        if self.confidence_stop is not None:
            # Before sampling, which may scale the logits in place.
            self.confidence_stop.update(logits, draft_step)
```

Construction in `DraftModelSpeculator.__init__` (after draft buffers; class attr `confidence_stop: DraftConfidenceStop | None = None`):

```python
        threshold = self.speculative_config.draft_confidence_threshold
        if threshold is not None:
            fallback_depth = self.speculative_config.draft_confidence_fallback_depth
            assert fallback_depth is not None
            self.confidence_stop = DraftConfidenceStop(
                threshold,
                fallback_depth,
                self.max_num_reqs,
                self.num_speculative_steps,
                device,
            )
```

Round decision in `TargetDependentARSpeculator.propose` (after draft prefill, before decode steps):

```python
        num_draft_steps = num_speculative_tokens
        confidence_stop = None
        stop = self.confidence_stop
        if stop is not None and not (dummy_run or is_profile):
            if input_batch.has_structured_output_reqs:
                # Grammar masks cover every scheduled draft, so draft them all.
                stop.fixed_round(input_batch.idx_mapping_np, num_draft_steps)
            elif num_reqs > 1:
                # Past one request the per-step wait does not pay off.
                num_draft_steps = stop.fallback_depth
                stop.fixed_round(input_batch.idx_mapping_np, num_draft_steps)
            else:
                confidence_stop = stop
                stop.begin_round(int(input_batch.idx_mapping_np[0]))
                stop.step_launched()
```

…and `decode_batch_desc = self.decode_cudagraph_manager.specialize_spec_tokens(decode_batch_desc, num_draft_steps)`; `decode_fn = self._fused_multi_step_decode if self.supports_decode_metadata_update else partial(self._multi_step_decode, confidence_stop=confidence_stop)`. Fused multi-step decode is disabled when confidence-stop is on (`_configure_decode_metadata_update`: `if self.num_speculative_steps == 1 or self.confidence_stop is not None: self.supports_decode_metadata_update = False`) — **each step needs its own graph because the stop decides between steps**.

Decode loop hooks (`_multi_step_decode`, new kwarg `confidence_stop: DraftConfidenceStop | None = None`):

```python
            # Wait only after building this step's metadata.
            if confidence_stop is not None and not confidence_stop.should_continue():
            return

            self.current_draft_step.fill_(step)
            ...  # run_fullgraph(batch_desc) or _generate_draft(...)
            if confidence_stop is not None:
                confidence_stop.step_launched()

            if confidence_stop is not None:
            confidence_stop.end_round()
```

Verify-side trim (`v1/worker/gpu/model_runner.py`, where `num_draft_tokens_np` is built):

```python
            confidence_stop = getattr(self.speculator, "confidence_stop", None)
            if (
                confidence_stop is not None
                and not scheduler_output.has_structured_output_requests
            ):
                # Verify only the last round's drafts; the scheduler rolls back
                # the trimmed placeholders like rejected tokens.
                num_verifiable = np.minimum(
                    num_draft_tokens_np,
                    confidence_stop.num_verifiable_drafts(idx_mapping_np),
                )
                num_scheduled_tokens -= num_draft_tokens_np - num_verifiable
                num_draft_tokens_np = num_verifiable
                num_toks = int(num_scheduled_tokens.sum())
                max_query_len = int(num_scheduled_tokens.max())
```

Output plumbing (`v1/outputs.py` `ModelRunnerOutput`):

```python
    # [num_reqs] spec tokens the target verified per request, when the runner
    # may verify fewer than were scheduled. None means all of them.
    num_verified_spec_tokens: list[int] | None = None
```

set in the runner when building the output:

```python
        if (
            getattr(self.speculator, "confidence_stop", None) is not None
            and input_batch.num_draft_tokens_per_req is not None
        ):
            model_runner_output.num_verified_spec_tokens = (
                input_batch.num_draft_tokens_per_req.tolist()
            )
```

Scheduler stats (`v1/core/sched/scheduler.py`, update-from-output):

```python
                # Only the verified drafts count as proposed.
                num_proposed = num_draft_tokens
                if model_runner_output.num_verified_spec_tokens is not None:
                    num_proposed = model_runner_output.num_verified_spec_tokens[
                        req_index
        ]
                spec_decoding_stats = self.make_spec_decoding_stats(
                    spec_decoding_stats,
                    num_draft_tokens=num_proposed,
    ...
            )
...
                    adj_draft_tokens = num_proposed
```

CUDA-graph capture sizes (`v1/worker/gpu/cudagraph_utils.py`):

```python
        single_req_only_lens: set[int] = set()
...
        elif (
            speculative_config
            and speculative_config.draft_confidence_fallback_depth is not None
            and self.decode_query_len > self.vllm_config.num_speculative_tokens
        ):
            # One request may stop after 1..K drafts; larger batches verify the
            # fallback depth.
            base = self.decode_query_len - self.vllm_config.num_speculative_tokens
            decode_query_lens = list(range(base + 1, self.decode_query_len + 1))
            single_req_only_lens = set(decode_query_lens) - {
                self.decode_query_len,
                base + speculative_config.draft_confidence_fallback_depth,
}
...
                        or (
                            decode_query_len in single_req_only_lens
                            and rounded_num_reqs > 1
            )
```

### Knobs

`--speculative-config '{"method":"mtp","num_speculative_tokens":6,"draft_confidence_threshold":0.7,"draft_confidence_fallback_depth":3,...}'` (recipe values). Threshold is on the **pre-temperature top-1 probability** of the draft distribution, compared in log space: `amax − logsumexp ≥ ln(0.7)`.

### Port map (exact targets in our fork)

| Recipe file | Our target | Action |
|---|---|---|
| `vllm/config/speculative.py` | same path | add 2 fields (verbatim) |
| `vllm/config/vllm.py` | same path | add `_verify_draft_confidence_threshold` + call; keep SM121 gate (we are sm121); `use_multi_module_mtp`/`use_gemma4_mtp` guards may not exist in v0.33.0 — drop those two elif branches if absent |
| `vllm/v1/worker/gpu/spec_decode/confidence_stop.py` | same path, **new file** | verbatim; check `vllm.utils.gpu_sync_debug.gpu_sync_allowed` exists in v0.33.0 — if not, replace `with gpu_sync_allowed():` by `contextlib.nullcontext()` (it is a debug/assert wrapper around the sync) |
| `vllm/v1/worker/gpu/spec_decode/speculator.py` (`DraftModelSpeculator`) | same path (our file already has `draft_token_confidence_probs`/`OnlineAcceptanceEstimator` — matches `pr-head/base_speculator.py`) | class attr + ctor block + `sample_draft` update hook, verbatim |
| `vllm/v1/worker/gpu/spec_decode/target_dependent_ar/speculator.py` | locate our AR speculator subclass (the one whose `propose` runs `_multi_step_decode`; if our fork folded it into `speculator.py`/`llm_base_proposer.py`, apply there) | round decision + loop hooks + disable fused decode + `specialize_spec_tokens(num_draft_steps)` |
| `vllm/v1/worker/gpu/model_runner.py` | same path | trim block + `max_query_len` recompute in the `batch_req_state` path + output field set |
| `vllm/v1/outputs.py` | same path | `num_verified_spec_tokens` field |
| `vllm/v1/core/sched/scheduler.py` | same path | `num_proposed` stats change; **verify** the trimmed-placeholder rollback happens via the existing `num_rejected` path (unverified drafts are rejected by the sampler/verifier as usual) |
| `vllm/v1/worker/gpu/cudagraph_utils.py` | same path | `single_req_only_lens` capture logic |

### Quality gates / acceptance

- Lossless by construction: trimming only removes *proposals*; the target still verifies everything it accepts. GSM8K subset must stay ≥99/100-class; run the recipe gate suite (§Quality gates).
- Acceptance-rate stats must use `num_proposed` (verified count) as denominator — check `spec_decoding_stats` output after port, otherwise acceptance metrics silently inflate.
- Structured-output requests draft full depth (grammar masks cover all scheduled drafts).
- Behavior checks: single stream stops early on low-confidence chains (log `_num_drafts_np` distribution); 2+ streams use exactly `fallback_depth`; dummy/profile runs never read back.
- Interaction with our block rejection + probabilistic draft: compatible (PR head wires the same `sample_draft`); `update()` reads row 0 only — valid because confidence-stop is single-request-only.

---

## P2 — Patch 0011: context-aware sparse lm-head (vllm#59740, FR-Spec)

**Status: (b) portable core + (c) quantized-row backend adaptation.** New layer file `vllm/model_executor/layers/draft_vocab.py` (649 lines) is self-contained except for the weight-only kernel helpers; the Triton kernels (`gather_rows_gemv`, `scatter_draft_logits`) port verbatim. Our fork keeps its int4 65k head as the batch>1 fallback (patch 0014).

### Mechanism

The drafter's shared lm_head is restricted to a **static listed row set** (`draft_token_map`, 32,766 ids) plus **dynamic rows picked per draft token by context**: a rank-256 projection of the lm_head (top right singular vectors) scores *all* non-listed rows cheaply; the best 16,384 per token get **exact** logits via a gather-GEMV that never materializes rows. Draft logits are scattered into a full-vocab tensor that is `-inf` outside listed+picked. The target verifies with the full vocabulary → outputs follow the usual speculative-decoding guarantees (lossless; only acceptance length can change). Listed and gathered rows are weight-only quantized (nvfp4: one E4M3 scale per 16 weights + global scale; the dynamic *scorer* stays fp8 because ranking survives FP8 far better than NVFP4).

### Row-selection mechanism (verbatim)

Basis + scorer construction (`DraftVocab._init_dynamic_rows`):

```python
    def _init_dynamic_rows(
        self, weight: torch.Tensor, rank: int, quantization: str | None
    ) -> None:
        """Score the rows outside the list with a rank-`rank` lm_head factor.

        The basis is the top right singular vectors of the lm_head, so
        `(x @ basis) @ (weight[i] @ basis)` approximates the logit of row `i`.
        The best `num_dynamic_rows` per token then get exact logits.
        """
        vocab_size, hidden_size = weight.shape
        if not 0 < rank <= hidden_size:
            raise ValueError(
                f"draft_token_map_dynamic_rank must be in [1, {hidden_size}], "
                f"got {rank}."
            )
        assert self.token_ids is not None
        is_static = torch.zeros(vocab_size, dtype=torch.bool, device=weight.device)
        is_static[self.token_ids] = True
        self.candidate_ids = (~is_static).nonzero()[:, 0]
        if self.num_dynamic_rows > self.candidate_ids.numel():
            raise ValueError(
                "draft_token_map_dynamic_rows must be at most "
                f"{self.candidate_ids.numel()}, got {self.num_dynamic_rows}."
            )

        chunk = _CHUNK
        gram = weight.new_zeros(hidden_size, hidden_size, dtype=torch.float32)
        for start in range(0, vocab_size, chunk):
            block = weight[start : start + chunk].float()
            gram.addmm_(block.t(), block)
        basis = torch.linalg.eigh(gram).eigenvectors[:, -rank:].flip(-1)
        del gram
        self.basis = basis.to(weight.dtype).contiguous()
        scores = torch.cat(
            [
                (weight[ids].float() @ basis).to(weight.dtype)
                for ids in self.candidate_ids.split(chunk)
            ]
        )
        # The scorer only ranks rows, which FP8 preserves far better than NVFP4.
        self.scorer = _Rows(scores, None if quantization is None else "fp8")
        # Quantized copies hold only the candidates and are indexed by position.
        self.gather_rows = (
            (weight,)
            if quantization is None
            else _quantize_rows(weight, quantization, self.candidate_ids)
        )
```

Per-step selection (`DraftVocab._token_map_logits`):

```python
    def _token_map_logits(
        self, hidden_states: torch.Tensor
    ) -> tuple[torch.Tensor, tuple[torch.Tensor, torch.Tensor] | None]:
        """Logits of the listed rows, and of the picked rows with the picks as
        positions in `candidate_ids`."""
        assert self.rows is not None
        logits = self.rows(hidden_states)
        if self.tp_size > 1:
            logits = tensor_model_parallel_all_gather(logits)
        if self.valid_cols is not None:
            logits = logits.index_select(-1, self.valid_cols)
        if self.num_dynamic_rows == 0:
            return logits, None
        scores = self.scorer(hidden_states @ self.basis)
        picks = scores.topk(self.num_dynamic_rows, dim=-1, sorted=False).indices
        gather_ids = self.candidate_ids[picks] if len(self.gather_rows) == 1 else picks
        picked = gather_rows_gemv(hidden_states, self.gather_rows, gather_ids)
        return logits, (picked, picks)
```

Scatter to full vocab (`scatter_draft_logits` body, verbatim — Triton kernel on CUDA, index fallback on CPU):

```python
    out = listed.new_full((listed.shape[0], vocab_size), float("-inf"))
    if not listed.is_cuda:
        out[:, token_ids] = listed
        out.scatter_(1, candidate_ids[picks], picked)
        return out
    num_listed, num_picked = listed.shape[1], picked.shape[1]
    block = 1024
    grid = (listed.shape[0], triton.cdiv(num_listed + num_picked, block))
    _scatter_draft_logits_kernel[grid](
        out,
        listed.contiguous(),
        token_ids,
        picked.contiguous(),
        picks.contiguous(),
        candidate_ids,
        vocab_size,
        num_listed,
        num_picked,
        BLOCK=block,
    )
    return out
```

Greedy path without full logits (`DraftVocab.get_top_tokens`, dynamic branch verbatim):

```python
            logits, picks = picked
            picked_max, picked_col = logits.max(dim=-1)
            pick = picks.gather(1, picked_col.unsqueeze(1)).squeeze(1)
            # Ties go to the listed row, as an argmax over [listed, picked] would.
            return torch.where(listed_max >= picked_max, top, self.candidate_ids[pick])
```

Map loader (`load_draft_token_ids`): JSON list or SGLang `.pt`; `torch.tensor([int(i) for i in ids] + extra_ids)` → `torch.unique(..., sorted=True)`; EOS ids always included (from `hf_text_config.eos_token_id` + generation config; for this model: 248044, 248046). `load_draft_token_map(model, vllm_config)` calls `model.draft_token_map_head()` if present (BF16-copy hook for quantized shared heads) else `model.lm_head`.

Row quantization (`_quantize_rows`): chunked (`_CHUNK = 16384`) `ops.scaled_fp8_quant(rows, use_per_token_if_dynamic=True)` for fp8; `ops.scaled_fp4_quant(rows, global_scale, is_sf_swizzled_layout=False)` for nvfp4 with `global_scale = (FLOAT4_E2M1_MAX * fp8_max) / weight_amax(weight)` computed over the **whole** head so any subset quantizes identically. `_Rows` is a `ReplicatedLinear` wrapper running `init_wfp8_a16_linear_kernel(...)` / `init_nvfp4_linear_kernel(use_a16=True)` from `vllm.model_executor.kernels.linear`.

### Config knobs (verbatim fields)

```python
    draft_token_map: str | None = None
    draft_token_map_dynamic_rows: int = Field(default=0, ge=0)
    draft_token_map_dynamic_rank: int = Field(default=256, ge=1)
    draft_token_map_quantization: Literal["fp8", "nvfp4"] | None = None
```

Validation: dynamic_rows/quantization require `draft_token_map`; `draft_token_map` requires `method == "mtp"`; dynamic rows require TP1; V1 runner unsupported (added to the V2-only unsupported list in `config/vllm.py`). `load_token_map` itself refuses a quantized/biased/scaled/soft-capped head unless the model offers `draft_token_map_head()`.

### BF16-copy hook for a block-FP8 shared head (recipe addition, verbatim)

`Qwen4ExpMTP.draft_token_map_head()` in `vllm/models/qwen4_exp/nvidia/mtp.py`:

```python
        head = self.lm_head
        if isinstance(head.quant_method, UnquantizedEmbeddingMethod):
            return head
        vocab = int(self.config.vocab_size)
        _, _, lo, hi, w = self._draft_rows(vocab)
        self._draft_vocab_cache = None  # do not keep a full BF16 copy resident
        if w is None or lo != 0 or hi != vocab:
            raise ValueError(
                "draft_token_map on a quantized shared lm_head needs tensor "
                "parallel size 1."
            )
        rows = ParallelLMHead(
            vocab,
            int(self.config.hidden_size),
            params_dtype=w.dtype,
            prefix="mtp.draft_token_map_rows",
            disable_tp=True,
        )
        replace_parameter(rows, "weight", w)
        return rows
```

where `_draft_rows` rebuilds BF16 rows from an FP8 head through the head's **own FP8 apply on one-hot inputs** (256-column chunks of `eye(hidden)`), so rows equal the dequantized FP8 weight to BF16 rounding regardless of scale layout (see 0002 hunk below). Load hook placement (`v1/worker/gpu/spec_decode/eagle/utils.py`, `load_eagle_model`, after the drafter holds its lm_head):

```python
    # Only now does the drafter hold the lm_head it drafts with.
    if speculative_config.draft_token_map is not None:
        from vllm.model_executor.layers.draft_vocab import load_draft_token_map

        load_draft_token_map(eagle_model, vllm_config)
```

### Port map

| Recipe file | Our target | Action |
|---|---|---|
| `vllm/model_executor/layers/draft_vocab.py` (new, 649 lines) | same path | (b) verbatim **if** v0.33.0 has `vllm.model_executor.kernels.linear.{init_nvfp4_linear_kernel, init_wfp8_a16_linear_kernel}`, `quantization.utils.nvfp4_emulation_utils.{FLOAT4_E2M1_MAX,_e2m1_inline}`, `quant_utils.{kFp8DynamicTensorSym,kFp8StaticChannelSym,weight_amax}`, `ops.scaled_fp4_quant`. Check on spark first. (c) fallback: keep `_Rows` unquantized (BF16 listed rows, 168 MB) or route through our marlin int4 path for listed rows; the Triton gather/scatter kernels and the dynamic-row machinery are independent of the kernel helpers and port regardless. Scorer can stay BF16 (`_Rows(scores, None)`) at +~55 MB read cost. |
| `vllm/config/speculative.py` | same path | 4 fields + validation (verbatim) |
| `vllm/config/vllm.py` | same path | V2-only unsupported entry |
| `vllm/models/qwen4_exp/nvidia/mtp.py` hunks | `vllm/models/qwen3_8_flash_next/nvidia/mtp.py` | `self.draft_vocab = DraftVocab(self.logits_processor, config.vocab_size)` in `__init__`; `compute_logits` token-map branch **before** the int4-slice branch; `draft_token_map_head()` hook (only needed if our shared head is FP8 under `VLLM_FP8_HYBRID`; our `_dv_build` already rebuilds rows for marlin — reuse that BF16 row source) |
| `vllm/v1/worker/gpu/spec_decode/eagle/utils.py` hook | our MTP drafter load path (where `_dv_build`/lm_head sharing happens — `load_draft_model` in our speculator or `v1/spec_decode/llm_base_proposer.py` wiring) | call `load_draft_token_map(draft_model, vllm_config)` after the head is bound |
| eagle3/dflash/dspark/qwen3_5 model hunks | — | skip (not our model) |

### Cost model (computed, GB10 ruler 245 GB/s, b=1)

| Head option | Bytes/draft-step | ~time |
|---|---|---|
| full BF16 head (248320×2560) | 1271 MB | 5.19 ms |
| our int4 g128 65k slice (+scales) | 86.5 MB | 0.35 ms |
| recipe sparse: listed nvfp4 47.2 + scorer fp8 56.0 + gathered nvfp4 23.6 + basis 1.3 | 128.1 MB | 0.52 ms |

The sparse head costs ~0.17 ms/step more than our int4 slice (~1.0 ms/cycle at 6 draft steps) and buys **context-aware coverage**: 32,766 listed + 16,384 picked = 49,150 exact rows per token, with the picked set adapting to the hidden state (recovers acceptance on traffic the static BPE-prefix slice misses). Worth it iff acceptance gain ≳4%; measure acceptance length before/after on the same prompts. At batch>1 the scorer cost scales per row — hence 0014's switch back to the int4 head.

### Quality gates

- Lossless: target verifies full vocab; `-inf` outside subset only restricts proposals. GSM8K subset + needle + canary (§Quality gates).
- Acceptance-length regression check vs int4-slice baseline on multilingual/rare-token prompts (the dynamic rows' reason to exist).
- `draft_token_map` ids range-checked against `org_vocab_size`; EOS always included; TP1 asserted for dynamic rows.

---

## P2 companion — Patch 0014: draft-head-per-batch

**Status: (b) portable, small.** Recipe-local patch (no upstream PR). Gates the sparse token-map head by the number of rows in the draft step: `draft_token_map_max_rows=1` → token map only for single-request steps; the 65,536-row quantized head serves larger batches. "The sparse head's dynamic rows cost time per row: they pay with one request and not with six."

### Key hunks (verbatim)

Config (`vllm/config/speculative.py`):

```python
    draft_token_map_max_rows: int | None = Field(default=None, ge=1)
    """Use the `draft_token_map` head only for draft
    steps with at most this many rows (one per running request), and the
    drafter's other head above it. Its dynamic rows cost time per row, so they
    can pay with one request and not with six. None uses it at every batch size.
    Requires `draft_token_map` and a drafter that keeps a second head."""
```

```python
        if self.draft_token_map is None and self.draft_token_map_max_rows is not None:
            raise ValueError("draft_token_map_max_rows requires draft_token_map.")
```

Gate in `Qwen4ExpMTP.compute_logits`:

```python
        # Vllm#59740: a draft_token_map replaces the reduced vocabulary,
        # Up to draft_token_map_max_rows rows per step when that is set.
        if self.draft_vocab.token_ids is not None and self._use_token_map(
            hidden_states.shape[0]
        ):
            return self.draft_vocab.compute_logits(self.lm_head, hidden_states)
```

```python
    # --- the draft head per batch size
    def _use_token_map(self, rows: int) -> bool:
        """Whether a draft step of `rows` rows uses the draft_token_map head.

        Above draft_token_map_max_rows the step falls through to the reduced
        vocabulary head (QWEN4EXP_DRAFT_VOCAB rows, quantized by
        draft_lm_head_quantization). `rows` is the padded batch inside a CUDA
        graph, so each captured size takes one branch for good.
        """
        spec = getattr(self.vllm_config, "speculative_config", None)
        limit = getattr(spec, "draft_token_map_max_rows", None)
        use = limit is None or rows <= limit
        seen = self.__dict__.setdefault("_token_map_rows_logged", set())
        if limit is not None and rows not in seen:
            seen.add(rows)
            from vllm.logger import init_logger

            init_logger(__name__).info(
                "QWEN38 draft head for %d rows: %s",
                rows,
                "draft_token_map" if use else f"reduced vocabulary ({_draft_vocab_size()})",
            )
        return use
```

Cache-keeping fix in `draft_token_map_head` (both heads must coexist):

```python
        # Keep the reduced head's cache (with draft_token_map_max_rows
        # both heads serve); quantize_draft_rows left it without BF16 rows.
        kept = getattr(self, "_draft_vocab_cache", None)
        _, _, lo, hi, w = self._draft_rows(vocab)
        self._draft_vocab_cache = kept  # do not keep a full BF16 copy resident
```

### Port map

- `config/speculative.py`: field + validation (verbatim).
- `models/qwen3_8_flash_next/nvidia/mtp.py`: `_use_token_map(rows)` verbatim (rename the log tag; `_draft_vocab_size()` → our `VLLM_MTP_DRAFT_VOCAB` size helper). In `compute_logits`, order: **token-map branch (rows≤limit) → int4 slice branch (`_dv_build` head) → full head**. Our fork already keeps two heads (int4 slice + shared), so the "drafter that keeps a second head" requirement is satisfied.
- CUDA-graph note (verbatim from the patch): `rows` is the **padded** batch inside a graph — each captured size branches permanently. With confidence-stop's per-length single-request graphs, rows=1 graphs use the token map; the fallback-depth batch graphs use the int4 head. No dynamic branching inside a captured graph.
- Knob: `draft_token_map_max_rows: 1`.

---

## P3 — Patch 0010: RecoverSSM for Qwen GDN + PLE short conv (vllm#58863)

**Status: (b) large hand-port (GDN path matches our file layout) + (c) PLE-conv adaptation to our fork.** ~2,420 diff lines; 5 new files + config/runner/backend wiring. This is the lever that makes k=6 verify cheap: **no per-draft state snapshots** — one read-only checkpoint per window, a small fp32 per-token replay record, and a single post-sampling commit of the accepted prefix.

### Mechanism

1. **Verify** (`gdn_recoverssm_verify`): runs the speculative window (T = k+1 rows) against the checkpoint *without modifying it*. Per token it caches in one fp32 replay record `[HV, k+1, V+K+1]`: the delta-rule correction `c_t = beta_t·(v_t − S'_t k_t)` (V floats), the normalised key (K floats), and the decay `exp(g_t)` (1 float) — *the exact floats the verify kernel used*. GDN specifics vs the KDA original: scalar gate per value head `g = −exp(A_log)·softplus(a + dt_bias)`, q/k heads grouped over value heads (`HV//H`), optional in-kernel q/k L2-norm.
2. **Commit** (after sampling, outside the graph): `prepare_commit_plan_kernel` computes per-request commit length + destination blocks from accepted counts (and block table in align mode); `_commit_gdn_state_kernel` folds the accepted prefix with the verify step's own update so the committed state is **bit-for-bit** the per-token state: `h = fma(c_t, k_tᵀ, h·decay_t)`; `compact_conv_state_kernel` moves the accepted suffix of the extended short-conv window to the front of the destination block (and writes the block-boundary window in align mode).
3. **Metadata protocol**: every active decode row takes the spec path (a draft-less step is a T=1 window); spec state indices keep only the checkpoint column; `num_accepted_tokens` is forced to 1 during verify (the checkpoint already holds the accepted state); the real accepted counts drive the post-sampling commit. Uniform spec batches replay as FULL cudagraphs (`AttentionCGSupport.UNIFORM_BATCH`, null-state zero-length padding rows skipped by the kernel).
4. **PLE short conv** follows the same protocol (extended window in one state block, read at offset 0, compact after sampling) because the runner resets the shared `num_accepted_tokens` to 1 after each commit in align mode.

### Key hunks (verbatim)

Verify-kernel core update (`_gdn_recoverssm_verify_kernel`, per token t):

```python
        g = neg_A * sp
        beta = tl.sigmoid(
            tl.load(b_ptr + tok * stride_b_token + pid_hv, mask=valid, other=0.0).to(
                tl.float32
            )
        )
        if USE_QK_L2NORM:
            q = q * tl.rsqrt(tl.sum(q * q) + 1e-6)
            k = k * tl.rsqrt(tl.sum(k * k) + 1e-6)
        q = q * scale
        decay = tl.exp(g)
        new_state = state * decay
        corr = (v - tl.sum(new_state * k[None, :], 1)) * beta
        new_state = new_state + corr[:, None] * k[None, :]
        state = tl.where(valid, new_state, state)
        o = tl.sum(state * q[None, :], 1)
        tl.store(
            out_ptr + tok * stride_out_token + pid_hv * V + offs_v,
            o.to(out_ptr.dtype.element_ty),
            mask=valid & mask_v,
        )
        rec = rec_base + t * stride_replay_pos
        tl.store(rec + offs_v * stride_replay_dim, corr, mask=valid & mask_v)
        if pid_v == 0:
            tl.store(rec + (V + offs_k) * stride_replay_dim, k, mask=valid & mask_k)
            # the decay as multiplied here, so the commit replays this exact float
            tl.store(rec + (V + K) * stride_replay_dim, decay, mask=valid)
```

Commit fold (`_commit_gdn_state_kernel`):

```python
    # Forward over the accepted tokens with the verify step's own update, so the committed
    # state is the per-token state bit for bit (the decay and corr stored are the floats
    # the verify kernel used).
    h = s0
    for t in range(n):
        rec = rec_base + t * stride_replay_pos
        c = tl.load(rec + offs_v * stride_replay_dim, mask=mask_v, other=0.0)
        kk = tl.load(rec + (V + offs_k) * stride_replay_dim, mask=mask_k, other=0.0)
        decay = tl.load(rec + (V + K) * stride_replay_dim)
        h = tl.fma(c[:, None], kk[None, :], h * decay)
```

State shape/dtype extension (`QwenGatedDeltaNetAttention` in `qwen_gdn_linear_attn.py` — **same path in our fork**):

```python
    def _uses_gdn_recoverssm(self) -> bool:
        """One predicate for the replay state's shape, dtype and the attention
        backend."""
        from vllm.model_executor.layers.mamba.recoverssm_utils import uses_recoverssm

        return uses_recoverssm(self.cache_config, self.num_spec)
```

```python
        if self._uses_gdn_recoverssm():
            # per-token replay record [HV, spec_query_len, V + K + 1] fp32
            shapes = (
                *shapes,
                (
                    self.num_v_heads // self.tp_size,
                    self.num_spec + 1,
                    self.head_v_dim + self.head_k_dim + 1,
                ),
            )
        return shapes
```

```python
        # RecoverSSM verify replaces the per-draft snapshot path (Triton decode
        # only)
        self.use_gdn_recoverssm = self._uses_gdn_recoverssm()
        if self.use_gdn_recoverssm:
            self.gdn_decode_kernel = "triton"
            self.enable_fused_gdn_spec_decode = False
            self.enable_packed_recurrent_decode = False
```

Verify dispatch in the GDN forward (spec branch):

```python
            core_attn_out_spec = gdn_recoverssm_verify(
                self.A_log,
                a_spec,
                b_spec,
                self.dt_bias,
                query_spec,
                key_spec,
                value_spec,
                checkpoint_state=ssm_state,
                replay_cache=self_kv_cache[2],
                query_start_loc=spec_query_start_loc[: _n + 1],
                state_indices=spec_state_indices_tensor[:_n, 0],
                spec_query_len=self.num_spec + 1,
                use_qk_l2norm_in_kernel=True,
                # spec-only batch: write straight into the layer output
                out=(
                    core_attn_out[:num_actual_tokens].unsqueeze(0)
                    if verify_views
                    and mixed_qkv_non_spec is None
                    and query_spec.shape[1] == num_actual_tokens
                    else None
                ),
            )
            last_recurrent_state = None
```

Activation predicate (`recoverssm_utils.py`, new file):

```python
def uses_recoverssm(cache_config, num_speculative_tokens: int) -> bool:
    """True when this model instance runs RecoverSSM for its recurrent states.

    VllmConfig sets ``cache_config.use_recoverssm`` for every model whose recurrent
    states support it (Kimi-K3 KDA, Qwen GDN/PLE). Without speculative tokens there is
    nothing to recover, so the stock path runs."""
    return (
        bool(getattr(cache_config, "use_recoverssm", False))
        and num_speculative_tokens > 0
    )
```

Config selection (`config/vllm.py` `validate_mamba_cached_kernel`): `--use-replayssm` + architecture in `("KimiLinearForCausalLM","KimiK3ForConditionalGeneration","Qwen4ExpForCausalLM","Qwen4ExpForConditionalGeneration","Qwen4ExpMTP")` + `num_speculative_tokens > 0` → `cache_config.use_recoverssm = True` (renamed from `use_kda_recoverssm`); on Qwen archs the flag **requires** spec decoding (raises otherwise); stochastic rounding must be off. Spec-row classification shared by GDN+PLE builders (`recoverssm_metadata.py`):

```python
    query_lens = query_start_loc_cpu[: num_reqs + 1].diff()
    active_decode = (~is_prefilling_cpu[:num_reqs]) & (query_lens > 0)
    spec_mask = (num_decode_draft_tokens_cpu[:num_reqs] >= 0) | active_decode
    drafts = torch.full_like(num_decode_draft_tokens_cpu, -1)
    drafts[:num_reqs] = torch.where(spec_mask, 1, -1).to(drafts.dtype)
    return drafts, spec_mask.nonzero().flatten()
```

### New files (port whole)

| File | Lines | Content |
|---|---|---|
| `vllm/model_executor/layers/mamba/gdn/recoverssm_gdn.py` | 702 | verify kernel + `gdn_recoverssm_verify` (shape/stride validation via `recoverssm_require`) + `_commit_gdn_state_kernel` + `GDNRecoverSSMCommitContext` (ptr tables, plan buffers, `commit()`; BV=16 commit tiles — "about 13% more bandwidth than 32 on H200"; final-state launch before boundary launch) |
| `vllm/model_executor/layers/mamba/ops/recoverssm.py` | 200 | model-independent `prepare_commit_plan_kernel` + `compact_conv_state_kernel` (extracted from the KDA ops file) |
| `vllm/model_executor/layers/mamba/recoverssm_utils.py` | 37 | `uses_recoverssm`, `recoverssm_require`, `recoverssm_ptr_table` (int64 pointer table preserving uint64 bit patterns) |
| `vllm/v1/attention/backends/gdn_recoverssm.py` | 198 | `GDNRecoverSSMAttentionBackend`/`MetadataBuilder` wrapping the GDN builder; checkpoint-column state indices; `_ones` accepted counts; commit metadata incl. align-mode block table; `_cudagraph_support = UNIFORM_BATCH`; capture flag for dummy batches |
| `vllm/v1/attention/backends/ple_recoverssm.py` | 344 | same protocol for the PLE dilated short conv (`_PleConvCommit` + builder + backend) |

Plus edits: `config/cache.py` (`use_kda_recoverssm`→`use_recoverssm` rename), `config/compilation.py` (breakable-cudagraph PIECEWISE note), `model_executor/models/interfaces.py` (`MambaStateShapes` 3-tuple variant), `models/qwen4_exp/nvidia/model.py` + `mtp.py` (`SupportsReplaySSM`, `get_mamba_state_shape/dtype_from_config` append the fp32 replay record), `ple_layer.py` (`get_attn_backend` switch), `mamba_attn.py` (RecoverSSM bypasses the Mamba2 ReplaySSM ring workspaces), `v1/worker/gpu/model_states/mamba_hybrid.py` + `recoverssm.py` (`RecoverSSMState` activation + `reset()`), `cudagraph_utils.py` (mixed-mode capture guard + profiling-teardown `recoverssm.reset()`), KDA files (rename only).

### Port map to our fork

| Piece | Our target | Notes |
|---|---|---|
| GDN layer edits | `model_executor/layers/mamba/gdn/qwen_gdn_linear_attn.py` | **identical path** — apply hunks; our sm121 fork already runs Triton GDN decode, so forcing `gdn_decode_kernel="triton"` and disabling fused/packed-recurrent decode is consistent (verify those attrs exist under the same names in v0.33.0) |
| 5 new files | same paths | verbatim; Triton kernels are self-contained (sm121-safe: plain loads/stores, no TMA/wgmma) |
| model class hooks | `models/qwen3_8_flash_next/` model + MTP classes (`get_mamba_state_shape_from_config`, `get_mamba_state_dtype_from_config`, `SupportsReplaySSM`) | rename archs in `_QWEN4EXP_RECOVERSSM_ARCHS` to our registered architecture names |
| `use_recoverssm` config | `config/cache.py` + `config/vllm.py` | v0.33.0 is newer than the recipe base — **check whether the rename/KDA RecoverSSM already landed upstream**; if `use_recoverssm` exists, only add our archs to the selector |
| 3-tuple mamba state | `interfaces.MambaStateShapes`, `kv_cache_utils.py` mamba spec/page handling, `MambaSpec` | verify v0.33.0 accepts a third state tensor per mamba layer (KDA path uses it, so likely yes); page size grows by the replay record |
| commit hook | runner post-sampling path that already serves KDA (`model_states/recoverssm.py` `record_step` → `commit_recoverssm_state(num_accepted_tokens)` → align-mode postprocess) | our fork has the KDA machinery in base; wire GDN/PLE metadata into it |
| PLE conv | our PLE short-conv layer + `short_conv_attn` backend (locate in `models/qwen3_8_flash_next/`; `vllm_ple_mmap.py` is the n-gram **table**, not the conv) | (c) if our PLE conv layer/backend differs, adapt `ple_recoverssm.py` to it; the protocol is mandatory when GDN runs RecoverSSM in align mode (shared `num_accepted_tokens` reset to 1) |
| CPU `is_prefilling` mask | `CommonAttentionMetadata` in our runner | builder raises without it — verify our v0.33.0 metadata carries `is_prefilling` on CPU + `query_start_loc_cpu` |

### Memory cost (computed)

Replay record per GDN layer per state block: `HV·(k+1)·(V+K+1)·4 B` = 48·(k+1)·257·4 → **k=3: 192.8 KiB; k=6: 337.3 KiB** (×1.75). With 36 GDN layers: 7.1 MB/block (k=3) → 12.4 MB/block (k=6). Multiply by the mamba group's block count (align mode: per-token-block states; none mode: per-slot). The recipe fits this at `--gpu-memory-utilization 0.80` with k=6 — **re-check our KV/mamba budget after the port** (profile log line "KV cache ... tokens"). SSM state itself stays bf16 (`--mamba-ssm-cache-dtype bfloat16`): 1.57 MB/layer/slot vs 3.15 MB fp32.

### Quality gates

- Bit-exact commit: committed state must equal the per-token verify state bit-for-bit (the kernel replays stored floats; add a unit test comparing RecoverSSM commit vs a reference sequential GDN update on random windows, incl. boundary-crossing windows in align mode).
- Prefix-cache canary (cold vs warm identical answers) — align-mode boundary states are the risk area; needle @~131K; GSM8K subset.
- CUDA-graph capture with padded null rows; draft-less decode steps (T=1 windows); mixed prefill+decode batches fall back correctly.
- Interaction with confidence-stop: verify window length varies per step (1..k+1); the verify kernel masks `t < query_len` and the commit plan clamps to `query_len`, so variable depth is supported — but capture the per-length FULL graphs (see §Interactions).

---

## P4 — Patch 0009: skinny-gemm-rows

**Status: (b) if our fork has the SM121 skinny-GEMM planner; else (c)/skip.** Recipe-local. Plans the SM121 skinny BF16 GEMM for **every** row count up to the max planned, not just 1/2/4/8/16 — a k=6 single-request verify has **7 rows** (and confidence-stop produces 2..7), which otherwise falls back to `F.linear` → cuBLAS's SM80 WMMA kernel.

### Key hunk (verbatim, complete)

`vllm/models/qwen4_exp/nvidia/low_latency_gemm.py`:

```python
def _qwen38_fill_row_gaps(plans: dict[tuple[int, int], dict[int, SkinnyGemmConfig]]) -> None:
    # The plans cover 1, 2, 4, 8 and 16 rows, but a verify step at one request with k=4
    # has 5 rows (and the k=3 schedule 12, 20 or 24 at 3, 5 or 6 requests), so those steps fell back to
    # F.linear and cuBLAS's SM80 WMMA kernel. Fill every row count up to the largest planned one with the
    # next larger plan's tuning at the exact row count. QWEN38_SKINNY_FILL=0 turns this off.
    import dataclasses
    import os

    if os.environ.get("QWEN38_SKINNY_FILL", "1") == "0":
        return
    for plan in plans.values():
        planned = sorted(plan)
        for m in range(1, planned[-1] + 1):
            if m not in plan:
                plan[m] = dataclasses.replace(plan[next(p for p in planned if p > m)], num_rows=m)


_qwen38_fill_row_gaps(QWEN4_EXP_SM121_GEMM_PLANS)
```

### Port map

- Check `serve_tree/vllm/models/qwen3_8_flash_next/nvidia/low_latency_gemm.py` (or a shared module our MTP imports — base `mtp.py` calls `enable_qwen4_exp_low_latency_gemm(self, dtype)` in `__init__`). If present with `QWEN4_EXP_SM121_GEMM_PLANS`-style dicts: insert the function + call verbatim (rename env knob if desired, keep `QWEN38_SKINNY_FILL=0` escape hatch).
- If absent: (c) either port the whole `low_latency_gemm.py` planner from the recipe base (it is model-side Triton/skinny tuning, sm121-specific) or measure first — with k=6 the 7-row verify GEMM is on the critical path every cycle, so this is a required enabler for P1, not optional polish.
- Knob: `QWEN38_SKINNY_FILL` (default on). Quality: lossless (same math, different tiling); gate = GSM8K subset + bit-compare logits vs `F.linear` on random skinny inputs.

---

## P4 — Patch 0007: widen the QSA raw-key ring (vllm#54912)

**Status: (b) portable, near-verbatim; required for k=6 feasibility.** Our fork has the same file: `models/qwen3_8_flash_next/common/qsa_cache.py`.

### Mechanism

The raw-key ring must hold the open group's committed keys **plus every row a speculative step stores before acceptance is known** (`span = compress_ratio + k`), rounded up to whole groups; a rejected draft row must never overwrite a committed key needed to close the group. The base code *asserts* the minimal capacity divides the attention block size; the patch instead **widens** to the next multiple of `compress_ratio` that divides it, capped at `QSA_RING_MAX_WIDENING = 2`× minimal (every request holds one ring block for life, so a huge divisor must not be picked silently — e.g. 20 rows → 212 on block size 848 = 16·53), else raises with guidance. The ring joins the LCM that sets the scheduler block size (`kv_cache_utils.resolve_kv_cache_block_sizes`: `scheduler_block_size = math.lcm(*group_block_sizes)`).

### Key hunk (verbatim, complete function)

```python
# The ring may be widened past the minimal whole-group size by at most this
# factor. Widening keeps the scheduler LCM unchanged, but every request holds
# one ring block for its lifetime, so a large divisor must not be picked
# silently (e.g. 20 rows -> 212 on a block size of 848 = 16 * 53).
QSA_RING_MAX_WIDENING = 2


def qsa_ring_capacity(
    compress_ratio: int, num_speculative_tokens: int, block_size: int
) -> int:
    """Rows of the QSA raw-key ring for a given attention block size.

    The ring holds the open group's committed keys plus every row a
    speculative step stores before acceptance is known (``span``). Anything
    narrower lets a rejected draft row overwrite a committed key the next
    step needs to close the group, so ``span`` is a lower bound; a wider ring
    is slack. The ring is rounded up to whole groups, and a whole-group size
    that divides ``block_size`` is preferred so that adding the circular-buffer
    group does not increase the scheduler block size (the LCM over all
    groups). When the minimal size does not divide ``block_size``, the next
    multiple of ``compress_ratio`` that does is used, up to
    ``QSA_RING_MAX_WIDENING`` times the minimal size; beyond that a
    ``ValueError`` is raised rather than allocating a disproportionate ring.
    """
    span = compress_ratio + num_speculative_tokens
    minimal = compress_ratio * cdiv(span, compress_ratio)
    limit = min(block_size, QSA_RING_MAX_WIDENING * minimal)
    capacity = minimal
    while capacity <= limit:
        if block_size % capacity == 0:
            if capacity != minimal:
                logger.info_once(
                    "QSA ring widened from %d to %d rows so that it divides the "
                    "attention block size %d (num_speculative_tokens=%d).",
                    minimal,
                    capacity,
                    block_size,
                    num_speculative_tokens,
                )
            return capacity
        capacity += compress_ratio
    raise ValueError(
        f"QSA ring needs {minimal} rows for num_speculative_tokens="
        f"{num_speculative_tokens} (compress ratio {compress_ratio}), and no "
        f"multiple of {compress_ratio} up to {limit} divides the attention "
        f"block size {block_size}; choose a depth whose ring divides it"
    )
```

Call site (`QSAKeyStateCache.get_kv_cache_spec`): replace the `span/round_up/assert` block with `capacity = qsa_ring_capacity(self.compress_ratio, vllm_config.num_speculative_tokens, self.cache_config.block_size)`; `CircularBufferSpec(block_size=capacity, ...)` unchanged.

### k=6 feasibility (computed; read our actual `compress_ratio` from `qsa_cache.py`)

`capacity(compress_ratio, k, block_size)` with widening cap 2:

| cr | k=3 minimal | k=6 minimal | bs=16 | bs=32 | bs=64 | bs=128 | bs=848 |
|---|---|---|---|---|---|---|---|
| 4 | 8 | 12 | 8→8 / 12→16 | 8 / 16 | 8 / 16 | 8 / 16 | 8 / 16 |
| 8 | 16 | 16 | 16 / 16 | 16 / 16 | 16 / 16 | 16 / 16 | 16 / 16 |
| 16 | 32 | 32 | **fails** | 32 / 32 | 32 / 32 | 32 / 32 | **fails** (32,48,64 ∤ 848) |

So at cr=16 the attention block size must be a multiple of 32 (≥32); at cr=4/8, k=6 fits common block sizes via widening. If startup raises the ValueError, adjust k or the block-size layout — do not raise `QSA_RING_MAX_WIDENING` silently.

### Quality gates

Lossless (ring sizing only). Gate: long-context needle + rejection-heavy prompts (force low acceptance) with prefix caching on; assert no committed-key overwrite (the failure mode is subtle long-context corruption — the recipe's needle @131K is the canary).

---

## P4 — Patch 0013: avoid re-marking committed prompt-tail boundaries (vllm#62841)

**Status: (b) 4-line guard — but check first: merged upstream after the recipe's base, so v0.33.0 may already contain it (a).**

### Key hunk (verbatim, complete)

`vllm/v1/core/single_type_kv_cache_manager.py`, `MambaManager` (partial-block caching path):

```python
        source_block = blocks[block_idx]
        if source_block.is_null:
            return None
        # Already keyed here by a hit or an earlier step; re-caching would
        # mark it cached this step and defer every sibling that hits it.
        if source_block.block_hash_num_tokens == num_tokens:
            return None
```

### Port map / gates

- Our `v1/core/single_type_kv_cache_manager.py` `MambaManager`: grep for `block_hash_num_tokens == num_tokens` guard; if absent, insert at the same site (before `cache_partial_block`).
- Effect: prefix-cache hit latency (warm runs / shared-prefix siblings), relevant to our harness's warm 1-stream runs and the 6-stream aggregate. Lossless; gate = prefix-cache canary (same answer cold and warm) + mamba align-mode checkpoint correctness.

---

## Audit — Patch 0002: fp8-dense-and-draft-vocab

**Status: (a) mostly present — audit + small deltas.** Our `VLLM_FP8_HYBRID=1` ≈ recipe `QWEN38_FP8_DENSE=gdn,attn,shared,mtp,lm_head`; our `VLLM_MTP_DRAFT_VOCAB=ids.npy` 65k slice ≈ recipe `QWEN4EXP_DRAFT_VOCAB=65536` (recipe uses the contiguous prefix `[0,k)` — token ids as BPE-merge-order frequency proxy, no corpus; ours uses an explicit id slice, which is strictly more flexible).

### Mechanism + key hunks (verbatim essentials)

1. **FP8 dense cast at load** (`modelopt.py`): for layers the MIXED_PRECISION checkpoint leaves unquantized, `get_quant_method` returns `Fp8PerBlockOnlineLinearMethod()` (128×128 block FP8, the scheme FP8_PB_WO checkpoints store) when the prefix matches a group regex:

```python
_QWEN38_FP8_DENSE_PATTERNS = {
    "gdn": re.compile(r"\.linear_attn\.(in_proj_qkvz|out_proj)$"),
    "attn": re.compile(r"\.self_attn\.(qkv_proj|o_proj)$"),
    "shared": re.compile(r"\.mlp\.shared_expert\.(gate_up_proj|down_proj)$"),
}
```

Groups: `gdn,attn,shared,lm_head,mtp` (`mtp` allows the groups inside the drafter). **Routers, gates, hyper-connection mixes, `in_proj_ba`, the PLE layer, the indexer and embeddings stay BF16 whatever is set.** The indexer guard raises if the fused QKV+indexer linear would be cast:

```python
    if type(layer).__name__ == "Qwen4ExpQSAQKVIndexerLinear":
        raise ValueError(
            f"QWEN38_FP8_DENSE: {prefix} carries the indexer Q/K rows, which "
            "stay BF16; the attn group needs the unfused projections"
        )
```

2. **Unfused indexer when attn is FP8** (`qsa.py`):

```python
        self.fuse_indexer_projection = (
            vllm_config.lora_config is None and not _qwen38_fp8_dense_attn()
        )
```

3. **lm_head gets the quant config** (`model.py`): `ParallelLMHead(..., quant_config=self.quant_config if _fp8_head else None, ...)`.

4. **Reduced-vocab drafting** (`mtp.py`, credited Kai/2Wild, FR-Spec idea): `compute_logits` → `_reduced_vocab_logits(hidden_states, k)`: per-TP-rank rows `[lo,hi)` of the head inside `[0,k)`, matmul into a `[n,k]` buffer, all-reduce, scatter into full-width `[n,vocab]` filled `-inf`. **BF16 row rebuild from an FP8 head** (`_draft_rows`, the trick `draft_token_map_head` reuses):

```python
            if w is not None and w.dtype == torch.float8_e4m3fn:
                cols = int(self.config.hidden_size)  # weight may be stored transposed
                eye = torch.eye(cols, dtype=torch.bfloat16, device=w.device)
                wt = torch.empty((cols, hi - lo), dtype=torch.bfloat16, device=w.device)
                for c in range(0, cols, 256):
                    out = head.quant_method.apply(head, eye[c : c + 256])
                    wt[c : c + 256] = out[:, lo - start : hi - start]
                w = wt.t().contiguous()
                del eye, wt
```

Draft-only approximation; the target verifies every token over the full vocab → lossless.

### Audit checklist against our fork

- [ ] `VLLM_FP8_HYBRID` covers the same 5 groups (197 linears in the recipe); confirm GDN in/out proj, QSA qkv/o, shared experts, MTP dense, lm_head are block-FP8 and the exclusions (indexer Q/K rows, `in_proj_ba`, routers, PLE, embeddings) stay BF16.
- [ ] Our `indexer_qsa.py`: indexer projection **unfused** when attn is FP8 (equivalent of `fuse_indexer_projection=False`); otherwise the indexer rows get cast and QSA index quality silently degrades.
- [ ] Our `_dv_build` int4 head rebuilds rows from the FP8 head correctly (one-hot dequant equivalence above, or direct dequant with the block scales) — the marlin 3-tuple fix is already in.
- [ ] If our FP8 cast uses a different method class than `Fp8PerBlockOnlineLinearMethod`, keep ours — the recipe's hook is only needed where the cast is missing.
- Quality gates: GSM8K subset (the recipe's "scale trap" lesson: wrong-scaled weights still produce fluent text — only scored checks catch it); acceptance-length comparison vs BF16-dense baseline.

---

## Audit — Patch 0003: nvfp4 draft lm-head (vllm#59973, merged upstream)

**Status: (a) equivalent present (int4 marlin slice head); optional (b) upgrade.** The core `draft_lm_head_quantization` + `quantized_lm_head_copy` machinery is already in the recipe's *base* config (`base-vllm/vllm/config/speculative.py` has the field) — v0.33.0 very likely ships it. The patch's deltas are only:

1. `eagle/utils.py` `load_eagle_model`: a reduced-vocab drafter quantizes **its own rows** instead of a full-head copy:

```python
        quantization = speculative_config.draft_lm_head_quantization
        own_rows = quantization is not None and getattr(
            eagle_model, "wants_own_draft_rows", lambda _head: False
        )(target_lm_head)
        if quantization is not None and not own_rows:
            draft_head = quantized_lm_head_copy(target_lm_head, quantization)
...
        if own_rows:
            eagle_model.quantize_draft_rows(quantization)
```

2. `mtp.py` `quantize_draft_rows`: build a `ParallelLMHead(hi-lo, hidden)` over the draft rows, `quantized_lm_head_copy(rows, quantization)`, then **unregister the source reference** so the BF16 rows don't stay resident:

```python
        # vllm#59973 (e037067e) registers every copy against its source for
        # re-derivation on reload; that strong reference would keep these BF16
        # rows resident. The draft rows are not reloadable here, so unregister.
        olh._SOURCES.pop(self._draft_rows_q, None)
```

### Recommendation for our fork

Keep **int4 marlin** for the 65k batch head: evidence notes measure Marlin W4A16 at 91–96% of the GB10 ruler for M≤256 while NVFP4 GEMMs run 1.03–1.07× slower there; int4 g128 is 4.125–4.25 bpw vs NVFP4 4.5 bpw. NVFP4 becomes relevant only for the **token-map rows** (0011), where the recipe's `_Rows` nvfp4 path is the reference implementation. If we adopt `quantized_lm_head_copy` anywhere, port the `_SOURCES.pop` hygiene. `wants_own_draft_rows` also returns True when the shared head is non-BF16 (FP8) even at full vocab — relevant if we ever drop the slice.

---

## Patch 0001: PLE host-file gather (vllm#58815 + recipe preadv pool)

**Status: (a) decode-path staging architecture present in `vllm_ple_mmap.py` + (b) port the preadv pool/fadvise/dedup deltas (mostly a prefill/TTFT lever).** Recipe purpose: the 51.2 GB FP8 PLE n-gram table is **never resident**; rows are read per step from the checkpoint safetensors (page-cache served when warm), which is how a 123.6 GiB checkpoint fits a 121 GiB unified pool. Our mmap overlay already does file-backed gather + async pinned staging with prefetch/consume/prepare_inputs hooks — the same architecture as the patch's `stage_checkpoint_rows` in `model_state.prepare_inputs` behind a single stream sync.

### Mechanism + key hunks (verbatim essentials)

Step staging (`stage_checkpoint_rows`, called from `Qwen4ExpModelState.prepare_inputs`):

```python
def stage_checkpoint_rows(
    modules: list[Qwen4ExpNGramEmbedding],
    input_ids: torch.Tensor,
    query_start_loc: torch.Tensor,
    ngram_context: torch.Tensor,
) -> None:
    """Stage host-file-gather PLE rows for one step behind a single stream sync."""
    num_tokens = input_ids.shape[0]
    for module in modules:
        ids = module.compute_ngram_ids(input_ids, query_start_loc, ngram_context)
        module.ngram_embedding._host_ids[:num_tokens].copy_(ids, non_blocking=True)
    if input_ids.device.type != "cpu":
        torch.accelerator.current_stream().synchronize()
    for module in modules:
        module.ngram_embedding.stage_rows(num_tokens)
```

Row read with dedup + page-run fadvise + pool (`stage_rows` / `_read_rows`):

```python
            ids, inverse = ids.unique(return_inverse=True)
...
            shard = ids // self._shard_size
            local = ids - shard * self._shard_size
            page, row_bytes = mmap.PAGESIZE, out.shape[1]
            start = self._bases[shard] + local * row_bytes
            first, last = start // page, (start + row_bytes - 1) // page
            run = torch.ones_like(first, dtype=torch.bool)
            run[1:] = (first[1:] > last[:-1] + 1) | (shard[1:] != shard[:-1])
            fds, lows = self._fds_t[shard[run]].tolist(), first[run].tolist()
            # Queue every page read before the serial reads.
            for fd, lo, hi in zip(fds, lows, last[run.roll(-1)].tolist()):
                os.posix_fadvise(
                    fd, lo * page, (hi - lo + 1) * page, os.POSIX_FADV_WILLNEED
            )
            rows = self._rows[: ids.numel()]
            self._read_rows(
                rows.numpy(), self._fds_t[shard].tolist(), start.tolist(), row_bytes
            )
            torch.index_select(rows, 0, inverse, out=out)
...
        self._staging[:num_tokens].copy_(
            self._host_rows[:num_tokens], non_blocking=True
            )
```

```python
    # Below this many distinct rows the reads stay on the calling thread: a
    # decode step reads a few hundred rows, and dispatching them to a pool costs
    # more than reading them. Above it, explicit reads on a thread pool keep the
    # NVMe queue deep (cold 9k-token prefill 89 s -> 13 s on a GB10 with 64
    # Workers).
    _POOL_MIN_ROWS = int(os.environ.get("VLLM_PLE_FILE_GATHER_POOL_MIN_ROWS", "256"))
    _POOL_WORKERS = int(os.environ.get("VLLM_PLE_FILE_GATHER_WORKERS", "64"))
    _POOL_CHUNK_ROWS = 256
```

`_read_span` does `os.preadv(fd, [row], offset)` per row and raises on short reads. File binding: `accept_checkpoint_shard` keeps zero-copy uint8 views of loader shards; `bind_file_shards` (called from `process_weights_after_loading`) resolves each shard's **path + file offset via `/proc/self/maps`** (`_maps_entry`), opens fds, then drops the loader views. NVFP4 PLE tables are refused (per-row block scales not read from file); BF16/FP8 served as stored + `dequantize()`.

### Port map

- Our `serve_tree/vllm_ple_mmap.py`: keep our staging/prefetch/consume hooks; add (b) the **preadv ThreadPoolExecutor** (64 workers, 256-row chunks, `_POOL_MIN_ROWS=256` threshold), **fadvise WILLNEED page-run queuing**, and **`unique(return_inverse)` dedup + `index_select` scatter-back** if missing. These are the cold-prefill deltas (89 s → 13 s measured on GB10); decode reads a few hundred rows and stays on the calling thread.
- If our binding already uses mmap offsets directly, the `/proc/self/maps` trick is only needed when shard tensors come from the safetensors loader as file-backed views.
- **Scale trap (quality gate, verbatim from docs/memory-budget.md):** "The PLE tables are FP8 with a per-table `weight_scale`. A loader that reads the bytes without applying the scale produces wrong embeddings, and the model still writes fluent text. Only scored checks catch it." → our mmap gather must apply the per-table scale in `dequantize`; gate with GSM8K + arithmetic checks, not eyeballing.
- Knobs: `--engram-config '{"host_file_gather": true}'` (recipe) / our overlay's equivalent; `VLLM_PLE_FILE_GATHER_WORKERS=64`, `VLLM_PLE_FILE_GATHER_POOL_MIN_ROWS=256`.

---

## Recipe serve.args / serve.env — single-stream-speed-relevant settings

`recipe/serve.args` (verbatim values; launch.sh adds --host/--port):

| Setting | Value | Relevance to single-stream speed |
|---|---|---|
| `--speculative-config` | `{"method":"mtp","num_speculative_tokens":6,"draft_lm_head_quantization":"nvfp4","draft_confidence_threshold":0.7,"draft_confidence_fallback_depth":3,"draft_token_map":"/root/.cache/draft-token-maps/d22ff523….json","draft_token_map_dynamic_rows":16384,"draft_token_map_dynamic_rank":256,"draft_token_map_quantization":"nvfp4","draft_token_map_max_rows":1}` | the whole P1+P2 stack: k=6 max depth, confidence stop 0.7/3, sparse head with 16k dynamic rows, per-batch head switch |
| `--compilation-config` | `{"mode": 0, "cudagraph_mode": "FULL_DECODE_ONLY"}` | no torch.compile; FULL graphs for decode only — pairs with RecoverSSM UNIFORM_BATCH and confidence-stop per-length graphs |
| `--no-enable-flashinfer-autotune` | — | avoids the autotune boot lottery (evidence: no repeatable C1 gain, regressions reported) |
| `--use-replayssm` | — | selects RecoverSSM on Qwen archs (requires spec tokens) |
| `--mamba-ssm-cache-dtype` | `bfloat16` | halves GDN state traffic vs fp32 (replay record stays fp32) |
| `--kv-cache-dtype` | `fp8_e4m3` | KV capacity + long-ctx decode bandwidth |
| `--kv-cache-dtype-skip-layers` | `48` | keeps one full-attn layer's KV unquantized (quality-sensitive layer) |
| `--enable-prefix-caching` | — | mamba align mode; warm-run TTFT; needs 0013 guard |
| `--max-num-seqs` | `6` | fallback-depth regime boundary (>1 req → fixed depth 3) |
| `--max-num-batched-tokens` | `4096` | prefill chunk bound |
| `--gpu-memory-utilization` | `0.80` | leaves headroom for page cache (PLE reads) on the unified pool |
| `--max-model-len` | `262144` | context ceiling |
| `--tensor-parallel-size` / `--quantization` | `1` / `modelopt` | TP1 required by dynamic rows + confidence stop; MIXED_PRECISION checkpoint |
| `--engram-config` | `{"host_file_gather": true}` | PLE never resident (0001) |
| `--default-chat-template-kwargs` | `{"enable_thinking": false}` | harness runs thinking-off; reasoning-parser qwen3 + tool parser qwen3_xml for serving |

`recipe/serve.env` (verbatim):

```
HF_HUB_OFFLINE=1
TRANSFORMERS_OFFLINE=1
VLLM_ENGINE_READY_TIMEOUT_S=3600
PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
VLLM_PLE_FILE_GATHER_WORKERS=64
QWEN4EXP_DRAFT_VOCAB=65536
VLLM_USE_V2_MODEL_RUNNER=1
QWEN38_FP8_DENSE=gdn,attn,shared,mtp,lm_head
```

Speed-relevant: `VLLM_USE_V2_MODEL_RUNNER=1` (confidence stop + token map are V2-only), `QWEN38_FP8_DENSE` group list, `QWEN4EXP_DRAFT_VOCAB=65536` (batch-head rows), `VLLM_PLE_FILE_GATHER_WORKERS=64`, `expandable_segments` (fragmentation on the unified pool). Our equivalents: `VLLM_FP8_HYBRID=1`, `VLLM_DRAFTER_EXPERTS_FP8=1`, `VLLM_MTP_DRAFT_HEAD=int4`, `VLLM_MTP_DRAFT_VOCAB=ids.npy`.

## draft-token-maps.json — contents (verified locally)

- Flat JSON **list of 32,766 integers: exactly `0..32765`** — sorted, unique, a contiguous prefix of the 248,320-token vocabulary (BPE-merge-order frequency proxy, half the 65,536 draft vocab; no corpus needed).
- `sha256 = d22ff5232d12f6935add32541a2a447976349217e5b125669fab0e92e3e2a20b` — **matches the file name referenced by serve.args** (`/root/.cache/draft-token-maps/<sha256>.json`), so the local copy IS the runtime map (launch.sh verifies hash-to-name before installing it).
- At load, `load_draft_token_ids` appends EOS ids (generation_config: `[248046, 248044]`) and re-sorts/uniques → **32,768 listed rows**; the remaining ~215,552 ids are the dynamic-row candidate pool, of which 16,384 are picked per draft token by the rank-256 scorer.
- For our port: we can reuse this file as-is (ids are target-vocab ids of the same tokenizer) or regenerate a prefix of our `ids.npy` slice; the loader accepts any flat JSON list or SGLang `.pt`.

## Quality gates (recipe's, adopt for every port step)

From `results/2026-10-22-8e2beaa3/quality.json` + `bench/README.md`:

1. **GSM8K fixed 100-problem subset**, temp 0.6, top-p 0.95, thinking on, max 3072 tokens (cap-hit = wrong): recipe scored **99/100** (Wilson 95%: 94.55–99.82). "A score in the high 90s says the build is not broken; it does not resolve one-point differences."
2. Fixed checks: arithmetic 12/12, ten short tasks 9/10, **needle @~131K context**, **prefix-cache canary** (same answer cold and warm), truncation, smoke — all pass.
3. Speed harness: tonyd2wild `bench_categories.py` @6ad1c8f unchanged — 40 prompts/8 categories, temp 0, thinking off, max 900, streaming; decode tok/s = (completion−1)/(last−first token time); 1-stream = median of 3 runs' 40-prompt medians; 6-stream = median of 7 batch aggregates; **run the 6-stream harness twice, keep the second** (first batch after start is slower).
4. Lossless invariant for our fork: target-side outputs must be distribution-identical to no-speculation at temp 0 (greedy token-by-token compare on a fixed prompt set) — every lever here is draft-side/state-side, so this must hold exactly.

## Cross-patch interactions & verification checklist

1. **Confidence-stop exclusivity**: disable `enable_adaptive_verification` and `num_speculative_tokens_per_batch_size` when the threshold is set (validator enforces). Keep `index_share_for_mtp_iteration` on. Probabilistic draft + block rejection stay (PR head wires the same `sample_draft`).
2. **Graph capture matrix**: confidence-stop captures single-request verify graphs for query lens base+1..base+K (only num_reqs=1 except full-K and fallback depth); RecoverSSM adds UNIFORM_BATCH FULL support; 0014 branches heads by padded rows. Capture the cross-product on our fork and check replay dispatch for trimmed verifies (2..7 rows at k=6). Recipe runs all three together on its base, so the combination is proven there.
3. **k=6 enablers before k=6 flip**: 0009 (7-row verify GEMM plans) and 0007 (ring capacity at k=6) must land first, else the verify falls back to slow GEMM or startup raises.
4. **RecoverSSM + prefix caching**: align mode needs the boundary-state commit (second kernel launch) + 0013 guard + PLE conv protocol; run the canary and needle before/after.
5. **Memory**: re-profile after 0010 (replay record 12.4 MB/block at k=6 ×36 layers) and after 0011 (scorer ~56 MB + listed ~47 MB + gathered-row copies resident); recipe fits at 0.80 util.
6. **v0.33.0 upstream drift**: before porting, grep our tree for already-merged pieces — `draft_lm_head_quantization`/`quantized_lm_head_copy` (0003 core), `use_recoverssm` vs `use_kda_recoverssm` (0010 rename), the 0013 `block_hash_num_tokens` guard, `gpu_sync_debug.gpu_sync_allowed`, `kernels.linear` helpers for 0011. Port only the deltas.
7. **Order of work**: (1) 0008 + k=6 with 0009/0007 → measure cycle/acceptance; (2) 0011+0014 → measure acceptance on multilingual/rare-token prompts; (3) 0010 → measure state-traffic/cycle at k=6; (4) 0001 pool + audits. After each step: greedy lossless compare + GSM8K subset + the speed harness (twice for 6-stream).

## Files produced by this task

- `/home/sandbox/research/recipe-patches-spec.md` — this spec.
- No source files modified; recipe-src treated as read-only. All claims grounded in the local patch files, `base-vllm/` references, `pr-head/` speculator copies, `recipe/serve.*`, `recipe.yaml`, `results/`, `docs/`, and computed numbers (python).