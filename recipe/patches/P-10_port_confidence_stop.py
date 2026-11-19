#!/usr/bin/env python3
"""Port recipe patch 0008 (confidence-stop, vllm#60068) + k=6 enablers
(0007 QSA ring widening, 0009 skinny-GEMM row fill) into the FlashStates fork.
Modes: RECON (print uncertain regions, no writes) | APPLY (patch + compile).
Lossless by construction: trimming only removes proposals; target verifies all.
"""
import ast
import pathlib
import py_compile
import re
import sys

ROOT = pathlib.Path("/home/rendel/flashstates-research/work/serve_tree/vllm")
MODE = sys.argv[1] if len(sys.argv) > 1 else "RECON"


def rd(rel):
    return (ROOT / rel).read_text()


def wr(rel, s):
    p = ROOT / rel
    bak = pathlib.Path(str(p) + ".bak-20261119-cs")
    if not bak.exists():
        bak.write_text(p.read_text())
    p.write_text(s)


def rep(s, old, new, n=1, tag=""):
    c = s.count(old)
    assert c == n, f"[{tag}] anchor count {c} != {n}: {old[:80]!r}"
    return s.replace(old, new)


if MODE == "RECON":
    sch = rd("v1/core/sched/scheduler.py")
    i = sch.find("def update_from_output")
    print("=== update_from_output head ===")
    print(sch[i:i + 1600])
    mr = rd("v1/worker/gpu/model_runner.py")
    for m in re.finditer(r"model_runner_output = ModelRunnerOutput\(", mr):
        a = mr.rfind("\n", 0, m.start() - 400)
        print("=== MRO site ===")
        print(mr[m.start() - 400:m.start() + 700])
    ar = rd("v1/worker/gpu/spec_decode/target_dependent_ar/speculator.py")
    i = ar.find("def propose")
    print("=== propose head ===")
    print(ar[i:i + 1500])
    sp = rd("v1/worker/gpu/spec_decode/speculator.py")
    m = re.search(r"^class \w+.*:", sp, re.M)
    print("=== base class line ===", m.group(0))
    lg = rd("models/qwen3_8_flash_next/nvidia/low_latency_gemm.py")
    i = lg.find("class SkinnyGemmConfig")
    print("=== SkinnyGemmConfig def ===")
    print(lg[max(0, i - 120):i + 400])
    sys.exit(0)

# ---------------- APPLY ----------------
# A. new file confidence_stop.py (verbatim, gpu_sync_debug exists in fork)
CS = '''# SPDX-License-Identifier: Apache-2.0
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
'''
p = ROOT / "v1/worker/gpu/spec_decode/confidence_stop.py"
assert not p.exists(), "confidence_stop.py already exists"
p.write_text(CS)
print("A confidence_stop.py created")

# B. config fields
s = rd("config/speculative.py")
s = rep(
    s,
    "    enable_adaptive_verification: bool = False",
    '''    draft_confidence_threshold: float | None = Field(default=None, gt=0.0, le=1.0)
    """While a single request is decoding, stop autoregressive drafting once its
    drafter top-1 probability falls below this threshold, treating
    num_speculative_tokens as the maximum depth. Requires
    draft_confidence_fallback_depth. SM121 GPUs, Model Runner V2 and methods
    'mtp', 'eagle' and 'eagle3' only."""

    draft_confidence_fallback_depth: int | None = Field(default=None, ge=1)
    """Fixed number of draft tokens used, without the confidence stop, whenever
    more than one request is decoding. Required with
    draft_confidence_threshold; usually the best fixed depth for the model."""

    enable_adaptive_verification: bool = False''',
    tag="B-fields",
)
wr("config/speculative.py", s)
print("B config fields added")

# C. validator in config/vllm.py
s = rd("config/vllm.py")
VALIDATOR = '''    def _verify_draft_confidence_threshold(self) -> None:
        spec = self.speculative_config
        if spec is None or spec.draft_confidence_threshold is None:
            if spec is not None and spec.draft_confidence_fallback_depth is not None:
                raise ValueError("draft_confidence_fallback_depth needs a threshold.")
            return
        from vllm.platforms import current_platform

        fallback = spec.draft_confidence_fallback_depth
        error = None
        mm = getattr(spec, "use_multi_module_mtp", False)
        if callable(mm):
            mm = mm()
        g4 = getattr(spec, "use_gemma4_mtp", False)
        if callable(g4):
            g4 = g4()
        if spec.method not in ("mtp", "eagle", "eagle3"):
            error = f"requires method 'mtp', 'eagle' or 'eagle3', got {spec.method!r}"
        elif mm or g4:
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

    def _maybe_override_dynamic_sd_cudagraph_mode(self) -> None:'''
s = rep(s, "    def _maybe_override_dynamic_sd_cudagraph_mode(self) -> None:", VALIDATOR, tag="C-method")
# call after the dynamic-SD override call in __post_init__
m = re.search(r"^(\s+)self\._maybe_override_dynamic_sd_cudagraph_mode\(\)\s*$", s, re.M)
assert m, "C-call anchor not found"
s = s[:m.end()] + f"\n{m.group(1)}self._verify_draft_confidence_threshold()" + s[m.end():]
wr("config/vllm.py", s)
print("C validator added + called")

# D. base speculator: class attr + ctor + sample_draft hook
s = rd("v1/worker/gpu/spec_decode/speculator.py")
m = re.search(r"^class DraftModelSpeculator\b.*:\s*$", s, re.M)
assert m, "D class anchor"
s = s[:m.end()] + '\n    confidence_stop: "DraftConfidenceStop | None" = None\n' + s[m.end():]
s = rep(
    s,
    "        self.max_num_reqs = self.scheduler_config.max_num_seqs",
    '''        self.max_num_reqs = self.scheduler_config.max_num_seqs
        threshold = self.speculative_config.draft_confidence_threshold
        if threshold is not None:
            from vllm.v1.worker.gpu.spec_decode.confidence_stop import (
                DraftConfidenceStop,
            )

            fallback_depth = self.speculative_config.draft_confidence_fallback_depth
            assert fallback_depth is not None
            self.confidence_stop = DraftConfidenceStop(
                threshold,
                fallback_depth,
                self.max_num_reqs,
                self.num_speculative_steps,
                device,
            )''',
    tag="D-ctor",
)
s = rep(
    s,
    "        logits = self.compute_draft_logits(hidden_states, spec_step_idx)",
    '''        logits = self.compute_draft_logits(hidden_states, spec_step_idx)
        if self.confidence_stop is not None:
            # Before sampling, which may scale the logits in place.
            self.confidence_stop.update(logits, draft_step)''',
    tag="D-sample",
)
wr("v1/worker/gpu/spec_decode/speculator.py", s)
print("D base speculator hooked")

# E. AR speculator
REL = "v1/worker/gpu/spec_decode/target_dependent_ar/speculator.py"
s = rd(REL)
if "from functools import partial" not in s:
    s = rep(s, "from __future__ import annotations", "from __future__ import annotations\n\nfrom functools import partial", tag="E-import") if "from __future__ import annotations" in s else "from functools import partial\n" + s
s = rep(
    s,
    '''        # With one speculative step there are no draft decode steps to update.
        if self.num_speculative_steps == 1:''',
    '''        # With one speculative step there are no draft decode steps to update.
        # Confidence-stop decides between steps: each step needs its own graph.
        if self.num_speculative_steps == 1 or self.confidence_stop is not None:''',
    tag="E-configure",
)
ROUND = '''        # Confidence-stop round decision (single decoding request only).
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
        # Each request produces exactly 1 token per draft generation step,
        # enabling FULL graph replay.
        decode_batch_desc, decode_batch_sync = dispatch_cg_and_sync_dp('''
s = rep(
    s,
    '''        # Each request produces exactly 1 token per draft generation step,
        # enabling FULL graph replay.
        decode_batch_desc, decode_batch_sync = dispatch_cg_and_sync_dp(''',
    ROUND,
    tag="E-round",
)
s = rep(
    s,
    '''            decode_batch_desc = self.decode_cudagraph_manager.specialize_spec_tokens(
                decode_batch_desc, num_speculative_tokens
            )''',
    '''            decode_batch_desc = self.decode_cudagraph_manager.specialize_spec_tokens(
                decode_batch_desc, num_draft_steps
            )''',
    tag="E-specialize",
)
s = rep(
    s,
    '''        decode_fn = (
            self._fused_multi_step_decode
            if self.supports_decode_metadata_update
            else self._multi_step_decode
        )''',
    '''        decode_fn = (
            self._fused_multi_step_decode
            if self.supports_decode_metadata_update
            else partial(self._multi_step_decode, confidence_stop=confidence_stop)
        )''',
    tag="E-decodefn",
)
s = rep(
    s,
    '''            input_batch.seq_lens_cpu_upper_bound,
            num_speculative_tokens,
        )
        self.on_multi_step_decode_end(num_reqs)''',
    '''            input_batch.seq_lens_cpu_upper_bound,
            num_draft_steps,
        )
        self.on_multi_step_decode_end(num_reqs)''',
    tag="E-call",
)
# _multi_step_decode: operate only within its body slice
a = s.find("    def _multi_step_decode(")
b = s.find("    def _fused_multi_step_decode(")
assert a != -1 and b != -1 and a < b, "E-slice anchors"
body = s[a:b]
body = rep(
    body,
    "        num_speculative_steps: int,\n    ) -> None:",
    '        num_speculative_steps: int,\n        confidence_stop: "DraftConfidenceStop | None" = None,\n    ) -> None:',
    tag="E-sig",
)
body = rep(
    body,
    "\n            self.current_draft_step.fill_(step)",
    '''
            # Wait only after building this step's metadata.
            if confidence_stop is not None and not confidence_stop.should_continue():
                return

            self.current_draft_step.fill_(step)''',
    tag="E-continue",
)
body = rep(
    body,
    '''                    num_speculative_steps=num_speculative_steps,
                )
''',
    '''                    num_speculative_steps=num_speculative_steps,
                )

            if confidence_stop is not None:
                confidence_stop.step_launched()
''',
    tag="E-launched",
)
body = body.rstrip() + "\n\n        if confidence_stop is not None:\n            confidence_stop.end_round()\n\n"
s = s[:a] + body + s[b:]
wr(REL, s)
print("E AR speculator hooked")

# F. model_runner trim (stats plumbing added after RECON of MRO sites)
s = rd("v1/worker/gpu/model_runner.py")
s = rep(
    s,
    '''            if self.adaptive_verification is not None:
                num_toks = self.adaptive_verification.get_num_tokens(
                    num_tokens_per_req, draft_tokens
                )
''',
    '''            if self.adaptive_verification is not None:
                num_toks = self.adaptive_verification.get_num_tokens(
                    num_tokens_per_req, draft_tokens
                )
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
''',
    tag="F-trim",
)
wr("v1/worker/gpu/model_runner.py", s)
print("F model_runner trim added")

# G. outputs/scheduler stats plumbing SKIPPED (metrics-only): trimmed
# placeholders roll back via the scheduler's output-derived num_rejected
# (num_draft_tokens - num_accepted), verified at scheduler.py ~2567. Aggregate
# acceptance is reported vs scheduled drafts (lower bound when early-stop
# fires); per-position detailed histograms still show the trim. tok/s unaffected.

# I. cudagraph capture sizes
s = rd("v1/worker/gpu/cudagraph_utils.py")
s = rep(
    s,
    '''        else:
            decode_query_lens = [self.decode_query_len]
''',
    '''        elif (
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
        else:
            decode_query_lens = [self.decode_query_len]
''',
    tag="I-lens",
)
s = rep(
    s,
    "        speculative_config = self.vllm_config.speculative_config\n",
    "        speculative_config = self.vllm_config.speculative_config\n        single_req_only_lens: set[int] = set()\n",
    tag="I-init",
)
s = rep(
    s,
    '''                    if (
                        rounded_num_tokens > max_decode_tokens
                        or rounded_num_tokens > max_cg_capture_size
                        or rounded_num_reqs > self.max_num_reqs
                    ):
                        continue''',
    '''                    if (
                        rounded_num_tokens > max_decode_tokens
                        or rounded_num_tokens > max_cg_capture_size
                        or rounded_num_reqs > self.max_num_reqs
                        or (
                            decode_query_len in single_req_only_lens
                            and rounded_num_reqs > 1
                        )
                    ):
                        continue''',
    tag="I-skip",
)
wr("v1/worker/gpu/cudagraph_utils.py", s)
print("I cudagraph capture sizes added")

# J. QSA ring widening (0007)
s = rd("models/qwen3_8_flash_next/common/qsa_cache.py")
if "init_logger" not in s:
    s = rep(s, "from vllm.config import CacheConfig, VllmConfig",
            "from vllm.config import CacheConfig, VllmConfig\nfrom vllm.logger import init_logger", tag="J-logimport")
    s = s.replace("from vllm.triton_utils import HAS_TRITON, tl, triton",
                  "from vllm.triton_utils import HAS_TRITON, tl, triton\n\nlogger = init_logger(__name__)", 1)
RING_FN = '''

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

'''
# insert before the class that contains get_kv_cache_spec (after imports block):
# anchor on first "class " line
m = re.search(r"^class ", s, re.M)
assert m, "J class anchor"
s = s[:m.start()] + RING_FN.lstrip("\n") + "\n" + s[m.start():]
# replace span/capacity/assert block
old_block = s[s.find("        span = self.compress_ratio + vllm_config.num_speculative_tokens"):]
end = old_block.find("        return CircularBufferSpec(")
assert end != -1, "J block end"
old_block = old_block[:end]
assert "assert" in old_block, "J assert expected in block"
s = s.replace(
    old_block,
    "        capacity = qsa_ring_capacity(\n"
    "            self.compress_ratio,\n"
    "            vllm_config.num_speculative_tokens,\n"
    "            self.cache_config.block_size,\n"
    "        )\n",
    1,
)
wr("models/qwen3_8_flash_next/common/qsa_cache.py", s)
print("J QSA ring widening added")

# K. skinny-GEMM row fill (0009)
s = rd("models/qwen3_8_flash_next/nvidia/low_latency_gemm.py")
assert "QWEN38NEXT_GEMM_PLANS" in s
FILL = '''

def _qwen38_fill_row_gaps(plans: dict[tuple[int, int], dict[int, SkinnyGemmConfig]]) -> None:
    # The plans cover 1, 2, 4, 8 and 16 rows, but a verify step at one request
    # with k=6 has 7 rows (and confidence-stop produces 2..7), which otherwise
    # falls back to F.linear and cuBLAS's SM80 WMMA kernel. Fill every row
    # count up to the largest planned one with the next larger plan's tuning
    # at the exact row count. QWEN38_SKINNY_FILL=0 turns this off.
    import dataclasses
    import os

    if os.environ.get("QWEN38_SKINNY_FILL", "1") == "0":
        return
    for plan in plans.values():
        planned = sorted(plan)
        for m in range(1, planned[-1] + 1):
            if m not in plan:
                plan[m] = dataclasses.replace(plan[next(p for p in planned if p > m)], num_rows=m)


_qwen38_fill_row_gaps(QWEN38NEXT_GEMM_PLANS)
'''
if "_qwen38_fill_row_gaps" not in s:
    s = s.rstrip() + "\n" + FILL
wr("models/qwen3_8_flash_next/nvidia/low_latency_gemm.py", s)
print("K skinny-GEMM row fill added")

# compile-check everything touched
touched = [
    "config/speculative.py", "config/vllm.py",
    "v1/worker/gpu/spec_decode/confidence_stop.py",
    "v1/worker/gpu/spec_decode/speculator.py",
    "v1/worker/gpu/spec_decode/target_dependent_ar/speculator.py",
    "v1/worker/gpu/model_runner.py",
    "v1/worker/gpu/cudagraph_utils.py",
    "models/qwen3_8_flash_next/common/qsa_cache.py",
    "models/qwen3_8_flash_next/nvidia/low_latency_gemm.py",
]
for rel in touched:
    p = ROOT / rel
    ast.parse(p.read_text())
    py_compile.compile(str(p), doraise=True)
print("ALL COMPILE OK:", len(touched), "files")
print("P1 PORT APPLIED: confidence-stop + ring widening + skinny fill")
print("Metrics note: aggregate acc = lower bound when early-stop fires (no num_verified plumbing)")
