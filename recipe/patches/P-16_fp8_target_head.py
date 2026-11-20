#!/usr/bin/env python3
"""P-16 (opt150): fp8 TARGET lm_head — env-gated VLLM_TARGET_HEAD_FP8=ptpc.

Reuses the fork's quantized_lm_head_copy machinery (eagle/utils.py precedent,
direction flipped): per-row e4m3 weight scales + dynamic per-token activation
scales (W8A8 PTPC), TritonFP8ScaledMMLinearKernel FORCED (P-11 lesson: the
default selector picks Humming whose utils import is absent on this fork).
Swap happens at the END of load_dflash_model — AFTER the drafter received the
bf16 original (sharing block above), so the draft head + P-13 context head +
batch>=2 fallback stay bf16. The target verifies full-vocab fp8 logits; the
only distribution change in the engine is the target head (clean attribution).

Gates (spec: research/opt150/fp8-target-head-spec.md):
  - env off (default) = exact baseline, zero behavior change
  - bf16 source head assert; VLLM_BATCH_INVARIANT must be unset (dequant path)
  - identity: fp8 weight dtype + weight_scale [N,1]; log line at load
  - accuracy battery BEFORE keeping: GSM8K-100 >=98 vs baseline, needles
    32k/128k, >=99% greedy token-match, delta-PPL <=1% (owner's 99% rule)
Expected: -2.65 ms/cycle (1.271 GB bf16 -> 0.636 GB fp8 head read per verify).
Rollback: env off (no checkpoint mutation).
Target: gpu/spec_decode/dflash/utils.py (in-tree; bake-check exact COPY dest).
"""
import ast
import pathlib
import py_compile
import shutil
import sys

ROOT = pathlib.Path(sys.argv[1]) if len(sys.argv) > 1 else pathlib.Path(
    "/home/rendel/flashstates-research/work/serve_tree/vllm/v1/worker")
TARGET = ROOT / "gpu/spec_decode/dflash/utils.py"
BAK = TARGET.with_suffix(".py.bak-20261120-p16")

HOOK = '''    # --- P-16 (opt150): fp8 TARGET lm_head, env-gated; draft keeps bf16 ---
    import os as _os
    _p16_mode = _os.environ.get("VLLM_TARGET_HEAD_FP8", "off").lower()
    if _p16_mode in ("ptpc", "fp8", "1", "true"):
        import logging
        import torch
        from vllm.config import set_current_vllm_config
        from vllm.model_executor.layers.quantization.online import fp8 as _ofp8
        from vllm.model_executor.layers.quantization.online.lm_head import (
            quantized_lm_head_copy,
        )
        from vllm.model_executor.kernels.linear.scaled_mm.triton import (
            TritonFP8ScaledMMLinearKernel,
        )
        _p16_log = logging.getLogger("vllm.opt150")
        assert target_lm_head is not None, "P-16: no target lm_head found"
        assert target_lm_head.weight.dtype == torch.bfloat16, \\
            "P-16 requires a bf16 target head (P-09 unpacked)"
        assert not _os.environ.get("VLLM_BATCH_INVARIANT"), \\
            "P-16: batch-invariant mode dequantizes (zero gain)"
        _p16_hd = getattr(vllm_config.model_config, "head_dtype", None)
        assert _p16_hd in (None, torch.bfloat16), \\
            f"P-16: head_dtype {_p16_hd} unsupported for a quantized head"
        _p16_orig = _ofp8.init_fp8_linear_kernel

        def _p16_forced(*a, **kw):
            kw["force_kernel"] = TritonFP8ScaledMMLinearKernel
            return _p16_orig(*a, **kw)

        with set_current_vllm_config(vllm_config):
            _ofp8.init_fp8_linear_kernel = _p16_forced
            try:
                _p16_head = quantized_lm_head_copy(target_lm_head, "fp8")
            finally:
                _ofp8.init_fp8_linear_kernel = _p16_orig
        assert _p16_head.weight.dtype == torch.float8_e4m3fn
        assert _p16_head.weight_scale.shape[0] == target_lm_head.num_embeddings
        assert _p16_head.weight_scale.shape[1] == 1
        # Drafter already holds the bf16 original (sharing block above).
        # Swap ONLY the target's reference(s).
        target_model.lm_head = _p16_head
        if target_language_model is not target_model:
            target_language_model.lm_head = _p16_head
        _p16_log.info(
            "P-16: TARGET lm_head -> fp8 ptpc (Triton forced); "
            "draft head stays bf16; weight_scale %s",
            tuple(_p16_head.weight_scale.shape))

'''


def main() -> None:
    s = TARGET.read_text()
    if "P-16 (opt150)" in s:
        print("P-16 already applied — no-op")
        return
    anchor = "    return dflash_model"
    assert s.count(anchor) == 1, f"anchor count {s.count(anchor)} != 1"
    if not BAK.exists():
        shutil.copy(TARGET, BAK)
    s = s.replace(anchor, HOOK + anchor)
    ast.parse(s)
    TARGET.write_text(s)
    py_compile.compile(str(TARGET), doraise=True)
    print("P-16 APPLIED: fp8 target head hook (env-gated, default OFF)")
    print("backup:", BAK.name)


if __name__ == "__main__":
    sys.exit(main())
