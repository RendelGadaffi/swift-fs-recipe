"""Offline fp8 per-tensor conversion of the DFlash2 drafter (draft-side, lossless).
Quantizes exactly the Linear-module 2D weights; codebooks/norms/conv kernels stay bf16.
Run inside the serving image (torch + safetensors), CPU-only.
"""
import json
import pathlib
import shutil

import torch
from safetensors.torch import load_file, save_file

SRC = pathlib.Path("/models/dflash2-qwen38")
DST = pathlib.Path("/models/dflash2-qwen38-fp8")
DST.mkdir(parents=True, exist_ok=True)

LINEAR_SUFFIXES = (
    "q_proj.weight", "k_proj.weight", "v_proj.weight", "o_proj.weight",
    "gate_proj.weight", "up_proj.weight", "down_proj.weight",
    "kernel_projection.weight",
)
# candidate_selector.hidden_projection is hardcoded quant_config=None in
# qwen3_dflash2.py:332 — it can never hold fp8 scales; keep it bf16 (1.3 MB).
EXTRA = {"fc.weight"}
FP8_MAX = 448.0  # float8_e4m3fn max

tensors = load_file(str(SRC / "model.safetensors"))
out = {}
nq = 0
saved_bytes = 0
for name, t in tensors.items():
    is_linear = name.endswith(LINEAR_SUFFIXES) or name in EXTRA
    if is_linear and t.dim() == 2:
        w = t.to(torch.float32)
        amax = w.abs().amax().clamp_min(1e-12)
        scale = amax / FP8_MAX
        q = (w / scale).clamp(-FP8_MAX, FP8_MAX).to(torch.float8_e4m3fn)
        out[name] = q
        out[name + "_scale"] = scale.reshape(1).to(torch.float32)
        nq += 1
        saved_bytes += t.numel()  # bf16 2B -> fp8 1B
    else:
        out[name] = t
save_file(out, str(DST / "model.safetensors"))

cfg = json.loads((SRC / "config.json").read_text())
cfg["quantization_config"] = {"quant_method": "fp8", "activation_scheme": "dynamic"}
(DST / "config.json").write_text(json.dumps(cfg, indent=2))
print(f"quantized {nq} linear tensors; saved {saved_bytes/1e6:.0f} MB/block-read")
print("kept bf16:", [k for k in tensors if k not in out or out[k].dtype != torch.float8_e4m3fn][:12], "...")
print("DST:", sorted(p.name for p in DST.iterdir()))
