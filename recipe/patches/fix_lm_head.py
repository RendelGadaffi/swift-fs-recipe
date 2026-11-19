#!/usr/bin/env python3
"""Un-pack the 8-bit GPTQ lm_head in swift-1.5-gb10 back to bf16 lm_head.weight.

Verified checkpoint facts (2026-11-19):
  lm_head.qweight I32 [640, 248320]   640 = hidden 2560 / PACK 4; out = vocab 248320
  lm_head.qzeros  I32 [20, 62080]     20 = 2560/128 groups; 62080 = 248320/4
  lm_head.scales  F16 [20, 248320]    [groups(in), vocab]
  config: quantization_config bits=4 (main model); lm_head packed INT8 g128 sym
  (hidden_size 2560, vocab_size 248320 — vocab_size lives in text_config)

Producer tool (source of truth for the layout):
/home/rendel/qwen3.8-Flash-DGX-UltraFast/recipe/tools/quantize_lm_head_int8.py
packs w [out, in] as:  q [in, out] row-major (uint8)
                       -> reshape [in/4, 4, out] -> permute(0,2,1) [in/4, out, 4]
                       -> int32 view = [in/4, out] = stored shape (640, 248320)
  q = clamp(round(w/scale) + 128, 0, 255), scale [groups(in), out]
  dequant: w = (q - 128) * scale  (lossless for packed int8 values)

The FlashStates fork's Qwen3_8FlashNextForCausalLM ParallelLMHead registers only
`lm_head.weight`, so fastsafetensors loading dies at 96%:
  ValueError: There is no module or parameter named 'lm_head.qweight'

The script rewrites shard 81 in place (original kept as .int8head.bak),
deletes lm_head.qweight/qzeros/scales, inserts lm_head.weight [248320, 2560]
bf16, and updates model.safetensors.index.json (total_size recomputed).

Run INSIDE the flashstates-spark:dev image with the model dir mounted:
  docker run --rm --entrypoint python3 -v /models/swift-1.5-gb10:/model \
    -v ~/flashstates-research/fix:/fix flashstates-spark:dev /fix/fix_lm_head.py /model
"""
import glob
import json
import os
import shutil
import sys
from pathlib import Path

import numpy as np
import torch
from safetensors.torch import load_file, save_file

GROUP = 128
PACK = 4  # uint8 per int32 (int8 GPTQ)


def unpack_int8(qweight, qzeros, scales):
    """Inverse of producer quantize(): packed int8 -> [out, in] bf16.

    Layout (producer): qweight int32 [in/4, out] == uint8 [in/4, out, 4] little-endian
    == producer's [in/4, 4, out] permuted to last-axis packing.
    """
    in_packed, out_f = qweight.shape          # [640, 248320]
    in_f = in_packed * PACK                    # 2560
    groups = in_f // GROUP                     # 20
    assert qzeros.shape == (groups, out_f // PACK), f"qzeros {tuple(qzeros.shape)}"
    assert scales.shape == (groups, out_f), f"scales {tuple(scales.shape)}"
    assert int(qzeros.max()) == 0x7F7F7F7F and int(qzeros.min()) == 0x7F7F7F7F, \
        "qzeros not all-127 (zp=128) pattern"

    # undo producer packing: [in/4, out, 4] uint8 (int32 LE view) -> [in/4, 4, out]
    u = qweight.numpy().view(np.uint8).reshape(in_packed, out_f, PACK)
    q = u.transpose(0, 2, 1).reshape(in_f, out_f)            # [in, out]
    w = (q.astype(np.float32) - 128.0) * np.repeat(
        scales.numpy(), GROUP, axis=0)[:in_f, :]              # [in, out]
    w = w.T                                                   # -> [out, in]
    return torch.from_numpy(np.ascontiguousarray(w)).to(torch.bfloat16)


def main():
    model = Path(sys.argv[1] if len(sys.argv) > 1 else "/model")
    idx_path = model / "model.safetensors.index.json"
    idx = json.loads(idx_path.read_text())
    wm = idx["weight_map"]
    lm = [k for k in wm if k.startswith("lm_head.")]
    if not lm:
        print("no lm_head.* packed tensors - checkpoint already converted")
        return
    shards = sorted({wm[k] for k in lm})
    print("lm_head tensors:", sorted(lm), "in shards:", shards)
    assert len(shards) == 1, "lm_head split across shards - handle manually"
    shard = shards[0]

    src = model / shard
    bak = src.with_suffix(".safetensors.int8head.bak")
    tensors = load_file(str(src))
    w = unpack_int8(tensors["lm_head.qweight"], tensors["lm_head.qzeros"],
                    tensors["lm_head.scales"])
    cfg = json.loads((model / "config.json").read_text())
    tc = cfg.get("text_config", cfg)
    rows, cols = tc["vocab_size"], tc["hidden_size"]
    assert w.shape == (rows, cols), f"shape {tuple(w.shape)} != ({rows},{cols})"
    print(f"lm_head.weight: {tuple(w.shape)} bf16, finite={bool(torch.isfinite(w).all())}, "
          f"absmax={float(w.abs().max()):.4f}, std={float(w.float().std()):.5f}")
    assert torch.isfinite(w).all()

    # Layout is pinned by the byte-exact round-trip gate in roundtrip_check.py:
    # quantize_lm_head_int8(w) reproduces the checkpoint's qweight/qzeros/scales
    # bit-for-bit. (Row/col skew heuristics are statistically vacuous at int8 scale
    # std and were removed as gates.)

    shutil.move(str(src), str(bak))
    for k in lm:
        tensors.pop(k, None)
    tensors["lm_head.weight"] = w.contiguous()
    save_file(tensors, str(src), metadata={"format": "pt"})
    for k in lm:
        wm.pop(k, None)
    wm["lm_head.weight"] = shard
    idx["metadata"]["total_size"] = sum(
        os.path.getsize(p) - (8 + int.from_bytes(open(p, "rb").read(8), "little"))
        for p in glob.glob(str(model / "model-*-of-*.safetensors")))
    idx_path.write_text(json.dumps(idx, indent=2) + "\n")
    print(f"wrote {src} (original kept at {bak.name}; delete .bak after a verified launch)")


if __name__ == "__main__":
    main()
