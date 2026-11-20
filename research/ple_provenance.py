"""PLE provenance test: is our Qwen-base FP8 table the same table Swift ships?

Compares Swift bf16 PLE rows (ukisai W4A16 shard 28) against our dequantized
FP8 base rows (/models/ple-table-fp8). Frozen-table hypothesis: differences
are pure FP8 e4m3 rounding noise (~2.6% row RMSE). Trained-table hypothesis:
many rows differ far beyond the noise floor.

CPU-only, read-only mounts — safe beside the running server.
"""
import json
import struct
import sys
import glob

import torch
from safetensors import safe_open

SWIFT = "/models/ple-audit-swift/model-00028-of-00081.safetensors"
FP8_DIR = "/models/ple-table-fp8"


def header(path):
    with open(path, "rb") as f:
        n = struct.unpack("<Q", f.read(8))[0]
        return json.loads(f.read(n))


# 1. inventory both sides
sh = header(SWIFT)
swift_tensors = {k: v for k, v in sh.items() if k != "__metadata__"}
print("SWIFT shard tensors:")
for k, v in swift_tensors.items():
    print(" ", k, v["dtype"], v["shape"])

fp8_files = sorted(glob.glob(FP8_DIR + "/*.safetensors"))
fp8_map = {}   # tensor name -> file
scale_info = None
for p in fp8_files:
    h = header(p)
    for k, v in h.items():
        if k == "__metadata__":
            continue
        if "weight_scale" in k:
            scale_info = (p, k, v)
        if "ngram_embedding.shard" in k and k.endswith(".weight"):
            fp8_map[k] = p
print("FP8 shard tensors:", len(fp8_map), "scale:", scale_info)

# 2. pick the matching shard tensor(s) present in the Swift file
common = [k for k in swift_tensors if k in fp8_map]
assert common, f"no common shard tensors; swift={list(swift_tensors)[:4]} fp8={list(fp8_map)[:4]}"
print("comparing:", common)

with safe_open(SWIFT, framework="pt") as f:
    scale = None
    if scale_info:
        with safe_open(scale_info[0], framework="pt") as sf:
            scale = sf.get_tensor(scale_info[1]).to(torch.float32).item()
    print("global weight_scale:", scale)
    for name in common[:1]:  # one full shard = 2.5M rows is plenty
        swift_t = f.get_tensor(name)          # bf16 [2500012, 160]
        with safe_open(fp8_map[name], framework="pt") as ff:
            fp8_t = ff.get_tensor(name)       # f8_e4m3 [2500012, 160]
        assert swift_t.shape == fp8_t.shape, (swift_t.shape, fp8_t.shape)
        n = swift_t.shape[0]
        g = torch.Generator().manual_seed(42)
        idx = torch.cat([torch.arange(0, 10000), torch.randint(0, n, (10000,), generator=g)])
        sb = swift_t[idx].to(torch.float32)
        fb = fp8_t[idx].to(torch.float32)
        if scale is not None:
            fb = fb * scale
        diff = sb - fb
        row_norm = sb.norm(dim=1).clamp_min(1e-9)
        rel_rmse = diff.norm(dim=1) / row_norm
        # requantize Swift bf16 with our scale -> byte match vs stored FP8
        if scale is not None:
            rq = (sb / scale).clamp(-448.0, 448.0).to(torch.float8_e4m3fn)
            match = (rq.view(torch.uint8) == fp8_t[idx].view(torch.uint8)).float().mean().item()
        else:
            match = float("nan")
        print(f"\n=== {name} ({n} rows, sampled {len(idx)}) ===")
        print(f"row rel-RMSE: median={rel_rmse.median().item():.4f} "
              f"p90={rel_rmse.quantile(0.90).item():.4f} "
              f"p99={rel_rmse.quantile(0.99).item():.4f} "
              f"max={rel_rmse.max().item():.4f}")
        print(f"requant byte-match vs stored FP8: {match:.4%}")
        print(f"swift row-norm: median={row_norm.median().item():.4f}")
        med = rel_rmse.median().item()
        p99 = rel_rmse.quantile(0.99).item()
        if med <= 0.035 and p99 <= 0.09:
            print("VERDICT: CONSISTENT WITH FROZEN TABLE (pure FP8 rounding noise)")
        elif med <= 0.05:
            print("VERDICT: BORDERLINE — inspect distribution before concluding")
        else:
            print("VERDICT: TABLE MISMATCH — Swift table differs beyond FP8 noise")
