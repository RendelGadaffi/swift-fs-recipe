#!/usr/bin/env python3
"""PLE row-quantization fidelity simulation (synthetic rows, exact e4m3/bf16/int8,
idealized block formats). Companion to research/accuracy-ple-ngram.md."""
import numpy as np

rng = np.random.default_rng(42)
N, D = 50_000, 160

def e4m3_grid():
    vals = [0.0]
    for e in range(16):
        for m in range(8):
            if e == 15 and m == 7:  # NaN in e4m3fn
                continue
            v = (2.0 ** (e - 7)) * (1 + m / 8) if e > 0 else (2.0 ** -6) * (m / 8)
            vals.append(v)
    return np.unique(vals)

G = e4m3_grid()  # max 448

def q_e4m3(x):
    a = np.clip(np.abs(x), 0, G[-1])
    i = np.clip(np.searchsorted(G, a), 1, len(G) - 1)
    lo, hi = G[i - 1], G[i]
    pick = np.where(a - lo <= hi - a, lo, hi)
    return np.sign(x) * pick

def q_bf16(x):
    u = np.asarray(x, dtype=np.float32).view(np.uint32)
    r = (u + 0x7FFF + ((u >> 16) & 1)) & np.uint32(0xFFFF0000)
    return r.view(np.float32).astype(np.float64)

def q_int8_row(x, scale_bf16=True):
    s = np.abs(x).max(axis=1, keepdims=True) / 127.0
    s = np.where(s == 0, 1.0, s)
    if scale_bf16:
        s = q_bf16(s)
    q = np.clip(np.round(x / s), -127, 127)
    return q * s

def q_int8_tensor(x):
    s = np.abs(x).max() / 127.0
    return np.clip(np.round(x / s), -127, 127) * s

def q_block(x, bits, block):
    nb = D // block
    xb = x.reshape(N, nb, block)
    s = np.abs(xb).max(axis=2, keepdims=True) / ((2 ** (bits - 1)) - 1)
    s = np.where(s == 0, 1.0, s)
    s = s.astype(np.float16).astype(np.float64)
    q = np.clip(np.round(xb / s), -(2 ** (bits - 1)), 2 ** (bits - 1) - 1)
    return (q * s).reshape(N, D)

E2 = np.array([0, .5, 1, 1.5, 2, 3, 4, 6])

def q_nvfp4(x):
    sg = np.abs(x).max() / 448.0 / 6.0
    nb = D // 16
    xb = x.reshape(N, nb, 16)
    sb = q_e4m3(np.abs(xb).max(axis=2, keepdims=True) / (6.0 * sg))
    sb = np.where(sb == 0, sg, sb)
    a = np.clip(np.abs(xb) / (sb * sg), 0, 6)
    i = np.clip(np.searchsorted(E2, a), 1, len(E2) - 1)
    pick = np.where(a - E2[i - 1] <= E2[i] - a, E2[i - 1], E2[i])
    return (np.sign(xb) * pick * sb * sg).reshape(N, D)

def metrics(x, xh):
    err = xh - x
    rel = np.sqrt((err ** 2).sum() / (x ** 2).sum())
    rowrel = np.sqrt((err ** 2).sum(1)) / np.maximum(np.sqrt((x ** 2).sum(1)), 1e-12)
    cos = (x * xh).sum(1) / np.maximum(np.linalg.norm(x, axis=1) * np.linalg.norm(xh, axis=1), 1e-12)
    return rel, rowrel.mean(), 1 - cos.mean(), np.quantile(rowrel, .99)

datasets = {
    "gaussian": rng.standard_normal((N, D)),
    "gauss+lognorm-norms": rng.standard_normal((N, D)) * np.exp(rng.normal(0, .7, (N, 1))),
    "heavy-tail(t7)": rng.standard_t(7, (N, D)) / np.sqrt(7 / 5),
}
fmts = {
    "bf16": q_bf16,
    "fp8 e4m3 per-TENSOR": lambda x: q_e4m3(x / (np.abs(x).max() / 448.0)) * (np.abs(x).max() / 448.0),
    "int8 per-ROW (bf16 scales)": q_int8_row,
    "int8 per-TENSOR": q_int8_tensor,
    "Q6_K-like (6bit/16blk)": lambda x: q_block(x, 6, 16),
    "Q4_K-like (4bit/32blk)": lambda x: q_block(x, 4, 32),
    "NVFP4-like (e2m1/16blk)": q_nvfp4,
}
print(f"{'dataset':22s} {'format':28s} {'relRMSE':>9s} {'rowRel':>8s} {'1-cos':>9s} {'p99row':>8s}")
for dn, x in datasets.items():
    for fn, f in fmts.items():
        m = metrics(x, f(x))
        print(f"{dn:22s} {fn:28s} {m[0]:9.5f} {m[1]:8.5f} {m[2]:9.6f} {m[3]:8.5f}")

print("\n--- memory math (bytes) ---")
rows, dim = 320_001_536, 160
n = rows * dim
GiB = 2 ** 30
for name, bpe in [("fp8/int8 rows", 1), ("bf16 rows", 2), ("Q8_0 (8.5bpw)", 8.5 / 8),
                  ("Q6_K (6.5625bpw)", 6.5625 / 8), ("Q5_1 (5.5bpw)", 5.5 / 8), ("IQ4_NL (4.5bpw)", 4.5 / 8)]:
    b = n * bpe
    print(f"{name:20s} {b:>15,.0f} B = {b/1e9:7.2f} GB = {b/GiB:7.2f} GiB")
scales = rows * 2
print(f"bf16 per-row scales  {scales:>15,.0f} B = {scales/1e9:7.3f} GB = {scales/GiB:7.2f} GiB")
print(f"int8+row-scales total{n+scales:>15,.0f} B = {(n+scales)/1e9:7.2f} GB")
print(f"bytes/token (16 rows): fp8/int8 {16*160}, bf16 {16*320}")
print(f"121 GiB pool - 66 GiB weights - 21 GiB KV = {121-66-21} GiB before OS/CUDA/staging")
print(f"check: 128 shards x 2,500,012 rows = {128*2_500_012:,} (target 320,001,536)")
print(f"check Q8_0 GGUF size: {rows*160//32*34:,} vs unsloth API 54,400,261,312")
print(f"check ukisai bf16 shard-file: 4 x 2,500,012 x 160 x 2 = {4*2_500_012*160*2:,} vs API 3,200,016,032 (delta=header)")
