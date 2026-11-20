import csv
import re
import subprocess

out = subprocess.run(
    ["nsys", "stats", "--report", "cuda_gpu_kern_sum", "--format", "csv",
     "/tmp/prof/dflash2_counting.nsys-rep"],
    capture_output=True, text=True).stdout
lines = out.splitlines()
start = next(i for i, l in enumerate(lines) if l.startswith("Time (%)"))
rows = list(csv.reader(lines[start:]))
hdr, data = rows[0], [r for r in rows[1:] if len(r) >= 9 and r[0]]
tot = sum(float(r[1]) for r in data)
print(f"TOTAL GPU kernel time in window: {tot/1e9:.2f}s")


def shortname(name):
    if "marlin_moe" in name:
        return "MARLIN_MOE_EXPERTS"
    if "gdn_decode" in name:
        return "GDN_DECODE_POST_CONV_MTP"
    if "marlin::Marlin" in name:
        m = re.findall(r"\(int\)(\d+)", name)
        return "MARLIN_DENSE_" + "x".join(m[:4])
    if "nvjet" in name:
        return "NVJET_" + name.split("nvjet_sm121_")[1][:30]
    if "gemvx" in name:
        return "CUBLAS_GEMV_BF16"
    if "fp8_blockwise" in name:
        return "CUTLASS_FP8_BLOCKWISE_DENSE"
    if "float_e4m3" in name:
        return "CUTLASS_FP8_SM120_drafter"
    if "wmma" in name:
        return "CUTLASS_WMMA_BF16_SMALL"
    if "s16816gemm_relu" in name:
        return "CUTLASS_BF16_BIG_RELU"
    if "topkGating" in name:
        return "MOE_TOPK_GATING"
    if "moe_sum" in name:
        return "MOE_SUM"
    if "moe_align" in name:
        return "MOE_ALIGN"
    if "act_and_mul" in name:
        return "SILU_MUL"
    if "conv1d" in name:
        return "CAUSAL_CONV1D_UPDATE"
    if "gather_rows_gemv_nvfp4" in name:
        return "CTX_HEAD_NVFP4_GEMV"
    if name.startswith("_qsa") or name.startswith("_hc"):
        return name[:42]
    if "triton" in name:
        return name[:55]
    if "elementwise" in name or "vectorized" in name:
        return "ELEMENTWISE"
    return name[:55]


agg = {}
for r in data:
    ns, inst, avg, med = float(r[1]), int(r[2]), float(r[3]), float(r[4])
    k = shortname(r[8])
    a = agg.setdefault(k, [0.0, 0, 0.0, 0.0])
    a[0] += ns
    a[1] += inst
    a[2] = max(a[2], avg)
    a[3] = max(a[3], med)
for k, (ns, inst, avg, med) in sorted(agg.items(), key=lambda x: -x[1][0])[:28]:
    print(f"{ns/tot*100:5.1f}% {ns/1e6:8.1f}ms inst={inst:6d} "
          f"avg~{avg/1000:7.1f}us med~{med/1000:7.1f}us  {k}")
