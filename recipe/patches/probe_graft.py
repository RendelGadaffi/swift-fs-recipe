import inspect
import torch

import vllm._C_stable_libtorch  # noqa: F401  (dlopen only, no CUDA init)
import vllm._moe_C_stable_libtorch  # noqa: F401
from vllm import _custom_ops as ops
from vllm.scalar_type import scalar_types

CAST = ("Expected a value of type", "Unable to cast", "missing required argument",
        "too many positional arguments", "Schema error")


def verdict(tag, fn):
    try:
        fn()
        print(f"{tag}: returned without error (unexpected on CPU)")
    except Exception as e:
        msg = str(e)
        bad = any(s in msg for s in CAST)
        print(f"{tag}: {'FAIL schema/binding' if bad else 'OK past schema'} | {msg[:200]}")
        return not bad
    return True


ok = True
# 1. linear wrapper binding (prod-style call, empty g_idx/perm convention)
a = torch.randn(16, 128, dtype=torch.bfloat16)
wq = torch.zeros(16, 64, dtype=torch.int32)
sc = torch.ones(1, 64, dtype=torch.bfloat16)
empty = torch.empty(0, dtype=torch.int32)
ws = torch.zeros(1024, dtype=torch.int32)
ok &= verdict("LINEAR ops.marlin_gemm", lambda: ops.marlin_gemm(
    a, None, wq, None, sc, None, None, empty, ws, scalar_types.uint4b8,
    size_m=16, size_n=64, size_k=128,
    g_idx=empty, perm=empty, is_k_full=True))

# 2. moe wrapper binding (defaults fill g_idx/perm/is_full_k)
ok &= verdict("MOE ops.moe_wna16_marlin_gemm", lambda: ops.moe_wna16_marlin_gemm(
    a, None, torch.zeros(2, 16, 64, dtype=torch.int32), None,
    torch.ones(2, 1, 64, dtype=torch.bfloat16), None, None, None,
    ws, torch.zeros(32, dtype=torch.int32), torch.zeros(2, dtype=torch.int32),
    torch.zeros(1, dtype=torch.int32), torch.ones(16, dtype=torch.float32),
    moe_block_size=16, top_k=1, mul_topk_weights=False,
    b_q_type=scalar_types.uint4b8, size_m=16, size_n=64, size_k=128,
    use_atomic_add=False, use_fp32_reduce=True, is_zp_float=False))

# 3. apply_gptq_marlin_linear binds the MTP positional call layout
from vllm.model_executor.layers.quantization.utils.marlin_utils import (
    apply_gptq_marlin_linear, marlin_is_k_full, marlin_make_empty_g_idx,
    marlin_sort_g_idx, marlin_make_workspace_new)
sig = inspect.signature(apply_gptq_marlin_linear)
sig.bind(a, wq, sc, empty, empty, empty, ws, scalar_types.uint4b8, 64, 128, True)
print("APPLY signature binds mtp.py positional layout: OK")
assert marlin_is_k_full(False, False) is True
assert marlin_make_empty_g_idx(torch.device("cpu")).numel() == 0
g = torch.tensor([2, 0, 1], dtype=torch.int32)
gs, si = marlin_sort_g_idx(g)
assert gs.tolist() == [0, 1, 2] and si.tolist() == [1, 2, 0]
w = marlin_make_workspace_new(torch.device("cpu"))
w2 = marlin_make_workspace_new(torch.device("cpu"), existing=w)
assert w2.data_ptr() == w.data_ptr()
print("HELPERS is_k_full/empty_g_idx/sort_g_idx/workspace-reuse: OK")

# 4. MPLinearKernel plumbing
from vllm.model_executor.kernels.linear.mixed_precision.MPLinearKernel import (
    MPLinearLayerConfig)
c = MPLinearLayerConfig(full_weight_shape=(128, 64), partition_weight_shape=(128, 64),
                        weight_type=scalar_types.uint4b8, act_type=torch.bfloat16,
                        group_size=128, zero_points=False, has_g_idx=False)
print("CONFIG has_g_idx field: OK")

# 5. real checkpoint config + quant resolution (CPU, no weights)
from vllm.config import ModelConfig
mc = ModelConfig(model="/model", trust_remote_code=False, max_model_len=8192)
print("ARCH:", mc.architectures)
import json
qc = json.load(open("/model/config.json"))["quantization_config"]
from vllm.model_executor.layers.quantization import get_quantization_config
cfg = get_quantization_config(qc["quant_method"]).from_config(qc)
print("modules_in_block_to_quantize:", len(cfg.modules_in_block_to_quantize))
from vllm.model_executor.layers.linear import LinearBase

class Probe:
    pass

probe_layer = Probe()
probe_layer.__class__ = LinearBase  # isinstance gate only; real cfg drives resolution

for prefix in [
    "model.language_model.layers.0.linear_attn.in_proj_qkvz",
    "model.language_model.layers.0.mlp.experts.0.down_proj",
    "model.language_model.layers.0.mlp.shared_expert.down_proj",
    "lm_head",
]:
    try:
        m = cfg.get_quant_method(probe_layer, prefix)
        print(f"QUANT {prefix}: {type(m).__name__}")
    except Exception as e:
        print(f"QUANT {prefix}: EXC {type(e).__name__} {str(e)[:120]}")

print("PROBE", "PASS" if ok else "FAIL")
