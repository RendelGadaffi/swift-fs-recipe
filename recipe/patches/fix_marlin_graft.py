#!/usr/bin/env python3
"""Complete the DGX marlin graft in the FlashStates serve tree.

Root cause of the 2026-11-19 13:02 UTC crash (and the latent MoE variant):
the op registrations were grafted to the DGX 19/29-arg compiled schemas, but
the Python call sites kept the fork's pre-act-order layout, shifting
workspace/wtype.id into the g_idx/perm slots of _C::marlin_gemm.

The Swift checkpoint is desc_act=False and ships NO g_idx tensors, so the
non-act-order convention (empty numel-0 int g_idx/perm, is_k_full=True) is
the correct runtime value — exactly what production iter6d passes.

Files touched (all under work/serve_tree/vllm, .bak-20261119-marlin backups):
  A MPLinearKernel.py   has_g_idx field, w_gidx_name plumbing, 4-tuple params
  B marlin.py           <- verbatim iter6d production version
  C 9 sibling kernels   4-tuple unpack (ignore w_gidx)
  D marlin_utils.py     prod apply_gptq_marlin_linear signature/call,
                        marlin_is_k_full / marlin_make_empty_g_idx /
                        marlin_sort_g_idx helpers, workspace existing= reuse
  E auto_gptq.py        has_g_idx + w_gidx_param_name at construction
  F _custom_ops.py      moe wrapper + fake: g_idx/perm/is_full_k slots
"""
import ast
import pathlib
import py_compile
import shutil
import sys

ROOT = pathlib.Path("/home/rendel/flashstates-research/work/serve_tree/vllm")
PORT = pathlib.Path("/home/rendel/flashstates-research/port/iter6d")
STAMP = "20261119-marlin"
backed_up = set()
touched = []


def bak(p):
    if p not in backed_up:
        shutil.copy2(p, str(p) + ".bak-" + STAMP)
        backed_up.add(p)


def edit(rel, old, new, count=1):
    p = ROOT / rel
    s = p.read_text()
    n = s.count(old)
    if n != count:
        sys.exit(f"FAIL {rel}: pattern found {n}x, expected {count}x:\n{old[:300]}")
    bak(p)
    p.write_text(s.replace(old, new))
    if rel not in touched:
        touched.append(rel)
    print(f"OK {rel}: {count} replacement(s)")


# ---- A. MPLinearKernel.py -------------------------------------------------
MPL = "model_executor/kernels/linear/mixed_precision/MPLinearKernel.py"
edit(MPL,
     "    group_size: int\n    zero_points: bool\n"
     "    out_type: torch.dtype | None = None\n",
     "    group_size: int\n    zero_points: bool\n"
     "    out_type: torch.dtype | None = None\n    has_g_idx: bool = False\n")
edit(MPL,
     "        w_zp_param_name: str | None = None,\n    ) -> None:\n"
     "        assert self.can_implement(c)\n",
     "        w_zp_param_name: str | None = None,\n"
     "        w_gidx_param_name: str | None = None,\n    ) -> None:\n"
     "        assert self.can_implement(c)\n")
edit(MPL,
     "        self.w_zp_name: str | None = w_zp_param_name\n",
     "        self.w_zp_name: str | None = w_zp_param_name\n"
     "        if c.has_g_idx:\n"
     "            assert w_gidx_param_name is not None\n"
     "        self.w_gidx_name: str | None = w_gidx_param_name\n")
edit(MPL,
     "        torch.Tensor | None,  # w_zp\n    ]:\n"
     "        return (\n"
     "            getattr(layer, self.w_q_name),\n"
     "            getattr(layer, self.w_s_name),\n"
     "            getattr(layer, self.w_zp_name or \"\", None),\n        )\n",
     "        torch.Tensor | None,  # w_zp\n"
     "        torch.Tensor | None,  # w_gidx\n    ]:\n"
     "        return (\n"
     "            getattr(layer, self.w_q_name),\n"
     "            getattr(layer, self.w_s_name),\n"
     "            getattr(layer, self.w_zp_name or \"\", None),\n"
     "            getattr(layer, self.w_gidx_name or \"\", None),\n        )\n")

# ---- B. marlin.py <- verbatim production ----------------------------------
p = ROOT / "model_executor/kernels/linear/mixed_precision/marlin.py"
bak(p)
p.write_text((PORT / "marlin.py.iter6d").read_text())
touched.append("model_executor/kernels/linear/mixed_precision/marlin.py")
print("OK marlin.py <- iter6d production version (verbatim)")

# ---- C. sibling kernels: 4-tuple unpack ------------------------------------
K = "model_executor/kernels/linear/mixed_precision/"
for f in ["conch.py", "cpu.py", "exllama.py", "machete.py", "rdna3_w4a16.py",
          "rdna_hybrid_w4a16.py", "triton_w4a16.py", "xpu.py"]:
    edit(K + f, "w_q, w_s, w_zp = self._get_weight_params(layer)",
         "w_q, w_s, w_zp, _ = self._get_weight_params(layer)")
edit(K + "cutlass.py", "w_q, w_s, _ = self._get_weight_params(layer)",
     "w_q, w_s, _, _ = self._get_weight_params(layer)")

# ---- D. marlin_utils.py -----------------------------------------------------
MU = "model_executor/layers/quantization/utils/marlin_utils.py"
s = (ROOT / MU).read_text()
lines = s.splitlines(keepends=True)
span = None
for n in ast.walk(ast.parse(s)):
    if isinstance(n, ast.FunctionDef) and n.name == "apply_gptq_marlin_linear":
        span = (n.lineno - 1, n.end_lineno)
if span is None:
    sys.exit("FAIL: apply_gptq_marlin_linear not found")

NEW_APPLY = '''def apply_gptq_marlin_linear(
    input: torch.Tensor,
    weight: torch.Tensor,
    weight_scale: torch.Tensor,
    weight_zp: torch.Tensor,
    g_idx: torch.Tensor,
    g_idx_sort_indices: torch.Tensor,
    workspace: torch.Tensor,
    wtype: ScalarType,
    output_size_per_partition: int,
    input_size_per_partition: int,
    is_k_full: bool,
    input_global_scale: torch.Tensor | None = None,
    bias: torch.Tensor | None = None,
    use_fp32_reduce: bool = USE_FP32_REDUCE_DEFAULT,
    input_dtype: torch.dtype | None = None,
) -> torch.Tensor:
    # qwen38-flash-dgx: signature mirrors production (iter6d); the MTP draft
    # head (nvidia/mtp.py) calls this positionally with that layout. The
    # compiled _C.marlin_gemm takes g_idx/perm after b_zeros and is_k_full
    # after size_k; the local _custom_ops.marlin_gemm wrapper accepts them
    # as trailing keywords and inserts them at those slots.
    from vllm import _custom_ops as ops

    reshaped_x = input.reshape(-1, input.shape[-1])
    out_shape = input.shape[:-1] + (output_size_per_partition,)

    padded_n, padded_k = marlin_repacked_nk(weight, wtype.size_bits)
    reshaped_x = marlin_pad_dim(reshaped_x, input_size_per_partition, padded_k)

    use_atomic_add = should_use_atomic_add_reduce(
        m=reshaped_x.size(0),
        n=padded_n,
        k=padded_k,
        device=input.device,
        dtype=input.dtype,
    )

    a_scales = None
    if input_dtype == torch.int8:
        assert wtype == scalar_types.uint4b8, (
            "W8A8-INT8 is not supported by marlin kernel."
        )
        reshaped_x, a_scales = marlin_quant_input(reshaped_x, input_dtype)
        a_scales = a_scales * input_global_scale
    elif input_dtype == torch.float8_e4m3fn:
        assert wtype == scalar_types.uint4b8, (
            "INT8 weight + FP8 activation is not supported by marlin kernel."
        )

        reshaped_x, a_scales = marlin_quant_input(reshaped_x, input_dtype)

    output = ops.marlin_gemm(
        reshaped_x,
        None,
        weight,
        bias,
        weight_scale,
        a_scales,
        None,
        weight_zp,
        workspace,
        wtype,
        size_m=reshaped_x.shape[0],
        size_n=padded_n,
        size_k=padded_k,
        use_atomic_add=use_atomic_add,
        use_fp32_reduce=use_fp32_reduce,
        is_zp_float=False,
        g_idx=g_idx,
        perm=g_idx_sort_indices,
        is_k_full=is_k_full,
    )

    output = marlin_unpad_output(output, output_size_per_partition, padded_n)
    return output.reshape(out_shape)
'''
bak(ROOT / MU)
a, b = span
s = "".join(lines[:a]) + NEW_APPLY + "".join(lines[b:])
(ROOT / MU).write_text(s)
print("OK marlin_utils: apply_gptq_marlin_linear -> prod signature + call")

# workspace upgrade + missing helpers, from the verbatim prod file
prod = (PORT / "marlin_utils.py.iter6d").read_text()
plines = prod.splitlines(keepends=True)


def pspan(name):
    for n in ast.walk(ast.parse(prod)):
        if isinstance(n, ast.FunctionDef) and n.name == name:
            return "".join(plines[n.lineno - 1:n.end_lineno])
    sys.exit(f"FAIL prod: {name} not found")


s = (ROOT / MU).read_text()
lines = s.splitlines(keepends=True)
for n in ast.walk(ast.parse(s)):
    if isinstance(n, ast.FunctionDef) and n.name == "marlin_make_workspace_new":
        a, b = n.lineno - 1, n.end_lineno
        break
else:
    sys.exit("FAIL: marlin_make_workspace_new not found")
s = "".join(lines[:a]) + pspan("marlin_make_workspace_new") + "".join(lines[b:])
lines = s.splitlines(keepends=True)
for n in ast.walk(ast.parse(s)):
    if isinstance(n, ast.FunctionDef) and n.name == "marlin_make_empty":
        ins = n.end_lineno
        break
else:
    sys.exit("FAIL: marlin_make_empty not found")
helpers = ("\n\n" + pspan("marlin_is_k_full") + "\n\n"
           + pspan("marlin_make_empty_g_idx") + "\n\n"
           + pspan("marlin_sort_g_idx") + "\n")
s = "".join(lines[:ins]) + helpers + "".join(lines[ins:])
(ROOT / MU).write_text(s)
touched.append(MU)
print("OK marlin_utils: workspace existing= reuse + 3 prod helpers added")

# ---- E. auto_gptq.py --------------------------------------------------------
AG = "model_executor/layers/quantization/auto_gptq.py"
edit(AG,
     "            group_size=self.quant_config.group_size,\n"
     "            zero_points=False,\n        )\n",
     "            group_size=self.quant_config.group_size,\n"
     "            zero_points=False,\n"
     "            has_g_idx=self.quant_config.desc_act,\n        )\n")
edit(AG,
     '            w_q_param_name="qweight",\n'
     '            w_s_param_name="scales",\n'
     '            w_zp_param_name="qzeros",\n        )\n',
     '            w_q_param_name="qweight",\n'
     '            w_s_param_name="scales",\n'
     '            w_zp_param_name="qzeros",\n'
     '            w_gidx_param_name="g_idx",\n        )\n')

# ---- F. _custom_ops.py: moe wrapper + fake ---------------------------------
CO = "_custom_ops.py"
edit(CO,
     "    thread_k: int = -1,\n    thread_n: int = -1,\n"
     "    blocks_per_sm: int = -1,\n) -> torch.Tensor:\n"
     "    return torch.ops._moe_C.moe_wna16_marlin_gemm(\n",
     "    thread_k: int = -1,\n    thread_n: int = -1,\n"
     "    blocks_per_sm: int = -1,\n"
     "    g_idx: torch.Tensor | None = None,\n"
     "    perm: torch.Tensor | None = None,\n"
     "    is_full_k: bool = True,\n) -> torch.Tensor:\n"
     "    # qwen38-flash-dgx: the compiled op inserts g_idx/perm after b_zeros\n"
     "    # and is_full_k after size_k (act-order support added upstream after\n"
     "    # v0.33.0). Swift checkpoint is desc_act=False -> empty g_idx/perm\n"
     "    # (numel 0), the linear path's marlin_make_empty_g_idx convention.\n"
     "    if g_idx is None:\n"
     "        g_idx = torch.empty(0, dtype=torch.int32, device=input.device)\n"
     "    if perm is None:\n"
     "        perm = torch.empty(0, dtype=torch.int32, device=input.device)\n"
     "    return torch.ops._moe_C.moe_wna16_marlin_gemm(\n")
edit(CO,
     "        global_scale,\n        b_qzeros,\n        workspace,\n"
     "        sorted_token_ids,\n",
     "        global_scale,\n        b_qzeros,\n        g_idx,\n        perm,\n"
     "        workspace,\n        sorted_token_ids,\n")
edit(CO,
     "        b_q_type.id,\n        size_m,\n        size_n,\n        size_k,\n"
     "        use_atomic_add,\n        use_fp32_reduce,\n        is_zp_float,\n"
     "        thread_k,\n        thread_n,\n        blocks_per_sm,\n    )\n",
     "        b_q_type.id,\n        size_m,\n        size_n,\n        size_k,\n"
     "        is_full_k,\n        use_atomic_add,\n        use_fp32_reduce,\n"
     "        is_zp_float,\n        thread_k,\n        thread_n,\n        blocks_per_sm,\n    )\n")
# fake impl for _moe_C::moe_wna16_marlin_gemm -> iter6d signature
edit(CO,
     "        global_scale: torch.Tensor | None,\n"
     "        b_qzeros: torch.Tensor | None,\n"
     "        workspace: torch.Tensor,\n"
     "        sorted_token_ids: torch.Tensor,\n",
     "        global_scale: torch.Tensor | None,\n"
     "        b_qzeros: torch.Tensor | None,\n"
     "        g_idx: torch.Tensor | None,\n"
     "        perm: torch.Tensor | None,\n"
     "        workspace: torch.Tensor,\n"
     "        sorted_token_ids: torch.Tensor,\n")
edit(CO,
     "        b_q_type: ScalarType,\n        size_m: int,\n"
     "        size_n: int,\n        size_k: int,\n"
     "        use_atomic_add: bool,\n        use_fp32_reduce: bool,\n"
     "        is_zp_float: bool,\n    ):\n",
     "        b_q_type: ScalarType,\n        size_m: int,\n"
     "        size_n: int,\n        size_k: int,\n"
     "        is_k_full: bool,\n        use_atomic_add: bool,\n"
     "        use_fp32_reduce: bool,\n        is_zp_float: bool,\n    ):\n")

# ---- verify -----------------------------------------------------------------
for rel in touched:
    p = ROOT / rel
    ast.parse(p.read_text())
    py_compile.compile(str(p), doraise=True)
print(f"SYNTAX OK: {len(touched)} files")
print("DONE")
