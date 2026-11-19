import ast
import pathlib
import py_compile

p = pathlib.Path(
    "/home/rendel/flashstates-research/work/serve_tree/vllm/_custom_ops.py")
s = p.read_text()
old = """    torch.ops._moe_C.moe_align_block_size(
        topk_ids,
        num_experts,
        block_size,
        sorted_token_ids,
        experts_ids,
        num_tokens_post_pad,
        expert_map,
        scatter_idx,
    )
"""
new = """    # qwen38-flash-dgx: the base image's compiled op takes 7 args (no
    # scatter_idx — that is a fork-added EP feature needing the fork's own
    # compiled kernel). Single-GPU serving never passes scatter_idx.
    if scatter_idx is not None:
        raise NotImplementedError(
            "moe_align_block_size scatter_idx is not supported by the DGX "
            "base image's compiled op (7-arg schema)."
        )
    torch.ops._moe_C.moe_align_block_size(
        topk_ids,
        num_experts,
        block_size,
        sorted_token_ids,
        experts_ids,
        num_tokens_post_pad,
        expert_map,
    )
"""
assert s.count(old) == 1, f"pattern count {s.count(old)}"
if not pathlib.Path(str(p) + ".bak-20261119-align").exists():
    pathlib.Path(str(p) + ".bak-20261119-align").write_text(s)
p.write_text(s.replace(old, new))
ast.parse(p.read_text())
py_compile.compile(str(p), doraise=True)
print("ALIGN FIX OK")
