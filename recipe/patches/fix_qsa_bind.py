import ast
import pathlib
import py_compile

p = pathlib.Path(
    "/home/rendel/flashstates-research/work/serve_tree/vllm/models/"
    "qwen3_8_flash_next/common/qsa_cache.py")
s = p.read_text()
bak = pathlib.Path(str(p) + ".bak-20261119-bind")
if not bak.exists():
    bak.write_text(s)

old = """    def bind_kv_cache(self, kv_cache: torch.Tensor) -> None:
        if kv_cache.ndim != 4 or kv_cache.shape[2] != 1:
            raise ValueError("QSA raw cache must be [blocks, block_size, 1, width]")
"""
new = """    def bind_kv_cache(self, kv_cache: torch.Tensor) -> None:
        # qwen38-flash-dgx graft: the v0.33.0 allocator binds [B, H, N, C]
        # views; with H == 1 that is memory-identical to the DGX
        # [B, N, 1, C] layout (the size-1 head dim is stride-neutral), so
        # normalize instead of refusing.
        if (
            kv_cache.ndim == 4
            and kv_cache.shape[1] == 1
            and kv_cache.shape[2] != 1
        ):
            dense = kv_cache.squeeze(1)
            if not dense.is_contiguous():
                raise ValueError(
                    "QSA raw cache view is not block-dense; the QSA kernels "
                    "index it flat per block"
                )
            kv_cache = dense.unsqueeze(2)
        if kv_cache.ndim != 4 or kv_cache.shape[2] != 1:
            raise ValueError("QSA raw cache must be [blocks, block_size, 1, width]")
"""
assert s.count(old) == 1, f"pattern count {s.count(old)}"
p.write_text(s.replace(old, new))
ast.parse(p.read_text())
py_compile.compile(str(p), doraise=True)
print("BIND FIX OK")
