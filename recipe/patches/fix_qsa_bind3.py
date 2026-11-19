import ast
import pathlib
import py_compile

p = pathlib.Path(
    "/home/rendel/flashstates-research/work/serve_tree/vllm/models/"
    "qwen3_8_flash_next/common/qsa_cache.py")
s = p.read_text()
bak = pathlib.Path(str(p) + ".bak-20261119-bind3")
if not bak.exists():
    bak.write_text(s)

old = """    def bind_kv_cache(self, kv_cache: torch.Tensor) -> None:
        super().bind_kv_cache(kv_cache)
        # qwen38-flash-dgx: QSA kernels index this cache flat per block;
        # a padded/overlay stride would corrupt silently. Refuse it.
        # (QSAKeyStateCache overrides bind and normalizes its own view.)
        if not kv_cache.is_contiguous():
            raise ValueError(
                "QSA compressed cache must be block-dense for flat slot "
                f"indexing; got shape={tuple(kv_cache.shape)} "
                f"strides={kv_cache.stride()}"
            )
"""
new = """    def bind_kv_cache(self, kv_cache: torch.Tensor) -> None:
        # qwen38-flash-dgx: the v0.33.0 allocator binds [B, H, N, C] views;
        # DGX QSA ops expect [B, N, 1, C]. With H == 1 and block-dense
        # storage the two are memory-identical — normalize before storing.
        if (
            kv_cache.ndim == 4
            and kv_cache.shape[1] == 1
            and kv_cache.shape[2] != 1
        ):
            kv_cache = kv_cache.squeeze(1).unsqueeze(2)
        super().bind_kv_cache(kv_cache)
        # QSA kernels index this cache flat per block; a padded/overlay
        # stride would corrupt silently. Refuse it.
        # (QSAKeyStateCache overrides bind and normalizes its own view.)
        if not kv_cache.is_contiguous():
            raise ValueError(
                "QSA compressed cache must be block-dense for flat slot "
                f"indexing; got shape={tuple(kv_cache.shape)} "
                f"strides={kv_cache.stride()}"
            )
"""
assert s.count(old) == 1, f"count {s.count(old)}"
p.write_text(s.replace(old, new))
ast.parse(p.read_text())
py_compile.compile(str(p), doraise=True)
print("BIND3 FIX OK")
