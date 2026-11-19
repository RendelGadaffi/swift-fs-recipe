import ast
import pathlib
import py_compile

p = pathlib.Path(
    "/home/rendel/flashstates-research/work/serve_tree/vllm/models/"
    "qwen3_8_flash_next/common/qsa_cache.py")
s = p.read_text()
bak = pathlib.Path(str(p) + ".bak-20261119-catchup")
if not bak.exists():
    bak.write_text(s)

old = """        return CircularBufferSpec(
            block_size=capacity,
            num_kv_heads=1,
            head_size=self.head_size,
            head_size_v=0,
            dtype=self.dtype,
        )
"""
new = """        return CircularBufferSpec(
            block_size=capacity,
            num_kv_heads=1,
            head_size=self.head_size,
            head_size_v=0,
            dtype=self.dtype,
            # qwen38-flash-dgx: the fork's frontier checkpoint manager requires
            # every ring to declare how a mid-open-group resume continues.
            # QSA prefill pools completed groups from the ring as well as this
            # step's rows (qsa_compress_groups_with_ratio / qsa_pre_indexer),
            # so the restored ring is read by the prefill path -> "prefill".
            # (Under MTP the manager only accepts decode-only rings; frontier
            # + spec decode is therefore refused for this model until the
            # prefill path stops reading the ring.)
            resume_catchup="prefill",
            # group_size must be the compression ratio, not the capacity
            # (which grows with speculative lookahead).
            compression_ratio=self.compress_ratio,
        )
"""
assert s.count(old) == 1, f"count {s.count(old)}"
p.write_text(s.replace(old, new))
ast.parse(p.read_text())
py_compile.compile(str(p), doraise=True)
print("CATCHUP FIX OK")

q = pathlib.Path("/home/rendel/serve-flashstates.sh")
t = q.read_text()
old2 = "  --mamba-frontier-checkpoint\n"
new2 = "  --mamba-cache-mode align\n  --mamba-frontier-checkpoint\n"
assert t.count(old2) == 1, f"script count {t.count(old2)}"
q.write_text(t.replace(old2, new2))
print("ALIGN FLAG OK")
