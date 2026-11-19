import ast
import pathlib
import py_compile

p = pathlib.Path(
    "/home/rendel/flashstates-research/work/serve_tree/vllm/model_executor/"
    "layers/mamba/gdn/qwen_gdn_linear_attn.py")
s = p.read_text()
bak = pathlib.Path(str(p) + ".bak-20261119-gdn")
if not bak.exists():
    bak.write_text(s)


def rep(old, new, count=1):
    global s
    assert s.count(old) == count, f"count {s.count(old)} != {count}: {old[:100]!r}"
    s = s.replace(old, new)


rep("import functools\nimport itertools\n",
    "import functools\nimport inspect\nimport itertools\n")

rep("""        use_cp=use_cp,
        backend="flashinfer",
    )
""",
    """        use_cp=use_cp,
        # qwen38-flash-dgx: the base image's flashinfer predates the
        # backend= selector; pass it only when the signature accepts it.
        **(
            {"backend": "flashinfer"}
            if "backend"
            in inspect.signature(chunk_gated_delta_rule_fi).parameters
            else {}
        ),
    )
""")

p.write_text(s)
ast.parse(s)
py_compile.compile(str(p), doraise=True)
print("GDN FIX OK")
