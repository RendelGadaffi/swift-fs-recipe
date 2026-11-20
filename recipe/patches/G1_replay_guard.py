#!/usr/bin/env python3
"""G1 (opt150, R1 step 1): replay-side classification guard in run_fullgraph.

A FULL cudagraph is valid ONLY for a uniform decode batch (equal query length
per request, no prefill). The base gates classification at dispatch
(model_runner.py:1399-1411 decode_graph_eligible = not has_prefill), but a
misdispatch past that gate would replay baked decode shapes on wrong data —
silent corruption, vllm#53051/#55123 class. This assert fails loudly at the
replay boundary instead. Uniform decode: num_tokens = num_reqs x query_len,
so divisibility is the invariant; mixed/prefill batches break it. The
1-token-extension exception (prefill_runs_as_decode) is uniform q=1 and passes
correctly. Cost: one integer mod per replay (~ns). Rollback: revert the file.
Target: gpu/cudagraph_utils.py (in-tree; bake-check exact COPY destination).
"""
import ast
import pathlib
import py_compile
import shutil
import sys

ROOT = pathlib.Path(sys.argv[1]) if len(sys.argv) > 1 else pathlib.Path(
    "/home/rendel/flashstates-research/work/serve_tree/vllm/v1/worker")
TARGET = ROOT / "gpu/cudagraph_utils.py"
BAK = TARGET.with_suffix(".py.bak-20261120-g1")

GUARD = '''        # G1 (opt150): replay-side classification guard (#53051/#55123 class).
        # FULL graphs are uniform-decode-only; a mixed/prefill batch reaching
        # here would replay baked shapes on wrong data. Fail loudly.
        assert desc.num_reqs > 0 and desc.num_tokens % desc.num_reqs == 0, (
            f"FULL replay on non-uniform batch: tokens={desc.num_tokens} "
            f"reqs={desc.num_reqs} (prefill leak into FULL dispatch?)"
        )
'''


def main() -> None:
    s = TARGET.read_text()
    if "G1 (opt150)" in s:
        print("G1 already applied — no-op")
        return
    anchor = '        assert desc in self.graphs, f"No cudagraph for {desc}"\n'
    assert s.count(anchor) == 1, f"anchor count {s.count(anchor)} != 1"
    if not BAK.exists():
        shutil.copy(TARGET, BAK)
    s = s.replace(anchor, anchor + GUARD)
    ast.parse(s)
    TARGET.write_text(s)
    py_compile.compile(str(TARGET), doraise=True)
    print("G1 APPLIED: replay-side uniform-batch assert")


if __name__ == "__main__":
    sys.exit(main())
