#!/usr/bin/env python3
"""Fix J insertion: place qsa_ring_capacity BEFORE any decorator block."""
import ast
import pathlib
import py_compile
import re

ROOT = pathlib.Path("/home/rendel/flashstates-research/work/serve_tree/vllm")
p = ROOT / "models/qwen3_8_flash_next/common/qsa_cache.py"
bak = pathlib.Path(str(p) + ".bak-20261119-cs")
s = bak.read_text()  # pristine pre-port copy

if "init_logger" not in s:
    assert s.count("from vllm.config import CacheConfig, VllmConfig") == 1
    s = s.replace(
        "from vllm.config import CacheConfig, VllmConfig",
        "from vllm.config import CacheConfig, VllmConfig\nfrom vllm.logger import init_logger",
        1,
    )
    assert s.count("from vllm.triton_utils import HAS_TRITON, tl, triton") == 1
    s = s.replace(
        "from vllm.triton_utils import HAS_TRITON, tl, triton",
        "from vllm.triton_utils import HAS_TRITON, tl, triton\n\nlogger = init_logger(__name__)",
        1,
    )

RING_FN = '''# The ring may be widened past the minimal whole-group size by at most this
# factor. Widening keeps the scheduler LCM unchanged, but every request holds
# one ring block for its lifetime, so a large divisor must not be picked
# silently (e.g. 20 rows -> 212 on a block size of 848 = 16 * 53).
QSA_RING_MAX_WIDENING = 2


def qsa_ring_capacity(
    compress_ratio: int, num_speculative_tokens: int, block_size: int
) -> int:
    """Rows of the QSA raw-key ring for a given attention block size.

    The ring holds the open group's committed keys plus every row a
    speculative step stores before acceptance is known (``span``). Anything
    narrower lets a rejected draft row overwrite a committed key the next
    step needs to close the group, so ``span`` is a lower bound; a wider ring
    is slack. The ring is rounded up to whole groups, and a whole-group size
    that divides ``block_size`` is preferred so that adding the circular-buffer
    group does not increase the scheduler block size (the LCM over all
    groups). When the minimal size does not divide ``block_size``, the next
    multiple of ``compress_ratio`` that does is used, up to
    ``QSA_RING_MAX_WIDENING`` times the minimal size; beyond that a
    ``ValueError`` is raised rather than allocating a disproportionate ring.
    """
    span = compress_ratio + num_speculative_tokens
    minimal = compress_ratio * cdiv(span, compress_ratio)
    limit = min(block_size, QSA_RING_MAX_WIDENING * minimal)
    capacity = minimal
    while capacity <= limit:
        if block_size % capacity == 0:
            if capacity != minimal:
                logger.info_once(
                    "QSA ring widened from %d to %d rows so that it divides the "
                    "attention block size %d (num_speculative_tokens=%d).",
                    minimal,
                    capacity,
                    block_size,
                    num_speculative_tokens,
                )
            return capacity
        capacity += compress_ratio
    raise ValueError(
        f"QSA ring needs {minimal} rows for num_speculative_tokens="
        f"{num_speculative_tokens} (compress ratio {compress_ratio}), and no "
        f"multiple of {compress_ratio} up to {limit} divides the attention "
        f"block size {block_size}; choose a depth whose ring divides it"
    )


'''

m = re.search(r"^class ", s, re.M)
assert m, "class anchor"
# walk back over decorators / comments / blanks preceding the class
lines = s[:m.start()].splitlines(keepends=True)
i = len(lines)
while i > 0 and (lines[i - 1].lstrip().startswith("@") or lines[i - 1].strip() == ""):
    i -= 1
insert_at = sum(len(l) for l in lines[:i])
s = s[:insert_at] + RING_FN + s[insert_at:]

# replace span/capacity/assert block
start = s.find("        span = self.compress_ratio + vllm_config.num_speculative_tokens")
assert start != -1
end = s.find("        return CircularBufferSpec(", start)
assert end != -1
old_block = s[start:end]
assert "assert" in old_block
s = s[:start] + (
    "        capacity = qsa_ring_capacity(\n"
    "            self.compress_ratio,\n"
    "            vllm_config.num_speculative_tokens,\n"
    "            self.cache_config.block_size,\n"
    "        )\n"
) + s[end:]

p.write_text(s)
ast.parse(s)
py_compile.compile(str(p), doraise=True)
print("J FIXED + COMPILE OK")

# also compile the last touched file the first run never reached
lg = ROOT / "models/qwen3_8_flash_next/nvidia/low_latency_gemm.py"
ast.parse(lg.read_text())
py_compile.compile(str(lg), doraise=True)
print("K COMPILE OK")

# sanity: ring math for our layout (cr=4, k=6, bs=1568)
import importlib.util
spec = importlib.util.spec_from_file_location("qsa_probe", p)
# cannot import (torch deps) — eval the function standalone
ns = {"cdiv": lambda a, b: (a + b - 1) // b}
fn_src = s[s.find("def qsa_ring_capacity"):s.find("\n\n\n", s.find("def qsa_ring_capacity"))]
class _L:
    def info_once(self, *a):
        print("RING:", a[0] % a[1:])
ns["logger"] = _L()
exec(fn_src, ns)
for k in (3, 6):
    print(f"k={k} cr=4 bs=1568 ->", ns["qsa_ring_capacity"](4, k, 1568))
