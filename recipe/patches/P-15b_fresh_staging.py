#!/usr/bin/env python3
"""P-15b: one-shot fresh staging — the eager capture-safe op reads graph_rows
instead of consume(). Fixes the P-15 double-gather: stage_for_graph takes the
pending job, so the op's consume() always missed (50% miss rate) and re-gathered
synchronously. Now: hook stages once (hit), op copies the staged fixed buffer
(one-shot _graph_fresh flag), no second gather. Capture branch unchanged.
Applies on top of P-15 (anchors match the P-15 output)."""
import ast
import pathlib
import py_compile
import shutil
import sys

ROOT = pathlib.Path(sys.argv[1]) if len(sys.argv) > 1 else pathlib.Path(
    "/home/rendel/flashstates-research/work/serve_tree")
TARGET = ROOT / "vllm_ple_mmap.py"
BAK = TARGET.with_suffix(".py.bak-20261120-p15b")


def rep(s, old, new, n=1):
    c = s.count(old)
    assert c == n, f"anchor count {c} != {n}: {old[:70]!r}"
    return s.replace(old, new)


s = TARGET.read_text()
if "_graph_fresh" in s:
    print("P-15b already applied — no-op")
    sys.exit(0)
assert "stage_for_graph" in s, "P-15 must be applied first"
if not BAK.exists():
    shutil.copy(TARGET, BAK)

# 1. staging sets the one-shot freshness flag
s = rep(
    s,
    "        self._graph_staged = max(n, want_rows)\n"
    '        _STATS["pf_hit"] = _STATS.get("pf_hit", 0) + 1\n',
    "        self._graph_staged = max(n, want_rows)\n"
    "        self._graph_fresh = True\n"
    '        _STATS["pf_hit"] = _STATS.get("pf_hit", 0) + 1\n',
)

# 2. init the flag
s = rep(
    s,
    "        self._graph_staged = 0\n",
    "        self._graph_staged = 0\n"
    "        self._graph_fresh = False\n",
)

# 3. op: capture-safe eager branch reads the staged buffer (one-shot)
s = rep(
    s,
    '        if getattr(table, "_capture_safe", False) and \\\n'
    "                torch.cuda.is_current_stream_capturing():\n",
    '        if getattr(table, "_capture_safe", False) and \\\n'
    "                torch.cuda.is_current_stream_capturing():\n",
)  # no-op anchor check (capture branch stays)
s = rep(
    s,
    "            got = table.graph_rows[:n].to(output.device, non_blocking=True)\n"
    "        else:\n"
    "            got = consume(output.numel() // table.row_bytes, output.device)\n",
    "            got = table.graph_rows[:n].to(output.device, non_blocking=True)\n"
    '        elif getattr(table, "_capture_safe", False) and \\\n'
    '                getattr(table, "_graph_fresh", False):\n'
    "            # P-15b: eager capture-safe step — the hook already staged this\n"
    "            # step's rows into the fixed buffer; copy them (no re-gather).\n"
    "            n = output.numel() // table.row_bytes\n"
    "            if n > table.graph_rows.shape[0]:\n"
    "                raise RuntimeError(\n"
    '                    f"PLE capture-safe: rows {n} exceed graph_rows cap")\n'
    "            if table._graph_staged < n:\n"
    "                # tail beyond staged rows is cudagraph padding (masked);\n"
    "                # zero it CPU-side (eager only) for determinism.\n"
    "                table.graph_rows[table._graph_staged:n].zero_()\n"
    "            got = table.graph_rows[:n].to(output.device, non_blocking=True)\n"
    "            table._graph_fresh = False\n"
    "        else:\n"
    "            got = consume(output.numel() // table.row_bytes, output.device)\n",
)

ast.parse(s)
TARGET.write_text(s)
py_compile.compile(str(TARGET), doraise=True)
print("P-15b APPLIED: one-shot fresh staging (no double gather)")
