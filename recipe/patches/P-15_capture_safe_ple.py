#!/usr/bin/env python3
"""P-15: PLE capture-safe staging for FULL_AND_PIECEWISE cudagraphs.

Env-gated (VLLM_PLE_MMAP_CAPTURE_SAFE=1, requires VLLM_PLE_MMAP_PREFETCH=1);
default OFF = zero behavior change. Implements upstream-guard-specs Phase 1
P1-P5 (research/upstream-guard-specs.md:789-833) + R1 gate-evidence F3:

  P1 consume-only inside capture: the captured H2D reads ONLY the fixed
     graph_rows buffer; a prefetch miss raises at STAGING time (outside the
     graph, before replay) — never silent stale rows, never sync gather in
     a captured region.
  P2 single persistent fixed-address pinned graph_rows (the double-buffered
     slots stay upstream; a captured copy bakes its source address, so the
     replayed H2D must read one stable base).
  P3 graph_rows zero-initialized: dummy/capture runs bypass the prepare_inputs
     hook, so capture copies deterministic zeros (fixed-shape pinned H2D).
  P4 shape contract: stage job.n rows; zero-fill up to want_rows when given;
     n > want_rows or capacity overflow raises. Decode capture sizes need
     <= max_num_seqs*(k+1)*16 rows (1280 for 10x8x16); buffer = _SLOT rows.
  P5 all host waits (job done.wait) happen in stage_for_graph at
     prepare_inputs time, OUTSIDE any capture; the in-graph work is only
     the fixed-address H2D + output.copy_.

During FULL replay the op's Python does not execute — only the recorded
H2D from graph_rows runs; the hook refreshes graph_rows before every step.
PIECEWISE/eager steps keep the existing consume/sync path untouched.

Target: serve_tree/vllm_ple_mmap.py (ROOT overlay module — bake-check the
Dockerfile's exact COPY destination, dist-packages/vllm_ple_mmap.py).
"""
import ast
import pathlib
import py_compile
import shutil
import sys

ROOT = pathlib.Path(sys.argv[1]) if len(sys.argv) > 1 else pathlib.Path(
    "/home/rendel/flashstates-research/work/serve_tree")
TARGET = ROOT / "vllm_ple_mmap.py"
BAK = TARGET.with_suffix(".py.bak-20261120-capture")


def rep(s: str, old: str, new: str, n: int = 1) -> str:
    c = s.count(old)
    assert c == n, f"anchor count {c} != {n}: {old[:70]!r}"
    return s.replace(old, new)


def main() -> None:
    s = TARGET.read_text()
    if "stage_for_graph" in s:
        print("P-15 already applied — no-op")
        return
    if not BAK.exists():
        shutil.copy(TARGET, BAK)

    # A1: fixed-address graph staging buffer + capture-safe flag (P2, P3)
    s = rep(
        s,
        "        self._slot = 0\n",
        "        self._slot = 0\n"
        "        # P-15: capture-safe staging (env-gated; requires PREFETCH=1)\n"
        "        self._capture_safe = __import__(\"os\").environ.get(\n"
        "            \"VLLM_PLE_MMAP_CAPTURE_SAFE\", \"0\").lower() in (\"1\", \"true\", \"yes\")\n"
        "        # P2/P3: ONE fixed-address pinned buffer, zero-initialized for\n"
        "        # dummy/capture runs. Captured H2D copies bake the source base;\n"
        "        # the alternating slots above must never be a captured source.\n"
        "        self.graph_rows = (\n"
        "            torch.zeros((self._SLOT, inner.row_bytes),\n"
        "                        dtype=torch.uint8, pin_memory=True)\n"
        "            if self._capture_safe else None)\n"
        "        self._graph_staged = 0\n",
    )

    # A2: stage_for_graph — host-side refresh before every FULL replay (P1/P4/P5)
    s = rep(
        s,
        "        return rows.to(device, non_blocking=True)\n",
        "        return rows.to(device, non_blocking=True)\n"
        "\n"
        "    def stage_for_graph(self, want_rows: int = 0) -> None:\n"
        "        \"\"\"P-15: copy the ready prefetch rows into the FIXED graph_rows\n"
        "        buffer. Called from the prepare_inputs hook, OUTSIDE any graph.\n"
        "        All host waits live here (P5). A miss RAISES (P1): a missed\n"
        "        prefetch is a scheduling bug; replaying stale rows would be\n"
        "        silent corruption. want_rows=0 stages exactly job.n rows.\n"
        "        \"\"\"\n"
        "        job, self._pending = self._pending, None\n"
        "        if job is None or not job[\"done\"].wait(5.0) or not job[\"ok\"]:\n"
        "            _STATS[\"pf_miss\"] = _STATS.get(\"pf_miss\", 0) + 1\n"
        "            raise RuntimeError(\n"
        "                \"PLE capture-safe: prefetch miss at staging — refusing \"\n"
        "                \"to replay stale graph_rows (scheduling bug)\")\n"
        "        n = job[\"n\"]\n"
        "        cap = self.graph_rows.shape[0]\n"
        "        if n > cap or (want_rows and (n > want_rows or want_rows > cap)):\n"
        "            raise RuntimeError(\n"
        "                f\"PLE capture-safe: shape mismatch job={n} \"\n"
        "                f\"want={want_rows} cap={cap}\")\n"
        "        self.graph_rows[:n].copy_(\n"
        "            self.rows_t[job[\"base\"]:job[\"base\"] + n])\n"
        "        if want_rows > n:\n"
        "            self.graph_rows[n:want_rows].zero_()\n"
        "        self._graph_staged = max(n, want_rows)\n"
        "        _STATS[\"pf_hit\"] = _STATS.get(\"pf_hit\", 0) + 1\n",
    )

    # A3: _lookup_impl — capture-time branch reads ONLY graph_rows (P1/P2/P3)
    s = rep(
        s,
        "        got = consume(output.numel() // table.row_bytes, output.device)\n",
        "        if getattr(table, \"_capture_safe\", False) and \\\n"
        "                torch.cuda.is_current_stream_capturing():\n"
        "            # P-15 capture branch: fixed-address pinned H2D, no host\n"
        "            # waits, no data-dependent shapes. At replay only this\n"
        "            # recorded copy runs; the hook refreshes graph_rows first.\n"
        "            n = output.numel() // table.row_bytes\n"
        "            if n > table.graph_rows.shape[0]:\n"
        "                raise RuntimeError(\n"
        "                    f\"PLE capture-safe: capture rows {n} exceed \"\n"
        "                    f\"graph_rows cap {table.graph_rows.shape[0]}\")\n"
        "            got = table.graph_rows[:n].to(output.device, non_blocking=True)\n"
        "        else:\n"
        "            got = consume(output.numel() // table.row_bytes, output.device)\n",
    )

    # A4: prepare_inputs hook — stage after prefetch kicks off (outside graph)
    s = rep(
        s,
        "                    _PREFETCH.on = True\n"
        "                    try:\n"
        "                        layers[0]._ple_mmap_orig_forward_impl(\n"
        "                            None, ids, qsl, ctx)\n"
        "                    finally:\n"
        "                        _PREFETCH.on = False\n",
        "                    _PREFETCH.on = True\n"
        "                    try:\n"
        "                        layers[0]._ple_mmap_orig_forward_impl(\n"
        "                            None, ids, qsl, ctx)\n"
        "                    finally:\n"
        "                        _PREFETCH.on = False\n"
        "                    # P-15: refresh the fixed staging buffer BEFORE any\n"
        "                    # FULL replay of this step (host wait lives here).\n"
        "                    _tbl = layers[0].ngram_embedding.table\n"
        "                    if getattr(_tbl, \"_capture_safe\", False):\n"
        "                        _tbl.stage_for_graph()\n",
    )

    # A5: capture-safe requires the prefetch pipeline (loud config gate)
    s = rep(
        s,
        '        if _env_int("VLLM_PLE_MMAP_PREFETCH", 0):\n'
        "            table = PrefetchingMmapTable(mmap_table)\n",
        '        if _env_int("VLLM_PLE_MMAP_PREFETCH", 0):\n'
        "            table = PrefetchingMmapTable(mmap_table)\n"
        '        if __import__("os").environ.get("VLLM_PLE_MMAP_CAPTURE_SAFE", "0")'
        '.lower() in ("1", "true", "yes"):\n'
        "            if not isinstance(table, PrefetchingMmapTable):\n"
        "                raise RuntimeError(\n"
        '                    "VLLM_PLE_MMAP_CAPTURE_SAFE=1 requires '
        'VLLM_PLE_MMAP_PREFETCH=1")\n'
        "            logger.info(\"PLE capture-safe staging ENABLED \"\n"
        "                        \"(fixed graph_rows, consume-only in capture)\")\n",
    )

    ast.parse(s)
    TARGET.write_text(s)
    py_compile.compile(str(TARGET), doraise=True)
    print("P-15 APPLIED: capture-safe PLE staging (env-gated, default OFF)")
    print("backup:", BAK.name)


if __name__ == "__main__":
    sys.exit(main())
