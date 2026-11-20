# Swift-FS on one DGX Spark — serving recipe

**Private research repo.** Serving recipe + measured attribution + bring-up
surgery + 150 tok/s roadmap for `Swift-Qwen3.8-Flash-Next` (arch
`Qwen4ExpForConditionalGeneration`: 36 GDN linear-attention layers + 12 full-attn
with QSA sparse indexer, 512-expert MoE top-10, 47.7 GiB PLE trigram table,
native MTP drafter) on **one NVIDIA DGX Spark** (GB10, sm_121, 121 GiB unified
LPDDR5x), via the FlashStates vLLM fork (v0.33.0 base + DGX model graft).

Not affiliated with or endorsed by NVIDIA, Qwen, vLLM, or FlashStates. Numbers
are this host's measurements, not promises. Lossless-only policy: the target
model verifies every drafted token; no lever here changes the output
distribution.

## Results (measured 2026-11-19/20, `bench/suite.py`, warm second runs)

Two serving modes, one switch (both lossless — the target verifies every token):

- **MTP mode (default, boot)** — native MTP drafter, k=6 + confidence-stop +
  context-aware NVFP4 draft head. Balanced champion: best prose/reasoning/
  concurrency, **+19% Dutch prose** over the pre-context-head config.
- **DFlash2 mode (opt-in)** — `incoai/Qwen3.8-Flash-Next-DFlash2` block drafter
  (0.6B, trained for this exact target)[25], k=7 (block 8). Structured champion:
  **counting 114.0 tok/s (≥100 goal met), code 99.9**. Costs prose/concurrency
  (full-block drafting has no confidence early-stop). First vLLM serving of this
  checkpoint on GB10 (upstream verified SGLang/GB300 only); required porting
  target-feature capture into the fork (P-12).

| workload | swift-prod | MTP mode (default) | DFlash2 mode (opt-in) |
|---|---|---|---|
| counting, best-case decode | 57.6 | 93.9 | **114.0** (+98% vs prod) |
| code | 57.1 | 78.3 | **99.9** (+75%) |
| prose | 32.4 | **40.3** | 31.8 |
| reasoning (thinking budget 200) | 101.1 | **151.3** | 118–144 (noisy) |
| chat | 39.2 | **46.6** | 45.9 |
| 4-stream aggregate | 79.7 | **93.4** | 71.3 |

Switch: stop the incumbent, then `bash ~/serve-flashstates-dflash.sh` (or
`serve-flashstates.sh` for MTP mode). Correctness gates pass on both; DFlash2
mode needles PASS at 21,704 and 100,904 prompt tokens (GDN-state rollback
without frontier checkpoints verified). Raw data:
[`bench/results/suite_results.jsonl`](bench/results/suite_results.jsonl)
(21 records). **Every gain is attributed to a reason and a method source in
[`ATTRIBUTION.md`](ATTRIBUTION.md)** — including the honest row: FlashStates'
own frontier-checkpoint feature contributes 0 tok/s today (prefix reuse is
blocked; its payoff is multi-turn TTFT, next project).

For context, the published community recipe for the NVFP4 sibling checkpoint on
one Spark reports 69.3 tok/s median / 41 prose / 91.9 at 6 streams
([salient-data/qwen38-next-dgx-recipe](https://github.com/salient-data/qwen38-next-dgx-recipe));
its 14 patches are vendored under `research/upstream-recipe/` as porting
reference. Targets: **≥100 tok/s single-stream — MET in DFlash2 structured mode
(counting 114.0); ≥150 — met on reasoning (151.3, MTP mode), structured ≥150
still research** — see [`docs/roadmap-150.md`](docs/roadmap-150.md).

## What makes it fast (summary)

1. **Private int4 Marlin draft head on a 65k vocab slice** — draft-head traffic
   1.27 GB → 84 MB per step; target head stays bf16/exact (+27% combined).
2. **FP8 drafter experts** (TRITON backend on sm_121) + **QSA index sharing**
   across MTP iterations (+2%).
3. **Confidence-stop + k=6** (recipe 0008): draft rounds end early when the
   drafter is unsure (+26% counting over k=3; QSA ring widened 12→16).
4. **Context-aware NVFP4 draft head** (recipe 0011/0014): 32,768 static +
   16,384 per-token context-picked rows, exact logits (+19% Dutch prose,
   +22% reasoning; −2% English structured — acceptance already ~99% there).
5. **DFlash2 block drafter, k=7** (opt-in mode): k tokens in ONE forward —
   counting 114.0 / code 99.9 (P-12 capture port + guard relaxation).
6. Bring-up surgery that makes the fork serve this checkpoint at all
   (marlin graft, QSA bind normalization, frontier ring declarations, …) —
   [`recipe/patches/PROVENANCE.md`](recipe/patches/PROVENANCE.md).

## Quickstart

Prerequisites: one DGX Spark (GB10, aarch64), NVIDIA driver + Docker with the
NVIDIA container runtime, ~100 GiB free memory, the checkpoint at
`/models/swift-1.5-gb10` (W4A16 AutoRound, bf16 lm_head — see
`docs/memory-budget.md` for the config surgery it needs), the PLE table at
`/models/ple-table-fp8`, the draft-vocab slice at `/draft-vocab/ids.npy`, and the
FlashStates fork tree built into `flashstates-spark:dev`
(`~/flashstates-research/work/Dockerfile.fs`; bring-up fixes in `recipe/patches/`).

```bash
# launch (MTP on; refuses if swift-prod/nemotron hold the pool)
SPEC=1 bash recipe/serve-flashstates.sh CONFIRM=1
# health: curl http://127.0.0.1:18010/v1/models  (~4-5 min load)

# benchmark (fixed suite, appends to /tmp/suite_results.jsonl)
python3 bench/suite.py my_tag

# boot default (user systemd unit; linger must be on; NO crash-restart)
cp recipe/swift-fs.service ~/.config/systemd/user/
systemctl --user daemon-reload && systemctl --user enable swift-fs.service

# fallback to the prod image (stop flashstates first)
bash recipe/serve-swift.sh
```

## Repo map

```
ATTRIBUTION.md            per-gain reasons + cited method sources (start here)
recipe/
  serve-flashstates.sh    verified launch script (run-1 winner config)
  serve-swift.sh          prod-image fallback launcher (gated)
  swift-fs.service        boot unit (oneshot, Restart=no)
  patches/                bring-up fix scripts + PROVENANCE.md (P-01..P-09)
bench/
  suite.py                fixed A/B harness (5 workloads + gate + conc4)
  results/                raw measurements (jsonl)
docs/
  throughput-research.md  4-stream research report (roofline, levers, sources)
  roadmap-150.md          path to 100/150: levers, guards, original methods
  accuracy-impact.md      precision audit of the whole stack + eval battery
  troubleshooting.md      bring-up collisions + OOM lesson + diagnostics
  memory-budget.md        the 121 GiB pool: who lives where, what OOMs
research/
  upstream-recipe/        salient-data patches (Apache-2.0, porting reference)
  *.json, *.md            spec-decode / sm121 / aggregate-scaling research
```

## Safety discipline (learned the hard way)

- **One infra flag at a time**, memory watched during load. Stacking six
  scheduler/allocator flags OOM-killed the container mid weight-load
  (`OOMKilled=true`, exit 137) and thrashed the host. The host survived; the
  lesson stuck. See `docs/troubleshooting.md`.
- **No crash-restart loops.** Launch-once semantics everywhere (docker
  `restart=no`, systemd `Restart=no`). A failed start stays dead.
- **Connection timeouts are not host death.** Check uptime / `docker inspect`
  before concluding anything about the box.
- **Equivalence gates** before keeping any graph/state change: greedy outputs +
  acceptance probes (upstream #53051/#49010-class bugs are silent).
- Nothing here touches firmware, clocks, or power. Worst case is a recoverable
  hang, not hardware damage.

## License

Apache-2.0 (see `LICENSE` + `NOTICE`). Upstream recipe patches vendored under
`research/upstream-recipe/` are Apache-2.0, © salient-data contributors, with
provenance in `UPSTREAM-PROVENANCE.md`.

## Sources

[25] https://huggingface.co/incoai/Qwen3.8-Flash-Next-DFlash2 — incoai DFlash2 trained drafter for Qwen3.8-Flash-Next (exact target)
