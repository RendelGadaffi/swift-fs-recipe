# Precision levers: what actually moves BATCH-1 decode cycle time

Parent-completed 2026-11-20 (R5 subagent hit the model rate limit after writing
`final-report.json` + `cycle-math.json`; this deliverable completes its brief
with arithmetic verified against the checkpoint config on box).

**Frame:** DFlash2 counting cycle ≈ 70 ms at 114 tok/s (τ≈7.98). Weight-traffic
floor ≈ 23–26 ms/verify. 150 tok/s needs ≤53.2 ms at τ7.98. Bandwidth ruler:
240 GB/s measured-effective. Checkpoint dims (host-verified): 36 GDN layers
(48 v-heads × 128 k-dim × 128 v-dim state, conv kernel 4, 16 k-heads), 12
full-attn layers (2 kv heads × 256 head_dim), QSA budget 2048 / compress 4,
indexer 4 heads × 128 dim / 1 kv head, vocab 248320, hidden 2560, 512 experts
top-10 (moe_intermediate 640), W4A16 g128 (~4.03 bits/weight) + block-128 FP8
dense + bf16 lm_head.

## The table (ruthless version)

| lever | bytes saved / cycle | ms saved @240GB/s | accuracy verdict + gate | recommendation |
|---|---|---|---|---|
| **fp8 KV (e4m3)** | short ctx (200 tok): 2.4 MB; 128k ctx w/ QSA cap: ~29 MB | **0.01 ms short; ≤0.12 ms @128k** | GATED (FA3 accum-bug history; QSA Triton dequant path needs FP32-accum audit — accuracy-kv-state.md) | **SKIP for speed.** KV read = 12 layers × 2 kv × 256 × 2B = 24,576 B/token; QSA caps selected reads at budget 2048 → 50 MB/verify even at 128k. Capacity lever, not a batch-1 time lever |
| **bf16 GDN state** | T=8 verify: 1019→510 MB (1 read + 8 per-token checkpoint writes, halved) | **2.12 ms floor @B=1** (corrected 2026-11-20: was 0.47 ms under a single-token assumption; GDN report §0) | GATED — no controlled fp32-vs-bf16 A/B at 128k+ anywhere; INT8 sibling collapse 81→41% GSM8K (vllm#55196) proves delta-rule compounding | SKIP unless bundled: 0.7% of cycle for a real drift risk. State = 48×128×128 fp32 × 36 layers = 113.2 MB/req (matches 0.109 GiB/slot audit); conv state 4.4 MB negligible |
| **fp8/int8 PLE rows** | ~1.25 KB/token | **~0.000005 ms** | SAFE-with-scale-check (provenance verified frozen; Q5–Q6 class) | **Speed: zero.** int8 per-row repack is an ACCURACY lever (4× fidelity, same footprint), not a speed lever |
| **W4A8 / fp8 activations** | ~6 MB (M=8 activations across 48 layers) | **~0.025 ms** | draft-side n/a; target-side GATED | SKIP at batch 1 — activations are noise vs 6 GB weights. Prefill/compute-bound lever only |
| **fp8 lm_head (TARGET)** | 0.636 GB (1.271→0.636 GB/verify) | **2.65 ms** | GATED — target-side: per-channel fp8 or int8, NOT per-tensor (outlier risk); full battery B1–B4 + ≥99% greedy token-match | **CANDIDATE.** Head read = 5.29 ms = 21% of the 25 ms floor. ~3.8% cycle → counting ~118. Verification needs full-vocab logits (rejection correction), so sparsifying the TARGET head is not free — precision reduction is the only head lever here |
| **fp8 DFlash2 drafter (DRAFT-side)** | 0.6 GB/block (1.2→0.6 GB) | **2.5 ms** | **LOSSLESS by construction** (target verifies); acceptance may dip — measure B5 | **DO IT.** Cheapest real ms on the board: online fp8 cast of the 0.6B dense drafter (fork has the machinery). Counting ~118, acceptance check required |
| **W3 experts (<4.03 bits)** | ~0.4 GB/verify | ~1.7 ms | AVOID without evidence — no published W3 AutoRound for this model; MoE expert quant below 4 bits is outlier-sensitive; >1% risk plausible | SKIP. 1.7 ms not worth the accuracy gamble |
| **NVFP4 requant of body** | NEGATIVE (4.5 bpp > 4.03) | **−2 ms (slower)** | sibling recipe GSM8K 99/100 but MORE traffic | SKIP for speed (it's a kernel-ecosystem lever, not a bandwidth lever, on this checkpoint) |

## Verdict

Precision levers together buy **~5 ms max** (fp8 target head 2.65 gated + fp8
drafter 2.5 lossless) → counting ~123 tok/s. **They cannot reach 150 alone.**
The 44–47 ms of non-weight overhead per cycle (PIECEWISE Python re-entry,
launch gaps, PLE staging sync, draft selector walk) is the real target —
FULL/breakable cudagraphs + graph-safe PLE staging is the only lever with
150+ headroom (see `full-cudagraphs-spec.md`, `parent-recon-gates.txt`).

Order of operations: (1) fp8 drafter now (lossless, 2.5 ms); (2) FULL graphs
project (the big one); (3) fp8 target head only if still short and the
battery passes; (4) everything else in the table is a dead end for batch-1
speed — do not spend cycles on them.

## Sources

- Checkpoint config: host-verified `/models/swift-1.5-gb10/config.json` (dims above).
- Accuracy gates: `swift-fs-recipe/research/accuracy-kv-state.md` (31 sources),
  `accuracy-ple-ngram.md` (30 sources), `docs/accuracy-impact.md`.
- Cycle math: `cycle-math.json` (R5), measured suite `bench/results/suite_results.jsonl`.
- vllm#55196 (INT8 GDN-state collapse), vllm#67220 (context head on this model),
  vllm#51008 (eager-GDN CPU microbench ~15.4 ms/pass — transfer unmeasured).
