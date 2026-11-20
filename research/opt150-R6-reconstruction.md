# SALVAGED from deleg_b3971f26/task-4.log (agent hit 429 at final write)

{ "task": "DFlash2 block-drafter research on Swift-Qwen3.8-Flash-Next / FlashStates vLLM v0.33 (DGX Spark GB10): ground the live k=7 results, explain the prose/conc4 regression vs confidence-stop MTP from fork code, and rank fixes. Interpretation note: original question text was not visible in this correction turn; report covers every element of the supplied task context.", "headline": "DFlash2 k=7 is a structured-text win (counting 114.0 tok/s, +21% vs MTP-final; code 99.9, +28%) and a prose/conc4 loss (-21% / -24%). The loss is NOT draft quality: prose acceptance is higher than confidence-st …(+3373 chars)

---

S_t(a,b)=U_t(b)+<A(a)*H(h_t),B(b)>)", "cite": "dflash2/speculator.py:15-75,111-185; qwen3_dflash2.py:290-358"}, {"claim": "2-tap grouped dynamic conv (group 16, base+delta coefficients) before/after each attention and MLP sublayer; Triton kernel, block-local stateless (matches blog: +3% params, +0.7% cycle latency)", "cite": "qwen3_dflash2.py:26-78,170-287"} ], "levers_ranked": [ {"rank": 1, "lever": "Keep shipped opt-in routing: DFlash2 for structured single-stream (count/code), MTP+confidence-stop boot default for prose/chat/multilingual/conc4", "status": "already implemented (recipe/serve-f …(+3392 chars)

---

HC-stream-mean of completed layer outputs [5,15,25,35,45], mask_token 248077). Config per task context + ATTRIBUTION.md:190-193."}, {"url": "https://github.com/vllm-project/vllm/issues/42084", "what": "DFlash Spark crash k>=10 + prefix (cited via ATTRIBUTION.md:295)"}, {"url": "https://github.com/z-lab/dflash/issues/172", "what": "GDN-state rollback lossy in HF loop - does NOT reproduce in this fork's verify path; needles PASS @21.7k/100.9k (ATTRIBUTION.md:202-204)"}, {"url": "https://github.com/vllm-project/vllm/pull/60068", "what": "upstream confidence-stop (ported as P-10); fork gate restri …(+1020 chars)

---

## PARENT RECONSTRUCTION (2026-11-20, GPU-blocked window)

The agent's full report was truncated by the delegation logger (+3373/+3392/+1020
char markers); the fragments above are all that survived. The three brief items
are resolved as follows — [SALVAGED] = agent fragment, [DERIVED] = parent work.

### (1) Confidence-adaptive block depth [DERIVED from local source]
- Selector walk = `_selector_walk_kernel` (dflash2/speculator.py:16-75), top-16
  path tree per position; block verified in ONE non-causal pass, cost FLAT in
  acceptance (spec-cycle-attribution.md). Trimming the block at a path-probability
  cliff = verify fewer tokens = less expert/GDN-state traffic.
- Counting: acceptance 7.94/8 -> trim almost never fires -> ~0 gain.
- Prose: acceptance ~4-5/8 -> verify 5-6 instead of 8 saves ~25-35% of verify GPU
  (~8-10 ms) => prose ~35 -> ~45 tps [S, needs measurement]. Lossless: only draft
  tokens dropped; target verifies every emitted token.
- Plumbing analog exists: MTP confidence-stop (P-10) + V2 central truncation
  (num_rejected derivation). Secondary to the 4.3 ms CPU-gap fix.

### (2) Block-12/16 fine-tune via SpecForge [SALVAGED sources + DERIVED math]
- [SALVAGED] DFlash paper Table 8 = block-size mismatch ablation; SpecForge has
  native DFlash2 support; vllm#42084 = Spark crash k>=10 + prefix.
- [DERIVED] counting math: tau8=7.94 (99.3%). Optimistic tau16~14: verify expert
  reads ~1.85x (137 vs 74 unique experts) => MoE 13.1->24 ms, GDN writes 16x =>
  ~8.5 ms, verify ~55-60 ms + draft ~8 + gaps ~29 => cycle ~95 ms => 14/0.095 =
  ~147 tps. Barely matches the gap-fix path (~155) WITHOUT training, and carries
  k>=10 crash risk + SpecForge GPU-days on an occupied Spark. VERDICT: not worth
  it for counting; prose needs adaptive depth (flat verify cost), not bigger blocks.

### (3) Per-batch k scheduling [DONE — I2, commit 37af198]
- Dynamic-k port for dflash landed + offline-verified (42 layout/schedule checks):
  num_speculative_tokens_per_batch_size follows the batch, k=7 solo / k=3 batched.
  Expected conc4 71 -> ~85-90 [S, UNMEASURED — needs GPU window].

### Surviving agent headline [SALVAGED]
Prose/conc4 regression is NOT draft quality: prose acceptance is HIGHER than
confidence-stop MTP; the loss is paying full verify depth regardless of acceptance.
Rank-1 lever = keep dual-mode routing (already shipped).
