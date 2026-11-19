# Roadmap to 150 tok/s single-stream on one DGX Spark — research dossier

**Date:** 2026-11-19 · **Box:** DGX Spark GB10 (sm_121, 121 GiB unified LPDDR5x, 273 GB/s spec / 230–245 GB/s measured decode ruler, 48 SMs, ~1 PFLOP FP4 sparse, up to 4 TB NVMe) [75][76]
**Model:** Swift-Qwen3.8-Flash-Next (Qwen4Exp: 36 GDN linear-attn + 12 full-attn QSA layers, 512-expert MoE top-10, PLE 47.7 GiB trigram table, native MTP), W4A16 AutoRound + FP8 dense cast.
**Goal:** 150 tok/s single-stream, lossless-only serving (draft-side training/approximation allowed; target verifies).
**Evidence labels:** `[measured-local]` = our Spark measurements in `swift-fs-throughput-research.md`, `spec-decode-throughput-levers.json`, `research/sm121-decode-levers-evidence.md`, `research/recipe-src/`; `[published]` = cited external source; `[estimate]` = arithmetic from the former two, assumptions stated.

## Verdicts at a glance

| # | Question | Verdict |
|---|----------|---------|
| 1 | EAGLE-3 head training on the Spark itself | **FEASIBLE** overnight (offline hidden-state cache + head-only training, ~6–8 GB trainer RAM, 210–630 GB NVMe cache). Coexistence with serving is memory-feasible but bandwidth-contended → throttle or off-peak. **Expected lift vs native MTP is uncertain/modest** (sibling head: 1.37× vs *no-spec*, MT-Bench only 1.18×); DFlash2 is the better-evidenced acceptance lever. |
| 2 | DFlash on hybrid GDN after vllm#41190 | **VIABLE.** The acceptance collapse was a drafter-porting artifact (KV-group/attention-type handling), since fixed; healthy hybrid acceptance is published, and a **trained DFlash2 checkpoint for our exact target exists** (incoai), beating native MTP by +13–24% tok/s at c=1 on GB300. Remaining work: port to our vLLM fork + sm_121 + PLE, audit GDN state rollback and prefix-cache interaction. |
| 3 | Prior art for the two original ideas | **(i) PLE-driven draft vocab: partially anticipated** — vLLM's context-aware sparse LM head (#67220) already picks 16k context rows per draft token *on this exact model and box*, but via a rank-256 lm_head scorer, not PLE hits. PLE-hit-driven selection is **not found** in papers/repos/patents searched → narrow, real novelty. **(ii) Verify-logit calibration: strongly anticipated** — OSD (ICML'24), DVI, ReSpec (MLSys'26), AdaSPEC (NeurIPS'25) + Huawei/Groq/Qualcomm patent filings. Novelty is integration-level only. |
| 4 | Is 150 tok/s reachable? | **YES for counting/code/structured** (cycle ≤25–28 ms AND acceptance ≥3.75–4.2 — code acceptance is already ~3.8 today). **NO for open prose on published evidence** (best hybrid prose acceptance ≈2.8–3.0 → 90–120 tok/s at 25–30 ms). Math/reasoning lands ~105–145. |

---

## 0. Baseline (measured-local)

From `swift-fs-throughput-research.md` and `research/recipe-src/docs/memory-budget.md`:

- Measured cycle **53.9 ms** with MTP k=3; counting **74–76 tok/s** (acceptance τ≈4.0), prose **44 tok/s** (τ≈2.2–2.4), code ~70 tok/s (τ≈3.8). Counting with k=6 confidence-stop: 90–117 tok/s.
- Weight traffic ≈ **5.6–6 GB per verify forward**; the bf16 lm_head alone is **1.27 GB (25–30% of traffic)** → roofline floor **23–26 ms/cycle** at the measured 230–245 GB/s ruler. Absolute bytes/token ceiling ≈ 1.076 GB/token → ~223–228 tok/s at 240–245 GB/s `[estimate]`.
- FULL cudagraphs are blocked today by PLE mmap lookups doing CPU copies (capture blocker) → fork runs PIECEWISE with GDN/QSA/PLE outside graphs; upstream microbench shows ~15.4 ms CPU per pass for 48 eager GDN calls (vllm#51008, cited in local dossier). Fix = graph-safe PLE staging, then FULL.
- Memory: weights resident **73.57 GiB**; KV pool ~1.0–1.09 M fp8 tokens (~14 GiB); PLE tables (51.2 GB FP8 in checkpoint) are **never fully loaded** — row reads served from reclaimable page cache; container cap 112 GiB. Free headroom after weights+KV+graphs ≈ **29 GiB** `[estimate]`.
- Recipe already carries: FR-Spec-style static 32k draft token map + 16k context-picked rows (patch 0011, port of vLLM #59740), `draft-token-maps.json`, confidence-stop k=6 lever.

---

## Q1. EAGLE-3 draft-head TRAINING on the Spark itself

### 1.1 Tooling — three production pipelines, all support hybrid targets

**SpecForge (SGLang project)** — the reference EAGLE-3 trainer [4][5][6]:
- Modes: **online** (SGLang server captures target hidden states during generation), **offline** (precompute features with `scripts/prepare_hidden_states.py`, then train head-only on one GPU) [8][63][65], and **disaggregated/streaming** (capture server streams features to a separate trainer with durable-ack ledgers) [22].
- **Hybrid GDN support is explicit**: config flags `sglang_linear_attn_prefill_backend` (GDN/KDA kernels), `sglang_mamba_radix_cache_strategy`, and `sglang_disable_radix_cache=false` for hybrid targets [22].
- **A Qwen3-Next-80B-A3B EAGLE-3 preset exists**: `qwen3-next-80b-a3b-eagle3.yaml` — 1-layer `Eagle3DraftModel`, hidden 2048, **target_layer_ids [1, 23, 44]** (attention layers), `draft_vocab_size: 32000` (reduced draft vocabulary baked into training), `target_bindings: embed_tokens` [82]. A `qwen3-coder-next-eagle3.yaml` preset exists for the sibling [84].
- EAGLE-3 training-time-test (TTT) unroll defaults to `ttt_length: 7` [22]; the EAGLE-3 concept doc describes multi-layer feature fusion (low/mid/high) [4][21].
- SpecForge also trains **DFlash/DFlash2/Domino/DSpark** objectives (fused conv for DFlash2, Liger kernels), with presets incl. `qwen3.5-35b-a3b-dflash.yaml`, `qwen3.8-27b-dflash2.yaml` (5-layer, hidden 5120, non-causal sliding-window attention + 2-tap grouped causal conv) [83][84] — i.e., the same trainer can produce the DFlash2 head if we choose that route.

**NVIDIA TensorRT Model Optimizer (ModelOpt)** [26][28]:
- `examples/speculative_decoding` supports EAGLE-3 (and draft-target/Medusa-family) with **offline** (disk-cached hidden states), **online**, and **streaming** capture: a live `vllm serve` produces base-model hidden states on the fly and ships them to the trainer over a NIXL/RDMA connector (`RdmaHiddenStatesConnector`, out-of-tree, no vLLM source edits; requires vLLM ≥ 0.29 per the example docs). `SaveHiddenStatesDecodingConfig` controls which layers are saved [28].
- Streaming-from-live-serving is the cleanest conceptual fit for "train while serving". The RDMA streaming PR's validation includes a **co-located topology (1 serve + 1 trainer rank on one node)** alongside multi-node DDP, and the README describes "a co-located server produces the base-model hidden states on the fly" [26]. ModelOpt also trains **DFlash2** (its recipe stack reproduces `nvidia/Muse-Spark-Open-816B-A42B-DFlash2`), so the same pipeline covers either head family [26]. Single-box Spark co-location still needs the loopback NIXL transport validated on sm_121 `[estimate]`.

**Thoughtworks fork (sibling head provenance)** [1][80][81]:
- The published Qwen3-Coder-Next EAGLE-3 head (278 MB) was trained via SpecForge with SGLang patches adding `capture_aux_hidden_states` on the causal-LM class and aux-state unpacking in the forward pass. **Aux layers must come from attention layers only**: GDN layers emit recurrent states that cannot be decomposed into per-token features; their model code reads `full_attention_interval` and filters GDN layers automatically [1].

Our fork already ships `extract_hidden_states` + EAGLE-3 serving (measured-local dossier), so the serving-side plumbing is partly in place.

### 1.2 Aux hidden-state extraction from the 12 attention layers

- EAGLE-3 fuses early/middle/late features [4][21]. Sibling head used aux **[3, 23, 47]**; SpecForge's Qwen3-Next preset uses **[1, 23, 44]** [1][82]. For Qwen4Exp (same 36+12 layout) pick first/middle/last of the 12 full-attn layers; GDN layers excluded [1].
- DFlash ablations: 5 target feature layers > 3 (higher τ, linearly more cache); 5 draft layers best speedup/quality trade [45].
- Caveat from the sibling writeup: with only 12 attention layers to capture from (vs 62–92 on dense models), aux features carry less information per sample — one reason hybrid EAGLE-3 speedups are modest [1].

### 1.3 Memory / compute / time budget (computed; assumptions stated)

Head size anchor: sibling head = 1 layer, hidden 2048, **278 MB bf16 ≈ 139 M params** [1][23].

| Item | Size | Notes |
|---|---|---|
| Head bf16 weights + grads | 0.28 + 0.28 GB | [estimate] |
| Adam fp32 m/v + fp32 master | 1.11 + 0.56 GB | [estimate] |
| Frozen target embed + lm_head in trainer | 2.54 GB | 2 × 248,320 × 2,560 × bf16 [estimate] |
| Activations (TTT 7, batch 1–2, seq 1–2k) | ~1–3 GB | [estimate] |
| **Trainer total** | **~6–8 GB** | fits in the ~29 GiB serving headroom [estimate] |

Feature cache (EAGLE-3 needs aux×3 + final hidden = 4 × 2560 × bf16 ≈ **20.5 KB/token**):

| Dataset | Tokens | Cache | Capture time @ ~1.7k tok/s prefill* |
|---|---|---|---|
| 10k samples × 1024 | 10.2 M | **210 GB** | ~1.7 h |
| 54k × 512 (sibling mix size) | 27.6 M | **566 GB** | ~4.5 h |
| 30k × 1024 | 30.7 M | **629 GB** | ~5.0 h |

\* prefill rate from local 8k-chunk measurement (~4.8 s/chunk) `[estimate]`. Spark NVMe is up to 4 TB [75]; recipe asks ≥200 GB free — a 210–630 GB cache fits. FP8 caching halves it (unvalidated for feature fidelity).

Head-training compute: ~6 × 139 M × tokens × TTT(7) FLOPs/epoch → **17–100 min/epoch** at 30–60 effective TFLOPS bf16 `[estimate]`; at batch 1–2 the trainer is launch/bandwidth-bound, so plan **hours per epoch, 6 epochs overnight** (sibling recipe: 6 epochs, LR 1e-4 [1]).

**Can training coexist with serving?**
- *Memory:* yes — ~6–8 GB trainer fits alongside 73.57 GiB weights + ~14 GiB KV (page cache is reclaimable) [measured-local + estimate].
- *Bandwidth/SMs:* the box is bandwidth-bound; concurrent training reads steal from the 230–245 GB/s decode ruler. OSD measured draft-update cost at **1/82–1/208 of a target forward** on A100 [46] — small, but on Spark schedule updates off-peak or throttle (small batch, low-priority streams) and re-measure ITL.
- *Target features:* a second full target copy for online capture does **not** fit (73.6 GiB weights × 2 > 121 GiB). Viable paths: (a) offline cache built by the serving engine itself during idle windows (fork `extract_hidden_states`), (b) ModelOpt-style streaming connector attached to the live serving process [26][28], (c) dedicated overnight capture run. SpecForge *online* mode's managed SGLang capture server implies a second target instance — avoid on one box [6][22].
- **Overnight plan:** capture 10–30k samples (serving logs + public mix) → 210–630 GB cache → 6 epochs head-only → morning A/B vs native MTP. Total ~8–14 h `[estimate]`.

### 1.4 Expected acceptance lift — sober reading of sibling results

- Sibling Qwen3-Coder-Next EAGLE-3 head: **1.37× mean vs NO-spec**, SWEBench-Verified **1.52×**, MT-Bench **1.18×**; code beats chat (code-trained target → stylistically consistent outputs); temp>0 hurts because MoE expert routing becomes non-deterministic [1]. These are vs *no speculation* — our baseline already has native MTP + context-aware head, so the relevant delta is smaller and must be A/B'd.
- NVIDIA's draft-mechanism comparison rates EAGLE-3 "**not recommended — lower AL than MTP**" for larger models on GPUs (MTP "best for larger models on GPUs"; DFlash/DSpark "smaller models, batch size 1") [24].
- Trained-head acceptance varies enormously by training quality: EAGLE-3 paper dense targets reach τ≈4.9–7.5 (T=0, wide draft trees) [21], but the AngelSlim Qwen3-8B EAGLE-3 checkpoints used in the DFlash paper's B200 comparison manage only **τ≈2.96–3.40** (tree 10/60) [45].
- Best same-target evidence: **DFlash2 for Qwen3.8-Flash-Next beats native MTP by τ +0.18…+0.42** (k=3, GB300) [44] — that is the realistic order of magnitude for a *trained* head upgrade over our MTP baseline, not +2 τ.
- `[estimate]` for Qwen4Exp EAGLE-3: prose τ 2.5–3.2, code τ 3.5–4.5. Against today's prose 2.2–2.4 / code 3.8, expect **modest prose gain, code roughly parity-to-small-gain** unless training data is strongly code/structured-weighted.

### 1.5 Data source

- **Serving logs** = free, on-policy (context, target top-k) pairs — the same signal as idea (ii); best distribution match, zero generation cost.
- **Public corpora:** ShareGPT + UltraChat (EAGLE-3/SpecForge default mixes) [6][21]; PerfectBlend-style 54k mix (sibling) [1]; Nemotron Post-Training V2 + CodeAlpaca ~800k samples **regenerated by the target** (DFlash recipe) [45].
- Target regeneration is expensive on one Spark: 10–30 M tokens at ~90–180 tok/s aggregate ≈ **16–95 h** `[estimate]` → prefer off-policy public text or serving logs; SpecForge recommends regeneration for alignment [63], but the sibling shipped a head trained on mixed public corpora [1].
- Domain-draft best-practices paper (Intel): KD from target + domain data materially raises acceptance; data mix matters more than trainer tricks [16].

**Q1 verdict: FEASIBLE.** Offline overnight training is well within Spark's memory/compute envelope; coexistence is possible with throttling/streaming capture. The strategic caveat: expected lift over native MTP is uncertain and likely smaller than DFlash2's published same-target delta — train the head as an A/B candidate, not as the primary plan.

---

## Q2. DFlash state of the art on hybrid GDN models

### 2.1 Where DFlash/DFlash2 stands (published)

- **DFlash** (ICML 2026): block-diffusion drafter predicts a whole block in one pass; target features injected as **KV entries into every draft layer** beat EAGLE-3-style input fusion (τ 4.2 vs 3.5 on Qwen3-4B GSM8K); 5 draft layers optimal speedup; block-16 training generalizes down to smaller inference blocks [2][45].
- Hybrid results in the paper (SGLang, one B200, concurrency 8, Table 11): **Qwen3-Coder-Next DFlash τ = 6.0 (Math500) / 7.2 (HumanEval) / 3.9 (MT-Bench)**; Qwen3.5-35B-A3B DFlash τ 7.2/7.9/5.4 vs native MTP 6.9/7.1/5.2 — i.e., block drafting works on GDN hybrids when the serving stack handles state correctly, and note the prose (MT-Bench) column is far below math/code even here [45].
- **DFlash2** (Inco AI, Aug 2026): keeps top-16 candidates per position + a **2 M-param pairwise path selector (+0.6% cycle latency)** + 2-tap dynamic convolutions; beats DSpark's 77.8 M-param sequential correction (+9.6% latency). On Qwen3.8-27B mean acceptance **4.44 → 5.70** (MT-Bench 3.52 → 4.42); Recall@16 analysis shows the right token is in top-16 99.5% at position 0 vs 85.4% top-1 — selection, not prediction, is the headroom [30].
- **For our exact target:** `incoai/Qwen3.8-Flash-Next-DFlash2` (Apache-2.0), evaluated on **one GB300, TP1, SGLang** with a target-feature capture patch shipped in the repo; block size 4 (3 drafts/verify, limited by current QSA implementation); official sampling (temp 1.0, top-p 0.95, top-k 20, xhigh reasoning) [44]:

| Task (c=1) | MTP τ | DFlash2 τ | MTP tok/s | DFlash2 tok/s | uplift |
|---|---|---|---|---|---|
| GSM8K | 3.08 | 3.26 | 326.0 | 368.2 | +12.9% |
| MATH-500 | 2.93 | 3.17 | 325.9 | 383.6 | +17.7% |
| HumanEval | 2.52 | 2.94 | 296.9 | 363.8 | +22.5% |
| MBPP | 2.65 | 3.06 | 304.7 | 378.3 | +24.2% |
| MT-Bench | 2.50 | 2.83 | 285.1 | 343.8 | +20.6% |

  (uplift column computed from the card's numbers `[estimate]`; card reports speedups vs AR of 1.63–1.82×.)
- Ecosystem: runs in SGLang, **vLLM (`method: "dflash"` accepts DFlash2 checkpoints)**, TensorRT-LLM, llama.cpp, Ollama, oMLX [30]; NVIDIA reports up to 15× throughput on Blackwell with DFlash [68], Google 3× on TPUs [69]; >3.5 M HF downloads; official drafters ship with Nemotron/Muse/Poolside/Xiaomi models [30]. DFlash2 training code is requested but not fully public (z-lab#174); SpecForge carries DFlash2 objectives/presets [31][83][84].

### 2.2 What happened after vllm#41190 (fixes)

- **#41190** (Qwen3-Next DFlash on vLLM): TP=2 crashes + acceptance collapse to **0.129–0.146** (vs MTP 0.667) when the drafter was forced to a single attention type, and ~0.003 with missing per-KV-group slot mappings [3].
- Fixes landed: **#40898** (SWA support for DFlash drafter, merged ~May 2026; maintainers could no longer reproduce on main) [11]; **#48245** (`num_output_placeholder` preemption underflow, v0.27.0) [72]; **#49620** (illegal-memory-access after speculative preemption) [73]; v0.31.0 release notes also carry an MTP acceptance-collapse fix (#59309) for hybrid models [74].
- **Root cause was porting, not physics**: the drafter's mixed attention/KV-groups must be preserved and per-group block tables/slot mappings supplied. The paper's healthy hybrid τ [45] and the incoai same-target card [44] confirm GDN hybrids accept block drafts well when state is managed correctly. No post-fix vLLM acceptance number for Qwen3-Next appears in the #41190 thread itself — the positive evidence comes from SGLang/B200 and the Flash-Next card.

### 2.3 Remaining hybrid-specific risks for Qwen4Exp on our fork

1. **Spark-specific crash:** vllm#42084 — DFlash on GB10 with k≥10 + prefix caching crashes; workarounds k≤5 or prefix off [10]. Our k=3–6 regime is below the crash threshold, but test.
2. **Prefix-cache interaction:** z-lab#165 — DFlash2 + vLLM prefix caching drops hit rate to 0 (full re-prefill each request), losing to MTP+cache on multi-turn wall-clock [34]. Our PLE short-conv already gives ~0% prefix recovery (measured-local), so the interaction differs — measure, don't assume.
3. **GDN state rollback on partial acceptance:** z-lab#172 — in the HF reference loop, `Cache.crop` trims conv states but keeps the recurrent state written by rejected drafts → output depends on the drafter (not lossless); fix = clone/restore recurrent states + re-run accepted rows (PR #178) [32][33]. The issue explicitly notes serving stacks have separate implementations — **our fork's GDN rollback path must be audited with a teacher-forcing divergence test** before claiming losslessness.
4. **QSA block-size limit:** Flash-Next DFlash2 is capped at block 4 by the current QSA implementation [44] — matches our k=3 verify width, so no cycle-size penalty vs MTP k=3.
5. **Quantization/multilingual/engine sensitivity:** w4a16 drafter acceptance collapsed to 6.25% vs 75% at w4a32 on M1 Max (#160) [38]; quantized-target acceptance 2–12% under llama.cpp (#152) [39]; Danish acceptance collapse (#163) [37]; same drafter τ≈3 on llama.cpp vs ≈5.5 on vLLM (#170) [40]. Keep the drafter unquantized (card uses `--speculative-draft-model-quantization unquant` [44]) and re-measure on sm_121.
6. **Cheap transfer probe:** z-lab#149 reports drafts transferring across a model lineage with ~98% acceptance cross-model [36] — worth testing sibling Qwen3-Coder-Next/Flash-Next checkpoints before training anything.

**Q2 verdict: VIABLE and best-evidenced.** A trained DFlash2 head for the exact target exists and beats native MTP on every benchmark class at equal draft count. The work is a porting/verification spike on our vLLM fork (QSA verify backend, GDN rollback audit, PLE/prefix interaction, sm_121 kernels), not new science.

---

## Q3. Prior-art check for the two original method ideas

### 3.1 Idea (i): PLE-driven context-aware draft vocabulary

*Proposal: use the PLE trigram table's context hits (already computed for target embeddings) to select the per-context 16k draft-head rows, instead of prompt-frequency selection.*

**Nearest prior art (closest first):**

| Work | Mechanism | Relation to our idea |
|---|---|---|
| **vLLM Context-Aware Sparse LM Head** (#59740 → tracker #67220, PR stack #67222/#67897/#67223/#67238/#60226) [41][42][43] | Static 32k FR-Spec list + **16k rows picked per draft token** by a **rank-256 projection of the lm_head** (built from weights at load, no calibration data); best rows get exact logits; target verifies full-vocab → lossless. **Measured on Qwen3.8-Flash-Next-NVFP4 + MTP k=3 on one DGX Spark**: +13.8% decode c=1 (BF16 rows), +23.3% (NVFP4 rows vs full BF16 head), +5.5–7.9% on top of an already-NVFP4 head (k=3–8); draft recall 94.7%→99.2% (multilingual 64.8%→88.6%); static-32k-only loses 5.7% AL and 33% on multilingual. #67897 explicitly lists **Qwen4Exp MTP** support. | **This is our recipe's patch 0011.** The "per-context 16k rows" concept is already implemented and measured on this exact model+box. The *selection signal* differs: they score rows with a low-rank head projection; we propose PLE trigram hits. |
| SpecVocab (arXiv 2602.13836) [18] | Predicts a context-relevant vocab subset per step via approximate (low-rank) logits from the draft hidden state; top-k subset evaluated exactly. | Same problem (context vocab selection), learned scorer, target-side cost reduction framing. |
| DynaSpec (arXiv 2510.13847) [19] | Meta-classifier routes each context to a cluster-specific reduced vocabulary. | Context-aware vocab, cluster-granularity not per-token. |
| FR-Spec (arXiv 2502.14856) [17]; vllm#58578 [79]; SGLang `--speculative-token-map` [9] | Frequency-ranked static draft vocab. | The baseline our idea replaces; already in recipe. |
| VocabTrim (arXiv 2603.05210, Intuit) [20] | Coverage-vs-draft-latency optimization of trimmed vocab, up to 97% reduction with high coverage. | Static trimming theory; no retrieval signal. |
| SpecForge Qwen3-Next EAGLE-3 preset [82] | `draft_vocab_size: 32000` baked into head training. | Reduced-vocab drafting is standard in hybrid EAGLE-3 training. |
| Retrieval drafting family: REST, SAM-Decoding (suffix automaton + draft-model hybrid, match-length-based switching) [59][62], SuffixDecoding, prompt-lookup decoding, DReSD [61], AgSpec (retrieval SD for coding-agent pipelines) [58], survey/awesome lists [57][60] | Retrieve continuations from datastore/suffix structures keyed by context; some hybridize retrieval with a learned drafter. | Closest *retrieval-as-drafter* art; none uses an n-gram **embedding table's hit set** to select a learned head's output rows. |
| Patents: WO2025227352A1 (n-gram pool populated from **verified tokens**, lookahead branches) [49]; Qualcomm US20250245430A1 / US12688235B2 (top-k/nucleus candidate selection, tree truncation) [50][51]; NVIDIA US20260236763A1 (draft-set selection by marginal profit/cost from **historical acceptance rates**) [52] | n-gram pooling from verification output; probability-based candidate pruning; acceptance-history-driven draft selection. | Adjacent claims exist, but none keys draft-vocab rows off an embedding-table lookup hit set. |

**What would be novel:** using **PLE trigram-table hits as the row-selection signal** — (a) *zero additional scoring compute* (the lookups already happen for target embeddings; the rank-256 scorer in #67220 adds a projection GEMV per draft token), (b) *retrieval-grounded tail coverage*: trigram hits are exact evidence of context usage (identifiers, rare/multilingual tokens) that a linear head approximation can miss, (c) no calibration data. **Not found** in the papers, repos, or patents searched.

**Caveats / why it might not win:** PLE returns *embeddings*, not next-token distributions — hits say "this n-gram is known", not "this token follows"; the candidate set must be derived from matched n-grams' tokens + their observed successors in context. Draft steps run ahead of verification, so hit availability needs prefetch plumbing (trigram keys are functions of known token ids — prefetchable; local dossier A5). The #67220 scorer already achieves 99.2% recall; the marginal room is ~0.8% overall but **11.4 points on multilingual** — that tail is where PLE hits could pay. Design as **union/override of the rank-256 scorer**, A/B on recall + AL + cycle ms.

**Verdict (i): narrow but real novelty; cheap experiment; partially anticipated by #67220 (same model, same box).** Position as "retrieval-grounded zero-cost row selection", not "context-aware draft vocab" per se.

### 3.2 Idea (ii): verification-logit head calibration (online self-improvement)

*Proposal: target logits are computed anyway during spec verification — log (context, target top-k) pairs as free training signal to periodically calibrate/fine-tune the draft head.*

**Nearest prior art:**

| Work | Mechanism | Relation |
|---|---|---|
| **Online Speculative Decoding (OSD)**, ICML 2024 (arXiv 2310.07177) [12][46][47] | Continuously adapts draft to the query distribution: on draft/target mismatch, **stores both distributions in a buffer**; when buffer full/stale, updates draft by distillation loss; replay buffer + per-distribution draft routing. **Acceptance rate +0.1–0.65 absolute → 1.42–2.17× latency reduction**; draft-update cost ≈ 1/82–1/208 of a target forward. | **The core idea, published.** "Free signal from verification + periodic draft updates" is exactly OSD's loop (they additionally route among drafts). |
| **DVI — Draft, Verify, and Improve** (arXiv 2510.05421) [13][77] | Training-aware speculative decoding: uses the verify step's accept/reject outcomes to improve the drafter online. | Same verify-signal-as-training-data concept. |
| **ReSpec**, MLSys 2026 (arXiv 2510.26475) [14][78][86] | RL systems: target rollout logits + replay buffer + asynchronous reward-weighted distillation to keep the drafter aligned as the target evolves during RL. | Online target-logit distillation at serving/training boundary. |
| **AdaSPEC**, NeurIPS 2025 [15] | Selective knowledge distillation for efficient speculative decoders (token-level filtering of KD signal). | Which verification tokens to learn from. |
| Domain draft-model training best practices (arXiv 2503.07807) [16] | KD from target on domain data; data-mix insights. | Offline variant of the same signal. |
| NVIDIA ModelOpt streaming capture + external-draft top-k policy dumps [26][28] | Live-serving hidden states/logits streamed to a trainer; tooling for exactly this pipeline. | Engineering substrate already exists. |
| **Patents:** Huawei **US20250384043A1** "Draft model selection for speculative decoding with multiple expert models" (filed 2025-01-17, priority 2024-06-18, **pending**) [48] — description explicitly covers OSD-style online updates using surplus serving compute, buffering draft+expert distributions, updating when buffer full/stale; claims focus on a *trained selection policy* among multiple drafts. Groq **WO2026050635A1** "Machine-learned speculative decoding engines" (priority 2024-08-30) [55]; **US20250209355A1** parallel drafts [53]; **US20260073287A1** early-exit estimation/verification [54]; **CN121835936B** end-cloud collaborative SD with credit-inertia scheduling [56]. | Crowded filing space around draft adaptation/selection; Huawei's pending claims are the closest commercial risk if the *selection-policy* aspect is productized. OSD's 2023/2024 publication is prior art against the broad concept. |

**What remains novel:** only the **specific single-box hybrid integration** — zero-overhead (context, target top-k) logging inside the vLLM spec-verify path of a GDN+PLE model, periodic **LoRA** calibration of an EAGLE-3/DFlash2 head on the Spark itself, coupled to the PLE-driven vocab selector of idea (i). No paper/repo/patent found describing that exact combination, but each component is published.

**Expected value:** OSD-scale gains (+0.1–0.65 acceptance) come from *distribution shift* between draft training data and live traffic. Our prose τ gap (2.2 vs structured 4.0) is largely architectural/entropy-driven, not just distribution mismatch — calibration will help domain drift (new codebases, languages, tool schemas) more than it will close the prose gap. Treat as **distribution-shift insurance + slow self-improvement**, not a 150-tok/s lever.

**Verdict (ii): not novel as a method; valuable as engineering.** FTO note: avoid claiming draft-*selection-policy* training (Huawei pending claims [48]); the calibration loop itself sits on well-established academic prior art [12][13][14].

---

## Q4. Validating the 150 tok/s roofline

**Model:** single-stream tok/s = τ / cycle_seconds, where τ = mean accepted tokens per verify cycle (incl. the verifier's bonus token) and cycle includes draft + verify + overhead. All numbers below computed in `research/roadmap-150-numbers.json`.

### 4.1 Grid (tok/s)

| cycle \ τ | 2.2 | 2.5 | 3.0 | 3.75 | 4.0 | 4.5 | 5.0 | 6.0 |
|---|---|---|---|---|---|---|---|---|
| 23 ms (floor) | 95.7 | 108.7 | 130.4 | 163.0 | 173.9 | 195.7 | 217.4 | 260.9 |
| **25 ms** | 88.0 | 100.0 | 120.0 | **150.0** | 160.0 | 180.0 | 200.0 | 240.0 |
| **27.5 ms** | 80.0 | 90.9 | 109.1 | 136.4 | 145.5 | **163.6** | 181.8 | 218.2 |
| **30 ms** | 73.3 | 83.3 | 100.0 | 125.0 | 133.3 | **150.0** | 166.7 | 200.0 |
| 53.9 ms (today) | 40.8 | 46.4 | 55.7 | 69.6 | 74.2 | 83.5 | 92.8 | 111.3 |

**τ required for exactly 150:** 3.45 @23 ms · **3.75 @25 ms** · 4.125 @27.5 ms · **4.5 @30 ms** · 8.09 @53.9 ms (impossible today).

### 4.2 What acceptance do trained heads actually achieve?

- **EAGLE-3, dense targets (paper, Table 1):** τ≈4.9–7.5 at T=0 (Vicuna-13B, LLaMA-3.1-8B, LLaMA-3.3-70B, R1-Distill-8B); MT-bench prose τ 5.6–6.7 at T=0, 4.2–5.5 at T=1; HumanEval best (τ up to 7.5, "fixed templates make code easiest") [21]. **Caveat:** these τ use ~60-node draft trees at depth 8, not k=3 chains — wider verification buys τ at higher verify cost, and the targets are dense models with 60–90 capture layers. Not directly transferable to our k=3 / QSA-block-4 hybrid regime.
- **EAGLE-3, Qwen3-8B (AngelSlim checkpoints, B200/SGLang):** τ≈2.96–3.40 (tree 10/60) [45] — trained-head quality varies hugely.
- **EAGLE-3, hybrid sibling (Qwen3-Coder-Next):** speedups 1.37× mean / 1.52× SWEBench / **1.18× MT-Bench** vs no-spec; code > chat inversion; only 12 aux layers → weaker features [1].
- **DFlash2, our exact target (k=3, GB300):** τ = 3.26 GSM8K / 3.17 MATH / 2.94 HumanEval / 3.06 MBPP / **2.83 MT-Bench** [44]. This is the best published same-model acceptance evidence.
- **DFlash, hybrid Qwen3-Coder-Next (B200, c=8, larger blocks):** τ 6.0 Math500 / 7.2 HumanEval / **3.9 MT-Bench** [45] — higher blocks + bigger draft raise τ but also verify cost; prose still lags, and it's not directly transferable to our k=3/QSA-block-4 regime.
- Domain dependence is real but evidence is mixed: a 99k-node study finds per-domain acceptance differences (and a "chat paradox" with a weak mismatched draft) [85] — directionally useful, not quantitatively transferable to trained heads on hybrids.
- NVIDIA's co-design guidance: EAGLE-3 "not recommended — lower AL than MTP" for larger GPU-served models; MTP/DFlash AL levels off as draft length D grows; at D=11 a 1-layer MTP head costs 11 sequential draft steps vs one 5-layer DFlash pass (O_d = 5·L_target) [24].

### 4.3 Per-workload projection at FULL-graph cycles (computed)

τ anchors: today's measured τ (counting 4.0, code 3.8, prose 2.2–2.4) + DFlash2 same-target deltas (+0.18…+0.42 [44]) + counting k=6 confidence-stop (local: 90–117 tok/s at 53.9 ms → τ≈4.9–6.3).

| Workload | τ low–mid–high | @25 ms | @27.5 ms | @30 ms |
|---|---|---|---|---|
| Counting / deterministic | 4.0 / 4.5 / 5.5 | 160–220 | 145–200 | 133–183 |
| Code / structured (JSON, tool calls) | 3.8 / 4.2 / 4.6 | **152–184** | **138–167** | 127–153 |
| Math / reasoning | 3.1 / 3.3 / 3.6 | 124–144 | 113–131 | 103–120 |
| Prose / open chat | 2.4 / 2.6 / 3.0 | 96–120 | 87–109 | 80–100 |

### 4.4 Verdict on 150

- **Structured/code/counting: REACHABLE.** Code τ is already ~3.8 today; at 25–27.5 ms that is 138–152 tok/s, and a DFlash2-class head (+0.3–0.4 τ) pushes it to **150–170**. Counting with k=6 confidence-stop exceeds 150 comfortably (160–220 at 25 ms). The binding constraint is the **cycle**, i.e., FULL cudagraphs + graph-safe PLE + sparse/quantized draft head rows (the 1.27 GB lm_head read is 25–30% of traffic; #67220-style rows already cut it [42]).
- **Prose: NOT reachable on published evidence.** 150 needs τ≥3.75 @25 ms or ≥4.5 @30 ms. Best published hybrid prose acceptance is 2.83 (DFlash2 MT-Bench, k=3) [44]; sibling EAGLE-3 MT-Bench speedup is 1.18× [1]. Even optimistic trained-head prose τ≈3.0–3.2 gives 100–128 tok/s. Closing the gap would require +35–60% acceptance over the best published hybrid result — no evidence supports that. Expect **prose 85–120**, mixed-chat median ~100–130 at 27.5 ms.
- **Math/reasoning: borderline, ~105–145** — below 150 unless blocks grow (QSA currently caps Flash-Next DFlash2 at block 4 [44]).
- **Sensitivities:** verify cost grows with k (local: verify2/verify1 = 1.79×, vllm#35387) — deeper k trades cycle for τ; the 23–26 ms floor assumes 5.6–6 GB/verify, so sparse-head rows and FP8 dense casts move the floor itself; absolute ceiling ~223–228 tok/s (1.076 GB/token at 240–245 GB/s) means 150 is ~66% of the physical max — demanding but not exotic.

---

## Recommended roadmap (ranked by evidence × effort)

1. **FULL cudagraphs + graph-safe PLE staging + hybrid corruption guards** (cycle 53.9 → 25–30 ms). Prerequisite for every 150 scenario; local dossier L1/A5. `[measured-local basis]`
2. **DFlash2 port & eval** with `incoai/Qwen3.8-Flash-Next-DFlash2` (τ +0.2–0.4, +13–24% vs MTP at equal k on GB300 [44]). Audit GDN rollback losslessness (#172-style teacher-forcing test [32]), prefix interaction (#165 [34]), Spark k-threshold (#42084 [10]); keep drafter unquantized. Cheap pre-step: cross-lineage checkpoint transfer probe (#149 [36]).
3. **PLE-driven vocab selector A/B** vs the rank-256 scorer (idea (i); novel signal, zero extra compute; target the multilingual/rare-token recall tail where #67220 leaves 11.4 points [42]).
4. **Verify-log calibration loop** (idea (ii); OSD-style buffer + periodic LoRA update, throttled/off-peak [46][26]; distribution-shift insurance, not a headline lever).
5. **EAGLE-3 head training overnight** as A/B alternative/fallback if the DFlash2 port stalls: SpecForge offline, Qwen3-Next preset aux layers, 10–30k samples, 6 epochs (~8–14 h total) [82][8][1].
6. **k-schedule + confidence-stop k=6** for deterministic workloads; per-workload draft routing (counting k6, prose k2–3 per local optimal-K analysis).

**Expected end-state (25–28 ms cycles):** counting 160–220 · code/structured 140–185 · math 110–145 · prose 90–120 tok/s. **150 is a structured-workload target, not a prose target.**

---

## Sources

[1] https://huggingface.co/blog/lujangusface/tw-eagle3-qwen3-coder-next
[2] https://arxiv.org/abs/2602.06036
[3] https://github.com/vllm-project/vllm/issues/41190
[4] https://sgl-project.github.io/SpecForge/concepts/EAGLE3.html
[5] https://sgl-project.github.io/SpecForge
[6] https://sgl-project.github.io/SpecForge/basic_usage/training.html
[7] https://rocm.docs.amd.com/projects/ai-developer-hub/en/latest/notebooks/pretrain/SpecForge_SGlang.html
[8] https://sgl-project.github.io/SpecForge/examples/llama3-eagle3-offline.html
[9] https://docs.sglang.io/docs/advanced_features/speculative_decoding
[10] https://github.com/vllm-project/vllm/issues/42084
[11] https://github.com/vllm-project/vllm/pull/40898
[12] https://arxiv.org/html/2310.07177
[13] https://ar5iv.labs.arxiv.org/html/2510.05421
[14] https://arxiv.org/html/2510.26475v1
[15] https://proceedings.neurips.cc/paper_files/paper/2025/file/801a6708014185e951a95108b8cc8349-Paper-Conference.pdf
[16] https://arxiv.org/pdf/2503.07807
[17] https://arxiv.org/html/2502.14856
[18] https://arxiv.org/html/2602.13836v2
[19] https://arxiv.org/html/2510.13847v1
[20] https://arxiv.org/html/2603.05210
[21] https://ar5iv.labs.arxiv.org/html/2503.01840
[22] https://github.com/sgl-project/SpecForge/blob/main/examples/configs/README.md
[23] https://huggingface.co/thoughtworks/Qwen3-Coder-Next-Eagle3
[24] https://developer.nvidia.com/blog/co-designing-ai-models-using-speculative-decoding-for-faster-llm-inference
[25] https://developer.nvidia.com/blog/an-introduction-to-speculative-decoding-for-reducing-latency-in-ai-inference
[26] https://github.com/NVIDIA/Model-Optimizer/tree/main/examples/speculative_decoding
[27] https://nvidia.github.io/TensorRT-LLM/latest/features/speculative-decoding.html
[28] https://nvidia.github.io/TensorRT-LLM/1.4.0rc0/llm-api/reference/SaveHiddenStatesDecodingConfig.html
[29] https://github.com/vllm-project/vllm/releases
[30] https://inco.ai/blog/dflash2
[31] https://github.com/z-lab/dflash/issues
[32] https://github.com/z-lab/dflash/issues/172
[33] https://github.com/z-lab/dflash/pull/178
[34] https://github.com/z-lab/dflash/issues/165
[35] https://github.com/z-lab/dflash/issues/176
[36] https://github.com/z-lab/dflash/issues/149
[37] https://github.com/z-lab/dflash/issues/163
[38] https://github.com/z-lab/dflash/issues/160
[39] https://github.com/z-lab/dflash/issues/152
[40] https://github.com/z-lab/dflash/issues/170
[41] https://github.com/vllm-project/vllm/pull/59740
[42] https://github.com/vllm-project/vllm/issues/67220
[43] https://github.com/vllm-project/vllm/pull/67897
[44] https://huggingface.co/incoai/Qwen3.8-Flash-Next-DFlash2
[45] https://arxiv.org/html/2602.06036v2
[46] https://arxiv.org/html/2310.07177v4
[47] https://github.com/LiuXiaoxuanPKU/OSD
[48] https://patents.google.com/patent/US20250384043A1/en
[49] https://patents.google.com/patent/WO2025227352A1/en
[50] https://patents.google.com/patent/US20250245430A1/en
[51] https://patents.google.com/patent/US12688235B2/en
[52] https://patents.google.com/patent/US20260236763A1/en
[53] https://patents.google.com/patent/US20250209355A1/en
[54] https://patents.google.com/patent/US20260073287A1/en
[55] https://patents.google.com/patent/WO2026050635A1/en
[56] https://patents.google.com/patent/CN121835936B/en
[57] https://dl.acm.org/doi/full/10.1145/3846171
[58] https://arxiv.org/html/2610.01108v2
[59] https://ar5iv.labs.arxiv.org/html/2411.10666
[60] https://github.com/NeuraLiying/awesome-speculative-decoding
[61] https://aclanthology.org/2025.findings-acl.1017.pdf
[62] https://github.com/hyx1999/sam-decoding
[63] https://sgl-project.github.io/SpecForge/_sources/basic_usage/data_preparation.md
[64] https://context7.com/sgl-project/specforge
[65] https://github.com/sgl-project/SpecForge/blob/main/scripts/prepare_hidden_states.py
[66] https://huggingface.co/z-lab/Muse-Glimmer-30B-DFlash2/raw/main/README.md
[67] https://github.com/hxri/dflash2
[68] https://developer.nvidia.com/blog/boost-inference-performance-up-to-15x-on-nvidia-blackwell-using-dflash-speculative-decoding
[69] https://developers.googleblog.com/supercharging-llm-inference-on-google-tpus-achieving-3x-speedups-with-diffusion-style-speculative-decoding
[70] https://arxiv.org/abs/2605.29707
[71] https://arxiv.org/abs/2607.05147
[72] https://github.com/vllm-project/vllm/pull/48245
[73] https://github.com/vllm-project/vllm/pull/49620
[74] https://github.com/vllm-project/vllm/releases/tag/v0.31.0
[75] https://docs.nvidia.com/dgx/dgx-spark/hardware.html
[76] https://www.nvidia.com/en-us/products/workstations/dgx-spark
[77] https://arxiv.org/html/2510.05421
[78] https://proceedings.mlsys.org/paper_files/paper/2026/file/dcb38c6ad7911842ab31081be9540b89-Paper-Conference.pdf
[79] https://github.com/vllm-project/vllm/issues/58578
[80] https://github.com/tails-mpt/sglang
[81] https://github.com/tails-mpt/SpecForge
[82] https://github.com/sgl-project/SpecForge/blob/main/specforge/config/draft/presets/qwen3-next-80b-a3b-eagle3.yaml
[83] https://github.com/sgl-project/SpecForge/blob/main/specforge/config/draft/presets/qwen3.8-27b-dflash2.yaml
[84] https://github.com/sgl-project/SpecForge/tree/main/specforge/config/draft/presets
[85] https://arxiv.org/abs/2604.14682
[86] https://mlsys.org/virtual/2026/oral/3836

*Local evidence files (not URLs): `swift-fs-throughput-research.md`, `spec-decode-throughput-levers.json`, `research/sm121-decode-levers-evidence.md`, `research/recipe-src/README.md`, `research/recipe-src/docs/memory-budget.md`, `research/recipe-src/recipe/patches/0011-vllm59740-context-aware-sparse-lm-head.patch`, `research/recipe-src/recipe/draft-token-maps.json`. Computed tables: `research/roadmap-150-numbers.json`.*
