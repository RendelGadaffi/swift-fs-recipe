# PLE n-gram table accuracy audit — Swift-Qwen3.8-Flash-Next on one DGX Spark

**Question from owner:** "the n-grams are probably quite bad below q6, but I'm unsure."
**Date:** 2026-11-19 · **Auditor:** Hermes research subagent · **Scope:** PLE (n-gram lookup embedding) table precision, the recipe's "PLE scale trap", origin-paper claims, quantization-fidelity evidence, and upgrade options within 121 GiB unified memory.
**Method:** local recipe checkout + read-only SSH inspection of Sparky (`/models`, serving image code) + fetched model cards / papers / community docs. All sources cited `[n]` (ledger IDs, see §6); host artifacts `[H1–H3]`; owner-verified host facts `[OWNER]`; own simulation `[SIM]` (`research/ple_quant_sim.py`, results in `research/ple_quant_sim_results.txt`). Unknowns are marked **⚠️ UNKNOWN**.

---

## 0. Verdicts at a glance

| Question | Verdict |
|---|---|
| What is the "PLE scale trap"? | A **loader bug, not a precision limit**: FP8 E4M3 table bytes read *without* applying the per-table `weight_scale` → uniformly wrong embedding magnitudes → **fluent but wrong answers**; only scored checks catch it [23][24]. Both our fork and the recipe guard against it (hard errors) [25][H3]. |
| Our table's fidelity class | FP8 E4M3 + one global scale ≈ **2.6% row RMSE** [SIM] — **between Q6-class (~1.9%) and Q5_1 (3.8% measured)** [16][SIM]. Below Q6, yes; but **~3× better than Q4-class**, so the owner's "~Q4-class" label is too pessimistic. |
| "n-grams collapse below ~Q6" | **Strong form: REFUTED** by measured evals on this exact table family — even 3-bit and 2-bit tables lose only ~0.1–0.2 GSM8K points and keep 92–95% top-1 agreement [1]. **Weak form (FP8 is noisier than Q6/Q8): SUPPORTED** numerically (~4× the row error of Q8_0) [16][SIM]. **Exact FP8-vs-BF16 eval delta on our stack: ⚠️ UNKNOWN — nobody has published it** [5][H2]. |
| Best upgrade within 121 GiB | **int8 per-row-scaled repack**: same 51.2 GB footprint + 0.64 GB bf16 row scales, ~4× lower row error than FP8, Q8-class fidelity, well-established prior art [21][30][16][19]. Our fork already supports bf16 tables as a drop-in alternative [H3]. |
| Bigger unresolved risk than mantissa bits | Our table is **Qwen-base FP8** while the body is **Swift-finetuned**. Whether Swift's post-training changed the table is **⚠️ UNKNOWN / UNVERIFIED** (§1.5). A Swift-matched **bf16** table exists in ukisai's W4A16 release (§4.6) and enables both the provenance check and the repack. |

---

## 1. What the PLE table stores, and how it is quantized

### 1.1 Mechanism (what a "row" is)

The model is Qwen3.8-Flash-Next (arch `Qwen4ExpForConditionalGeneration`): 125B-parameter main MoE + **51B n-gram embedding parameters**, 6B active per token [3][20]. The PLE table is a **hash-addressed n-gram memory**, not a token embedding:

- Per token, **16 rows** are looked up: **8 bigram heads + 8 trigram heads** (`heads_per_ngram: 8`, `ngram_size: 3`), each row **160 dims**; the 16 rows concatenate to `ple_embed_dim = 2560` (= hidden size) [OWNER][H2 config][18]. Row count **320,001,536 = 128 shards × 2,500,012** (`split_ngram_parts: 128`, `ngram_vocab_size_base: 20M` per head group) [OWNER][H1][SIM check].
- Addressing is deterministic: token n-gram → hash (splitmix64-style, `_MASK64`/`_SPLITMIX_GAMMA` in the model code) → row index [25 context][18]. Deterministic addressing is what makes host-memory offload + async prefetch possible by design [2][3][4].
- **One injection point, early**: `ple_layer_ids: [2]` (checkpoint module `model.language_model.layers.1.ple`) — the tech report places it at Layer 2 "allowing host-memory prefetching to overlap with the computation of the first layer", and ablates that a **single layer is sufficient** [4 §2.3, Table 7][H2 config].
- The looked-up rows are **not added raw**: they pass through `ple.key_proj` / `ple.value_proj` (bf16 in our checkpoint), a **context gate** (sigmoid of a normalized key·query match — Engram-style collision/noise suppression [2][18]), then a dilated short conv (`ple_conv_kernel_size: 4`), and the delta is injected into the 4 Gated-Residual branches [18][H3 ple_layer.py].
- Lookup happens **every forward step** (including MTP draft steps), but only 16 × 160 = 2,560 bytes/token in FP8 — the table is accessed sparsely, which is why both serving stacks keep it on disk and page it in [24][H3].

### 1.2 Our build (`/models/swift-1.5-gb10` + `/models/ple-table-fp8`)

Host-verified facts [OWNER][H1][H2]:

- Table shards: `ngram_embedding.shard_N.weight` = **F8_E4M3 [2,500,012 × 160]**, 128 shard tensors packed into 33 safetensors files (`model-00005…00037-of-00131`, i.e. the PLE subset of the official 131-shard FP8 checkpoint), plus **one per-tensor scale `ngram_embedding.weight_scale` BF16 [1]** — **not blockwise** — and `layer_multipliers` I64[3] (hash metadata).
- Provenance: `/models/ple-table-fp8/README.md` says the table is extracted from the **official `Qwen/Qwen3.8-Flash-Next-FP8`** repo (Qwen's own FP8 release choice), companion to `Saren/Qwen3.8-Flash-Next-ple-table-fp8` [H1][14][13].
- Body: **AutoRound/SignRound W4A16, group 128, symmetric, 50 iters/block**, light tuning (128 ultrachat_200k samples × 512 tokens, seed 42, lr 0.005), source `ukisai/Swift-Qwen3.8-Flash-Next` rev `f0892ab19c7229b912893f65ddc9361b8618f295`; `ignore_layers` includes `.*ple.*` → **in-model PLE weights (projections, gate, conv, norms) stay bf16**; the big table was physically removed from the body shards (`conversion/prep_swift_va.py`) and is served separately [H2 manifest = 10][12].
- Serving: the Saren/GB10 fork's `vllm_ple_mmap.py` mmaps the shard files (page-cache backed, reclaimable), dedups row IDs on CPU (`np.unique`), gathers unique rows via thread pool or `preadv` fast path, stages through pinned buffers, and runs the lookup as a custom op **outside piecewise CUDA graphs** [H3][13].
- **Scale handling in our fork**: `_dequantize_embeddings` multiplies FP8 rows by the global `weight_scale` at lookup time; if the scale is missing it raises `RuntimeError("FP8 PLE embedding is missing its global scale")` — a hard failure, not silent corruption [H3 ple_layer.py]. The mmap module keeps the scale as `_offload_weight_scale` for exactly this path [H3 vllm_ple_mmap.py].
- Supported table dtypes in the fork today: **F8_E4M3, F8_E5M2, BF16, F16** — **no int8** [H3].

### 1.3 The recipe's build (salient-data `qwen38-next-dgx-recipe`, NVIDIA NVFP4 checkpoint)

- The recipe's checkpoint (`nvidia/Qwen3.8-Flash-Next-NVFP4`) quantizes experts to NVFP4 but keeps **PLE in FP8**: `quantized_layers: model.language_model.layers.1.ple.ple_embedding.ngram_embedding → {"quant_algo": "FP8"}` [27]; memory-budget doc: "PLE n-gram embedding tables inside it | **51.2 GB, FP8 E4M3 with a per-table scale**" [24]. **Same precision scheme as ours.**
- Patch 0001 (port of vLLM PR #58815) never loads the table: it reads only the rows each step needs straight from the safetensors files with **64 parallel `pread` workers** (`VLLM_PLE_FILE_GATHER_WORKERS=64` in `serve.env`) [24][25][26]. Staged rows "are served as stored and decoded by the method's `dequantize()`" [25].
- The patch **validates the scale**: a sentinel check raises `ValueError("FP8 PLE checkpoint is missing its global scale")` [25]. It also **refuses NVFP4 PLE** for file-gather: "host_file_gather does not support NVFP4 Qwen4Exp PLE tables; use a checkpoint with a BF16 or FP8 PLE table" [25]. (An NVFP4-PLE variant does exist elsewhere — Inferact's NVFP4 release quantizes "per-layer embeddings in nvfp4 too" [20] — but the recipe does not serve it.)
- Recipe quality gate with this FP8 PLE: **GSM8K 99/100** (Wilson 95% CI 94.55–99.82), arithmetic 12/12, ten-task 9/10, ~131K needle pass, prefix-cache canary pass [28][29].

### 1.4 The "PLE scale trap", exactly

Verbatim from the recipe's `docs/memory-budget.md` [24]:

> "The PLE tables are FP8 with a per-table `weight_scale`. A loader that reads the bytes without applying the scale produces wrong embeddings, and the model still writes fluent text. Only scored checks catch it, which is why every result in this repo carries a GSM8K score and `verify.sh` asks two questions with known answers."

And `docs/troubleshooting.md` [23]: "`verify.sh` fails with fluent but wrong answers → The PLE tables are read without their FP8 scale (a broken or different build) → Rebuild from the pinned base and patches; do not mix images."

**What it is mechanistically:** E4M3 bytes are meaningless without the scale — the stored values are `x / scale` with `scale = amax/448`. Dropping the scale multiplies every memory row by `1/scale` (a large, uniform gain). The model stays fluent because (a) the base transformer pathway is intact, (b) PLE is a **gated auxiliary delta at one early layer**, not the residual stream itself, and (c) the gate/conv can partially absorb magnitude errors. But the *content* of the local-pattern memory is wrong → confident, fluent, incorrect answers (especially knowledge/math). It is a **build/loader integrity failure**, not an inherent property of FP8 precision. Both stacks now fail loudly instead (sentinel `ValueError` in the recipe [25]; `RuntimeError` in our fork [H3]). **Do not mix images/checkpoints** — the trap appears when a loader variant that skips `dequantize()` meets an FP8 table [23].

### 1.5 Provenance caveat — potentially bigger than the precision question

Our stack pairs a **Swift-finetuned body** with the **Qwen-base FP8 table** [H1][H2][14]. Swift 1.5 is a reasoning-efficiency finetune (RL + OPD post-training) of Qwen3.8-Flash-Next [7][8]. **⚠️ UNKNOWN: did Swift's post-training update the n-gram table?**

- If the table was frozen during post-training, base table == Swift table and only precision matters.
- If it was trained, our current table is **value-mismatched** to the body — an accuracy error potentially larger than any mantissa-bit effect, and invisible to the scale-trap guards.
- Circumstantial evidence for freezing: the GB10 repack found Swift's **MTP head byte-identical to base** (29/29 non-expert tensors + 8 sampled expert slices) [H2 README], suggesting auxiliary modules were frozen; ukisai's AutoRound manifest marks 1,406 tensors "bitwise_preserved" [10]. **This is inference, not verification.**
- **Cheap decisive test** (§4.7 step 0): download one bf16 PLE shard from `ukisai/Swift-1.5-Qwen3.8-Flash-Next-W4A16-AutoRound` (which contains the Swift table in bf16, §4.6) and compare rows against our dequantized FP8 base table. Differences ≫ FP8 rounding noise (~2.6% row RMSE [SIM]) on many rows ⇒ the table was trained ⇒ swap to the Swift-matched table **before** any precision work.

---

## 2. What the origin papers / model cards say about table precision and its accuracy role

### 2.1 Lineage of the mechanism

- **PLE = Per-Layer Embeddings**, introduced by Google's **Gemma 3n** (per-layer token-indexed lookup embeddings, cached/offloaded on host) — the Qwen blog explicitly says N-gram Embedding is "Inspired by Per-Layer Embedding in Gemma 3n and works such as DeepSeek Engram" [3]. The 2-bit quantization paper treats Gemma PLE (token-indexed) and hashed n-gram tables as two distinct families with different sensitivity profiles [1 App. H].
- **DeepSeek Engram** — "Conditional Memory via Scalable Lookup: A New Axis of Sparsity for Large Language Models" (Cheng et al., arXiv **2601.07372**, Jan 2026) [2]: modernizes classic n-gram embedding into O(1) conditional memory; U-shaped sparsity-allocation law between MoE compute and static memory; gains not only in knowledge (MMLU +3.4, CMMLU +4.0) but reasoning (BBH +5.0, ARC-C +3.7), code/math (HumanEval +3.0, MATH +2.4) and long-context retrieval (Multi-Query NIAH 84.2 → 97.0); "deterministic addressing enables runtime prefetching from host memory, incurring negligible overhead" [2 abstract]. Notably, **DeepSeek ships its Engram tables in FP8 e4m3 with UE8M0 scales** as the *original* format [1 Table 6 fn. b] — first-party precedent that FP8 n-gram memory is an acceptable release precision.
- **Qwen3.8-Flash-Next** combines both into a single early N-gram Embedding layer (125B + 51B, 6B active) [3][4].

### 2.2 Tech report (QwenLM/Qwen3.8-Flash-Next `tech_report.pdf`) [4]

- **Placement ablation (Table 7):** removing the n-gram layer drops the downstream average 47.30 → 45.44 (GSM8K 65.73 → 59.21, MMLU 64.19 → 62.78 at the 1st-layer variant). Single-layer placement is sufficient; multi-layer splits of the same budget give no consistent benefit. Layer 2 chosen for prefetch overlap with layer-1 compute [4 §2.3].
- **Vocabulary scaling (Tables 8–9):** training loss falls monotonically as the n-gram vocab grows 20×→200×, but downstream accuracy saturates/fluctuates (Chinese benchmarks keep improving). I.e., **more table capacity ≠ proportionally more accuracy** — the table is a cheap capacity axis, not a precision-critical compute path [4 §2.3].
- **Optimizer:** embeddings stay on AdamW while 2-D linear maps use Muon [4 §2.4]; community teardown adds that the table is trained with Adam, **no weight decay** [18].
- **What the report does NOT say:** it never mandates a serving precision for the table. Its FP8 discussion is about the **Gated-Residual state** ("Storing the branches in FP8 halves the bytes moved … with almost no loss in quality") [4 §2.2] — do not conflate that with the table. **⚠️ UNKNOWN: no first-party statement that FP8-table serving is lossless.** FP8-for-the-table is Qwen's *release* choice in the FP8 checkpoint [5][H1], not a report claim.

### 2.3 Qwen's FP8 model card — parity claimed, not demonstrated

`Qwen/Qwen3.8-Flash-Next-FP8` card: "The quantization method is fine-grained fp8 quantization with block size of 128, and its **performance metrics are nearly identical to those of the original model**" [5]. However, the FP8 card's benchmark table is **the same single-column table as the BF16 card** — verified programmatically: 16/16 spot-checked benchmark values identical (SWE-bench Pro 62.5, GPQA 91.7, LiveCodeBench 91.9, HLE 35.9, …) [5][6] — **no FP8-vs-BF16 side-by-side, no delta column, no KL/token-agreement measurement is published**. The claim covers the whole checkpoint (block-128 FP8 weights + per-tensor FP8 PLE); it does not isolate the table. The vLLM official recipe lists the FP8 checkpoint as "Official dynamic FP8 checkpoint with blockwise weight quantization" and reports only a small GSM8K diagnostic (31/32 five-shot on 4×H200) [20]. **⚠️ UNKNOWN: the isolated accuracy cost of FP8-vs-BF16 for the PLE table, per Qwen.**

### 2.4 The table's accuracy role (measured)

From the 2-bit paper's removal controls on **Qwen3.8-Flash-Next BF16** [1 Tables 1, 8, 13, 14]:

| Setting | PopQA | TriviaQA | NQ | GSM8K | Overall (7 tasks) | WikiText-2 PPL | output KL | top-1 agree |
|---|---|---|---|---|---|---|---|---|
| Original (bf16 table) | 36.3 | 82.3 | 42.4 | 87.6 | 75.6 | 4.671 | 0 | 1.000 |
| **Table removed** | 26.6 (−9.7) | 73.4 | 37.6 | 83.0 (−4.6) | 72.4 (−3.2) | 6.476 | .308 | .815 |

The table matters most for **knowledge recall** (PopQA −9.7), moderately for math, and its removal is catastrophic for some architectures (LongCat-Flash-Lite GSM8K 90.8 → 13.0 [1]). For Qwen it is a meaningful but bounded contributor — consistent with a gated, single-layer auxiliary memory.

---

## 3. Evidence for/against "n-gram quality collapses below ~Q6"

### 3.1 Fidelity ladder for 160-dim embedding rows

**Own simulation** [SIM] — 50,000 synthetic rows × 160 dims; exact E4M3 grid rounding, exact bf16 RNE, exact int8; idealized block formats (labelled "-like"). Gaussian rows are the right primary model: the paper measures Qwen within-row kurtosis **2.94–2.97 ≈ Gaussian** [1 Table 15]. Metric: relative RMSE (‖x̂−x‖/‖x‖).

| Format | Gaussian rows | + lognormal row-norm spread | heavy-tail (t7) |
|---|---|---|---|
| bf16 | **0.0017** | 0.0017 | 0.0017 |
| **int8 per-ROW (bf16 scales)** | **0.0066** | 0.0066 | 0.0087 |
| int8 per-TENSOR | 0.0121 | **0.0690** (p99 row 0.586!) | 0.0387 |
| Q6_K-like (6-bit / 16-block) | 0.0192 | 0.0192 | 0.0215 |
| **FP8 E4M3 per-TENSOR (ours)** | **0.0265** | 0.0265 | 0.0265 |
| Q4_K-like (4-bit / 32-block) | 0.0971 | 0.0970 | 0.1133 |
| NVFP4-like (e2m1 / 16-block) | 0.0951 | 0.0951 | 0.0930 |

**Measured community numbers for this exact table** (Unsloth, median per-row RMSE vs BF16 over 3,000 random rows) [16]: **Q8_0 = 0.0053** (54.4 GB), **Q5_1 = 0.0376** (38.4 GB), **IQ4_NL = 0.0757** (28.8 GB), BF16 = 0 (102.4 GB). My int8-per-row sim (0.0066) is consistent with Q8_0 (0.0053; Q8_0 uses finer 32-wide blocks).

**Reading:** FP8 E4M3 per-tensor sits **between Q6-class and Q5_1** — call it **Q5–Q6 class, below Q6 but ~2.9–3.6× better than Q4-class formats**. The owner's "~Q4-class (3-bit mantissa + one global scale)" intuition double-counts the global scale: see §3.2.

**Format caveat:** literal **Q6_K cannot store this table** — K-quants need rows that are a multiple of 256 and these rows are 160 wide; llama.cpp itself falls back to **Q5_1 / Q8_0** for Q5_K/Q6_K requests on this tensor [16]. "Q6" here means a Q6-*class* block format (6-bit/16-block), not the GGUF type.

### 3.2 Why the single global scale barely hurts FP8 (but would kill int8)

E4M3 is **floating point**: the per-tensor scale only shifts the exponent range; relative precision (~2.6% RMS) is magnitude-independent as long as values stay above the subnormal floor (with scale = amax/448, Gaussian values essentially never underflow). Simulation confirms: FP8 error is identical (0.0265) across Gaussian, norm-spread, and heavy-tail rows [SIM]. **Int8 is fixed point**: a single global scale forces every row onto the same absolute grid — with heterogeneous row norms the error explodes (0.0121 → 0.0690, p99 row 0.586) [SIM]. This is exactly Facebook's production finding: "using a single (scale,bias) pair for the entire table usually leads to higher-than-acceptable quantization error. Thus, in practice, we do rowwise quantization … one (scale,bias) pair per row, stored adjacent to that row" [30]. **Consequence: the owner's proposed int8 repack MUST be per-row scaled (as he specified) — and then it is ~4× more faithful than our FP8 at the same footprint.**

### 3.3 Measured end-to-end deltas on this exact table (the decisive evidence)

"N-Gram Memories at Two Bits" (arXiv **2610.21810**) quantizes the **Qwen3.8-Flash-Next 102.4 GB bf16 table** (320.0M rows × 160, 16 rows/token — our table) and measures output KL over 6 domains, top-1 agreement, PPL, and 40 tasks [1 Tables 6, 13, 14, 1, 8]:

| Table format | bpp / GB | KL (geom. mean) | worst-domain KL | top-1 agree | GSM8K | PopQA | PPL |
|---|---|---|---|---|---|---|---|
| Original bf16 | 16.0 / 102.4 | 0 | 0 | 1.000 | 87.6 | 36.3 | 4.671 |
| **NVFP4** (e4m3 scale/16 + fp32/table) | 4.5 / 28.8 | **.0166** | .0289 | **.955** | — | — | — |
| MXFP4 (pow2 scale/32) | 4.25 / 27.2 | .0182 | .0274 | .953 | — | — | — |
| **RTN 3-bit** (min+scale per group) | 3.4 / 21.8 | **.0256** | .0316 | **.947** | **87.4** | **36.4** | 4.757 |
| RTN 2-bit | 2.4 / 15.4 | .0588 | .0990 | .923 | 86.4 | 35.1 | 5.089 |
| CP trellis 2-bit | 2.1 / 13.4 | .0327 | .0438 | .940 | 86.8 | — | 4.830 |
| CP 1.5-bit | 1.6 / 10.2 | .0477 | .0718 | .930 | — | — | 4.994 |
| Removed | 0 | .308 | .481 | .815 | 83.0 | 26.6 | 6.476 |

Overall 7-task score: original **75.6**, RTN-3 **75.5**, RTN-2 **75.4**, CP-2 **75.4** [1 Table 1]. RTN uses per-group min+scale (counted 2×16 bits; Qwen implementation keeps them fp32) [1 App. A.3].

**Implication for our FP8:** E4M3's row error (2.6% [SIM]) is **~3.6× smaller than NVFP4's** (~9.5% [SIM]) and far below RTN-3's uniform-3-bit error. Formats *worse* than our FP8 already produce only **KL ≈ 0.017–0.026, top-1 ≈ 95%, GSM8K −0.2, PPL +0.09**. There is **no cliff anywhere near Q6** in these measurements; degradation is gradual and small until ~2 bits, and even 2-bit tables retain most benchmark scores. (Caveats: measured on the **BF16 base model**, HF eager on 2×H200 — not our Swift W4A16 stack; KL/top-1 are the sensitive metrics, benchmark deltas have wide CIs [1 App. B].) **⚠️ UNKNOWN: the paper does not include an FP8-e4m3-per-tensor or int8-per-row row for Qwen** — our format's exact KL is unmeasured; it should lie between bf16 (0) and NVFP4 (.0166), plausibly ~0.003–0.006 by error-scaling — **extrapolation, not measurement**.

### 3.4 Community practice (what quantizers actually do with this table)

- **Unsloth** ships mix-and-match engram tables for this model (BF16 / Q8_0 / Q5_1 / IQ4_NL) with the RMSE table above, and states the tables are "not quantized that heavily (**4-bit minimum**) since they have random access pattern, and quantizing them heavily will damage the model"; llama.cpp ≥b12233 loads a separate table via `--ple` (PR #31185) [15][16][17]. Their whole-model KLD table (body quantized, table kept ≥4-bit): UD-Q4_K_XL top-1 92.3% / KLD 0.047; Q6_K_XL 94.1% / 0.027; Q8_0 94.1% / 0.027 [15] — i.e., **6→8 bit body changes are already in the noise**, and the table is deliberately kept above the body's precision.
- **llama.cpp/OpenVINO convention:** `token_embd`/output tensors convert to **Q8_0_C (8-bit, one scale per row)**; Q4 models use **Q6_K for token_embd** [19]. Embeddings are routinely held at 6–8 bits while bodies go to 4.
- **Community Qwen3.8 builds:** a 3.84 bpw build = IQ1_M body + **Q5_1 table**; llama.cpp qwen4exp correctness PR #27742: WikiText PPL 4.0068 vs reference 4.0126, top-1 agreement 98%; SGLang host-offload of the table is **bit-exact** with −0.07% throughput [18].
- **vLLM ecosystem:** official FP8 checkpoint keeps PLE FP8; Inferact's NVFP4 release quantizes PLE to NVFP4 too [20] — and per §3.3 NVFP4-PLE costs ~KL .017 / top-1 95.5%, i.e. still functional.

### 3.5 Is the trigram table *more* sensitive than weight quantization?

Partly yes, but the "errors compound through 48 layers" framing overstates it:

- **One injection, not 48.** The delta enters once at layer 2 and propagates through the remaining ~46 layers a single time — like token-embedding noise, not like per-layer weight noise. The Gated-Residual long-range branch does carry early information deep into the network [3], so an early perturbation has a direct path deep — but it is **gated** (sigmoid key·query match) and projected (bf16 key/value proj + conv), which attenuates mismatched/noisy memory [2][18][H3].
- **Empirically the end-to-end effect is small** even at row errors 3.6× worse than FP8 (§3.3): the network tolerates table noise far better than it tolerates table *removal* (KL .017 vs .308) [1].
- **Where sensitivity concentrates:** knowledge/recall tasks (PopQA is the most table-sensitive benchmark [1]); Gemma-style *token-indexed* PLE has a few heavy-tail rows (BOS + ~100 frequent tokens) that dominate quantization loss — keeping just those in bf16 (+0.006 bpp) cuts worst-domain KL .106 → .027 [1 App. H]. **For hashed n-gram tables (ours) this hot-row effect is weak:** protecting sequence-start rows changes aggregate KL by ≤1% (Qwen aggregate ratio 1.008), and frequency-tiered bit allocation does not clearly help Qwen (top-35% tier ratio 1.044) [1 App. E.3]. Row statistics are Gaussian-like with no special outlier rows [1 Table 15].
- **No published evidence that FP8 PLE specifically causes "fluent but wrong" answers.** That symptom is documented as the **scale trap** (loader bug) [23][24], and our fork hard-errors on a missing scale [H3].

### 3.6 Verdict on the owner's hypothesis

- **"Below Q6 the n-grams are probably quite bad" (collapse reading): REFUTED** by the best available measurements on this exact table — 4.5-bpp NVFP4 and 3.4-bpp RTN keep GSM8K within 0.2 points, top-1 ≥ 94.7%, overall within 0.1–0.2 points of bf16 [1]. FP8 is *more* faithful than both.
- **"Our FP8 is below Q6 fidelity" (ordering reading): SUPPORTED** — 2.6% row RMSE vs ~1.9% Q6-class and 0.53–0.66% Q8-class [SIM][16]. It is a real, ~4× noise increase vs int8/Q8, just not a catastrophic one.
- **"~Q4-class": too pessimistic** — Q4-class formats measure 7.6–9.7% row RMSE, ~3× worse than our FP8 [16][SIM].
- **Exact FP8-vs-BF16 accuracy delta on our Swift W4A16 stack: ⚠️ UNKNOWN.** Qwen claims parity without publishing deltas [5]; the GB10 checkpoint README explicitly says "Fidelity to BF16 (token agreement / KL) was not measured" [H2]; ukisai's INT4 quality benchmarks are "pending" [10][11]. The A/B eval in §4.7 would settle it.

---

## 4. Feasible higher-precision options within 121 GiB, and the eval that proves safety

### 4.1 Memory math (computed, [SIM])

Table = 320,001,536 × 160 = 51,200,245,760 elements-values.

| Option | On-disk / cache ceiling | GiB | Row RMSE (Gaussian) | Notes |
|---|---|---|---|---|
| FP8 E4M3 per-tensor (current) | 51.20 GB | 47.68 | 0.0265 [SIM] | +2 B scale |
| **int8 + bf16 per-row scales** | **51.84 GB** (51.20 + 0.64) | **48.28** | **0.0066** [SIM] | scales = 320,001,536 × 2 B = 640,003,072 B, resident in RAM |
| Q8_0 (GGUF) | 54.40 GB | 50.66 | 0.0053 measured [16] | 32-wide blocks |
| Q6-class block (6.5625 bpw) | 42.00 GB | 39.12 | 0.0192 [SIM] | literal Q6_K impossible (160-wide rows) [16] |
| bf16 | 102.40 GB | 95.37 | 0.0017 [SIM] | lossless vs source |

Budget: 121 GiB pool − ~66 GiB resident weights − 21 GiB KV (bf16 KV required; fp8 KV fails on QSA [H2]) = **~34 GiB before OS/CUDA-context/staging (~5–8 GiB) → ~26–29 GiB of page-cache headroom**. Crucially, **the table is never committed**: both stacks demand-page it (recipe: file-gather pread [24][25]; ours: mmap [H3]), so the relevant quantity is *cache hit rate*, not total size. The GB10 README's 860k-context config leaves ~10 GB free on a 128 GB Spark [H2] — consistent. Bytes touched per token: **2,560 B (fp8/int8) vs 5,120 B (bf16)**; at ~50 tok/s decode that is 128 vs 256 KB/s — bandwidth-trivial; the cost of bf16 is **2× random reads and half the row coverage per GiB of cache**, which hits prefill TTFT and cold-cache decode latency, not steady-state bandwidth. (Paper datapoint: bf16 table in pinned host DRAM on 2×H200 cost +5.5% decode time, 83.7 vs 79.3 ms/token [1 §4.4]; on Spark with a smaller cache the penalty would be larger. Paper also notes SSD reads are 4 KB-granular regardless of row format, so fp8→bf16 doubles bytes but not read count [1 App. G].)

### 4.2 Option A — int8 per-row-scaled repack (RECOMMENDED)

**Fidelity:** Q8-class, ~4× lower row error than current FP8 [SIM][16], at **identical footprint** (+0.6 GiB scales). This is the owner's proposal and it is sound.

**Prior art (strong):**
- Facebook production recommender embeddings: **row-wise uint8 deployed for years, ~50% size reduction "without noticeable accuracy degradation"**, with a 0.05% normalized-entropy deployment gate; per-table scales explicitly rejected as too lossy [30][21].
- Row-wise uniform **4-bit** with greedy clipping deployed quality-neutral at Facebook [22].
- llama.cpp/OpenVINO **Q8_0_C = 8-bit, one scale per row** for embedding tensors [19]; Unsloth's **Q8_0 engram table for this exact model**, RMSE 0.0053 [16][17].

**Implementation sketch (our fork, ~50–100 LOC + an offline repack tool):**
1. **Source:** bf16 Swift-matched table from `ukisai/Swift-1.5-Qwen3.8-Flash-Next-W4A16-AutoRound` PLE shards (§4.6) — after the §1.5 provenance check.
2. **Repack tool:** per row `s = max|x|/127` (store bf16), `q = clip(round(x/s), −127, 127)`; write 128 shard tensors `ngram_embedding.shard_N.weight` as **I8 [2,500,012 × 160]** in the same safetensors layout + a `ngram_embedding.row_scales` BF16 [320,001,536] tensor (640 MB). Keep `layer_multipliers` and hash metadata byte-identical.
3. **`vllm_ple_mmap.py` patch:** add `"I8": torch.int8` to `_TABLE_DTYPES` [H3]; load `row_scales` into resident RAM at bind time (640 MB, fine); in `_MmapNgramEmbedding.forward`, after `dev.view(torch.int8)` and inverse-index expansion, multiply by `row_scales[ids]` in bf16 **on GPU** (H2D stays 1 B/dim — half of bf16). The global-scale path (`_offload_weight_scale`) is bypassed for I8; keep the missing-scale hard error semantics for FP8.
4. **`ple_layer.py`:** `_dequantize_embeddings` currently handles FP8 only [H3]; extend (or handle in the mmap module before return) so I8 rows arrive already dequantized in bf16. The custom-op boundary (`vllm::ple_mmap_lookup`, outside piecewise graphs) and CUDA-graph splitting list are unchanged.
5. **Unit checks:** bit-exact dequant vs reference on random rows; dedup/prefill paths; `--load-format dummy` zeros path; scale-missing failure test.

**Risks:** custom-op signature change must keep torch.compile opacity (sm_121 Inductor assert workaround [H3]); row-scale gather adds one 640 MB-resident tensor and an extra GPU multiply per lookup (negligible vs page-fault latency); PREWARM streams 51.2 GB as today. **No memory-budget change** — this is the key advantage over bf16.

### 4.3 Option B — bf16 table drop-in (already supported, zero code)

The fork's mmap module **already accepts BF16/F16 tables** ("16-bit tables need no weight_scale: the stock `_dequantize_embeddings` is a no-op for non-FP8 rows") [H3][13]. Point `VLLM_PLE_MMAP_DIR` at bf16 shards and it works. Costs: 102.4 GB disk, 2× bytes/token, **half the cached-row coverage** at fixed RAM → more NVMe misses (cold prefill ≈ 2× table IO by arithmetic: 5,120 vs 2,560 B/token; no bf16-table prefill measurement is published in the recipe [24][29]). The "95 GiB page cache infeasible" framing is **too strong**: demand paging means it is a *ceiling*, not a commitment — bf16 is feasible, just slower on cache misses and strictly dominated by Option A on fidelity-per-byte. Use bf16 as the **reference arm of the A/B eval**, not necessarily as the production format.

### 4.4 Option C — Q6-style block repack

42.0 GB (39.1 GiB), ~1.9% row RMSE [SIM] — **smaller than int8 but 3× noisier**; only attractive if disk/cache pressure forces <51 GB. Literal Q6_K is impossible (160-wide rows) [16]; a custom 16/32-block 6-bit format + gather kernel would be needed. **Not recommended** vs Option A. (2-bit trellis codes [1] reach 13.4 GB at KL .033 — interesting for extreme compression, but worse fidelity than our current FP8 and a large engineering lift.)

### 4.5 Option D — bf16 hot-subset + low-bit cold

Prior art: Gemma PLE BOS+top-100 bf16 (+0.006 bpp) cuts worst-domain KL .106→.027 [1 App. H]; hot-tier designs exist for Engram. **But for hashed tables the effect is ≤1% aggregate KL** [1 App. E.3], and Qwen frequency tiers don't clearly help [1]. Complexity (two-tier gather, frequency tracking) outweighs the benefit here. Skip unless the A/B eval shows residual loss concentrated on specific rows.

### 4.6 bf16 PLE source availability (answer to the owner's question)

| Source | Matched to Swift body? | Size / access | Status |
|---|---|---|---|
| **`ukisai/Swift-1.5-Qwen3.8-Flash-Next-W4A16-AutoRound` PLE shards** | **Yes** (derived from Swift BF16 rev f0892ab) | ~102.4 GB across 31 dedicated 3.2 GB files (4 bf16 shards each: 4×2,500,012×160×2 B + header = 3,200,016,032 B, matches HF API [12][SIM check]); config `extra_config ".*ple.*": {bits:16, data_type:"float"}` [9]; manifest `embedding_storage_sharing: 31 files / 99,200,497,040 B` [10] | **Best source.** Gated repo, but owner already has access (the body was converted from it [H2]). Only the PLE shards need downloading. |
| `ukisai/Swift-Qwen3.8-Flash-Next` (BF16 Swift) | Yes | ~360 GB full checkpoint, gated [7] | Works but wasteful; only if W4A16 shards unavailable. |
| `Qwen/Qwen3.8-Flash-Next` (BF16 base) | Only if table frozen (§1.5) | 335.28 GiB full [6] | Ungated; extract PLE shards. |
| `unsloth/Qwen3.8-Flash-Next-GGUF` `engram/…-BF16.gguf_file` | Base, not Swift | 102,400,491,712 B [17] | Ready-made single file; needs GGUF→safetensors conversion; base-match caveat. |
| Our current FP8 table dequantized | Base | 51.2 GB on disk | **Not a precision upgrade** — dequantizing FP8 cannot recover lost mantissa bits. |

### 4.7 Eval plan that would prove safety (and settle the unknowns)

**Step 0 — provenance (do first, cheap):** compare ~10k random rows of ukisai bf16 Swift table vs our dequantized FP8 base table. If median row difference ≫ 2.6% (FP8 noise floor [SIM]), the table was trained by Swift → **swap to the Swift-matched table regardless of precision**; re-run everything below with the matched bf16 as reference.

**Step 1 — row-level fidelity:** repack vs bf16 source on ≥3,000 random rows (Unsloth protocol [16]): require median relative RMSE ≤ 0.008 for int8-per-row (sim predicts 0.0066 [SIM]).

**Step 2 — output fidelity (the metric that catches the scale trap):** two servers, identical body, bf16-table reference vs candidate table; fixed corpus of ~200 chunks × 2,047 tokens across web/code/math/chat (paper protocol [1 App. A.2]); greedy next-token **KL + top-1 agreement**. Acceptance (extrapolated from [1], mark as targets not guarantees): int8 ≤ ~0.005 KL / ≥ ~0.98 top-1; FP8 expected between bf16 and NVFP4's .0166/.955. Also run the **scale-trap canary**: a deliberately scale-less build must fail `verify.sh`-style scored checks (proves the guard, per [23][24]).

**Step 3 — scored gates (recipe + GB10 protocols):** GSM8K fixed 100-subset (recipe gate; current FP8 baseline 99/100 [28]), arithmetic 12, ten-task, ~131K needle, prefix-cache canary [28]; plus a **PopQA-style knowledge subset** (most table-sensitive [1]) and AIME-2025 30×2 at xhigh (GB10 baseline 57/60 [H2]). Require no regression outside Wilson/binomial noise.

**Step 4 — performance regression:** single-stream decode tok/s, 6-stream aggregate, cold/warm prefill TTFT at 8k/32k/131k. int8 ≈ FP8 (same bytes); bf16 arm expected slower on cold prefill (~2× table IO) — measure, don't assume.

Only after Steps 0–3 pass should the production table be switched. Keep the FP8 table on disk as rollback.

---

## 5. Explicit unknowns / not verified

1. **⚠️ Did Swift post-training modify the PLE table?** (§1.5) — decisive test defined; not yet run (needs one gated shard download).
2. **⚠️ Exact FP8-vs-BF16 PLE delta on our stack** (KL, top-1, benchmarks) — unpublished anywhere [5][H2]; §4.7 would measure it.
3. **⚠️ FP8-e4m3-per-tensor and int8-per-row KL for the Qwen table** — absent from the 2-bit paper's format set [1]; our placement between bf16 and NVFP4 is an error-scaling extrapolation.
4. **⚠️ Semantics of `layer_multipliers` I64[3]** — hash metadata; exact role not traced in code (not precision-relevant).
5. **⚠️ Cache hit-rate / TTFT impact of bf16 on our exact workload** — estimated from bytes/token and paper datapoints, not measured on Sparky.
6. **⚠️ ukisai W4A16 PLE shard download** — gated; file sizes/dtypes verified via public API + config [9][10][12], actual tensor headers not yet read (owner access required).
7. The 2-bit paper's Qwen evals use the **BF16 base model**, not Swift/W4A16 — deltas are indicative for our stack, not identical [1].
8. Recipe local copies were **diff-verified against upstream raw** (troubleshooting.md, memory-budget.md, PROVENANCE.md all MATCH) — no missing fetches remained.

## 6. Sources

Ledger-rendered web sources [1]–[30] follow; host and local artifacts are listed after. All fetched 2026-11-19.

**Host artifacts (read-only SSH `spark`, 2026-11-19):**
- **[H1]** `/models/ple-table-fp8/` — README.md (provenance: official Qwen FP8 repo) + shard headers `F8_E4M3 [2500012,160]` ×128, `weight_scale BF16[1]`, `layer_multipliers I64[3]` (header facts owner-verified [OWNER], README read via SSH).
- **[H2]** `/models/swift-1.5-gb10/` — `ukisai-quantization-manifest.json` (≡ [10]), `README.md` (GB10 repack: measured accuracy, "Fidelity to BF16 … not measured", MTP byte-identical finding, KV bf16 requirement), `config.json` (PLE fields, GPTQ dynamic `.*ple.*` exclusion), `conversion/prep_swift_va.py` (PLE removal from body shards).
- **[H3]** Serving image `qwen38-flash-dgx:iter6d-20260910` — `vllm/models/qwen3_8_flash_next/nvidia/ple_layer.py` (scale guard, dequant, gated injection) and top-level `vllm_ple_mmap.py` (dtype map, gather, prewarm); dumped read-only to `spark:/home/rendel/ple-audit/`.
- **[OWNER]** Owner-supplied host-verified facts (shard headers, manifest summary, config) — cross-checked against [H1–H3] and [9][10][12] where possible.
- **[SIM]** `research/ple_quant_sim.py` + `research/ple_quant_sim_results.txt` — own numpy simulation (exact e4m3/bf16/int8; idealized block formats labelled "-like"; Gaussian primary per [1 Table 15]).

**Local recipe artifacts (diff-matched to upstream `salient-data/qwen38-next-dgx-recipe@main`):** [23] docs/troubleshooting.md · [24] docs/memory-budget.md · [25] recipe/patches/0001-vllm58815-ple-host-file-gather.patch · [26] recipe/serve.env · [27] model-config.json · [28] results/2026-10-22-8e2beaa3/quality.json · [29] results/2026-10-22-8e2beaa3/summary.md.
## Sources

[1] https://arxiv.org/html/2610.21810v2
[2] https://arxiv.org/abs/2601.07372
[3] https://qwen.ai/blog?id=qwen3.8-flash-next
[4] https://raw.githubusercontent.com/QwenLM/Qwen3.8-Flash-Next/main/tech_report.pdf
[5] https://huggingface.co/Qwen/Qwen3.8-Flash-Next-FP8/raw/main/README.md
[6] https://huggingface.co/Qwen/Qwen3.8-Flash-Next/raw/main/README.md
[7] https://huggingface.co/ukisai/Swift-Qwen3.8-Flash-Next/raw/main/README.md
[8] https://huggingface.co/ukisai/Swift-1.5-Qwen3.8-Flash-Next-W4A16-AutoRound/raw/main/README.md
[9] https://huggingface.co/ukisai/Swift-1.5-Qwen3.8-Flash-Next-W4A16-AutoRound/raw/main/config.json
[10] https://huggingface.co/ukisai/Swift-1.5-Qwen3.8-Flash-Next-W4A16-AutoRound/raw/main/QUANTIZATION_MANIFEST.json
[11] https://huggingface.co/ukisai/Swift-1.5-Qwen3.8-Flash-Next-W4A16-AutoRound/raw/main/VALIDATION.json
[12] https://huggingface.co/api/models/ukisai/Swift-1.5-Qwen3.8-Flash-Next-W4A16-AutoRound/tree/main
[13] https://raw.githubusercontent.com/Saren-Arterius/qwen3.8-Flash-DGX-AutoRound/main/README.md
[14] https://huggingface.co/Saren/Qwen3.8-Flash-Next-ple-table-fp8/raw/main/README.md
[15] https://unsloth.ai/docs/models/qwen3.8-next
[16] https://huggingface.co/unsloth/Qwen3.8-Flash-Next-GGUF/raw/main/engram/README.md
[17] https://huggingface.co/api/models/unsloth/Qwen3.8-Flash-Next-GGUF/tree/main/engram
[18] https://raw.githubusercontent.com/ortegaalfredo/ngram-knowledge-injector/main/docs/qwen3-next-ngram-research.md
[19] https://github.com/ggml-org/llama.cpp/blob/master/docs/backend/OPENVINO.md
[20] https://raw.githubusercontent.com/vllm-project/recipes/main/models/Qwen/Qwen3.8-Flash-Next.yaml
[21] https://arxiv.org/abs/2105.12676
[22] https://arxiv.org/abs/1911.02079
[23] file:///home/sandbox/research/recipe-src/docs/troubleshooting.md
[24] file:///home/sandbox/research/recipe-src/docs/memory-budget.md
[25] file:///home/sandbox/research/recipe-src/recipe/patches/0001-vllm58815-ple-host-file-gather.patch
[26] file:///home/sandbox/research/recipe-src/recipe/serve.env
[27] file:///home/sandbox/research/recipe-src/model-config.json
[28] file:///home/sandbox/research/recipe-src/results/2026-10-22-8e2beaa3/quality.json
[29] file:///home/sandbox/research/recipe-src/results/2026-10-22-8e2beaa3/summary.md
[30] https://arxiv.org/html/2105.12676v1 — Deng et al. 2021 (HTML full text)
