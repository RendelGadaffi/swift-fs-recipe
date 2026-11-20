# Accuracy evidence review — non-BF16 storage/compute in the Swift-Qwen3.8-Flash-Next stack

**Scope.** Every non-BF16 storage/compute option touching the target model on one DGX Spark GB10 (sm_121), served via the FlashStates vLLM v0.33 fork: (1) FP8 KV cache, (2) FP4/INT4 KV, (3) GDN recurrent-state dtype, (4) MTP/draft-layer KV dtype, (5) QSA indexer precision, (6) FP8 block-128 dense-layer cast (plus the FP8 PLE table note). Model: Qwen4Exp — 36 GDN linear-attention layers + 12 full-attention layers with QSA sparse indexer (main attention head_dim 256; indexer heads are 128-dim with partial RoPE [19]), 512-expert MoE, native MTP.

**Owner rule.** Accuracy must not degrade; lossless-only serving. Draft-side approximations are acceptable *because the target verifies every token* (they can only cost acceptance/throughput, never output correctness); anything touching **target** compute/storage needs eval proof before adoption. Verdicts below are for **this model on this hardware/fork**, not generic claims.

**Stack snapshot (current).** KV bf16 · GDN state fp32 · dense side-layers blockwise FP8 (`VLLM_FP8_HYBRID=1`) · routed experts W4A16 AutoRound g128 · draft head int4 (acceptance-neutral, local measurement) · PLE trigram table FP8. The salient-data reference recipe instead ships KV fp8_e4m3 with the MTP layer skipped to BF16, GDN state bf16, and the same block-128 dense cast [6][31][3].

**Method.** All external claims are backed by the citation ledger `accuracy-kv-state-ledger.json` (31 sources, 108 verbatim quotes, fetched 2026-11-19); bracketed numbers refer to the Sources section. Local prior measurements are labeled *local* and listed in the appendix. Where evidence is from a sibling model/hardware, the transfer gap is stated explicitly.

---

## Verdict summary

| # | Option | Verdict | One-line rationale | Gate required (§7) |
|---|--------|---------|--------------------|--------------------|
| 1a | KV fp8_e4m3, uncalibrated (scale=1.0), QSA layers | **GATED** | Recipe ships it on this exact model (GSM8K 99/100, 131K needle pass) [3][7], but our fork/build differs; worst-case published shifts are decode-heavy and retrieval-sensitive [9] | Full battery B1–B4 + kernel accumulation audit |
| 1b | KV fp8_e4m3, calibrated scales | **GATED** | Calibration is the mitigation for persistent downward shift [9][10], not an exemption; per-head scales are FA3-only, QSA path uses per-tensor [10][30] | Full battery B1–B4 |
| 1c | KV fp8_e5m2 | **AVOID** | One fewer mantissa bit than e4m3 at same width; every published validation uses e4m3 [9][24]; zero evidence on this model | — (revisit only with range-overflow evidence + full battery) |
| 2 | KV fp4/int4 (NVFP4, turbo4, q4_0) | **AVOID** | QSA backend rejects non-bf16/fp8 KV [30]; NVFP4 KV measured 44.0 vs 56.8–58.6 tok/s fp8 on this model/GB10 [14][17]; 4-bit slower at every depth [14]; literature 4-bit quality needs machinery the QSA path lacks [20][21][22] | — |
| 3a | GDN state fp32 (current) | **SAFE** | Baseline; no quantization error; cost 0.109 GiB/slot ×5 [15], 35.8 GiB at 64 slots [2] | — |
| 3b | GDN state bf16 | **GATED** | Recipe + SGLang ship bf16 state on this model class with GSM8K 96.9–99% and needle pass [3][15], but no controlled fp32-vs-bf16 A/B at 128k+ exists; delta-rule per-step rounding drift is real (sibling INT8 collapse 81→41 [18]) | B1–B4 + B6 (state-resume + long-gen drift) |
| 3c | GDN state fp16 | **GATED** | Finer mantissa than bf16 but range risk; upstream pairs fp16 with stochastic rounding [11], which is unavailable on GB10 (CC-100-only `cvt.rs`, fp16-only) [12] | Only if bf16 fails; B1–B4 + B6 + range check |
| 3d | GDN state fp8/int8 (live state) | **AVOID** | Unsupported by vLLM/SGLang live-state dtypes [18][12]; INT8 uniform GDN state collapses GSM8K 81%→41% on sibling Qwen3.5-4B; only error-feedback recovers it [18]; fp8 has fewer mantissa bits and per-step requantization | — |
| 4a | MTP-layer KV bf16 (recipe pin, current) | **SAFE** | Recipe A/B: BF16 MTP KV worth ~+7.5% greedy decode over FP8 across 68 prompts [8]; draft KV is 1 of 13 attention layers, small memory cost [2] | — |
| 4b | MTP-layer KV fp8 | **GATED** | Draft-side ⇒ output-lossless by construction, but acceptance is the throughput currency; recipe evidence says net-negative single-stream on GB10 [8]; SGLang uses fp8 draft KV only in high-concurrency AMD cells [15] | B5 (acceptance + decode A/B); revisit only under memory pressure |
| 4c | Draft head int4 (current) | **SAFE** | Local A/B: acceptance identical to bf16 (33.4% vs 34.1%); precision is not the bottleneck, vocab coverage is (*local*) | B5 on any change |
| 5a | QSA indexer Q/K + raw-key ring BF16 (current) | **SAFE** | Recipe explicitly guards indexer rows BF16 [4] and widens the raw-key ring with exact int64 MRoPE positions [5]; selection metadata precision is correctness-critical | — |
| 5b | QSA indexer keys/scores fp8 | **GATED** | Precedent exists (BFLA FP8 indexer key state matches dense on this model [29]; DSA FP8 scoring [28]; V4 BF16 score rounding keeps 99.7% recall [28]) but none validates the *trained* QSA indexer quantized post-hoc; no kernel support today | B1–B3 + retrieval-recall probe; kernel work first |
| 5c | Indexer fp4/int4 | **AVOID** | Top-K selection is discrete: small score errors flip membership; no evidence anywhere | — |
| 6a | Dense block-128 FP8 cast (current, 197 linears) | **SAFE** | Eval-proven on this exact model + scheme: GSM8K 99/100 (Wilson 94.55–99.82), arith 12/12, needle pass [3][7]; scheme is W8A8 block-128 with dynamic per-128 act scales [13] | Keep B1–B2 as regression gates; re-gate any scope change |
| 6b | Per-tensor W8A8 FP8 dense | **AVOID** | Degrades sharply on outlier-heavy models (gemma-4 measured case) [26]; block-128 + dynamic act scales are the mitigation, don't remove them | — |
| 6c | PLE trigram table FP8 (current) | **SAFE** *with scale check* | FP8 PLE is the recipe default, but reading bytes without the per-table scale yields fluent-but-wrong output; only scored checks catch it [2][1] | B2 known-answer checks every build |

---

## 1. FP8 KV cache (e4m3/e5m2; calibrated vs uncalibrated) on hybrid GDN+QSA

### 1.1 What the path actually does on this fork

The pinned base QSA implementation accepts **only BF16 or FP8-e4m3 main KV**: "Qwen4Exp QSA requires a BF16 or FP8-e4m3 main KV cache" and "Qwen4Exp QSA requires BF16 Q and BF16 or FP8-e4m3 K/V" [30]. FP8 KV is stored as "e4m3 bytes in a uint8 cache, written by reshape_and_cache" with per-tensor scales, and is **dequantized on load inside the QSA Triton kernel** — "flash-attn never runs over this cache" [30]. Two consequences:

- The FA3-specific failure modes below (FP8 tensor-core accumulation, query quantization) do **not** apply to the QSA layers on this fork *provided* the Triton kernel dequantizes to BF16 and accumulates in FP32. That is an audit item, not an assumption: verify the fork's kernel before gating (B0 below).
- The GB10 wiki reports the TensorRT-LLM-style FP8 KV path "silently corrupts long-context decode on SM121/GB10" [14] — a concrete precedent that FP8-KV correctness on this silicon is kernel-dependent, not format-guaranteed. Keep the QSA Triton path; never route QSA KV through trtllm kernels.

On the hybrid memory side, `--kv-cache-dtype fp8` does **not** quantize the GDN state: vLLM RFC #55196 measures fp8 KV capacity at "1.84x at 32k context and 1.00x (no gain) at short context" on Mamba/GDN hybrids because the bf16 state page pins the uniform page size [18]. The recipe's measured pool with fp8 KV is 1,002,985–1,094,166 tokens across four boots [2]. So fp8 KV buys long-context capacity, not short-context concurrency, on this architecture.

### 1.2 e4m3 vs e5m2

e4m3 (4 exponent / 3 mantissa bits, ±448) is the format every published KV validation uses [9][10]; DeepSeek-V3 explicitly adopts "the E4M3 format on all tensors for higher precision" even for training, attributing feasibility to fine-grained scaling [24]. e5m2 trades one mantissa bit for range — strictly coarser rounding at equal scale, appropriate for gradients, not KV storage. vLLM accepts `fp8_e5m2` as a KV dtype [10] but there is **no accuracy evidence for it on any model in the sources reviewed**, let alone this one. **Verdict 1c: AVOID.**

### 1.3 Uncalibrated scales: the published worst cases

vLLM's default is uncalibrated: "All quantization scales are set to 1.0" [10]. The vLLM FP8-KV blog (Hopper/Blackwell, Llama-class and Qwen3.5 models — *not* this model) quantifies the risk [9]:

- **Retrieval collapse (the FA3 bug):** "On a 128k needle-in-a-haystack task, FP8 accuracy dropped from 91% (BF16 baseline) to just 13%." Root cause: FA3's FP8 tensor-core accumulator carries only ~14 mantissa bits, and "When the contraction dimension reaches 100K or more, this imprecise accumulation causes drastic numerical errors." The two-level-accumulation fix (promote partial sums to FP32 every 128 elements, DeepGEMM-style, as in DeepSeek-V3 Fig. 7(b)) "brought the FP8 accuracy back to 89%". **On B200 the accumulator issue is fixed in hardware** [9]. GB10 is sm_121 (consumer Blackwell), *not* sm_100 — whether it inherits the fixed accumulator is unverified; on our fork the QSA Triton dequant path sidesteps FA3 entirely (§1.1), which is the structural mitigation.
- **head_dim 256 TTFT cost:** on gemma-4-E2B (head_dim 256), "the TTFT quadratic coefficient is ~1.6x larger for FP8 than BF16" — FP8 dequantization plus two-level accumulation overhead in the prefill attention kernel [9]. This is an FA3/H100 measurement; transfer to the QSA-Triton prefill path on GB10 is unmeasured (our prior research carried it as a caveat — *local*). Expect some TTFT cost; measure it (B0).
- **Decode-heavy evals:** "FP8 KV-cache and attention quantization introduces at most 1-2 points of accuracy degradation, with the lowest recovery at 97% (GPQA:Diamond, BF16 model)" [9]. Long-form retrieval (MRCR) "recovers 97-98% of the baseline AUC@128k score" on H100, and "about 93% in the BF16-model setting and about 96% in the FP8-model setting" on B200 [9]. Decode speed itself improves: FP8 decode slope "at 54% of BF16" (BF16 model) / "68% of BF16" (FP8 model) [9].
- **Short-context is nearly free on the closest Qwen sibling:** on Qwen3.5-27B, "FP8 KV-cache and attention quantization shows negligible accuracy impact (at most 0.7 points)" [9]. (The blog labels Qwen3.5-27B "decoder-only" and does not state its head_dim; do not assume it matches this model's head_dim-256 geometry.) The same model's long-context result is the strongest sibling data point: "even at the extreme of 1M tokens on a strong baseline model, FP8 KV-cache and attention quantization fully recovers the aggregated AUC@1M metric" [9].

Note the blog's NIAH 91→13 collapse was an **accumulation bug**, not intrinsic FP8 rounding; after the fix, residual loss was ~2 points at 128k. Intrinsic uncalibrated-scale risk shows up as a *persistent downward shift* on decode-heavy workloads, which is exactly what calibration addresses.

### 1.4 Calibrated vs uncalibrated

The blog's guidance: "start with uncalibrated FP8 because it is simple and often good enough, but calibrate if you observe this kind of persistent downward shift on your real workload" (demonstrated on Kimi-K2.5 NVFP4) [9]. vLLM's calibration pathway (llm-compressor) supports per-tensor and per-attention-head scales, but "Per-attention-head quantization is currently available only with the Flash Attention backend" [10] — the QSA path uses per-tensor host scales folded into the Triton kernel [30], so **per-head calibration does not apply here; per-tensor calibration does**. Also note FA3 quantizes queries as well as K/V ("queries are quantized to FP8 in addition to keys and values" [10]) — an extra error source the QSA dequant path avoids (Q stays BF16 [30]).

### 1.5 Evidence on this exact model

- **Recipe (vLLM fork, GB10):** ships `--kv-cache-dtype fp8_e4m3` with MTP layer skipped to BF16 [6]; results: GSM8K **99/100** (Wilson 95% 94.55–99.82), arithmetic 12/12, ~131K needle **pass** [3][7]. This is an existence proof that uncalibrated fp8_e4m3 KV can be accuracy-neutral on this model *in that build*.
- **SGLang GB10 A/B (issue #36797):** bf16 KV 54–59 tok/s vs fp8_e4m3 56.8–58.6 tok/s; commenter: "bf16 (54-59, more variance) overlaps fp8_e4m3 (56.8-58.6): no winner yet" [17]. Short-context GSM8K-class quality indistinguishable; fp8 slightly faster and more stable.
- **SGLang cookbook (this model, GB10 + B200/MI355X):** fp8-KV cells score GSM8K 96.9–97.7% across exports and MTP on/off [15].
- **QSA itself costs a little:** BFLA's LongBench-v2 table on Qwen3.8-Flash-Next: Dense (FA3) 57.32 vs QSA 56.99 (−0.33) [29]. Any KV-precision delta sits on top of this baseline.
- **vLLM's own Spark guidance is conservative:** fp8 KV "can reduce KV-cache memory pressure, but it may affect model predictability and can carry a noticeable performance cost on Spark for some workloads; avoid it unless memory pressure requires it and quality checks pass" [27].

**Verdicts 1a/1b: GATED.** The recipe proves feasibility, not transferability to our fork/build. Gate with the full battery (§7, B1–B4) against a bf16-KV baseline on the *same* build, plus B0 (kernel audit: FP32 accumulation after dequant, no trtllm path, TTFT measurement at 32k/128k). If a persistent downward shift appears, calibrate per-tensor scales (llm-compressor) and re-run — calibration changes the verdict path, not the gate. **1c (e5m2): AVOID.**

---

## 2. FP4 / INT4 KV cache

**Verdict 2: AVOID** — on three independent grounds:

1. **No kernel support on the QSA path.** The pinned base raises on anything but BF16/FP8-e4m3 main KV [30]. 4-bit KV would require new gather/dequant kernels — the exact component class that already corrupts long-context decode on SM121 when done wrong [14].
2. **Measured loss on this model + silicon.** GB10 wiki, Qwen3.8-Flash-Next: "NVFP4 KV 44.0 vs fp8_e4m3 56.8-58.6 (BF16 54-59) tok/s" [14]; SGLang issue #36797 reproduces 44.0 tok/s for nvfp4 (default after the NVFP4-KV change) vs 56.8–58.6 fp8, attributing it to "The FP4 packed-KV path's gather-side dequant is expensive on this silicon" [17]. The wiki's depth sweep: "TurboQuant turbo4, q4_0 and NVFP4 KV are slower than f16 or FP8 at every published depth" (−23.6% at 32K, −36.8% at ~110K) [14]. Its standing rule: "KV at FP8, never 4-bit" [14]. (The 44.0-vs-56.8 gap is throughput; the same sources report no quality rescue for 4-bit on this model.)
3. **Literature 4-bit quality requires machinery the QSA path lacks.** KIVI shows "the key cache should be quantized per-channel" (keys have persistent channel outliers) while "the value cache should be quantized per-token", plus a residual full-precision window, to "maintain almost the same quality while using 2.6× less peak memory" at 2-bit [20]. KVQuant reaches "< 0.1 perplexity degradation with 3-bit quantization on both Wikitext-2 and C4" only with per-channel pre-RoPE key quantization, non-uniform NUQ datatypes, and 1% outlier isolation — noting "existing solutions fail to represent activations accurately in sub-4-bit precision" [21]. QServe's KV4 needs "SmoothAttention to effectively mitigate the accuracy degradation incurred by 4-bit KV quantization" [22]. None of per-channel pre-RoPE keys / outlier isolation / smoothing exists in the QSA Triton path, and none of these papers tests a GDN+QSA hybrid with a trained sparse indexer whose top-K selection would consume the degraded keys.

Under the lossless-only rule, 4-bit KV is a target-side change with negative expected value on every axis measured here. Do not gate it; reject it.

---

## 3. GDN recurrent state dtype: fp32 vs bf16 vs fp8

### 3.1 Why the state is the most quantization-sensitive tensor in the model

The 36 GDN layers carry a delta-rule recurrent state updated **every token**: gating "enables rapid memory erasure while the delta rule facilitates targeted updates" [23]. Unlike KV (write once, read many), the state is read-modify-write each step, so storage rounding error is *re-injected and compounded* across the whole sequence. The architecture stabilizes this with L2-normalized q/k — "L2 normalization bounds the magnitudes of 𝒒/𝒌 and stabilizes the rank-one delta transition" [19] — but normalization bounds the update, not the accumulated storage error. The state is the compressed long-term memory of the hybrid: drift here degrades everything downstream, and it is invisible to short-context evals. vLLM RFC #55196 states it plainly: "The recurrent path is the most quantization-sensitive component (Q-S5, arXiv:2406.09477), so this must ship with its own accuracy check (perplexity + one downstream task), not on an assumption of safety" [18].

**Direct sibling-model evidence (the strongest number in this review):** on Qwen3.5-4B (same GDN family), "INT8 uniform state collapses GSM8K 81% → 41%. Adding error feedback recovers all 40 points back to 81%, matching the bf16 baseline." With an int4 residual carry, "INT8 state + int4 residual: 1.28× memory vs bf16 at zero detectable quality cost (37/50 GSM8K vs 38/50 bf16 in a controlled run)" [18]. Read carefully: **bf16 is the reference baseline in that experiment** — bf16 state was not what collapsed; naive sub-bf16 uniform quantization was, and only error-feedback (carrying the rounding residual into the next step) repaired it.

### 3.2 fp32 (current) — SAFE

No quantization error; the lossless reference. Cost: SGLang measures "5 fp32 slots per request at 0.109 GiB" under the default extra_buffer strategy [15]; the recipe budgets 35.8 GiB of state at 64 slots [2]. This is the baseline every candidate below must match.

### 3.3 bf16 — GATED

Evidence *for* neutrality on this model class:
- The recipe ships `--mamba-ssm-cache-dtype bfloat16` [6] and lists "BF16 recurrent state" among deliberate settings [1]. It scores GSM8K 99/100 + needle pass with that state dtype [3][7].
- SGLang's cookbook for this exact model: on SM120/GB10 the Triton GDN kernel is used for both fp32 and bf16 state; "the bf16-state FlashInfer GDN auto-default applies only to SM100"; forcing FlashInfer explicitly "measured the same TPOT (within 0.3 ms) and accuracy" [15]. bf16 state halves slot cost to "(0.055 GiB per slot)" [15].
- SGLang's Qwen3-Next cookbook guidance: "use bfloat16 to save mamba cache size and float32 to get more accurate results. The default setting is float32" [16] — upstream itself frames bf16 as a size/accuracy trade, not a free win.

Evidence *gap*: no published controlled fp32-vs-bf16 A/B on this model at 128k+ context. The recipe's needle pass (~131K) and GSM8K are existence proofs in one build; the delta-rule compounding mechanism (§3.1) means drift risk grows with sequence length, and 32k+ is exactly where our prior research flagged it (*local*). bf16 has 8 mantissa bits; per-step relative rounding ~2⁻⁹ is small, but it is applied to the *accumulated* state every step, and the decay gate α<1 only partially forgets old error.

**Verdict 3b: GATED.** Expected outcome is neutral-to-near-neutral (recipe + SGLang ship it), but the owner rule demands proof on our build: B1–B4 plus B6 (state-resume equivalence and a 32k+ continuous-generation drift probe) against the fp32 baseline. Payoff if it passes: ~2× state slots / ~0.46 ms/step state-traffic relief (*local* estimate) — a concurrency lever, not a single-stream one.

### 3.4 fp16 — GATED (second choice)

fp16 has 11 mantissa bits (finer than bf16) but ±65504 range. Upstream's Nemotron-hybrid example deliberately pairs fp16 state with stochastic rounding: "The example uses FP16 state with stochastic rounding" [11]. **SR is unavailable on GB10 today:** the option is fp16-only and "The Triton backend requires compute capability 10.0 on CUDA or gfx950 on ROCm" [12]; the gate error names the reason — "compute capability 10.0 (data center Blackwell). The `cvt.rs`" PTX instruction is unsupported elsewhere [12]. GB10 is CC 12.1. The FlashInfer GDN backend that could offer SR is SM100-only [15], and the Triton ReplaySSM path "does not support stochastic rounding" [11]. Without SR, fp16 rounding is biased (round-to-nearest-even on a read-modify-write loop), and no source validates fp16 GDN state on this model. **Verdict 3c: GATED** — only pursue if bf16 fails the battery; same gates plus a state-magnitude range check.

### 3.5 fp8 / int8 live state — AVOID

- **Unsupported:** vLLM's mamba cache dtype "allowed values are only auto/float32/float16/bfloat16 (no fp8 or int8)" [18]; same option set in the pinned config [12]. SGLang's int8 mamba support is a *prefix-cache checkpoint store* (`--enable-int8-mamba-checkpoint`, `Int8CheckpointStore`, "~2x prefix capacity"), not the live recurrent update path [18].
- **Mechanism + sibling collapse:** fp8 e4m3 has 3+1 mantissa bits vs int8's 7+1 within a scale; the INT8 uniform collapse (81→41 GSM8K) [18] is an upper bound on how badly naive low-bit state can go, and fp8 requantized every step should be worse, not better. Error-feedback recovery exists only as a research prototype (carrykernel) [18], not in any serving path we run.
- **Do not transfer the paper's FP8 claim:** Qwen3.8-Next reports "Storing the branches in FP8 halves the bytes moved for the residual state relative to BF16, with almost no loss in quality" [19] — that is the **gated-residual (GR) stream**, written once per layer and bounded by gates, *not* the delta-rule recurrent state. Different tensor, different error dynamics.

**Verdict 3d: AVOID.**

---

## 4. MTP / draft-layer KV dtype — why the recipe pins BF16

**The pin.** The recipe runs `--kv-cache-dtype fp8_e4m3 --use-replayssm --kv-cache-dtype-skip-layers 48 --mamba-ssm-cache-dtype bfloat16` [6]: layers 0–47 (the 48 target layers) get fp8 KV; layer 48 — the appended MTP/draft layer — stays BF16. README lists "KV dtype of the MTP layer (BF16 here)" as a deliberate knob [3]; patch 0002 adds the per-layer `KVCacheSpec.kv_cache_dtype` honoring `--kv-cache-dtype-skip-layers` [4]; memory-budget confirms the MTP layer keeps BF16 while target KV is fp8 [2].

**Why (measured, this model, GB10).** The recipe authors' forum writeup: "MTP-layer KV kept in BF16 — worth ~+7.5% greedy decode over FP8 across 68 prompts in our A/B", with the final config "MTP-layer KV in BF16, QSA KV in FP8" [8]. Mechanism (inference from the configuration): the draft layer's KV is read on every draft step *and* every verify forward — k+1 accesses per cycle versus one write — so per-access fp8 dequant overhead is paid repeatedly on the latency-critical single-stream path, while the memory saved is tiny (the MTP layer is 1 of 13 attention layers; its BF16 KV is ~1/13 of the attention KV bytes). The trade flips under concurrency: SGLang's high-concurrency AMD cells (24–80) do use `--speculative-draft-kv-cache-dtype fp8_e4m3` — there "store the target and draft KV caches in FP8 E4M3" is a pool-size lever [15].

**Accuracy semantics.** MTP verification is exact: the target re-scores every drafted token, so draft-KV precision **cannot change the output distribution** — it can only change acceptance rate (throughput). Corroborating: Gemma-4's card reports "MTP (greedy, exact verify) is lossless within GSM8K run-to-run noise" [26]; the Qwen3.8-Next paper reports "no significant change in the mean accepted length after QSA reuse" in the MTP module [19]. Under the owner rule, draft-side precision is therefore *accuracy-safe by construction* — but acceptance is the currency, and the recipe's A/B says fp8 MTP KV costs ~7.5% of it on GB10 single-stream [8].

**Current stack.** MTP KV bf16 (4a): **SAFE**, keep. Draft head int4 (4c): **SAFE** — local A/B measured "int4 head acceptance identical to bf16 (33.4% vs 34.1%)"; the acceptance ceiling is vocab coverage (65536/248320 slice), not head precision (*local*, spec-decode-throughput-levers.json). fp8 MTP KV (4b): **GATED** — draft-side lossless, but require B5 (per-position acceptance + decode tok/s A/B) and expect a net loss single-stream; revisit only under memory pressure or high concurrency, where the SGLang precedent applies [15].

---

## 5. QSA indexer key/storage precision

**Architecture.** The trained indexer "adopts an MQA structure with four query heads and one shared key head, using the partial-RoPE configuration" [19], with "128 dimensions in each indexer head, matching the rotary dimension used in the core attention module" [19] (main attention head_dim is 256; RoPE covers 128 of it). It scores mean-pooled micro-blocks (r=4) and selects top-K (K=2048) tokens for the sparse attention [19]; the serving description matches: QSA "mean-pools the indexer's keys over" micro-blocks of four tokens [28]. Selection is **discrete**: a score error that flips top-K membership silently drops the wrong tokens from attention — the failure mode is retrieval loss, not fluent-but-slightly-off text.

**What the recipe guards.** Patch 0002 keeps the indexer out of the FP8 cast entirely: the attn group "carries the indexer Q/K rows, which" "stay BF16; the attn group needs the unfused projections" [4], and "Routers, gates, hyper-connection mixes, in_proj_ba, the PLE layer, the" "indexer and the embeddings stay BF16 whatever is set." [4]. Patch 0007 widens the QSA raw-key ring to carry "Raw BF16 key, optionally followed by exact int64 MRoPE positions." [5] — positional metadata kept exact, because selection correctness depends on it. **Verdict 5a: SAFE** — this is the validated configuration; keep it.

**Evidence on lower-precision indexing (adjacent, not direct):**
- **BFLA (arXiv 2605.12193), evaluated on Qwen3.8-Flash-Next itself:** a *training-free deterministic* Lightning-style indexer with "a block-level FP8 indexer key state from post-RoPE Q/K without learned indexer projections or model-weight modifications" [29] scores LongBench-v2 57.32 — equal to Dense (FA3) 57.32 and above native QSA 56.99 [29]. Ablation: "Replacing FP8 key-state storage with BF16 provides no accuracy gain." [29]. But the same paper proves a limit: because head-dimension reduction has a nontrivial nullspace, "Deterministic indexing, FP8 precision, and a fixed retention ratio therefore do not by themselves guarantee small score distortion." [29].
- **DSA (DeepSeek Sparse Attention):** the lightning indexer is cheap "mostly through its single shared key, FP8 scoring and a ReLU chosen" for throughput [28] — FP8 indexing is design-intent there, with a *trained* indexer.
- **DeepSeek-V4:** rounds index scores to BF16 for "a 2× speedup for the top-k selector, while preserving a 99.7% recall rate of KV entries" [28] — even BF16 score rounding is measured by recall, not assumed free.
- **Baseline sensitivity of QSA on this model:** QSA already sits −0.33 below dense on LongBench-v2 [29], while at extreme length it *helps*: "QSA improves the RULER score from 90.08 to 93.00 beyond 512K. On MRCR, the score increases from 30.66 to 40.53 at 512K and from 20.71 to 26.44 at 1M." [19].

**Transfer gap.** BFLA's FP8 state pools the *original* K deterministically; it does not quantize the *trained indexer projections* post-hoc. DSA/V4 indexers were trained/co-designed with their precision. No source validates quantizing this model's trained QSA indexer after the fact, and the fork has no fp8 indexer kernel. Note also an indirect exposure that already exists: with fp8 main KV (§1), indexer inputs are dequantized fp8 keys — indexer recall is part of what the §1 battery must catch.

**Verdicts.** 5a BF16 indexer + exact raw-key ring: **SAFE** (keep). 5b fp8 indexer keys/scores: **GATED** — plausible per BFLA/DSA/V4 precedent, but requires kernel work plus B1–B3 and a retrieval-recall probe (top-K agreement vs BF16 indexer at 32k/128k, V4-style [28]) before any adoption. 5c fp4/int4 indexer: **AVOID** — discrete selection amplifies small score errors; zero evidence.

---

## 6. FP8 block-128 dense-layer cast

**The scheme (verified from pinned source, not narrative).** Patch 0002 "casts the checkpoint's BF16 dense linears (GDN, QSA, shared experts, MTP dense, lm_head) to 128x128 block FP8 at load (197 linears)" [4]; memory-budget confirms "also casts the checkpoint's BF16 dense layers to FP8 at load" [2]; the forum reports the same 197-linear cast [8]. Exclusions are explicit: routers, gates, hyper-connection mixes, `in_proj_ba`, the PLE layer, indexer, embeddings stay BF16 [4]. The pinned base's `Fp8PerBlockOnlineLinearMethod` is "Online blockwise FP8 linear quantization. Loads fp16/bf16 weights and quantizes them per-block during loading." [13] with `self.weight_block_size = [128, 128]` and `activation_quant_key = kFp8Dynamic128Sym` [13] — i.e. **W8A8 block-128: static per-block weight scales + dynamic per-128 activation scales**. This is *not* ModelOpt's `FP8_PB_WO`, which is "block-scaled FP8 weight-only (typically 128×128 blocks)" [25]; weight-only accuracy arguments do not transfer wholesale. Our fork's `VLLM_FP8_HYBRID=1` plays the same role as the recipe's `QWEN38_FP8_DENSE=gdn,attn,shared,mtp,lm_head` [31] (owner context; verify scheme parity as a B0 audit item).

**Accuracy evidence on this exact model + scheme.** Recipe build 2026-10-22-8e2beaa3, with the cast active: GSM8K fixed 100-problem subset **99/100**, "Wilson 95% 94.55-99.82%" [3][7]; arithmetic **12/12**; ten-task 9/10; needle **pass**, canary pass [7]. Build gate: "GSM8K at least 98/100, arithmetic 11/12, ten tasks 9/10, needle and canary pass" [3]. **Verdict 6a: SAFE** — this is the rare case where the owner rule's eval proof already exists for the exact model, scheme, and hardware; keep it, and keep B1–B2 as regression gates on every build.

**Supporting evidence (other models).** DeepSeek-V3's fine-grained FP8 framework — "we introduce a fine-grained quantization strategy" of tile-wise 1×Nc / block-wise Nc×Nc groups with high-precision accumulation — keeps "the relative loss error of our FP8-training model remains consistently below 0.25%" vs BF16 at training scale [24]. Gemma-4-12B per-block 128×128 weight-only FP8 (MSE-calibrated): "Quantizing only the weights is lossless on GSM8K (0.9666 vs 0.9636 BF16)" [26].

**Counter-evidence and why the scheme survives it.** Per-tensor W8A8 FP8 "degrades sharply on gemma-4" because "its attention residual stream has persistent per-channel activation outliers that a single per-tensor activation scale crushes" [26]. Two mitigations are already in place here: (i) block-128 granularity + *dynamic per-128 activation scales* confine outlier damage to 128-element groups [13][24]; (ii) the model itself is outlier-hardened — Qwen3.8-Next's gated residual lets "Storing the branches in FP8 halves the bytes moved for the residual state relative to BF16, with almost no loss in quality" [19]. **Verdict 6b: AVOID per-tensor W8A8** — do not "simplify" the scheme; and do not extend the cast to routers/gates/indexer (excluded by design [4]) without a fresh full battery.

**PLE FP8 note (6c).** The PLE n-gram tables are "51.2 GB, FP8 E4M3 with a per-table scale" [2]. The trap is documented: "A loader that reads the bytes without applying the scale produces wrong embeddings, and the model still writes fluent text. Only scored checks catch it" [2]; troubleshooting lists "The PLE tables are read without their FP8 scale (a broken or different build)" as a failure mode [1]. FP8 PLE itself is accuracy-fine *with scales applied* (recipe default, 99/100 build [3][7]); widening "BF16 to FP32 is exact" [1] if a debug baseline is ever needed. **Verdict 6c: SAFE with mandatory B2 known-answer checks every build** — this is a loader-correctness gate, not a precision gate.

---

## 7. Minimal eval battery to gate any future precision change

Protocol constants: same build/commit for baseline and candidate; fixed seeds; recipe sampling for GSM8K (temperature 0.6, top-p 0.95, thinking on, max 3072 tokens) [3][7]; greedy elsewhere. Baseline = current lossless config (bf16 KV, fp32 state, fp8 dense, bf16 MTP KV, bf16 indexer). Run cheap gates first; any failure → revert, or calibrate (KV scales via llm-compressor [9][10]) and re-run the full battery.

| ID | Check | Protocol | Pass threshold | Catches |
|----|-------|----------|----------------|---------|
| B0 | Kernel/config audit (pre-eval, no GPU time) | Confirm QSA Triton dequant→FP32 accumulation, no trtllm FP8 path [14][30]; dense scheme = block-128 W8A8 dynamic act [13]; PLE scales applied [2]; skip-layers/MTP dtype as intended [6] | All assertions hold | Silent-corruption class [14], scheme drift, PLE scale trap [2] |
| B1 | GSM8K fixed 100-problem subset | Recipe protocol [3]; report Wilson 95% CI | ≥98/100 (recipe build gate [3]) **and** CI overlaps the 99/100 baseline [7] | Decode-heavy reasoning drift (the 1–2 pt class [9]) |
| B2 | Arithmetic gate suite (12 scored checks) + endpoint suite + PLE known-answer probes | Recipe fixed checks [3][7] | ≥11/12 arith [3]; all known-answer probes exact | Fluent-but-wrong embeddings/scales [2][1] |
| B3 | Needle-in-haystack at **32k and 128k** | Multi-needle, ≥3 depths × ≥3 repetitions per length; ~131K anchor as in recipe [7] | 100% needle retrieval at both lengths (recipe needle=pass [7]) | Retrieval collapse (FA3-class accumulation [9], indexer recall loss [28][29], trtllm-class corruption [14]) |
| B4 | Long-form perplexity | Held-out long documents (e.g. PG19/govreport subset), 8k–32k windows, baseline vs candidate on identical tokens | ΔPPL ≤ 1% relative (stricter than KVQuant's <0.1-abs at 3-bit [21]; lossless rule) | Diffuse state/KV drift that sparse needle probes miss |
| B5 | Draft-side probe (any MTP/draft change) | Fixed prompt set: greedy token-match vs baseline; per-position acceptance length A/B (precedent: int4 head 33.4% vs 34.1%, *local*) | Greedy outputs identical; acceptance within run-to-run noise; decode tok/s not worse | Acceptance regressions (output is lossless by construction, throughput is not) [8][26] |
| B6 | State-specific probe (any GDN-state dtype change) | (a) Prefix-cache-hit logits == full-recompute logits within tolerance; (b) 32k+ continuous-generation drift probe (counting/repetition/long-CoT tasks) | (a) equivalence; (b) no drift signature vs fp32 baseline | Delta-rule compounding drift [18][19], resume corruption |

Optional extended gates when the cheap battery passes but the change is high-stakes (state dtype, indexer precision): MRCR AUC@128k (blog protocol [9]), RULER multi-key retrieval beyond 512K where QSA is active [19], and an AIME25/MATH500 subset for the decode-heavy tail [9]. For indexer changes add a top-K recall probe (agreement with BF16-indexer selection, V4-style 99.7%-recall metric [28]).

**Decision rule.** Target-side change: B0–B4 (+B6 for state) must all pass on our build before adoption — existence proofs from the recipe [3][7] or SGLang [15] justify *trying*, never *shipping*. Draft-side change: B5 suffices for accuracy (exact verify), but require no acceptance/throughput regression under the owner's performance intent. Any persistent downward shift on B1/B3/B4 with fp8 KV → calibrate per-tensor scales and re-run [9][10]; if it persists, reject.

---

## Appendix A — local evidence (internal, not in the web ledger)

- `/home/sandbox/swift-fs-throughput-research.md` — prior findings carried into this review: fp8 KV ~neutral short-ctx on this model; 1–2 pt decode-heavy cost uncalibrated; head_dim-256 TTFT caveat; pre-fix NIAH collapse; 4-bit KV 44.0 vs 56.8–58.6; GDN bf16 drift risk at 32k+; upstream SR for Nemotron hybrid; recipe MTP-KV-BF16 pin.
- `/home/sandbox/research/sm121-decode-levers-evidence.md` — sm_121 decode-lever evidence (fp8-KV hybrid capacity, kernel caveats).
- `/home/sandbox/spec-decode-throughput-levers.json` — measured: int4 draft head acceptance identical to bf16 (33.4% vs 34.1%); vocab-coverage ceiling (65536/248320 slice); fork draft-precision configs (fp8 = per-row weight + per-token act scales; nvfp4 = W4A16).
- `/home/sandbox/research/recipe-src/` — local clone of salient-data/qwen38-next-dgx-recipe at build 2026-10-22-8e2beaa3; `base-vllm/` pinned at vLLM commit `8e2beaa3bff595577a069d49d96bde9074294ec2`. Remote `main` copies of patches 0002/0007, serve.args, serve.env, quality.json were diffed against the clone: identical. Pinned-base `qsa.py` and `online/fp8.py` fetched from the pinned commit and diffed against the clone: identical.
- Ledger: `/home/sandbox/research/accuracy-kv-state-ledger.json` (31 sources, 108 verbatim quotes).

## Appendix B — transfer-gap register (where evidence is NOT this model/this silicon)

| Claim source | Model/HW in source | Gap to our stack |
|---|---|---|
| vLLM FP8-KV blog [9] | Llama-class, Qwen3.5-27B, gemma-4-E2B; H100/B200, FA3 | NIAH collapse was FA3-specific (fixed); QSA-Triton path differs; sm_121 accumulator behavior unverified |
| Gemma-4 FP8 card [26] | gemma-4-12B, Hopper/Blackwell, weight-only | W8A8-block (ours) ≠ weight-only; outlier profile differs (GR-hardened model [19]) |
| INT8 state collapse [18] | Qwen3.5-4B GDN | Sibling architecture; bf16 was the *baseline* there, not the failure |
| BFLA FP8 indexer [29] | Qwen3.8-Flash-Next (this model!) but deterministic indexer, H200 | Not the trained QSA indexer; prefill-only method |
| SGLang cookbook cells [15] | This model; GB10/B200/MI355X, SGLang kernels | Different engine/kernels than our vLLM fork |
| Recipe results [3][7] | This model, GB10, vLLM fork build 8e2beaa3 | Closest evidence; still a different build than ours |
## Sources

[1] https://raw.githubusercontent.com/salient-data/qwen38-next-dgx-recipe/main/docs/troubleshooting.md
[2] https://raw.githubusercontent.com/salient-data/qwen38-next-dgx-recipe/main/docs/memory-budget.md
[3] https://raw.githubusercontent.com/salient-data/qwen38-next-dgx-recipe/main/README.md
[4] https://raw.githubusercontent.com/salient-data/qwen38-next-dgx-recipe/main/recipe/patches/0002-fp8-dense-and-draft-vocab.patch
[5] https://raw.githubusercontent.com/salient-data/qwen38-next-dgx-recipe/main/recipe/patches/0007-vllm54912-widen-the-qsa-raw-key-ring.patch
[6] https://raw.githubusercontent.com/salient-data/qwen38-next-dgx-recipe/main/recipe/serve.args
[7] https://raw.githubusercontent.com/salient-data/qwen38-next-dgx-recipe/main/results/2026-10-22-8e2beaa3/quality.json
[8] https://forums.developer.nvidia.com/t/six-weeks-optimizing-qwen3-8-flash-next-on-one-dgx-spark-67-5-tok-s-median-decode-80-on-structured-work-reproducible-recipe-with-raw-data/385463
[9] https://vllm.ai/blog/2026-04-22-fp8-kvcache
[10] https://docs.vllm.ai/en/latest/features/quantization/quantized_kvcache
[11] https://docs.vllm.ai/en/latest/features/automatic_prefix_caching
[12] https://raw.githubusercontent.com/vllm-project/vllm/main/vllm/config/mamba.py
[13] https://raw.githubusercontent.com/vllm-project/vllm/8e2beaa3bff595577a069d49d96bde9074294ec2/vllm/model_executor/layers/quantization/online/fp8.py
[14] https://raw.githubusercontent.com/sovereignbrah/gb10-inference-wiki/main/05-decode-optimization.md
[15] https://docs.sglang.io/cookbook/autoregressive/Qwen/Qwen3.8-Flash-Next.md
[16] https://docs.sglang.io/cookbook/autoregressive/Qwen/Qwen3-Next
[17] https://github.com/sgl-project/sglang/issues/36797
[18] https://github.com/vllm-project/vllm/issues/55196
[19] https://arxiv.org/html/2608.30320v1
[20] https://arxiv.org/abs/2402.02750
[21] https://arxiv.org/abs/2401.18079
[22] https://arxiv.org/abs/2405.04532
[23] https://arxiv.org/abs/2412.06464
[24] https://arxiv.org/html/2412.19437v2
[25] https://docs.vllm.ai/en/stable/features/quantization/modelopt
[26] https://huggingface.co/AxionML/Gemma-4-12B-FP8
[27] https://vllm.ai/blog/2026-06-01-vllm-dgx-spark
[28] https://models.inteligile.com/articles/sparse-attention-and-indexing.html
[29] https://arxiv.org/html/2605.12193v2
[30] https://raw.githubusercontent.com/vllm-project/vllm/8e2beaa3bff595577a069d49d96bde9074294ec2/vllm/models/qwen4_exp/nvidia/qsa.py
[31] https://raw.githubusercontent.com/salient-data/qwen38-next-dgx-recipe/main/recipe/serve.env
