# FP8 TARGET lm_head quantization — spec + accuracy evidence review

**Task opt150 / target-head lever.** Swift-Qwen3.8-Flash-Next on one DGX Spark GB10 (sm_121, 121 GiB unified LPDDR5x, ~230–245 GB/s effective), FlashStates vLLM fork, DFlash2 block drafter k=7, block rejection sampling. Goal: quantize the **target** lm_head bf16→fp8 to cut ~2.65 ms/cycle (~+4% counting tps) while passing the owner accuracy rule (GSM8K-100 ≥98 vs baseline 99, needles 32k/128k pass, ≥99% greedy token-match, ΔPPL ≤1%).

**Verdict (summary).** GO, gated. The "lm_head is outlier-sensitive, never quantize it" folklore is **half-true**: the head is the single most sensitivity-concentrated layer for **sub-8-bit** formats and its stop/continue margins are fragile, but **FP8 e4m3 with per-channel-or-finer weight scales is measured loss-neutral on this exact model and silicon** by two independent builds (§1.2), and NVIDIA ships an FP8 target lm_head shared with MTP drafting in a released checkpoint [15]. Recommended scheme: **reuse the fork's existing `quantized_lm_head_copy(..., "fp8")` machinery (per-row weight scales + dynamic per-token activation scales, W8A8) for the TARGET head, forcing the sm121-proven `TritonFP8ScaledMMLinearKernel`**, swapping only the target's module reference after drafter load so the shared draft head stays bf16 (§2–3). One premise correction: that Triton kernel is **W8A8, not W8A16** (§2.1).

**Evidence tiers used below:** *measured* = published number from a running build; *computed* = arithmetic verified in Python this session; *snippet* = claim taken from a search-result excerpt of the cited page, not a full-page read (flagged inline); *speculated* = our inference, unmeasured on this checkpoint. Local code claims cite `file:line` in the fork snapshot (`/home/sandbox/research/fork-snapshot/`) or the recipe clone (`/home/sandbox/research/recipe-src/`). Web ledger: `opt150/head-spec-ledger.json` (22 sources; verbatim quotes attached for the load-bearing ones).

---

## 1. Published evidence: lm_head / output-projection quantization sensitivity

### 1.1 Why the head is structurally different (mechanism, not folklore)

- **No downstream correction.** "Unlike errors inside a transformer block, an LM-head error is not followed by normalization, a residual path, or another learned transformation; it reaches the softmax directly" (ARCHead, arXiv 2608.02703) [13]. Every other linear's error is partially absorbed by norms/residuals; the head's error is the output error.
- **Weight-space MSE is the wrong objective.** Final hidden states are anisotropic: "a small error along a frequently activated direction can alter many vocabulary logits, whereas a larger error along a nearly inactive direction may have little effect" [13]. This is why naive INT4 head quantization fails (Qwen3-8B-Base: storage-matched naive INT4 relative PPL 1.14–1.16 vs ARCHead's 1.007 at 25.6% of BF16 storage) [13] — and why activation-aware scale choice matters more here than in the body.
- **The fragile quantity is a logit *difference*, not a logit.** NVIDIA's Nemotron 3.5 report isolates the stop-versus-continue decision as `margin = h·(v_stop − v_cont)`: "the decision lives in the difference of two nearly-orthogonal rows, where a small rotation of each becomes a large perturbation of their difference" [14] (snippet). FP4 head weights leave accuracy benchmarks unchanged but inflate verbosity by flipping this margin; hence "**the lm_head should stay at FP8 weights or above**" [14] (snippet), corroborated by the released-recipe precision table [15].
- **Activation outliers do reach the head input.** LLM.int8() established systematic emergent outliers at ≥6.7B params, concentrated in ~6 feature dimensions and active in up to 75% of sequence positions; plain vector-wise int8 fails and mixed-precision decomposition is required [3] (snippet). The head input is the final-RMSNorm residual stream, so those same channels appear in `x`. A Gemma-3-1B study states it directly for the head: "Direct per-channel quantization of activations incurs a large accuracy loss due to outlier channels in x, whereas the weights W are distributed far more evenly" [1]. SmoothQuant's framing: weights are easy to quantize, activations are not; per-channel *activation* quantization preserves accuracy but is incompatible with GEMM kernels, so difficulty is migrated to weights via per-channel smoothing [7][8] (snippets).
- **Outliers are not a law of nature.** They depend on the training recipe; bf16 training suppresses them, and a 52B model trained accordingly took INT8 W8A8 on both sides with 0.26% average degradation [6] (snippet). Qwen3.8-Next's gated-residual stream is explicitly outlier-hardened (FP8 residual storage "almost no loss in quality", local review `accuracy-kv-state.md` §6 citing arXiv 2608.30320). Our model is bf16-trained with GR — the mild-outlier regime, *speculated* to transfer.

### 1.2 Direct measurements on THIS model + silicon (strongest evidence)

**(a) jschmied / josch15366 blockwise-FP8 head, GB10 sm_121** [10][11] — *measured, third-party, Qwen-base head (not our Swift head)*:
- Artifact: `lm_head.weight` F8_E4M3 `(248320, 2560)` + `weight_scale_inv` F32 `(1940, 20)` = **128×128 block scales**, 606.2 MiB [10].
- No-spec decode: code 23.2→26.1 tok/s (+12.5%), factual 23.7→26.2 (+10.5%), German 23.5→25.4 (+8.1%); bandwidth model predicted ~+10%, measured +11% [10][11].
- Quality: paired NLL/token 0.9687→0.9628 (−0.60%) over 14 chunks / 646 held-out tokens (prose, code, German, French, technical); 9 chunks improved, 5 worsened — "mixed signs, so this is noise, not damage"; tasks 10/10 both arms [10][11].
- **With MTP k=2: c=1 29.2→36.3 tok/s (+24%), c=16 139.6→167.8 (+20%); "Acceptance is unchanged — mean accepted length 2.21 against 2.15"** [10]. The head is read k+1 times per speculative step, so halving it pays multiply [10].
- Format decision (weight-space, 16,384 sampled rows vs the BF16 head): **FP8 blockwise reconstruction error 2.642% vs NVFP4 plain-max 9.491%**; on sibling Qwen3.8-27B an NVFP4 head measured **2.4% worse NLL in 8/8 chunks** and was declined; Local-Hessian calibration cannot close a 6.85 pp gap (it bought 1.35 pp on experts) — "the head stays FP8" [11].
- Caveats they report: resident memory went **up** ~2.4 GiB (hypothesis: a dequantized BF16 copy retained alongside FP8 — our B0 audits for this); their quality gate was NLL+tasks, **not** GSM8K/needles; their vLLM needed three plumbing fixes (§1.5); the tensor is a drop-in **only** for checkpoints whose bf16 head matches sha256 `40bddd25…` — "a checkpoint shipping a different one will produce wrong logits, not an error" [10][11]. **Our Swift head (int8-GPTQ-unpacked, P-09) is not that tensor — we quantize online from our own loaded head, never drop theirs in.**

**(b) salient-data recipe, build 2026-10-22-8e2beaa3, GB10** [19][20] — *measured, sibling checkpoint, full owner-gate battery*:
- Patch 0002: "QWEN38_FP8_DENSE casts the checkpoint's BF16 dense linears (GDN, QSA, shared experts, MTP dense, **lm_head**) to 128x128 block FP8 at load (197 linears)" [19]; the patch hands `quant_config` to `ParallelLMHead` and notes "the V2 speculator shares this head with the MTP drafter, whose reduced-vocabulary path (mtp.py) rebuilds its draft rows as BF16 when the head is FP8" (local clone `recipe/patches/0002-fp8-dense-and-draft-vocab.patch:107-125`).
- `results/2026-10-22-8e2beaa3/quality.json`: **GSM8K 99/100 (Wilson95 94.55–99.82), arithmetic 12/12, ten-task 9/10, needle pass, canary pass** [20] — i.e., the exact owner gate passed with a block-128 W8A8 FP8 target head on this model family and silicon. This is the existence proof that FP8 head quantization can be gate-neutral here; it is still a different build/checkpoint than ours (transfer gap, §1.7).

### 1.3 NVIDIA primary evidence (hybrid Mamba+MoE, released checkpoint)

Nemotron 3.5 Super/Lightning technical report + quantization docs [14] (snippet)[15] (Table 39 numbers via the Open Models Almanac digest [2], full-page read):
- ModelOpt AutoQuantize sensitivity scan: "**the lm_head accounts for nearly half the NVFP4 sensitivity**, attention and Mamba projections come next, and MoE experts are comparatively robust" [15].
- Table 39: on identical hidden states the stop-vs-continue choice flipped **2.45% with an NVFP4 head vs 0.78% with an FP8 head**; NVFP4 head still holds high top-1 agreement — the failure is margin/verbosity, not argmax [2]. Real output-head weight error: NVFP4 0.0952 vs FP8 0.0265 (3.6×) [2].
- Released "aggressive" recipe: **lm_head FP8** (BF16 in the conservative tier; W4A16 only in an unreleased "very aggressive" tier) [15].
- **Spec-decode precedent:** "the released checkpoint quantizes the MTP experts to NVFP4 W4A4 … and the shared lm_head to FP8. This barely changes acceptance length while speeding up drafting" [15]; Table 20 (NVFP4 backbone, NVFP4 MTP experts): head BF16→FP8 moves acceptance draft-5 4.066→4.069, draft-7 4.518→4.514, projected speedup 1.043→1.114 [15]. "FP8 quantization of the target lm_head was ultimately selected, thus a single FP8 lm_head serves both target verification and MTP drafting" [14] (snippet).
- Projected head-latency reduction: **FP8 −49%, W4A16 −71%** [14] (snippet) — consistent with our bandwidth arithmetic (§5).
- Per-tensor caveat: "per-tensor FP8's dynamic range constrains attention logit granularity" [14] (snippet) — NVIDIA's own reason to prefer finer scales where margins matter.

### 1.4 Per-tensor vs per-channel vs int8 — the granularity evidence

- **vLLM's recommended FP8 recipe is per-channel weights + dynamic per-token activations** (`FP8_DYNAMIC`): "Static, per-channel quantization on the weights; Dynamic, per-token quantization on the activations … we do not need any calibration data" [4] (snippet). The fork's `Fp8PtpcOnlineLinearMethod` docstring says its layout "matches the llmcompressor's FP8_DYNAMIC recipe, so accuracy is comparable" (upstream `online/fp8.py:422-431`, fetched copy in scratch).
- **INT8 W8A8 at the same granularity is downstream-neutral at 70B:** Llama-3.1-70B-Instruct quantized.w8a8 (static per-channel weights + dynamic per-token acts): GSM8K CoT 93.10→93.25 (100.2% recovery), MMLU 99.7%, average 100.2% [5] (snippet). So 8-bit-class head/body quantization at per-channel granularity is not inherently destructive; format (int8 vs fp8) matters less than scale granularity and outliers.
- **Per-tensor W8A8 is the measured failure mode:** gemma-4 "degrades sharply" because "its attention residual stream has persistent per-channel activation outliers that a single per-tensor activation scale crushes"; the same card's per-block-128 **weight-only** FP8 is "lossless on GSM8K (0.9666 vs 0.9636 BF16)" [22; local review `accuracy-kv-state.md` §6]. Local verdict 6b already AVOIDs per-tensor W8A8 for the body; the head inherits that verdict.
- **Head-input outliers are real but smoothable:** manual SmoothQuant (α=0.5) on Gemma-3-1B's tied lm_head, INT8 W8A8, RTX 5090: **top-1 agreement 98.90%** on a 181-token held-out probe, **+0.85% perplexity**, isolated head-only speedup **1.071×** [1]. Note the small probe (181 tokens) and small model — directionally supportive, not a precision bar for us. The same paper documents a TensorRT-LLM exporter bug that "fake-quantizes" Gemma heads (scales present, weights still fp16) — a tooling trap, not a precision result [1].
- **Practice treats the head as relatively sensitive, not untouchable:** llama.cpp promotes `output.weight` to **Q6_K in every K-quant mix** (Q4_K_S/M, Q5_K_S/M; even Q3_K_M and Q2_K_L/XL keep output q6_k) and exposes `--output-tensor-type` / `--leave-output-tensor` [17][18] (snippets). Qwen's **official** `Qwen3.8-Flash-Next-FP8` release (block-128, dynamic acts) lists **`lm_head` first in `modules_to_not_convert`** [9] — the vendor keeps the head bf16. jschmied's investigation attributes this to **plumbing, not danger**: three independent vLLM blockers (no `quant_config` passed to `ParallelLMHead`; authoritative `ignore` list; vocab loader asserts `loaded_weight.shape[output_dim] == org_vocab_size`, which a `[1940,20]` scale tensor fails) — "that is not because it is unsafe" [10][11]. A community CPU engine quantizes this model's lmhead to **int8 per-row** (`max|w|/127`) for decode GEMVs (colibri docs, search snippet, low confidence).
- **Producer intent for OUR checkpoint:** the Swift producer shipped the head as **INT8 GPTQ g128 symmetric** (scales `[20, 248320]` fp16, per-128-input-group × per-output-channel); we unpacked it to bf16 (P-09, `recipe/patches/fix_lm_head.py:1-30`). So the producer considered an int8-class head acceptable; our bf16 head is *higher* precision than producer intent (`docs/accuracy-impact.md:17`). Nuance: our "bf16 baseline" already carries int8-g128 rounding vs the original trained head; fp8 per-row re-rounding adds ~2–3% relative element noise on top (*computed* from e4m3's 2⁻⁴ max relative rounding error; consistent with the 2.642% measured blockwise figure [11]). Gates compare against the **current stack**, not the pristine head.

### 1.5 Counter-evidence (kept honest)

- **lribeiro Qwen3.8-27B autoresearch** (sibling: 64-layer dense GDN hybrid, same 248,320 vocab): "Quantizing lm_head to FP8 increased KLD by ~30%. … **Verdict: always keep lm_head in BF16**" [16]. Read carefully: their whole-model KLD baselines are ~0.011–0.013, so +30% ≈ +0.003–0.004 absolute — a small absolute shift reported relatively; the head-experiment scheme is not specified in §8.3 (their FP8 configs elsewhere are per-channel static weight-only or W8A8 dynamic per-token) [16]. Single grey-literature experiment, different (dense, non-GR-hardened?) sibling, no downstream eval. It contradicts the two §1.2 builds on *this* model; weight it as a risk signal (head quantization is not automatically free on every Qwen3.8 variant), not a veto.
- **NVFP4 head is genuinely bad on this family:** +2.4% NLL 8/8 chunks (27B) [11]; 9.491% reconstruction [11]; NVIDIA stop-flip 2.45% [2]. Do not "upgrade" this lever to 4-bit later without a new battery.
- **Naive INT4 head:** relative PPL 1.14–1.16 on Qwen3-8B-Base [13]. The folklore is correct at 4 bits.
- **Gemma-3 tied-head export trap** [1] and **jschmied's +2.4 GiB resident anomaly** [11]: implementation bugs masquerading as precision results. Our B0 audit covers both classes.

### 1.6 Folklore verdict table

| Claim | Verdict | Evidence |
|---|---|---|
| "lm_head is the most quantization-sensitive single layer" | **Verified for sub-8-bit** (≈half of NVFP4 sensitivity); at FP8 it is manageable | [15][2][11] |
| "Head error hits softmax directly, no norm/residual absorbs it" | **Verified** (mechanism) | [13] |
| "Never quantize lm_head / always keep BF16" | **Refuted at FP8 per-channel-or-finer on this model**: +11% decode, NLL noise, 10/10 tasks, acceptance unchanged [10]. Recipe GSM8K 99/100 with FP8 head [19]. NVIDIA ships an FP8 shared target+MTP head [15]. Over-generalized from 4-bit results and one sibling KLD experiment [16] |
| "Per-tensor scales are fine for the head" | **Refuted**: row-norm spread + activation outliers; gemma-4 per-tensor collapse [22]; NVIDIA per-tensor granularity caveat [14]; vLLM recommends per-channel+per-token [4] |
| "Activation outliers make W8A8 head impossible" | **Refuted with per-token dynamic scales / smoothing**: FP8_DYNAMIC recipe [4], SmoothQuant head top-1 98.90% [1], 70B int8 per-channel GSM8K 100.2% [5] (outliers are training-dependent, §1.1) |
| "Qwen keeps the head bf16 because FP8 hurts" | **Unproven / likely plumbing**: official config excludes it [9], but three independent vLLM blockers explain the default [10][11], and two builds quantize it successfully [10][19] |
| "FP8 head will cost acceptance in spec decode" | **Refuted so far**: 2.21 vs 2.15 (noise) [10]; NVIDIA 4.066→4.069 / 4.518→4.514 [15]. Must still measure on our build (B5) |

### 1.7 Transfer gaps

- §1.2a is the **Qwen-base bf16 head** on a different vLLM (ModelOpt mixed-precision path), gated by NLL/tasks only — not our Swift int8-unpacked head, not GSM8K/needles. §1.2b is the **sibling recipe checkpoint/build** with the full gate but block-128 (finer than per-channel on both axes). NVIDIA is a different architecture (Mamba+MoE, GB200). The Gemma-3 head result is a 1B tied head on RTX 5090 with INT8+SmoothQuant. **No source measures per-channel W8A8 fp8 on OUR Swift head** — that is exactly what §4's battery establishes. Existence proofs justify *trying*, never *shipping* (local decision rule, `accuracy-kv-state.md` §7).

---

## 2. Scheme selection for this fork (least code, proven kernel)

### 2.1 Premise correction: the proven Triton kernel is W8A8, not W8A16

`TritonFP8ScaledMMLinearKernel` (`linear-kernels/scaled_mm/triton.py:159-196`) accepts per-tensor/per-token **activation** scales and per-tensor/per-channel/per-token **weight** scales (`can_implement`, :169-180), and its base class **quantizes the activations to fp8 inside `apply_weights`** via `QuantFP8` (`scaled_mm/ScaledMMLinearKernel.py:139-174`, esp. :164-165). So "per-channel fp8 W8A16 via TritonFP8ScaledMMLinearKernel" is a category error: the kernel proven on sm121 for the P-11 draft scorer is **W8A8 with per-channel weights + dynamic per-token activations** (PTPC). True fp8 **W8A16** (weight-only, bf16 activations) runs on the Marlin/Humming W8A16 kernels via `init_wfp8_a16_linear_kernel` (`linear-kernels/__init__.py:1153-1189`; `Fp8PtpcOnlineLinearMethod` with `activation_quant_key=None`, upstream `online/fp8.py:504-514`). P-11's `_Rows` fp8 arm itself uses the W8A16 *table* with the Triton kernel forced and a per-tensor activation placeholder (`recipe/patches/final/draft_vocab.py:141-158`) — fork drift worth knowing, but for the target head we use the method's default PTPC path.

### 2.2 Options compared

| Option | Scheme | Kernel on sm121 | Code delta | Accuracy evidence | Verdict |
|---|---|---|---|---|---|
| **A. `quantized_lm_head_copy(target_head, "fp8")` for the TARGET** | e4m3, per-row weight scale [N,1], dynamic per-token act (W8A8 PTPC) | `TritonFP8ScaledMMLinearKernel` **forced** (proven: P-11 scorer; default selector picks broken Humming on this fork — §3.3) | ~40–60 LOC hook + env knob; no checkpoint change | FP8_DYNAMIC-equivalent layout [4]; per-channel granularity is the documented sweet spot; head-specific proof is block-128 (§1.2), per-channel is coarser on both axes → gate required | **RECOMMENDED** |
| B. `Fp8Config` per-tensor online | one weight scale for the whole [248320,2560]; act per-tensor when cutlass unsupported (`Fp8PerTensorOnlineLinearMethod.activation_quant_key`, upstream `online/fp8.py:206-210`) | varies; per-tensor act likely on sm121 | medium (must defeat `_UNQUANT_HEAD` guard, `vllm_fp8_hybrid.py:80-81,151-156`) | **worst granularity**: crushes small-norm vocab rows + channel outliers; gemma-4 per-tensor collapse [22]; NVIDIA caveat [14] | **REJECT** |
| C. W8A16 weight-only per-channel fp8 | same per-row weights, **bf16 activations** (`Fp8PtpcOnlineLinearMethod(activation_quant_key=None)`) | `MarlinFP8ScaledMMLinearKernel` (`scaled_mm/marlin.py:29-47`, CC≥7.5; int4 Marlin proven here via P-07, **fp8 Marlin unproven on sm121**; disabled under `VLLM_BATCH_INVARIANT`) | ~same as A + kernel smoke test | strictly fewer error sources than A (no act rounding); NVIDIA projects −71% head latency for W4A16-class weight-only [14] | **FALLBACK #1** if A fails the gate on activation outliers |
| D. Block-128 W8A8 (recipe-identical) | 128×128 weight blocks, 1×128 dynamic act groups (`Fp8PerBlockOnlineLinearMethod`, upstream `online/fp8.py:322-418`; grid 1940×20 integral) | cutlass Sm120 blockwise / `TritonFp8BlockScaledMMKernel` (`triton.py:199-220`) — block-128 already runs in prod for the dense side-layers (`VLLM_FP8_HYBRID=1`) | ~60–80 LOC (custom method into the copy pattern; upstream `targets` path rejects block schemes for lm_head [12], so construct the method directly as the recipe did) | **strongest parity**: exact scheme of the 99/100 recipe build [19][20]. Also jschmied's loss-neutral head [10][11] | **FALLBACK #2** (or primary if the owner wants scheme-identity over code-minimality) |
| E. Offline checkpoint drop-in (jschmied tensor or P-14-style repack) | block-128 serialized | loader-dependent | checkpoint rewrite + 3 loader fixes + 2 construction sites [10][11] | proven artifact, but **wrong-logits-not-error** if the head hash differs [10] — ours differs (Swift, P-09) | **REJECT for our head** (hash incompatible; mutation risk; online quant is free of the scale-convention trap) |

**Why A wins on least code:** the fork already imports and exercises `quantized_lm_head_copy` (`gpu/spec_decode/eagle/utils.py:9-11,113-116`); the function builds a fresh `ParallelLMHead`, shares the source weight storage, quantizes per-row with `amax/448` (clamped), transposes to [K,N], registers `weight_scale` [N,1] fp32, and **leaves the source head unchanged** (upstream `online/lm_head.py:220-284`). Calling it for the target instead of the draft is a direction flip, not new machinery. No calibration data, no checkpoint edit, env-off = exact baseline.

**Accuracy ordering (speculated, to be measured):** D (block-128, proven scheme) ≳ C (W8A16, no act error) ≳ A (W8A8 PTPC) ≫ B (per-tensor). A is the cheapest proven-kernel path; if its gate fails, the failure mode tells you which fallback: activation-outlier damage → C or D; weight-row damage → D.

---

## 3. Implementation plan (exact)

### 3.1 Where the target head lives and runs

- Construction: `qwen3_8_flash_next/nvidia/model.py:652-658` — `self.lm_head = ParallelLMHead(config.vocab_size, config.hidden_size, quant_config=vllm_config.quant_config, prefix="lm_head")`; `self.logits_processor = LogitsProcessor(config.vocab_size)` (scale=1.0, soft_cap=None). The checkpoint's AutoGPTQ path + `vllm_fp8_hybrid.py:151-156` returns `None` for any `lm_head` prefix (`_UNQUANT_HEAD`, :80-81), so the head installs `UnquantizedEmbeddingMethod` and loads the P-09 bf16 weight. (The snapshot's model.py *does* pass `quant_config` — the jschmied blocker #1 applies to the stock model file, not ours; our blockers are the hybrid guard and the loader, which the online-copy path sidesteps entirely.)
- Logits path: `model.py:815-816` `compute_logits → self.logits_processor(self.lm_head, hidden_states)`; called from `gpu/model_runner.py:1011,1695-1700` and the speculator base (`gpu/spec_decode/speculator.py:454`). Verify batches (k+1=8 rows at batch 1) go through this same call — **one module swap covers prefill, decode, and verify**.
- `head_dtype`: `config/model.py:2112-2138` (+`_get_head_dtype` :2525-2546) defaults to model dtype (bf16) for generation. Upstream `LogitsProcessor._apply_head` (fetched `logits_processor.py:136-178`) calls `lm_head.quant_method.apply(...)` when `head_dtype == hidden_states.dtype`, and **raises** `"A head_dtype different from the model dtype is only supported for an unquantized lm_head"` otherwise. Our serve script sets no `head_dtype` override (checked `serve-flashstates-dflash.sh`) → safe; add a launch assert anyway (§3.5).
- scale/soft_cap: applied **after** the head projection (`logits_processor.py:112-120`); target processor has scale=1.0/soft_cap=None → **no interaction**. The draft's `candidate_logits_processor` carries `output_multiplier`/`final_logit_softcapping` (`qwen3_dflash2.py:401-406`) and applies them to the k selected values (`get_top_k_tokens`, monotonic → selection unchanged) — draft-side, untouched by this patch.
- `enable_qwen38next_low_latency_gemm` (`model.py:663`) is a **no-op on sm121** (`low_latency_gemm.py:152-157`, `_is_sm103()` gate) — no competing head method to displace.

### 3.2 Sharing topology — why the swap must come AFTER drafter load

- DFlash2: `gpu/spec_decode/dflash/utils.py:62-73` sets `dflash_model.lm_head = target_lm_head` — **the same module object**, no quantized-copy branch (unlike eagle). The validator restricts `draft_lm_head_quantization` to eagle/eagle3/mtp (`config/speculative.py:1988-1994`) — do **not** extend that knob to dflash; it quantizes the *draft's copy*, the opposite direction. New knob, new name.
- P-13 context head: the draft call path is `DFlash2Speculator._generate_draft → model.compute_candidates → candidate_logits_processor.get_top_k_tokens(self.lm_head, …)` (`qwen3_dflash2.py:408-413`); P-13 branches there to DraftVocab (32k static NVFP4 rows + 16k dynamic, rank-256 fp8 Triton scorer, exact logits scattered to full vocab) when `rows == 1 or rows == k`; **batches ≥2 keep the shared head** (`recipe/patches/P-13-plan.md:31-51`). DraftVocab is built on the drafter's base logits_processor and its `draft_token_map_head()` rebuilds bf16 rows from the checkpoint shard — independent of the runtime head object.
- Therefore: quantize **after** `load_dflash_model` has handed the drafter the bf16 original, and swap only `target_model.lm_head` (and `target_language_model.lm_head` if it is a distinct object — `get_target_lm_head`, `eagle/utils.py:37-42`). Drafter keeps bf16 → P-13 batch-1 path unchanged, batch≥2 fallback unchanged, scorer unchanged. The target verifies full-vocab (all 248320 rows quantized, none dropped) → block rejection sampling still gets full-vocab bf16 logits, as required.
- Precedent for the direction flip: the recipe's MTP path does the mirror image — FP8 shared head, drafter rebuilds BF16 rows [19]; NVIDIA ships one FP8 head for both roles [15]. We choose the stricter variant (draft stays bf16) so **the only distribution change in the whole engine is the target head** — clean attribution for the battery.

### 3.3 The patch (Option A, ~40–60 LOC)

New env `VLLM_TARGET_HEAD_FP8` ∈ {off (default), ptpc, w8a16, block}. Hook at the end of `load_dflash_model` (`gpu/spec_decode/dflash/utils.py`, before `return dflash_model`), mirroring the eagle quantized-copy call site:

```python
# --- opt150: fp8 TARGET head (draft keeps the bf16 original) ---
mode = os.environ.get("VLLM_TARGET_HEAD_FP8", "off").lower()
if mode not in ("", "off", "0"):
    import logging, torch
    from vllm.config import set_current_vllm_config
    from vllm.model_executor.layers.quantization.online.lm_head import (
        quantized_lm_head_copy,
    )
    logger = logging.getLogger("vllm.opt150")
    import vllm.model_executor.layers.quantization.online.fp8 as ofp8
    from vllm.model_executor.kernels.linear.scaled_mm.triton import (
        TritonFP8ScaledMMLinearKernel,
    )
    target_head = get_target_lm_head(target_model, target_language_model)
    assert target_head is not None and target_head.weight.dtype == torch.bfloat16
    # Fork drift (P-11 lesson): the default selector picks the Humming kernel
    # whose utils import is absent here; force the self-contained Triton one.
    orig_init = ofp8.init_fp8_linear_kernel
    def _forced(*a, **kw):
        kw["force_kernel"] = TritonFP8ScaledMMLinearKernel
        return orig_init(*a, **kw)
    with set_current_vllm_config(vllm_config):
        ofp8.init_fp8_linear_kernel = _forced
        try:
            fp8_head = quantized_lm_head_copy(target_head, "fp8")  # ptpc
        finally:
            ofp8.init_fp8_linear_kernel = orig_init
    # Swap ONLY the target's reference; dflash_model.lm_head already holds
    # the bf16 original (sharing happened above).
    target_model.lm_head = fp8_head
    if target_language_model is not target_model:
        target_language_model.lm_head = fp8_head
    logger.info("opt150: TARGET lm_head -> fp8 ptpc (Triton forced); "
                "draft head stays bf16 (%s)", mode)
```

Notes:
- `w8a16` mode: construct `Fp8PtpcOnlineLinearMethod(activation_quant_key=None)` and run the same `_quantize_copy` pattern with that method (upstream `online/lm_head.py:220-254` takes the method from `_LM_HEAD_METHODS`; subclass/parametrize instead of the string), forcing `MarlinFP8ScaledMMLinearKernel` via `init_wfp8_a16_linear_kernel(force_kernel=…)` — **smoke-test the kernel on sm121 first** (§3.5). `block` mode: same pattern with `Fp8PerBlockOnlineLinearMethod()` (Option D).
- **Kernel forcing is mandatory, not optional**: P-11's comment records that the default selector on this fork picks Humming with a missing utils import (`recipe/patches/final/draft_vocab.py:141-143`); the CUDA `_POSSIBLE_FP8_KERNELS` list (`linear-kernels/__init__.py:458-470`) does not even contain Triton by default — it is force-selected or registered (:1338-1344). `force_kernel` is honored at :709-718.
- `quantized_lm_head_copy` registers the copy in `_SOURCES` (weak keys) so `refresh_quantized_lm_heads` re-derives it **in place** after weight reloads, CUDA-graph-safe (upstream `online/lm_head.py:257-300`). No graph invalidation concerns beyond §3.4 ordering.
- **Snapshot gap:** `model_executor/layers/quantization/online/lm_head.py` is **not in the fork snapshot** (imported at `eagle/utils.py:9-11`); the code above was verified against upstream `main` (fetched copy: `~/.hermes/cache/scratch/opt150-head/lm_head.py`, `fp8.py`). At apply time, grep the serve tree for `def quantized_lm_head_copy` / `class Fp8PtpcOnlineLinearMethod` and diff signatures; the fork's config docstring (`config/speculative.py:484-489`) matches upstream verbatim, so drift risk is low but unverified.

### 3.4 weight_scale handling and memory

- Scales: `weight_scale = amax(row)/448`, `clamp_min(1/(448·512))`, fp32 `[248320, 1]` ≈ 0.99 MB; weight stored `qweight.t()` fp8 `[2560, 248320]`; `input_scale=None` (dynamic per-token at runtime) — all computed by `Fp8PtpcOnlineLinearMethod.process_weights_after_loading` (upstream `online/fp8.py:516-546`). **No checkpoint scale convention is involved** (jschmied's `weight_scale_inv`-holds-scale-not-reciprocal trap [11] applies only to Option E).
- Resident bytes: fp8 copy 0.6367 GB (*computed*, §5) **added**, bf16 original 1.2714 GB **retained** for the draft fallback → net **+0.636 GB** vs today. Trivial against 121 GiB unified. Do **not** free the bf16 original: batch≥2 drafting reads it (P-13 gate). Freeing it would make the draft fallback fp8 — still output-lossless (exact verify) but an acceptance-affecting draft change requiring its own B5; not worth 1.27 GB.
- B0 must check the resident delta is ~+0.6 GB, **not** jschmied's unexplained +2.4 GiB (retained-dequant-copy hypothesis) [11].
- `VLLM_BATCH_INVARIANT` must stay off: `Fp8PtpcOnlineLinearMethod.apply` dequantizes to bf16 + `F.linear` in that mode (upstream `online/fp8.py:554-563`) — correct but zero speedup; MarlinFP8 refuses it outright (`marlin.py:43-44`).

### 3.5 Ordering, guards, dry-run (P-13 protocol reuse)

1. Swap happens during drafter load → **before** P-12 CUDA-graph capture of `compute_logits`; the captured graph binds the fp8 tensors. Assert capture-after-swap in the log timeline.
2. Launch asserts: `model_config.head_dtype == torch.bfloat16` (else `_apply_head` raises for a quantized head); TP=1 (fork is TP1; per-row scales are TP-safe anyway via `amax_for_tp_weight_quant`, upstream `online/fp8.py:532-535`); `VLLM_BATCH_INVARIANT` unset; no `--hf-overrides head_dtype`.
3. Load-time log gate: `Selected TritonFP8ScaledMMLinearKernel for Fp8PtpcOnlineLinearMethod` (the selector logs `module_name`, `linear-kernels/__init__.py:816-822`) + the opt150 info line; absence = hook never ran.
4. Identity gate: `dflash_model.lm_head is original_bf16_head` and `target_model.lm_head is fp8_copy`; `fp8_copy.weight.dtype == float8_e4m3fn`, `weight_scale.shape == (248320, 1)`.
5. Apply mechanics per P-13-plan: per-file `.bak`, anchor-count asserts, `ast.parse` + `compileall`, **CPU dry-run container first** (`VLLM_TARGET_DEVICE=cpu`), md5-verify edited files inside the image, single-tenant launch gate, rollback = env off (no checkpoint mutation, exact baseline restored).
6. `w8a16`/`block` fallbacks: isolated GEMM smoke test at M∈{1,8,16,64} on sm121 before any serving claim (Marlin-fp8 repack layout is the risk).

---

## 4. Eval battery protocol (gate before adoption)

Constants (local battery B0–B6, `accuracy-kv-state.md` §7): same build/commit both arms; only `VLLM_TARGET_HEAD_FP8` differs; spec decode ON in both arms (block rejection makes the draft lossless, so any output delta is attributable to the target head); fixed seeds; baseline = current stack (bf16 head). Run cheap gates first; any failure → env off (instant rollback), then diagnose → fallback C/D.

**B0 — audit (no GPU eval time).** §3.5 items 2–4 + resident-memory delta ≈ +0.6 GB [11 trap] + nsys range around `compute_logits` to measure the **actual** bf16 head kernel time (reconciles the 2.8 ms vs 5.3 ms question, §5.3) + confirm no dequantized bf16 copy of the fp8 weight is retained.

**B-pre — offline logit probe (pre-gate, in-process, no serving A/B).** At load, both heads are resident. Capture hidden states from one baseline forward over a fixed probe set (the B2 prompts, prefill + a few decode steps); compute `logits_bf16` and `logits_fp8` on identical `x`. Report:
- top-1 agreement (bar: **≥99%**, aligned with the owner greedy rule);
- mean forward KL `KL(p_bf16 ‖ p_fp8)` per token (proposed bar **≤0.01 nats** — *speculated threshold*; anchor: whole-model quantization KLD baselines ~0.011–0.013 [16], head-only should sit well below; finalize after the baseline probe);
- **stop-margin flip rate**: sign flips of `h·(v_stop − v_cont)` for the EOS/stop rows vs the top continue candidate (bar **≤1%**; anchor: NVIDIA measured 0.78% for an FP8 head [2]);
- per-row relative logit error distribution (catches small-norm rare-token rows crushed by scale choice).
This probe is the cheapest possible go/no-go and directly implements NVIDIA's margin methodology [14][2]. If it fails, skip the expensive battery and go to fallback C/D.

**B1 — GSM8K-100 (owner bar ≥98/100).** Reuse the recipe harness verbatim: `recipe-src/bench/quality/gsm8k.py`.
- Dataset: GSM8K test split, `openai/grade-school-math` (1319 test problems; 8.5K dataset) [21]; the harness scores a **fixed seeded 100-problem subset** (`gsm8k-subset.jsonl` + `gsm8k-subset.provenance.json`). The subset file is not in the snapshot clone — copy it from the box's bench dir (it produced the 99/100 baseline [20]); if absent, regenerate with a recorded seed and re-baseline (never compare across different subsets).
- Protocol: temperature 0.6, top-p 0.95, thinking on, max_tokens 3072 (harness defaults; reference protocol was 8192 — deviation recorded in the JSON); instruction asks for `#### <number>`; parser takes the number after the last `####`, else the last number; **truncated replies score wrong** (`lucky_parse` kept visible); numeric equality with 1e-9 relative tolerance; Wilson 95% CI (harness `wilson()`, :78-88).
- Pass bar: **≥98/100 AND CI overlaps the baseline 99/100 [94.55, 99.82]**. Computed CIs: 98/100 → [93.00, 99.45] (overlaps); 97/100 → [91.55, 98.97] (also overlaps!) — so the **hard ≥98 bar is the operative gate**, CI overlap is a sanity check, not a discriminator. 100 problems detect collapse, not 1-point drift (harness docstring) — the greedy probe and PPL carry the fine-grained signal.
- Add a **greedy arm** (`--temperature 0`, same subset, both arms) to strip sampling noise from the head A/B; report both. Run baseline first on the current build (the 99/100 recipe number is a different build).

**B2 — greedy token-match probe (owner bar ≥99%).** 64–128 fixed prompts spanning counting, code, prose, reasoning, chat, multilingual (incl. German/French — jschmied's tails [10]), and rare-token/identifier-heavy text; generate 256–512 tokens each, temperature 0, fixed seed, spec ON both arms. Compare token-id sequences vs baseline: **≥99% overall match**, plus per-prompt match and first-divergence-position histogram (early systematic divergence = logit bias; late scattered divergence = margin noise). Also run the **conc4** (batch≥2) arm: it exercises the draft's bf16-fallback path and the target fp8 head under batching.

**B3 — needles 32k/128k (owner bar: pass both).** Multi-needle, ≥3 depths × ≥3 repetitions per length (local B3); 100% retrieval. Catches retrieval-class failures (the FA3 fp8-KV 91→13 collapse is the cautionary tale, local review §1.3 — different mechanism, same gate).

**B4 — perplexity delta (owner bar ≤1% relative).** Held-out long documents (PG19/govreport subset, local B4), 8k–32k windows, identical token sequences both arms, ΔPPL ≤1%. Plus the fast canary: jschmied-style paired short-chunk NLL (14 chunks × ~50 tokens, mixed domains incl. multilingual) — mixed-sign deltas = noise; consistent positive delta = damage [10][11].

**B2'/B5 — recipe regression + acceptance/throughput.** Arithmetic 12 checks ≥11/12; ten-task ≥9/10; PLE known-answer canary (scale trap). Acceptance A/B: per-position acceptance + mean accepted length on the fixed suite (expect ~neutral: 2.21 vs 2.15 [10], NVIDIA Δ≤0.003 [15]; our draft is unchanged bf16, so any move comes from target-prob shifts in rejection decisions). Throughput: suite ×2 keep the second (first-batch-after-boot is slow, P-13 protocol); counting expected 114→~118 (§5); **no regression on code/prose/reason/chat/conc4**.

**Decision rule.** Target-side change: B0 + B-pre + B1–B4 + B2' must all pass on OUR build before adoption; B5 must show no acceptance/throughput regression beyond noise. Existence proofs [10][19][15] justify trying, never shipping (local rule). Any persistent downward shift → fallback C (W8A16) or D (block-128), re-run the full battery; if both fail, the lever is dead and the bf16 head stays (env off = exact baseline, zero residual risk).

---

## 5. Expected gain arithmetic + risk table

### 5.1 Bytes and ms (computed, Python-verified this session)

Head: 248,320 × 2,560 = **635,699,200 params**.

| Quantity | bf16 | fp8 e4m3 + per-row fp32 scales | Δ |
|---|---|---|---|
| Bytes/read | 1,271,398,400 (1.2714 GB) | 635,699,200 + 993,280 = 636,692,480 (0.6367 GB) | **0.6347 GB** |
| @230 GB/s | 5.528 ms | 2.768 ms | **2.760 ms** |
| @240 GB/s | 5.297 ms | 2.653 ms | **2.645 ms** |
| @245 GB/s | 5.189 ms | 2.599 ms | **2.591 ms** |

- Head read = **21.2% of the 25 ms weight-traffic floor** (matches `opt150/cycle-math.json`).
- Counting cycle ≈70 ms at 114 tok/s (τ≈7.98, k=7): 70 → 67.355 ms ⇒ **114 → 118.5 tok/s (+3.9%)** (*computed*; matches `precision-ms-gains.md:24`).
- Composes with the P-14 fp8 drafter (~2.5 ms, draft-side lossless): together ~5 ms ⇒ counting ~123 (`precision-ms-gains.md` verdict). Neither reaches 150 alone — cudagraphs remain the big lever.
- Block-128 variant (D): scales 1940×20×4 B = 155 KB — same byte saving. W8A16 (C): identical weight bytes; activation quant kernel skipped.
- Extra runtime cost of A: per-token act quant over M×2560 (M=8 verify rows → 20,480 elements, µs-scale) + one Triton launch — negligible vs 2.6 ms (*computed/speculated*).

### 5.2 What the gain is NOT

Not a memory-capacity lever (we retain the bf16 original for the draft: net +0.636 GB). Not an acceptance lever (target probs shift slightly; acceptance expected ~neutral [10][15]). Not a prefill lever of note (prefill reads the head once per prompt too, but prefill is compute-bound; the same 0.63 GB saving applies per prefill head call — small vs total prefill traffic).

### 5.3 The nsys reconciliation (measure before trusting either number)

Task context reports nsys cuBLAS nvjet splitK+gemv head kernels at **~2.8 ms/forward (mixed workload)**. 1.2714 GB / 2.8 ms = **454 GB/s — above the 230–245 GB/s effective bandwidth**, so that attribution is suspect (it may sum several smaller GEMMs, profile a sliced/draft head call, or predate P-13). Two brackets:
- Bandwidth-floor case: bf16 head 5.3 ms → fp8 2.65 ms, **Δ2.65 ms (+3.9%)**.
- If the bf16 head kernel truly runs 2.8 ms: fp8 ≥ ~1.4 ms (half the bytes, same efficiency) → **Δ≈1.4 ms (+2.0%, 114→116.3)**.
B0's isolated nsys A/B of `compute_logits` (bf16 arm vs fp8 arm, M=8) resolves which bracket we live in. **Realized gain is a measurement, not the 2.65 ms ceiling.** Additional risk: Triton scaled-mm at M=8 may be less efficient than cuBLAS nvjet (tile quantization); P-11 proved the kernel at scorer shapes, not M=8 GEMV — the same B0 microbench covers it (if Triton disappoints, fallback C's Marlin-fp8 is the small-M specialist).

### 5.4 Risk table

| # | Risk | Likelihood | Impact | Mitigation / gate |
|---|---|---|---|---|
| 1 | Target distribution shift fails GSM8K/needles (the owner rule) | Low-med (two loss-neutral precedents on this model [10][19], but our Swift head unmeasured; sibling KLD +30% report [16]) | Reject lever | B-pre + B1–B4; fallback C/D; env-off rollback |
| 2 | Stop/EOS margin flips → verbosity inflation / runaway (NVIDIA mechanism [14]) | Low at FP8 (0.78% measured [2]) | Subtle quality drift benchmarks miss | B-pre stop-margin probe ≤1%; B4 PPL; optional hybrid: keep EOS/stop rows bf16 (~20 rows, negligible bytes) if flips concentrate there |
| 3 | Activation channel outliers in final hidden crush per-token fp8 acts | Low-med (GR-hardened, bf16-trained [6]; dense layers already W8A8 in prod) | Greedy-match <99% | B-pre KL/top-1; fallback C (W8A16, no act error) or D (1×128 act groups) |
| 4 | Per-row weight scale still too coarse for rare-token rows | Low (per-row handles row-norm spread; block-128 proven [19]) | Rare-token/multilingual degradation | B2 multilingual/rare prompts; B4 multilingual chunks; fallback D |
| 5 | Default kernel selector picks broken Humming on sm121 (P-11 drift) | **High if unforced** | Crash at load | Force Triton (§3.3); log-line gate |
| 6 | Triton M=8 GEMV slower than cuBLAS nvjet; gain evaporates | Medium | Lever pointless (not harmful) | B0 isolated microbench both arms; fallback C Marlin-fp8 |
| 7 | Shared draft head accidentally quantized (ordering bug) | Low | Draft-side change (lossless) muddies attribution; acceptance move | Swap-after-sharing + identity asserts (§3.5); B5 acceptance A/B |
| 8 | CUDA graph binds stale bf16 pointers | Low | Wrong logits / crash | Swap before capture (load order); `_SOURCES` refresh is copy-in-place (graph-safe) |
| 9 | `head_dtype=float32` override present | Very low (checked serve script) | Hard raise at first logits | Launch assert (§3.5) |
| 10 | Retained dequant bf16 copy (+2.4 GiB jschmied anomaly [11]) | Low-med | Memory surprise, no speed loss | B0 resident-delta check ≈ +0.6 GB |
| 11 | Double-quantization nuance: baseline head already int8-g128-rounded (P-09); fp8 adds ~2.6% rel noise | Certain (fact, not risk) | Gates measure vs current stack, not pristine head — bars already account for it | Documented §1.4; B-pre error distribution |
| 12 | `VLLM_BATCH_INVARIANT` on → dequant fallback, zero gain | Very low | No speedup, correct output | Launch assert (§3.5) |
| 13 | Upstream `online/lm_head.py` drift vs fork base (module absent from snapshot) | Low (config docstrings match verbatim) | Apply-time signature error | Grep+diff serve tree at apply; CPU dry-run first |
| 14 | Later "upgrade" to NVFP4 head | — | **Measured bad**: +2.4% NLL 8/8 [11], 9.49% recon [11], 2.45% stop-flips [2] | Out of scope; would need a new battery and likely fails |

---

## 6. Bottom line

- **Evidence:** the head-is-fragile folklore is real at 4 bits and for per-tensor scales, and refuted at FP8 with per-channel-or-finer scales on this exact model/silicon (two independent builds, one passing the full owner gate) [10][19][20]; NVIDIA's released hybrid ships an FP8 target head shared with MTP and recommends "FP8 weights or above" [14][15].
- **Scheme:** Option A — `quantized_lm_head_copy(target_head, "fp8")` (W8A8 PTPC) with Triton forced, target-only swap after drafter load; ~40–60 LOC, env-gated, no checkpoint mutation, draft head untouched, full-vocab verify preserved. Fallbacks: W8A16 weight-only (C), block-128 recipe-identical (D).
- **Gain:** computed ceiling Δ2.645 ms @240 GB/s → counting 114→118.5 (+3.9%); conservative nsys-reconciled bracket +2.0%; realized value is a B0 measurement.
- **Gate:** B0 audit + offline logit/margin probe + GSM8K-100 ≥98 (recipe harness, Wilson) + ≥99% greedy token-match + needles 32k/128k + ΔPPL ≤1% + acceptance/throughput A/B. Any failure → instant env-off rollback, then C/D.

## Sources

[1] https://arxiv.org/html/2608.28003v1 — Layer Bit-Width Allocation in LLM Quantization (Gemma-3 lm_head case)
[2] https://models.inteligile.com/articles/quantization-for-serving.html — Quantization for serving (NVIDIA head-sensitivity Table 39 digest)
[3] https://arxiv.org/html/2208.07339 — LLM.int8(): 8-bit Matrix Multiplication for Transformers at Scale
[4] https://docs.vllm.ai/en/latest/features/quantization/llm_compressor/fp8 — vLLM FP8 W8A8 docs (FP8_DYNAMIC; lm_head excluded online)
[5] https://developers.redhat.com/articles/2024/08/14/llm-compressor-here-faster-inference-vllm — LLM Compressor launch: Llama-3.1-70B W8A8 per-channel recovery table
[6] https://arxiv.org/html/2305.19268v1 — Intriguing Properties of Quantization at Scale (outliers not inherent; bf16 training)
[7] https://arxiv.org/html/2211.10438 — SmoothQuant (Xiao et al.)
[8] https://github.com/mit-han-lab/smoothquant/blob/main/README.md?plain=1 — SmoothQuant README PPL table
[9] https://huggingface.co/Qwen/Qwen3.8-Flash-Next-FP8/raw/main/config.json — Qwen official FP8 config (lm_head excluded)
[10] https://huggingface.co/josch15366/Qwen3.8-Flash-Next-FP8-lm_head — Blockwise-FP8 lm_head for this exact model (HF card)
[11] https://raw.githubusercontent.com/jschmied/qwen38-flash-next-gb10/main/notes/quantizing-lm-head.md — jschmied GB10 lm_head method+quality notes
[12] https://docs.vllm.ai/en/latest/features/quantization/online — vLLM Online Quantization docs (lm_head targets)
[13] https://ar5iv.labs.arxiv.org/html/2608.02703 — ARCHead: output-head quantization paper
[14] https://research.nvidia.com/labs/nemotron/files/NVIDIA-Nemotron-3.5-Super-and-Lightning-Technical-Report.pdf — NVIDIA Nemotron 3.5 Super/Lightning tech report (snippet)
[15] https://docs.nvidia.com/nemotron/latest/nemotron/super35/quantization.html — NVIDIA Nemotron 3.5 Super quantization docs
[16] https://raw.githubusercontent.com/lribeiro/qwen3.8-autoresearch/master/experiments/FINAL-REPORT.md — Qwen3.8-27B autoresearch report (fp8 head counter-evidence)
[17] https://android.googlesource.com/platform/external/ggml-org/llama.cpp/+/refs/tags/studio-2026.1.3-rc01/tools/quantize — llama.cpp quantize docs (snippet)
[18] https://ar5iv.labs.arxiv.org/html/2505.02390 — llama.cpp mixed-precision analysis (output=q6_k; snippet)
[19] https://raw.githubusercontent.com/salient-data/qwen38-next-dgx-recipe/main/recipe/patches/0002-fp8-dense-and-draft-vocab.patch — Recipe patch 0002 (lm_head block-128 cast)
[20] https://raw.githubusercontent.com/salient-data/qwen38-next-dgx-recipe/main/results/2026-10-22-8e2beaa3/quality.json — Recipe quality.json (99/100 with FP8 head)
[21] https://raw.githubusercontent.com/openai/grade-school-math/master/README.md — GSM8K dataset (openai/grade-school-math)
[22] https://huggingface.co/AxionML/Gemma-4-12B-FP8 — Gemma-4-12B FP8 card (per-tensor W8A8 degradation; per-block WO lossless)
