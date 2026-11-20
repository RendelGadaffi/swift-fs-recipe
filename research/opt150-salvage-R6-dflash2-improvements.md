# SALVAGED from deleg_b3971f26/task-4.log (agent hit 429 at final write)

{ "task": "DFlash2 block-drafter research on Swift-Qwen3.8-Flash-Next / FlashStates vLLM v0.33 (DGX Spark GB10): ground the live k=7 results, explain the prose/conc4 regression vs confidence-stop MTP from fork code, and rank fixes. Interpretation note: original question text was not visible in this correction turn; report covers every element of the supplied task context.", "headline": "DFlash2 k=7 is a structured-text win (counting 114.0 tok/s, +21% vs MTP-final; code 99.9, +28%) and a prose/conc4 loss (-21% / -24%). The loss is NOT draft quality: prose acceptance is higher than confidence-st …(+3373 chars)

---

S_t(a,b)=U_t(b)+<A(a)*H(h_t),B(b)>)", "cite": "dflash2/speculator.py:15-75,111-185; qwen3_dflash2.py:290-358"}, {"claim": "2-tap grouped dynamic conv (group 16, base+delta coefficients) before/after each attention and MLP sublayer; Triton kernel, block-local stateless (matches blog: +3% params, +0.7% cycle latency)", "cite": "qwen3_dflash2.py:26-78,170-287"} ], "levers_ranked": [ {"rank": 1, "lever": "Keep shipped opt-in routing: DFlash2 for structured single-stream (count/code), MTP+confidence-stop boot default for prose/chat/multilingual/conc4", "status": "already implemented (recipe/serve-f …(+3392 chars)

---

HC-stream-mean of completed layer outputs [5,15,25,35,45], mask_token 248077). Config per task context + ATTRIBUTION.md:190-193."}, {"url": "https://github.com/vllm-project/vllm/issues/42084", "what": "DFlash Spark crash k>=10 + prefix (cited via ATTRIBUTION.md:295)"}, {"url": "https://github.com/z-lab/dflash/issues/172", "what": "GDN-state rollback lossy in HF loop - does NOT reproduce in this fork's verify path; needles PASS @21.7k/100.9k (ATTRIBUTION.md:202-204)"}, {"url": "https://github.com/vllm-project/vllm/pull/60068", "what": "upstream confidence-stop (ported as P-10); fork gate restri …(+1020 chars)