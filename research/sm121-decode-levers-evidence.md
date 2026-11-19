# SM121 (DGX Spark GB10) vLLM decode levers — evidence notes
Task: research-only lever ranking for Swift-Qwen3.8-Flash-Next W4A16 AutoRound g128 hybrid GDN+QSA MoE (512 experts top-10, N=640, hidden 2560, vocab 248320). 74 tok/s single, ~54 ms/cycle, ~4.3 GB weight traffic/forward.
Budget used: 8 web searches + 4 web extracts; rest parametric (labeled in JSON). Date: 2026-11-19.
Ledger: /home/sandbox/research/sm121-levers-ledger.json (IDs [1]-[31]; 12 verbatim quotes attached to [19]/[26]).
NOTE: default shared ledger was clobbered by a parallel session mid-task; this task-local ledger is authoritative for the JSON's source IDs.

## Computed numbers (python, not mental math)
- lm_head bf16 = 248320*2560*2 = 1.271 GB = 29.6% of 4.3 GB/cycle.
- Roofline: 15.8 ms @273 GB/s; 17.6-18.7 ms @ measured GB10 ruler 230-245 GB/s [19]. Gap 54/17.6 = 3.08x.
- a(k) = 74*0.054 = 4.0 committed tokens/cycle. Bytes/committed token = 1.076 GB -> ~228 tok/s single-stream ceiling at ruler if all kernels optimal. 100 tok/s needs <=40 ms/cycle (-26%).
- Head GEMV: 64% of 273 (b1) = 7.28 ms; 86% (b2-4) = 5.42 ms; tuned 90% = 5.17 ms. Lossless retune saves ~2.1 ms (~3.9% of cycle) only if head runs at b1 efficiency.
- bpw: int4 g128 = 4.125-4.25; NVFP4 = 4.5 (e2m1 + fp8 scale/16). W4->NVFP4 = +6-9% weight bytes, NOT halving.
- KV (hybrid, full-attn layers only): 11.5-24 KB/token bf16 -> FP8 saves ~2-4 ms @84K (3.7-7.8% of cycle), ~6-13 ms @262K (11.7-24.3%).
- GDN state fp32 ~113 MB/slot (SGLang this model [31]): R+W ~0.92 ms/step; bf16 saves ~0.46 ms + 2x slots.
- Marlin atomic-add gate (n<2048 AND k>=2048): w1 N=1280,K=2560 YES; w2 N=2560,K=640 NO.

## Load-bearing measured evidence
- [19] gb10-inference-wiki 05-decode-optimization (extracted; community wiki, grades labeled per row):
  Marlin W4A16 MoE 91-96% of 245.9 GB/s ruler (M=8-256); ideal FP4 GEMM still 1.03-1.07x slower at M<=256, FP4 wins only M>=1024.
  GB10 MoE ladder (flash7777, Qwen3-Coder-30B-A3B): INT4 W4A16 86.9 / W4A8 86.7 / NVFP4 FI-CUTLASS 65.0 / FP8-Triton 50.5 / BF16 30.6 tok/s.
  BF16 F.linear lm_head 64% of 273 @b1, 86% @b2-4 (vLLM 0.27.1); INT8 Triton head GEMV 85-88%; albond INT8 head +6.8% c1 (0.27.1), +33% (0.19).
  Draft vocab 248K->64K on THIS model: +10-23% single-node C1, acceptance 58.6->52.2% (target outputs unchanged).
  SGLang Flash-Next TP2 c1: 52% GPU time cuBLAS BF16 GEMV non-expert; 3.7x QSA kernel speedup left c1 unchanged (sglang#36558).
  eager->graphs MoE 23.4->66.9 tok/s; graphs already on -> CPU gap 0.85-2.4% (closed lever).
  KV dtype this model (SGLang TP2, 400-tok): NVFP4 44.0 / fp8_e4m3 56.8-58.6 / BF16 54-59 tok/s.
  SM121 = SM120 paths never SM100; QSA trtllm path silently corrupts long-ctx on SM121 -> dedicated triton varlen kernel.
  Autotune boot lottery, no repeatable C1 gain; b12x+autotune 31->22 tok/s regression; 99 KB smem/block limit (vLLM#53748 FP8-KV Triton MLA needs 102,400 B, fix #54013 open).
  FULL-graph padded-spec-row wedge pre-vLLM#51538; MTP graph-mem negative estimate #44740; hybrid GDN spec misdispatch #53051.
  Flash-Next MTP3 single node vLLM: C4 93.8 / C8 146.0 agg. Ruler 230-245 GB/s; L2 24 MB; 48 SMs.
- [4] witcheer RTX 5090 Qwen3-14B vLLM 0.21 (extracted): AWQ-marlin b1 150 vs NVFP4-cutlass-JIT 100 (0.66x) vs FP8-marlin 90; NVFP4 MoE broken on sm120 (CUTLASS#2800); QuTLASS MXFP4 GEMM 4-6x but e2e decode 0.26x bf16.
- [26] vLLM FP8-KV blog 2026-04-22 (extracted): ITL slope 54% bf16 (Llama-8B H100/B200), 68% @head_dim256; break-even ~4-7k; head_dim256 prefill TTFT ~1.6x worse; accuracy 1-2 pts decode-heavy, MRCR 93-98% AUC; NIAH 91->13->89 w/ two-level accum fix; B200 FlashInfer no accum issue.
- [31] SGLang Qwen3.8-Flash-Next cookbook (extracted): 176B/6B-active GDN+QSA; single-Spark file-backed PLE: MTP 27.5 tok/s (TPOT 33.6 ms), 71.7@8; no-MTP 15.9, 83@24; MTP accept 3.5-3.7/4; SM120 GDN->triton, flashinfer decode backend same TPOT +/-0.3 ms; mamba fp32 slot 113 MB / bf16 55 MB; NVFP4 MoE auto->flashinfer_trtllm rejected on GB10, use flashinfer_cutlass; TP2 NVFP4 253@96.
- Snippet-verified (not full-page extracted): [7] TRT-LLM#11799 trtllm-gen FMHA SM100/103 only, NVIDIA "no plan to SM120/121", closed, XQA/FMHA_v2 fallback. [24] vLLM#55196 fp8-KV hybrid capacity 1.84x@32k / 1.00x short (mamba page pinning); mamba-cache-dtype only auto/f32/f16/bf16. [16] DeepGEMM#493 sm120_fp8_fp4_gemm_1d1d grouped in production (RTX 6000D); MegaMoE SM100-gated (vllm#65358). [17] DeepGEMM#236 PR#447 nv_dev SM120; old main GB10-unreachable. [29] cuDNN frost GDN fused decode/verify: cc12.1 admitted-unvalidated, d_model%1024==0 gate (hidden 2560 declined), head_dim128/conv4. [1] vLLM#47749 W4A16_NVFP4->Marlin by design; W4A4 native cutlass on SM120. [10] vLLM cuda_graphs FULL_AND_PIECEWISE default, hybrid min-capability downgrade. [6] flashinfer releases: cake NVFP4-KV decode/prefill SM120+GB10/SM121. [8][9] CUTLASS ex79 SM120 NVFP4 dense+grouped (mma.sync.block_scale). [5] anvil sm120 notebook: NVFP4-MoE garbage/crash gotcha#16; --moe-backend marlin; gpt-oss-120b MXFP4->Marlin 183 tok/s.

## Verdicts (detail in final JSON)
Pursue: lm_head bf16 GEMV retune + draft-vocab trim (conditional on neural drafter); dense-path bf16-GEMV audit; FP8 KV for long-ctx/capacity; spec depth/acceptance + PLE stall check.
Conditional/small: FULL_AND_PIECEWISE graphs (~0-5% over piecewise).
Keep as-is: Marlin W4A16 + atomic-add=1; Triton GDN decode; autotune disabled; DeepGEMM=0.
Reject: W4->NVFP4 requant for decode (+6-9% bytes, slower kernels at M<=256, MoE breakage reports, quality risk); 4-bit KV; fp8/int8 target head if lossless required; target vocab slicing.
