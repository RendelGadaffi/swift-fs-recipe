#!/usr/bin/env bash
# Serve swift (Swift 1.5 W4A16 GB10) on the Spark — exact replica of the swift-prod container.
# Recovered 2026-10-26 from the live swift-prod container config.
# 2026-11-19: removed --restart unless-stopped (crash-loop hazard on the shared 121 GiB pool;
#             a failed start must stay dead). Added incumbent gate + DRY_RUN=1.
set -euo pipefail

NAME=swift-prod

# Gate on WHICH model is running (named containers / known server), never on a free-RAM
# number. FORCE=1 overrides. The 121 GiB pool fits one big model; overlapping launches
# get OOM-killed mid weight-load.
if [[ "${FORCE:-0}" != "1" ]]; then
  for inc in flashstates nemotron-bolt; do
    if docker ps --format '{{.Names}}' | grep -qx "$inc"; then
      echo "REFUSED: $inc is running. Stop it first (or FORCE=1)." >&2
      exit 1
    fi
  done
  if pgrep -f 'llama-server.*--port 18009' >/dev/null 2>&1; then
    echo "REFUSED: nemotron llama-server is running on :18009. Stop it first (or FORCE=1)." >&2
    exit 1
  fi
fi

ARGS=(
  /model --served-model-name swift
  --host 0.0.0.0 --port 8000
  --load-format fastsafetensors
  --max-model-len 262144
  --max-num-seqs 10
  --gpu-memory-utilization 0.9
  --enable-prefix-caching
  --enable-chunked-prefill
  --max-num-batched-tokens 8192
  -cc.cudagraph_mode=PIECEWISE
  '-cc.splitting_ops=["vllm::unified_attention_with_output","vllm::unified_mla_attention_with_output","vllm::mamba_mixer2","vllm::mamba_mixer","vllm::short_conv","vllm::qwen3_8_flash_next_ple_short_conv","vllm::qwen3_8_flash_next_qsa_with_output","vllm::linear_attention","vllm::qwen_gdn_attention_core","vllm::qwen_gdn_attention_core_fused_norm_packed","vllm::sparse_attn_indexer","vllm::ple_mmap_lookup"]'
  --no-enable-flashinfer-autotune
  --kv-cache-dtype auto
  --kv-cache-memory-bytes 21g
  --enable-prompt-tokens-details
  --enable-auto-tool-choice
  --tool-call-parser qwen3_xml
  --reasoning-parser qwen3
  --speculative-config '{"method":"mtp","num_speculative_tokens":3,"rejection_sample_method":"block","draft_sample_method":"probabilistic"}'
)

RUN=(
  docker run -d
  --name "$NAME"
  --gpus all
  --shm-size 16g
  -p 0.0.0.0:18002:8000
  -e VLLM_PLE_MMAP=1
  -e VLLM_PLE_MMAP_DIR=/ple-table
  -e VLLM_PLE_MMAP_PREWARM=1
  -e VLLM_PLE_MMAP_MADV_RANDOM=1
  -e VLLM_PLE_MMAP_FAST_MAX_ROWS=262144
  -e VLLM_PLE_MMAP_FAST_ROWS=16
  -e VLLM_PLE_MMAP_CHUNK=8
  -e VLLM_PLE_MMAP_FAST_PATH=1
  -e VLLM_PLE_MMAP_PREFETCH=0
  -e VLLM_PLE_MMAP_WORKERS=32
  -e VLLM_FP8_HYBRID=1
  # VLLM_MTP_DRAFT_VOCAB removed 2026-11-19: the draft-vocab slice hook requires
  # the int8 GPTQ lm_head; the checkpoint now ships bf16 lm_head.weight, so the
  # drafter uses the full (unquantized) head instead.
  -e VLLM_KEEP_DRAFT_BLOCKS=1
  -e VLLM_DRAFTER_EXPERTS_FP8=0
  -e VLLM_VERIFY_TOPK_TRITON=1
  -e VLLM_USE_FLASHINFER_SAMPLER=1
  -e VLLM_MARLIN_USE_ATOMIC_ADD=1
  -e VLLM_USE_DEEP_GEMM=0
  -e QWEN38NEXT_LOW_LATENCY_GEMM=1
  -e QWEN38NEXT_LLG_PDL=0
  -e VLLM_STEP_PROFILE=0
  -e VLLM_HIT_DEBUG=0
  -e CUDA_LAUNCH_BLOCKING=0
  -v /home/rendel/.cache/qwen38-v16b/draft-vocab-ids-K65536.txt:/draft-vocab/ids.txt:ro
  -v /models/swift-1.5-gb10:/model:ro
  -v /models/ple-table-fp8:/ple-table:ro
  qwen38-flash-dgx:iter6d-20260910
  "${ARGS[@]}"
)

if [[ "${DRY_RUN:-0}" == "1" ]]; then
  printf '%q ' "${RUN[@]}"
  echo
  exit 0
fi

# Guidance only — not a gate. Read it, then launch.
free -g | head -2

docker rm -f "$NAME" 2>/dev/null || true
"${RUN[@]}"

echo "swift-prod starting on :18002 — follow with: docker logs -f swift-prod"
echo "NO restart policy is set: if it dies, it stays dead. Relaunch with: bash ~/serve-swift.sh"
