#!/usr/bin/env bash
set -Eeuo pipefail

NAME=flashstates
PORT=18010
IMAGE=flashstates-spark:dev
CONFIRM="${1:-0}"

if [[ "${FORCE:-0}" != "1" ]]; then
  for inc in swift-prod nemotron-bolt; do
    if docker ps --format '{{.Names}}' | grep -qx "$inc"; then
      echo "REFUSED: $inc is running. Stop it first (or FORCE=1)."
      exit 1
    fi
  done
  if pgrep -f 'llama-server.*--port 18009' >/dev/null 2>&1; then
    echo "REFUSED: nemotron llama-server is running on :18009. Stop it first (or FORCE=1)."
    exit 1
  fi
fi

ARGS=(
  /model
  --served-model-name swift-fs
  --host 0.0.0.0
  --port 8000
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
  # --mamba-cache-mode align  # dropped for dflash: frontier rejects SlidingWindowManager
  # --mamba-frontier-checkpoint  # dropped for dflash: frontier rejects SlidingWindowManager
  --per-request-spec-decode-metrics detailed
  # --mamba-prefill-export dropped 2026-11-19: the PLE short-conv layers
  # declare no checkpoint alignment, so in-chunk export is unavailable
  # for this model; align mode splits prefill at cacheable boundaries
  # instead (the fork's documented fallback).
  # --prefix-cache-eviction gds  # dropped for dflash: gds requires frontier
  --prefill-cost-coefficients 2.230e-5 4.34e-6
  # --prefix-cache-leaf-last  # dropped for dflash: requires gds/frontier
  # --prefix-cache-leaf-idle-seconds 60  # dropped for dflash: requires gds/frontier
  # --prefix-cache-retention-interval 0  # dropped for dflash: requires gds/frontier
)

if [[ "${SPEC:-0}" == "1" ]]; then
  SPEC_JSON='{"method":"dflash","model":"/dflash2","num_speculative_tokens":7,"rejection_sample_method":"block","draft_sample_method":"probabilistic","truncate_acceptance_at_stop":true,"disable_eagle_block_drop":true}'
  if [[ "${DYNAMIC_K:-0}" == "1" ]]; then
    # P-14 (UNMEASURED): per-batch-size k. batch 1 -> k7 (solo counting
    # 120.6 tok/s with the P-13 head, 114.0 without), batch >=2 -> k3
    # (static-k3 conc4 83.5 vs k7's 71.3; ctxhead conc4 65.2).
    # Inclusive (range_start, range_end, k) ranges; num_speculative_tokens
    # stays 7 = the max (block-8 checkpoint limit, QSA ring width, clamp).
    # Works WITHOUT P-14 baked: on Model Runner V2 the runner truncates
    # drafts centrally, so verify narrows but the drafter still pays full
    # block-8 (partial win). WITH P-14 the draft block narrows too (full
    # win). On V1 the schedule is silently disabled (warning) -> static k7.
    # Crossover batch size is unmeasured; sweep with DYNAMIC_K_SCHEDULE,
    # e.g. DYNAMIC_K_SCHEDULE='[[1,2,7],[3,10,3]]'. See docs/dflash2-dynamic-k.md.
    SCHED="${DYNAMIC_K_SCHEDULE:-[[1,1,7],[2,10,3]]}"
    SPEC_JSON="${SPEC_JSON%?},\"num_speculative_tokens_per_batch_size\":${SCHED}}"
  fi
  ARGS+=(
    --speculative-config
    "$SPEC_JSON"
  )
fi

RUN=(
  docker run -d
  --gpus all
  --name "$NAME"
  --ipc=host
  -p "$PORT:8000"
  -v /models/swift-1.5-gb10:/model:ro
  -v /models/dflash2-qwen38:/dflash2:ro \
  -v /models/ple-table-fp8:/ple-table:ro
  -v /home/rendel/.cache/qwen38-v16b/draft-vocab-ids-K65536.npy:/draft-vocab/ids.npy:ro
  -e VLLM_PLE_MMAP=1
  -e VLLM_PLE_MMAP_DIR=/ple-table
  -e VLLM_PLE_MMAP_PREWARM=1
  -e VLLM_PLE_MMAP_FAST_PATH=1
  -e VLLM_PLE_MMAP_PREFETCH=0
  -e VLLM_PLE_MMAP_WORKERS=32
  -e VLLM_PLE_MMAP_MADV_RANDOM=1
  -e VLLM_PLE_MMAP_CHUNK=8
  -e VLLM_PLE_MMAP_FAST_ROWS=16
  -e VLLM_PLE_MMAP_FAST_MAX_ROWS=262144
  -e VLLM_FP8_HYBRID=1
  -e VLLM_MTP_DRAFT_VOCAB=/draft-vocab/ids.npy
  -e VLLM_MTP_DRAFT_HEAD=int4
  -e VLLM_DRAFTER_EXPERTS_FP8=1
  -e VLLM_KEEP_DRAFT_BLOCKS=1
  -e VLLM_USE_FLASHINFER_SAMPLER=1
  -e VLLM_USE_DEEP_GEMM=0
  -e QWEN38NEXT_LOW_LATENCY_GEMM=1
  -e VLLM_MARLIN_USE_ATOMIC_ADD=1
  # Opt out of the fork's breakable-cudagraph auto-mode: it forces
  # compilation mode NONE and captures whole forwards; the PLE mmap
  # lookup does CPU copies and must run outside graphs via the
  # piecewise splitting_ops list (production's mode).
  -e VLLM_USE_BREAKABLE_CUDAGRAPH=0
  "$IMAGE"
  "${ARGS[@]}"
)

echo "Docker command:"
printf ' %q' "${RUN[@]}"
echo

if [[ "$CONFIRM" != "CONFIRM=1" && "$CONFIRM" != "1" ]]; then
  echo "DRY RUN. Launch with: bash ~/serve-flashstates.sh CONFIRM=1"
  exit 1
fi

docker rm -f "$NAME" 2>/dev/null || true
"${RUN[@]}"

sleep 10

if [[ "$(docker inspect -f '{{.State.Running}}' "$NAME" 2>/dev/null || true)" != "true" ]]; then
  echo "STARTUP FAILED. Container logs:"
  docker logs --tail 100 "$NAME" 2>&1 || true
  exit 1
fi

echo
echo "Container is running."
echo "Models endpoint:"
curl -sS "http://localhost:$PORT/v1/models" || true
echo
echo "Follow logs: docker logs -f $NAME"
