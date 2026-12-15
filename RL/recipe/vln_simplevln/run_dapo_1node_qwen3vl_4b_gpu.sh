#!/usr/bin/env bash
# Qwen3-VL-4B DAPO on a single GPU node. Start Habitat and Ray first.
set -euo pipefail

SCRIPT_DIR="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)"
source "$SCRIPT_DIR/single_node_dapo.sh"
profile=$(python3 "$SCRIPT_DIR/../../../qwen3vl_gpu.py" rollout)
mapfile -t defaults <<< "$profile"
read -r memory context tokens sequences workers <<< "${defaults[0]}"
# Four-card GPU profile. Honor explicit micro-batches, including Hydra overrides.
export PPO_MICRO_BATCH_SIZE=${PPO_MICRO_BATCH_SIZE-4}
export LOG_PROB_MICRO=${LOG_PROB_MICRO:-4}
export ROLLOUT_TP=${ROLLOUT_TP:-1}
export GPU_MEM_UTIL=${GPU_MEM_UTIL:-$memory}
export VLN_DEFAULT_WORKERS_PER_GPU=$workers
export VLN_INFERENCE_CONTEXT=$context
export VLN_MAX_NUM_SEQS=${VLN_MAX_NUM_SEQS:-$sequences}
export VLN_MAX_BATCHED_TOKENS=${VLN_MAX_BATCHED_TOKENS:-$tokens}
export VLN_ENFORCE_EAGER=${VLN_ENFORCE_EAGER:-False}
export VLN_PREFIX_CACHING=${VLN_PREFIX_CACHING:-True}
configure_single_node_dapo gpu "$@"

# vLLM sleep mode uses CUDA memory pools, incompatible with expandable segments.
export PYTORCH_CUDA_ALLOC_CONF="${PYTORCH_CUDA_ALLOC_CONF:-expandable_segments:False}"
export DEFAULT_EXPERIMENT="qwen3vl_4b_1node_${NGPUS}gpu_bs${TRAIN_BATCH_SIZE}_n${ROLLOUT_N}"

exec bash "${SCRIPT_DIR}/run_dapo.sh" qwen3vl_4b "${defaults[@]:1}" "$@"
