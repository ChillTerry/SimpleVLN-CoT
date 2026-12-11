#!/usr/bin/env bash
# Qwen3-VL-4B DAPO on a single GPU node. Start Habitat and Ray first.
set -euo pipefail

SCRIPT_DIR="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)"
source "$SCRIPT_DIR/single_node_dapo.sh"
configure_single_node_dapo gpu "$@"

# vLLM sleep mode uses CUDA memory pools, incompatible with expandable segments.
export PYTORCH_CUDA_ALLOC_CONF="${PYTORCH_CUDA_ALLOC_CONF:-expandable_segments:False}"
export DEFAULT_EXPERIMENT="qwen3vl_4b_1node_${NGPUS}gpu_bs${TRAIN_BATCH_SIZE}_n${ROLLOUT_N}"

exec bash "${SCRIPT_DIR}/run_dapo.sh" qwen3vl_4b "$@"
