#!/usr/bin/env bash
# Qwen3-VL-4B DAPO on a single PPU node. Start Habitat and Ray first.
set -euo pipefail

SCRIPT_DIR="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)"
source "$SCRIPT_DIR/single_node_dapo.sh"
configure_single_node_dapo ppu "$@"
source "$SCRIPT_DIR/ppu_env.sh"

export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:False
export GPU_MEM_UTIL=${GPU_MEM_UTIL:-0.50}
export USE_REMOVE_PADDING=${USE_REMOVE_PADDING:-False}
export DEFAULT_EXPERIMENT="qwen3vl_4b_1node_${NGPUS}ppu"

# Keep vLLM's captured graphs backed by their original allocations during FSDP weight sync.
rollout=actor_rollout_ref.rollout
engine=$rollout.engine_kwargs.vllm
exec bash "$SCRIPT_DIR/run_dapo.sh" qwen3vl_4b \
  "$rollout.enforce_eager=False" \
  "$rollout.free_cache_engine=False" \
  "$rollout.enable_prefix_caching=True" \
  '++ray_kwargs.ray_init.runtime_env.env_vars.VLN_ROLLOUT_EPISODE_AFFINITY="1"' \
  "++$engine.attention_backend=TRITON_ATTN" \
  "++$engine.mm_encoder_attn_backend=FLASH_ATTN" \
  "++$engine.mm_processor_cache_gb=4" \
  "++$engine.limit_mm_per_prompt={image:9,video:0}" \
  "$@"
