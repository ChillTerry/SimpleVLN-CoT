#!/usr/bin/env bash
# Qwen3-VL-4B DAPO with the vendor PPU runtime and a separate CPU Habitat service.
set -euo pipefail

SCRIPT_DIR="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)"
: "${PPU_SDK:?Set PPU_SDK to the SDK matching the vendor Torch and vLLM builds}"
if [[ ${DRY_RUN:-0} != 1 && ! -d $PPU_SDK/CUDA_SDK/lib64 ]]; then
  echo "SDK libraries do not exist at $PPU_SDK/CUDA_SDK/lib64" >&2
  exit 2
fi

export PPU_PATH="$PPU_SDK" PPU_HOME="$PPU_SDK"
export CUDA_HOME="$PPU_SDK/CUDA_SDK"
export CUDA_PATH="$CUDA_HOME" CUDA_SDK="$CUDA_HOME" CUDA_TOOLKIT_ROOT="$CUDA_HOME"
export CUDNN_HOME="$CUDA_HOME" CUDACXX="$CUDA_HOME/bin/nvcc"
export CUDA_SDK_VER=${PPU_CUDA_SDK_VER:-cuda-13.0}
export PATH="$CUDA_HOME/bin:$PPU_SDK/bin:$PPU_SDK/ppu-smi/bin:$PATH"
python_bin=${PYTHON:-python3}
if [[ $python_bin != */* ]]; then
  python_bin=$(command -v "$python_bin")
fi
python_lib=$(dirname -- "$python_bin")/../lib
export LD_LIBRARY_PATH="$CUDA_HOME/lib64:$PPU_SDK/lib:$python_lib${LD_LIBRARY_PATH:+:$LD_LIBRARY_PATH}"
export LIBRARY_PATH="$LD_LIBRARY_PATH" TRITON_LIBCUDA_PATH="$CUDA_HOME/lib64"

export VLLM_WORKER_MULTIPROC_METHOD=spawn VLLM_USE_V2_MODEL_RUNNER=0 VLLM_USE_FLASHINFER_SAMPLER=0
export VLLM_NO_USAGE_STATS=1 TOKENIZERS_PARALLELISM=false
export OMP_NUM_THREADS=${OMP_NUM_THREADS:-1} OPENBLAS_NUM_THREADS=${OPENBLAS_NUM_THREADS:-1}
export MKL_NUM_THREADS=${MKL_NUM_THREADS:-1}
export NCCL_IB_DISABLE=${NCCL_IB_DISABLE:-1}
export GLOO_SOCKET_IFNAME=${GLOO_SOCKET_IFNAME:-lo} VLLM_HOST_IP=${VLLM_HOST_IP:-127.0.0.1}
export CUDA_DEVICE_ORDER=${CUDA_DEVICE_ORDER:-PCI_BUS_ID}
export CUDA_VISIBLE_DEVICES=${CUDA_VISIBLE_DEVICES:-0,1,2,3,4,5,6,7,8,9,10,11,12,13,14,15}
export NNODES=1 NGPUS=${NGPUS:-16}
export FSDP_SIZE=${FSDP_SIZE:-$NGPUS}
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:False
export VLN_ENV_SERVER_URL=${VLN_ENV_SERVER_URL:-http://127.0.0.1:8002}
export RAY_ADDRESS=${RAY_ADDRESS:-local}

export ROLLOUT_TP=${ROLLOUT_TP:-1}
export ROLLOUT_WINDOW=${ROLLOUT_WINDOW:-${VLN_ROLLOUT_WINDOW:-112}}
export NUM_WORKERS=${NUM_WORKERS:-$ROLLOUT_WINDOW}
export GPU_MEM_UTIL=${GPU_MEM_UTIL:-0.50}
export TRAIN_BATCH_SIZE=${TRAIN_BATCH_SIZE:-32} GEN_BATCH_SIZE=${GEN_BATCH_SIZE:-48}
export ROLLOUT_N=${ROLLOUT_N:-8}
export PPO_MINI_BATCH_SIZE=${PPO_MINI_BATCH_SIZE:-$TRAIN_BATCH_SIZE}
export PPO_MICRO_BATCH_SIZE=${PPO_MICRO_BATCH_SIZE:-4} LOG_PROB_MICRO=${LOG_PROB_MICRO:-4}
export USE_REMOVE_PADDING=${USE_REMOVE_PADDING:-False}
export DEFAULT_EXPERIMENT=qwen3vl_4b_1node_16ppu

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
