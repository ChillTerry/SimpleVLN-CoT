#!/usr/bin/env bash
set -eu

# One node with 16 PPUs. See sft/README.md for Arrow cache preparation.
if (( $# )); then
    printf 'Usage: bash %s\n' "${0##*/}" >&2
    exit 2
fi

REPO_ROOT=$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")/../.." && pwd -P)
MODEL_PATH=${MODEL_PATH:-$REPO_ROOT/models/Qwen3-VL-4B-Instruct}
CACHE_DIR=${CACHE_DIR:-$REPO_ROOT/data/simplevln-cot-data/cache/qwen3-vl-4b-stage1/SFT/RxR}
OUTPUT_DIR=${OUTPUT_DIR:-$REPO_ROOT/outputs/sft/qwen3-vl-4b-stage1-16ppu}
PPU_VENV=${PPU_VENV:-$REPO_ROOT/data/ppu/venv}
MEGATRON_LM_PATH=${MEGATRON_LM_PATH:-$REPO_ROOT/data/ppu/Megatron-LM}
PPU_LIB=$("$PPU_VENV/bin/python" -c 'import sysconfig; print(sysconfig.get_path("platlib"))')/lib
TP=${TP:-2}
sequence_parallel=true
if [[ "$TP" == 1 ]]; then
    sequence_parallel=false
fi

sampler_args=()
if [[ "${NO_DATA_SHARDING:-0}" == 1 ]]; then
    sampler_args=(--megatron_extra_kwargs '{"no_data_sharding":true}')
fi

# This PPU SDK's prebuilt RTC kernels can be incompatible with the runtime.
mkdir -p -- "$OUTPUT_DIR"
OUTPUT_DIR=$(cd -- "$OUTPUT_DIR" && pwd -P)
ppu_config=$(mktemp -d -- "$OUTPUT_DIR/.ppu-XXXXXX")
printf '%s\n' 'RTC_CACHE_ENABLE=0' > "$ppu_config/acompute.cfg"

unset IMAGE_MAX_TOKEN_NUM
exec env \
    NNODES=1 \
    NODE_RANK=0 \
    NPROC_PER_NODE=16 \
    MASTER_ADDR=127.0.0.1 \
    MASTER_PORT="${MASTER_PORT:-29560}" \
    CUDA_VISIBLE_DEVICES="${CUDA_VISIBLE_DEVICES:-0,1,2,3,4,5,6,7,8,9,10,11,12,13,14,15}" \
    NCCL_SOCKET_IFNAME=lo \
    GLOO_SOCKET_IFNAME=lo \
    NCCL_IB_DISABLE=1 \
    MEGATRON_LM_PATH="$MEGATRON_LM_PATH" \
    PYTHONPATH="$MEGATRON_LM_PATH${PYTHONPATH:+:$PYTHONPATH}" \
    LD_LIBRARY_PATH="$PPU_LIB${LD_LIBRARY_PATH:+:$LD_LIBRARY_PATH}" \
    ALIPPU_CONFIG_PATH="$ppu_config" \
    PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True \
    TORCH_COMPILE_DISABLE="${TORCH_COMPILE_DISABLE:-0}" \
    USE_HF=1 \
    HF_HUB_OFFLINE=1 \
    HF_DATASETS_OFFLINE=1 \
    MAX_PIXELS=1003520 \
    TOKENIZERS_PARALLELISM=false \
    OMP_NUM_THREADS=1 \
    MKL_NUM_THREADS=1 \
    OPENBLAS_NUM_THREADS=1 \
    "$PPU_VENV/bin/megatron" sft \
    --model "$MODEL_PATH" \
    --model_type qwen3_vl \
    --load_safetensors true \
    --save_safetensors true \
    --bf16 true \
    --cached_dataset "$CACHE_DIR" \
    --lazy_tokenize false \
    --tensor_model_parallel_size "$TP" \
    --sequence_parallel "$sequence_parallel" \
    --packing true \
    --packing_length "${PACKING_LENGTH:-40960}" \
    --freeze_llm false \
    --freeze_vit true \
    --freeze_aligner true \
    --micro_batch_size "${MICRO_BATCH_SIZE:-2}" \
    --global_batch_size 256 \
    --calculate_per_token_loss true \
    --recompute_granularity full \
    --recompute_method uniform \
    --recompute_num_layers 1 \
    --finetune true \
    --cross_entropy_loss_fusion true \
    --cross_entropy_fusion_impl te \
    --lr 1e-5 \
    --lr_warmup_fraction 0.05 \
    --min_lr 1e-6 \
    --max_epochs "${MAX_EPOCHS:-1}" \
    --save "$OUTPUT_DIR" \
    --save_interval 50 \
    --max_length 40960 \
    --strict true \
    --num_workers "${DATALOADER_NUM_WORKERS:-1}" \
    --eval_iters 0 \
    --no_save_optim true \
    --no_save_rng true \
    --ddp_timeout 600 \
    "${sampler_args[@]}"
