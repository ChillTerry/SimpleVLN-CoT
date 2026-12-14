#!/usr/bin/env bash
# Sourced by the Qwen3-VL-4B launchers with the PPU count and stage (1, 2 or both).
set -euo pipefail

NPROC=$1
MODE=$2
shift 2
SFT_DIR=$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd -P)
REPO_ROOT=${SFT_DIR%/*}
SFT_VENV=${SFT_VENV:-$REPO_ROOT/.venv-sft}
CACHE_DIR=${CACHE_DIR:-$REPO_ROOT/data/simplevln-cot-data-v1/cache/qwen3-vl-4b-stage1}
DAGGER_CACHE_DIR=${DAGGER_CACHE_DIR:-$REPO_ROOT/data/simplevln-cot-data-v1/cache/qwen3-vl-4b-stage2}
sft_caches=("$CACHE_DIR/SFT/RxR" "$CACHE_DIR/SFT/R2R")
dagger_caches=()
if [[ $MODE != 1 ]]; then
    dagger_caches=("$DAGGER_CACHE_DIR/DAgger/RxR" "$DAGGER_CACHE_DIR/DAgger/R2R")
fi
STAGE1_STEPS=152
OUTPUT_ROOT=$REPO_ROOT/outputs/sft
STAGE1_DIR=$OUTPUT_ROOT/qwen3-vl-4b-stage1-${NPROC}ppu-v1-zero1/train
STAGE2_DIR=$OUTPUT_ROOT/qwen3-vl-4b-stage2-${NPROC}ppu-v1-zero1/train

fail() { printf '%s\n' "$1" >&2; exit 1; }
usage="Usage: bash ${0##*/} [--dry-run]"
[[ $MODE == both ]] || usage+=" [--resume CHECKPOINT]"
dry_run=false
resume=
while (($#)); do
    case "$1" in
        --dry-run) dry_run=true ;;
        --resume)
            [[ $MODE != both && -z "$resume" && -n ${2:-} && $2 != -* ]] || fail "$usage"
            resume=$(realpath -m -- "$2")
            shift ;;
        -h|--help) echo "$usage"; exit 0 ;;
        *) echo "$usage" >&2; exit 2 ;;
    esac
    shift
done

default_devices=$(seq -s, 0 "$((NPROC - 1))")
DEVICES=${CUDA_VISIBLE_DEVICES-$default_devices}
IFS=, read -r -a device_ids <<< "$DEVICES"
if [[ ! $DEVICES =~ ^(0|[1-9][0-9]*)(,(0|[1-9][0-9]*))*$ || ${#device_ids[@]} != "$NPROC" ]] ||
    [[ $(printf '%s\n' "${device_ids[@]}" | sort -u | wc -l) != "$NPROC" ]]; then
    fail "Set CUDA_VISIBLE_DEVICES to $NPROC distinct PPU indices."
fi
if [[ $NPROC == 16 && $(printf '%s\n' "${device_ids[@]}" | sort -n | paste -sd,) != "$default_devices" ]]; then
    fail 'Select all 16 PPUs (0–15).'
fi

reserve_devices() {
    local device fd smi
    # Share the 16-PPU lock between disjoint 8-PPU jobs, including during the handoff.
    exec 9>>"${TMPDIR:-/tmp}/simplevln-sft-16ppu.lock"
    if [[ $NPROC == 16 ]]; then
        flock -n 9 || fail 'Another SimpleVLN PPU launcher is active.'
    else
        flock -sn 9 || fail 'Another SimpleVLN 16-PPU launcher is active.'
        for device in "${device_ids[@]}"; do
            exec {fd}>>"${TMPDIR:-/tmp}/simplevln-sft-ppu-$device.lock"
            flock -n "$fd" || fail "PPU $device is already reserved."
        done
    fi

    smi=$(command -v nvidia-smi || printf /usr/local/cuda/bin/nvidia-smi)
    timeout 15 "$smi" --query-gpu=index,memory.used --format=csv,noheader,nounits |
        awk -F, -v devices="$DEVICES" '
            BEGIN { split(devices, ids, ","); for (i in ids) wanted[ids[i]] = 1 }
            { gsub(/[[:space:]]/, "") }
            $1 in wanted && NF == 2 && $2 ~ /^[0-9]+$/ && $2 <= 512 { delete wanted[$1] }
            END { exit (length(wanted) != 0) }
        ' || fail "All selected PPUs ($DEVICES) must be present and idle before launch."
}

check_output() {
    local output=$1 checkpoint tag rank
    mkdir -p -- "$output"
    exec 8<"$output"
    flock -n 8 || fail "Another launcher is using $output."
    if [[ -n $resume ]]; then
        [[ ${resume%/*} == "$output" && ${resume##*/} =~ ^checkpoint-[1-9][0-9]*$ &&
           -s $resume/trainer_state.json && -s $resume/latest ]] || fail "Select a full checkpoint in $output."
        tag=$(<"$resume/latest")
        [[ $tag == "global_step${resume##*-}" && -s $resume/$tag/mp_rank_00_model_states.pt ]] ||
            fail "Missing DeepSpeed state in $resume."
        for ((rank=0; rank<NPROC; rank++)); do
            [[ -s $resume/$tag/bf16_zero_pp_rank_${rank}_mp_rank_00_optim_states.pt ]] ||
                fail "Missing optimizer shard for rank $rank in $resume."
        done
        [[ ! -e $resume/$tag/bf16_zero_pp_rank_${NPROC}_mp_rank_00_optim_states.pt ]] ||
            fail "Resume with the original PPU count."
    elif [[ -e $output/args.json ]]; then
        fail "Training already exists in $output. Use --resume or another OUTPUT_DIR."
    fi
    for checkpoint in "$output"/checkpoint-*; do
        [[ -d $checkpoint && ${checkpoint##*/} =~ ^checkpoint-[1-9][0-9]*$ ]] || continue
        [[ -n $resume && ${checkpoint##*-} -le ${resume##*-} ]] || fail "A run or later checkpoint exists at $checkpoint."
    done
}

run_stage() {
    local stage=$1 model=$2 output=$3 global_batch pin_memory shuffle
    local -a caches=("${sft_caches[@]}") duration
    if [[ $stage == 1 ]]; then
        global_batch=256
        duration=(--num_train_epochs 1 --max_steps "$STAGE1_STEPS")
        pin_memory=true
        shuffle=false
    else
        global_batch=1024
        caches+=("${dagger_caches[@]}")
        duration=(--num_train_epochs 2)
        pin_memory=false
        shuffle=true
    fi

    local -a command=(
        env -u IMAGE_MAX_TOKEN_NUM SIMPLEVLN_SFT_STAGE="$stage" CUDA_VISIBLE_DEVICES="$DEVICES"
        PYTHONUNBUFFERED=1 PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
        OMP_NUM_THREADS=2 MKL_NUM_THREADS=2 OPENBLAS_NUM_THREADS=1 TOKENIZERS_PARALLELISM=false
        USE_HF=1 HF_HUB_OFFLINE=1 HF_DATASETS_OFFLINE=1 MODELSCOPE_OFFLINE=1 MAX_PIXELS=1003520
        NCCL_SOCKET_IFNAME=lo GLOO_SOCKET_IFNAME=lo NCCL_IB_DISABLE=1 NCCL_DEBUG=WARN
        TORCH_EXTENSIONS_DIR="$SFT_VENV/.cache/torch_extensions"
        "$SFT_VENV/bin/python" -m torch.distributed.run --standalone --nproc_per_node="$NPROC" "$SFT_DIR/train.py"
        --model "$model" --model_type qwen3_vl --cached_dataset "${caches[@]}"
        --train_type full --freeze_llm false --freeze_vit true --freeze_aligner true
        --torch_dtype bfloat16 --bf16 true --fp16 false --attn_impl flash_attn
        --gradient_checkpointing true --vit_gradient_checkpointing false
        --gradient_checkpointing_kwargs '{"use_reentrant":false}'
        --per_device_train_batch_size 1 --gradient_accumulation_steps "$((global_batch / NPROC))"
        --learning_rate 1e-5 --lr_scheduler_type cosine --warmup_ratio 0.05
        --optim adamw_torch --adam_beta1 0.9 --adam_beta2 0.95 --adam_epsilon 1e-8
        --weight_decay 0.1 --max_grad_norm 1 "${duration[@]}"
        --max_length 40960 --packing true --packing_length 40960 --padding_free true
        --split_dataset_ratio 0 --dataset_num_proc 1 --lazy_tokenize false
        --dataloader_num_workers 2 --dataloader_prefetch_factor 2 --dataloader_pin_memory "$pin_memory"
        --dataloader_persistent_workers true --dataloader_drop_last true --remove_unused_columns false
        --dataset_shuffle false --train_dataloader_shuffle "$shuffle" --strict true --seed 42 --data_seed 42
        --loss_scale default --acc_strategy token --average_tokens_across_devices true
        --ddp_find_unused_parameters false --use_logits_to_keep true
        --logging_steps 1 --logging_nan_inf_filter false --disable_tqdm true --report_to none
        --save_strategy steps --save_steps 50 --save_only_model false
        --output_dir "$output" --add_version false --deepspeed "$SFT_DIR/zero1.json"
    )
    if [[ $MODE == both ]]; then
        command+=(--save_total_limit 1)
    elif [[ -n $resume ]]; then
        command+=(--resume_from_checkpoint "$resume")
    fi
    if "$dry_run"; then
        printf '%q ' "${command[@]}"
        printf '\n'
        return
    fi
    check_output "$output"
    [[ $MODE == both ]] || exec "${command[@]}"
    printf 'Starting Stage %s in %s\n' "$stage" "$output"
    "${command[@]}"
}

# A paired run keeps one checkpoint per stage. Check the finished model before using it.
check_model() {
    "$SFT_VENV/bin/python" -S - "$@" <<'PY'
import json
import sys
from pathlib import Path

path = Path(sys.argv[1])
try:
    json.loads((path / "config.json").read_text())
    index = path / "model.safetensors.index.json"
    shards = set(json.loads(index.read_text())["weight_map"].values()) if index.exists() else {"model.safetensors"}
    if not shards or any(not (path / name).is_file() or not (path / name).stat().st_size for name in shards):
        sys.exit(f"Missing model weights in {path}")
    if len(sys.argv) > 2:
        state = json.loads((path / "trainer_state.json").read_text())
        if state["global_step"] != state["max_steps"] or path.name != f'checkpoint-{state["global_step"]}':
            sys.exit(f"Training did not finish at {path}")
except (OSError, ValueError, KeyError) as exc:
    sys.exit(f"Incomplete model in {path}: {exc}")
PY
}

model=${MODEL_PATH:-$REPO_ROOT/models/Qwen3-VL-4B-Instruct}
output=$STAGE1_DIR
if [[ $MODE == 2 ]]; then
    model=${MODEL_PATH:-$STAGE1_DIR/checkpoint-$STAGE1_STEPS}
    output=$STAGE2_DIR
fi
if ! "$dry_run"; then
    [[ -x "$SFT_VENV/bin/python" ]] || fail "Run bash $SFT_DIR/setup_env.sh first."
    check_model "$model"
    for cache in "${sft_caches[@]}" "${dagger_caches[@]}"; do
        [[ -s $cache/train/state.json ]] || fail "Missing Arrow cache at $cache/train."
    done
    reserve_devices
fi

if [[ $MODE != both ]]; then
    output=$(realpath -m -- "${OUTPUT_DIR:-$output}")
    run_stage "$MODE" "$model" "$output"
    exit 0
fi

parent=$(realpath -m -- "${OUTPUT_DIR:-$OUTPUT_ROOT}")
prefix="$parent/qwen3-vl-4b-${NPROC}ppu-v1-zero1-$(date +%Y%m%d-%H%M%S)"
run_dir=$prefix-dry-run
if ! "$dry_run"; then
    mkdir -p -- "$parent"
    run_dir=$(mktemp -d -- "$prefix-XXXXXX")
fi
stage1_model=$run_dir/stage1/checkpoint-$STAGE1_STEPS
run_stage 1 "$model" "$run_dir/stage1"
"$dry_run" || check_model "$stage1_model" final
run_stage 2 "$stage1_model" "$run_dir/stage2"
if ! "$dry_run"; then
    checkpoints=("$run_dir"/stage2/checkpoint-*)
    [[ ${#checkpoints[@]} == 1 ]] || fail "Expected one final checkpoint under $run_dir/stage2."
    check_model "${checkpoints[0]}" final
    printf 'Stage 1 model: %s\nStage 2 model: %s\n' "$stage1_model" "${checkpoints[0]}"
fi
