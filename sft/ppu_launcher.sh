#!/usr/bin/env bash
# Shared by the single-node Qwen3-VL-4B entry points.
set -euo pipefail

NPROC=$1
shift
[[ $NPROC == 8 || $NPROC == 16 ]] || { echo "Expected 8 or 16 PPUs." >&2; exit 1; }
SFT_DIR=$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd -P)
REPO_ROOT=${SFT_DIR%/*}
SFT_VENV=${SFT_VENV:-$REPO_ROOT/.venv-sft}
fail() { printf '%s\n' "$1" >&2; exit 1; }
usage="Usage: bash ${0##*/} [--preset mixed|rxr | --dataset FILE.jsonl | --resume CHECKPOINT] [--dry-run]"
dry_run=false
dataset=
resume=
while (($#)); do
    case "$1" in
        --dry-run) dry_run=true; shift ;;
        --preset|--dataset|--resume)
            [[ -z $dataset && -z $resume && -n ${2:-} && $2 != -* ]] || fail "$usage"
            case "$1" in
                --preset)
                    [[ $2 == mixed || $2 == rxr ]] || fail "$usage"
                    dataset="$REPO_ROOT/data/simplevln-cot-v3/$2/train.jsonl" ;;
                --dataset) dataset=$(realpath -m -- "$2") ;;
                --resume) resume=$(realpath -m -- "$2") ;;
            esac
            shift 2 ;;
        -h|--help) echo "$usage"; exit 0 ;;
        *) fail "$usage" ;;
    esac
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
    # Share the 16-PPU lock between disjoint 8-PPU jobs.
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

# Use the saved input even for custom datasets. Trainer restores the training state.
if [[ -n $resume ]]; then
    output=${resume%/*}
    [[ ${resume##*/} =~ ^checkpoint-[1-9][0-9]*$ && -s $resume/args.json &&
       -s $resume/trainer_state.json && -s $resume/latest ]] || fail "Expected a full Swift checkpoint: $resume"
    tag=$(<"$resume/latest")
    [[ $tag == "global_step${resume##*-}" && -s $resume/$tag/mp_rank_00_model_states.pt ]] ||
        fail "Missing DeepSpeed state in $resume."
    for ((rank=0; rank<NPROC; rank++)); do
        [[ -s $resume/$tag/bf16_zero_pp_rank_${rank}_mp_rank_00_optim_states.pt ]] ||
            fail "Missing optimizer shard for rank $rank. Resume with the original PPU count."
    done
    saved=$(python3 -S - "$resume/args.json" "$NPROC" <<'PY'
import json
import sys

with open(sys.argv[1]) as file:
    args = json.load(file)
if args["global_world_size"] != int(sys.argv[2]):
    sys.exit("Resume with the original PPU count.")
if (len(args["dataset"]) != 1 or args.get("cached_dataset") or args.get("packing")
        or args.get("max_steps", -1) > 0 or args["num_train_epochs"] != 3
        or args["gradient_accumulation_steps"] * int(sys.argv[2]) != 64):
    sys.exit("Resume requires a single-stage Mixed SFT checkpoint.")
print(args["model"])
print(args["dataset"][0])
PY
    )
    model=${saved%%$'\n'*}
    dataset=${saved#*$'\n'}
    [[ -z ${MODEL_PATH:-} || $MODEL_PATH == "$model" || $MODEL_PATH -ef $model ]] ||
        fail "MODEL_PATH conflicts with the checkpoint."
    for checkpoint in "$output"/checkpoint-*; do
        [[ ! -d $checkpoint || ! ${checkpoint##*/} =~ ^checkpoint-[1-9][0-9]*$ ||
           ${checkpoint##*-} -le ${resume##*-} ]] || fail "Resume from the latest checkpoint in $output."
    done
else
    model=$(realpath -m -- "${MODEL_PATH:-$REPO_ROOT/models/Qwen3-VL-4B-Instruct}")
    dataset=${dataset:-$REPO_ROOT/data/simplevln-cot-v3/mixed/train.jsonl}
    parent=$(realpath -m -- "${OUTPUT_DIR:-$REPO_ROOT/outputs/sft}")
    prefix="$parent/qwen3-vl-4b-mixed-${NPROC}ppu-$(date +%Y%m%d-%H%M%S)"
    output="$prefix-dry-run"
fi

if ! "$dry_run"; then
    [[ -x $SFT_VENV/bin/python ]] || fail "Run bash $SFT_DIR/setup_env.sh first."
    [[ -s $model/config.json ]] || fail "Missing model config in $model."
    [[ -f $dataset && -s $dataset ]] || fail "Missing or empty training JSONL: $dataset"
    export PPU_SDK=${PPU_SDK:-${PPU_HOME:-/usr/local/PPU_SDK}}
    export PPU_HOME="$PPU_SDK" PPU_PATH="$PPU_SDK" CUDA_SDK="$PPU_SDK/CUDA_SDK"
    export CUDNN_HOME="$CUDA_SDK" CUDACXX="$CUDA_SDK/bin/nvcc" CUDA_SDK_VER=${CUDA_SDK_VER:-cuda-12.9}
    export UMD_PLATFORM_TYPE=1 HGGC_DRIVER_CANDIDATE=UMD
    # The vendor script prepends the SDK libraries to these paths.
    export LD_LIBRARY_PATH="/opt/ac2/lib/python3.12/site-packages/lib${LD_LIBRARY_PATH:+:$LD_LIBRARY_PATH}"
    export LIBRARY_PATH=${LIBRARY_PATH:-}
    source "$PPU_SDK/envsetup.sh" cuda
    reserve_devices
    if [[ -z $resume ]]; then
        mkdir -p -- "$parent"
        output=$(mktemp -d -- "$prefix-XXXXXX")
    fi
    exec 8<"$output"
    flock -n 8 || fail "Another launcher is using $output."
    echo "Training on PPUs $DEVICES in $output"
fi

command=(
    env CUDA_VISIBLE_DEVICES="$DEVICES" PYTHONUNBUFFERED=1
    OMP_NUM_THREADS=2 MKL_NUM_THREADS=2 OPENBLAS_NUM_THREADS=1 TOKENIZERS_PARALLELISM=false
    USE_HF=1 HF_HUB_OFFLINE=1 HF_DATASETS_OFFLINE=1 MODELSCOPE_OFFLINE=1
    IMAGE_MAX_TOKEN_NUM=300 MAX_PIXELS=307200
    NCCL_SOCKET_IFNAME=lo GLOO_SOCKET_IFNAME=lo NCCL_IB_DISABLE=1 NCCL_DEBUG=WARN
    TORCH_EXTENSIONS_DIR="$SFT_VENV/.cache/torch_extensions"
    "$SFT_VENV/bin/python" -m torch.distributed.run --standalone --nproc_per_node="$NPROC" "$SFT_DIR/train.py"
    --model "$model" --model_type qwen3_vl --dataset "$dataset"
    --train_type full --freeze_llm false --freeze_vit true --freeze_aligner false
    --torch_dtype float32 --bf16 true --fp16 false --attn_impl flash_attn
    --gradient_checkpointing false --vit_gradient_checkpointing false
    --gradient_checkpointing_kwargs '{"use_reentrant":false}'
    --per_device_train_batch_size 1 --gradient_accumulation_steps "$((64 / NPROC))"
    --learning_rate 2e-5 --lr_scheduler_type cosine --warmup_ratio 0.05
    --optim adamw_torch --adam_beta1 0.9 --adam_beta2 0.999 --adam_epsilon 1e-8
    --weight_decay 0.01 --max_grad_norm 1 --num_train_epochs 3
    --max_length 6400 --packing false --padding_free false --group_by_length false
    --split_dataset_ratio 0 --dataset_num_proc 1 --lazy_tokenize true
    --dataloader_num_workers 4 --dataloader_prefetch_factor 2 --dataloader_pin_memory true
    --dataloader_persistent_workers true --dataloader_drop_last false --remove_unused_columns false
    --dataset_shuffle false --train_dataloader_shuffle true --strict true --seed 42 --data_seed 42
    --loss_scale default --acc_strategy token --average_tokens_across_devices true
    --ddp_find_unused_parameters false --use_logits_to_keep true
    --logging_steps 10 --logging_nan_inf_filter false --report_to tensorboard --logging_dir "$output/runs"
    --save_strategy steps --save_steps 1000 --save_total_limit 1 --save_only_model false
    --load_best_model_at_end false
    --output_dir "$output" --add_version false --deepspeed "$SFT_DIR/zero1.json"
)
if [[ -n $resume ]]; then
    command+=(--resume_from_checkpoint "$resume")
fi
if "$dry_run"; then
    printf '%q ' "${command[@]}"
    printf '\n'
    exit 0
fi
exec "${command[@]}"
