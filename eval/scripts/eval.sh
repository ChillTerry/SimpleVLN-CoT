#!/bin/bash
set -euo pipefail

usage() {
    cat <<'HELP'
Usage: EXP_NAME=<name> bash eval/scripts/eval.sh [r2r|rxr|lhpr] [--gpu|--cpu]

With no benchmark, evaluate R2R-CE and RxR-CE once per episode.
  --gpu   Render with GPUs from SIM_GPU_IDS (default 0, within CUDA_VISIBLE_DEVICES).
  --cpu   Render with Mesa llvmpipe. Model inference still uses the configured service.

HABITAT_PYTHON selects the interpreter. VLLM_BASE_URL and VLLM_MODEL_NAME select the service.
PASS_K sets CE trials per episode (default 1). SPLIT_NUM sets Habitat workers (20 per Qwen3-VL-4B CE server, otherwise 96).
HM3D_ROOT and LHPR_EPISODE_ARCHIVE override the LHPR asset paths.
R2R and RxR require the simplevln_subgoals_summary_v3 CoT checkpoint protocol.
LHPR always uses simplevln_lhpr. LHPR_PILOT=1 runs one episode per goal count.
Set SAVE_VIDEO=1 for MP4 or SAVE_METADATA=0 to turn off diagnostic JSON.
HELP
}

benchmark=
renderer=
for arg in "$@"; do
    case "$arg" in
        r2r|rxr|lhpr)
            [[ -z "$benchmark" ]] || { usage >&2; exit 2; }
            benchmark="$arg"
            ;;
        --cpu|--gpu)
            [[ -z "$renderer" ]] || { usage >&2; exit 2; }
            renderer="${arg#--}"
            ;;
        -h|--help) usage; exit 0 ;;
        *) usage >&2; exit 2 ;;
    esac
done

if [[ "$benchmark" != lhpr ]]; then
    protocol=simplevln_subgoals_summary_v3
    if [[ ${POLICY_FORMAT:-cot} != cot || ${COT_PROMPT_VERSION:-$protocol} != "$protocol" ]]; then
        echo "R2R and RxR require POLICY_FORMAT=cot and COT_PROMPT_VERSION=$protocol" >&2
        exit 2
    fi
    per_gpu=$(python3 "$(dirname "$0")/../../qwen3vl_gpu.py" eval)
    if [[ -n "$per_gpu" ]]; then
        renderer="${renderer:-cpu}"
        IFS=, read -r -a endpoints <<< "${VLLM_BASE_URL:-${CUDA_VISIBLE_DEVICES:-}}"
        servers=${VLLM_NUM_SERVERS:-${#endpoints[@]}}
        if [[ -n "${VLLM_BASE_URL:-}" ]]; then servers=${#endpoints[@]}; fi
        if [[ "$servers" == 0 ]]; then servers=8; fi
        VLLM_NUM_SERVERS=$servers
        SPLIT_NUM=${SPLIT_NUM:-$((servers * per_gpu))}
    fi
fi
caller_dir="$PWD"
cd "$(dirname "${BASH_SOURCE[0]}")/.."

EXP_NAME="${EXP_NAME:?set EXP_NAME to a tag for the output dir}"
result_dir="${RESULT_ROOT:-./results}/$EXP_NAME"
python_bin="${HABITAT_PYTHON:-${PYTHON:-python}}"
runner=("$python_bin")
sim_gpu_ids="${SIM_GPU_IDS:-0}"
workers="${SPLIT_NUM:-96}"
render_args=(--sim-gpu-ids "$sim_gpu_ids")
if [[ "$renderer" == cpu ]]; then
    # Keep PPU libraries out of Habitat while the separate inference service uses them.
    runner=(env -u LD_LIBRARY_PATH -u LD_PRELOAD
        CUDA_VISIBLE_DEVICES= LIBGL_ALWAYS_SOFTWARE=1 GALLIUM_DRIVER=llvmpipe EGL_PLATFORM=surfaceless
        "LP_NUM_THREADS=${LP_NUM_THREADS:-2}" "OMP_NUM_THREADS=${OMP_NUM_THREADS:-1}"
        "OPENBLAS_NUM_THREADS=${OPENBLAS_NUM_THREADS:-1}" "MKL_NUM_THREADS=${MKL_NUM_THREADS:-1}")
    mesa_vendor=/usr/share/glvnd/egl_vendor.d/50_mesa.json
    if [[ -r "$mesa_vendor" ]]; then
        runner+=("__EGL_VENDOR_LIBRARY_FILENAMES=$mesa_vendor")
    fi
    runner+=("$python_bin")
    render_args=(--cpu)
fi
artifact_args=()
if [[ "${SAVE_VIDEO:-0}" == 1 ]]; then
    artifact_args+=(--save-video)
fi

if [[ "$benchmark" == lhpr ]]; then
    if [[ "${POLICY_FORMAT:-simplevln_lhpr}" != simplevln_lhpr ]]; then
        echo "LHPR only supports simplevln_lhpr. Unset POLICY_FORMAT or set it to simplevln_lhpr." >&2
        exit 2
    fi
    lhpr_args=(--gpu-device-id "${sim_gpu_ids%%,*}")
    if [[ "$renderer" == cpu ]]; then
        lhpr_args=(--cpu)
    fi
    lhpr_args+=(--workers "$workers")
    if [[ "${LHPR_PILOT:-0}" == 1 ]]; then
        lhpr_args+=(--pilot)
    fi
    if [[ -n "${VLLM_BASE_URL:-}" ]]; then
        lhpr_args+=(--vllm-base-url "$VLLM_BASE_URL")
    fi
    if [[ -n "${VLLM_MODEL_NAME:-}" ]]; then
        lhpr_args+=(--vllm-model-name "$VLLM_MODEL_NAME")
    fi
    if [[ -n "${HM3D_ROOT:-}" ]]; then
        [[ "$HM3D_ROOT" == /* ]] || HM3D_ROOT="$caller_dir/$HM3D_ROOT"
        lhpr_args+=(--hm3d-root "$HM3D_ROOT")
    fi
    if [[ -n "${LHPR_EPISODE_ARCHIVE:-}" ]]; then
        [[ "$LHPR_EPISODE_ARCHIVE" == /* ]] || LHPR_EPISODE_ARCHIVE="$caller_dir/$LHPR_EPISODE_ARCHIVE"
        lhpr_args+=(--episode-archive "$LHPR_EPISODE_ARCHIVE")
    fi
    exec "${runner[@]}" vln/eval_lhpr_vln.py --result-dir "$result_dir/lhpr_vln" \
        "${lhpr_args[@]}" "${artifact_args[@]}"
fi

pass_k="${PASS_K:-1}"
run_ce() {
    local cfg="$1"
    local server_args=(--vllm_host "${VLLM_HOST:-http://localhost}"
        --vllm_port_start "${VLLM_PORT_START:-22001}" --vllm_num_servers "${VLLM_NUM_SERVERS:-8}")
    if [[ -n "${VLLM_BASE_URL:-}" ]]; then
        server_args=(--vllm_base_url "${VLLM_BASE_URL}")
    fi
    local eval_args=("${artifact_args[@]}" "${render_args[@]}")
    if [[ -n "${MAX_EPISODES:-}" ]]; then
        eval_args+=(--max-episodes "$MAX_EPISODES")
    fi
    if [[ -n "${MAX_COMPLETION_TOKENS:-}" ]]; then
        eval_args+=(--max-completion-tokens "$MAX_COMPLETION_TOKENS")
    fi
    "${runner[@]}" vln/eval.py \
        --exp-config "config/vln_$cfg.yaml" \
        "${server_args[@]}" \
        "${eval_args[@]}" \
        --vllm_model_name "${VLLM_MODEL_NAME:-qwen3vl}" \
        --policy-format cot \
        --cot-prompt-version "$protocol" \
        --split-num "$workers" \
        --pass-k "$pass_k" \
        --result-path "$result_dir/${cfg}_pass$pass_k" \
        --forward-distance "${FORWARD_DISTANCE:-25}" \
        --turn-angle "${TURN_ANGLE:-15}"
}

if [[ -n "$benchmark" ]]; then
    run_ce "$benchmark"
else
    run_ce r2r
    run_ce rxr
fi
