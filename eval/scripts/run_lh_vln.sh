#!/usr/bin/env bash
# Run the pinned BF16 model on GPUs 0–3 and resume the 500-step LH-VLN evaluation.
set -euo pipefail
ROOT=$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")/../.." && pwd)
cd "$ROOT"

if [[ -x "$ROOT/eval/.venv/bin/python" ]]; then
    EVAL_PYTHON=${EVAL_PYTHON:-"$ROOT/eval/.venv/bin/python"}
else
    EVAL_PYTHON=${EVAL_PYTHON:-python3}
fi

export WORKERS_PER_GPU=${WORKERS_PER_GPU:-8}
export MAX_NUM_SEQS=${MAX_NUM_SEQS:-8}
export MAX_NUM_BATCHED_TOKENS=${MAX_NUM_BATCHED_TOKENS:-32768}
export GPU_MEMORY_UTILIZATION=${GPU_MEMORY_UTILIZATION:-0.55}
export EXECUTION_MODE=${EXECUTION_MODE:-cuda_graph}

exec "$EVAL_PYTHON" -u eval/scripts/run_lh_vln.py "$@"
