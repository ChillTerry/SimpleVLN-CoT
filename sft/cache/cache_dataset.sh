#!/bin/bash
set -euo pipefail

# Export already-converted training JSONs as ms-swift Arrow caches.
#
# Inputs : ${JSON_DIR}/<dataset>.json   (produced by DataProcess/tool/convert_vln.py
#          or convert_dagger.py; see README section 3)
# Outputs: ${CACHE_DIR}/<dataset>/train/
#
# Usage:
#   bash cache_dataset.sh                    # cache all five datasets
#   bash cache_dataset.sh SFT/R2R SFT/RxR    # cache selected datasets

MODEL="${MODEL:-/path/to/models/Qwen3-VL-4B-Instruct}"
CACHE_DIR="${CACHE_DIR:-/path/to/cache_data}"
JSON_DIR="${JSON_DIR:-${CACHE_DIR}/annotations}"

SCRIPT_DIR="$(cd "$(dirname "$0")" && pwd)"

# The PPU environment uses ms-swift 3.10's public export command. Keep the
# fast exporter for callers using the original environment.
export_ppu_cache() (
    local input=$1 output=$2 dataset=$3 parent work_dir manifest
    parent=$(dirname -- "$output")
    manifest="$(dirname -- "$JSON_DIR")/dataset_info.json"
    mkdir -p -- "$parent"
    exec 9>"$parent/.${output##*/}.lock"
    flock 9

    export CUDA_VISIBLE_DEVICES= USE_HF=1 HF_HUB_OFFLINE=1 HF_DATASETS_OFFLINE=1
    export TOKENIZERS_PARALLELISM=false OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
    export MAX_PIXELS=1003520
    unset IMAGE_MAX_TOKEN_NUM

    validate() {
        "$PPU_VENV/bin/python" - "$1/train" "$manifest" "$dataset" <<'PY'
import json
import sys
from pathlib import Path

from datasets import load_from_disk

path, manifest, name = sys.argv[1:]
cache = load_from_disk(path)
if not len(cache) or not {'messages', 'images', 'length'}.issubset(cache.column_names):
    raise SystemExit(f'Incomplete training cache: {path}')
if any(not isinstance(length, int) or not 0 < length <= 40960 for length in cache['length']):
    raise SystemExit(f'Invalid packing lengths in {path}')
if Path(manifest).is_file():
    counts = json.loads(Path(manifest).read_text()).get('dataset_files', {})
    expected = counts.get(f'annotations/{name}.json')
    if isinstance(expected, int) and len(cache) != expected:
        raise SystemExit(f'Expected {expected} rows in {path}, found {len(cache)}')
print(f'Validated {len(cache):,} cached rows in {path}')
PY
    }

    if [[ -e "$output" ]]; then
        validate "$output"
        return
    fi

    work_dir=$(mktemp -d -- "$parent/.${output##*/}-export.XXXXXXXX")
    trap 'rm -rf -- "$work_dir"' EXIT
    "$PPU_VENV/bin/swift" export \
        --model "$MODEL" --max_length 40960 --strict true \
        --dataset "$input" --dataset_num_proc "${DATASET_NUM_PROC:-32}" \
        --split_dataset_ratio 0 --to_cached_dataset true --output_dir "$work_dir/cache"
    validate "$work_dir/cache"
    mv -T -- "$work_dir/cache" "$output"
)

ALL_DATASETS=(SFT/R2R SFT/RxR SFT/ScaleVLN DAgger/R2R DAgger/RxR)
if [ $# -eq 0 ]; then
    DATASETS=("${ALL_DATASETS[@]}")
else
    DATASETS=("$@")
fi

for DATASET in "${DATASETS[@]}"; do
    case "${DATASET}" in
        SFT/R2R|SFT/RxR|SFT/ScaleVLN|DAgger/R2R|DAgger/RxR)
            ;;
        *)
            echo "Unknown dataset: ${DATASET}" >&2
            echo "Available: ${ALL_DATASETS[*]}" >&2
            exit 1
            ;;
    esac

    JSON="${JSON_DIR}/${DATASET}.json"
    if [ ! -f "${JSON}" ]; then
        echo "Missing converted JSON: ${JSON}" >&2
        echo "Run the corresponding converter first (see README section 3)." >&2
        exit 1
    fi

    echo "=========================================="
    echo "Caching dataset: ${DATASET}"
    echo "Input : ${JSON}"
    echo "Output: ${CACHE_DIR}/${DATASET}"
    echo "=========================================="

    if [[ -n ${PPU_VENV:-} ]]; then
        export_ppu_cache "$JSON" "$CACHE_DIR/$DATASET" "$DATASET"
    else
        MAX_PIXELS=1003520 \
        python "${SCRIPT_DIR}/fast_cache_dataset.py" \
            --model "${MODEL}" \
            --dataset "${JSON}" \
            --dataset_num_proc 64 \
            --to_cached_dataset true \
            --output_dir "${CACHE_DIR}/${DATASET}"
    fi

    echo "Done: ${DATASET}"
    echo ""
done

echo "All done! Cached datasets are in: ${CACHE_DIR}"
