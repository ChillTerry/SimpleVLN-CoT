#!/usr/bin/env bash
# Install the stand-alone Habitat service on Linux x86-64.
set -euo pipefail

SCRIPT_DIR="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)"
if (( $# != 1 )); then
  echo "Usage: bash $0 /path/to/habitat-prefix" >&2
  exit 2
fi
prefix=$(realpath -m -- "$1")
if [[ $(uname -s)/$(uname -m) != Linux/x86_64 ]]; then
  echo "The Habitat-Sim 0.3.3 headless build requires Linux x86-64." >&2
  exit 2
fi

conda_bin=${CONDA_EXE:-}
if [[ -z $conda_bin ]]; then
  conda_bin=$(command -v micromamba || command -v conda) || {
    echo "Install conda or micromamba, or set CONDA_EXE." >&2
    exit 2
  }
fi
operation=create
if [[ -d $prefix/conda-meta ]]; then
  operation=install
fi
"$conda_bin" "$operation" -y --prefix "$prefix" --override-channels -c conda-forge -c aihabitat \
  python=3.9 numpy=1.26.4 'habitat-sim=0.3.3=py3.9_headless_linux_*'

overrides=()
if [[ -n ${HABITAT_LAB_WHEEL:-} ]]; then
  wheel_uri=$("$prefix/bin/python" -c 'from pathlib import Path; import sys; print(Path(sys.argv[1]).resolve(strict=True).as_uri())' "$HABITAT_LAB_WHEEL")
  overrides+=(--override /dev/fd/3)
fi
uv pip install --python "$prefix/bin/python" "${overrides[@]}" \
  -r "$SCRIPT_DIR/requirements.txt" 'numpy==1.26.4' 'opencv-python==4.11.0.86' \
  3< <(printf 'habitat-lab @ %s\n' "${wheel_uri:-}")

printf 'Habitat CPU interpreter: %s\n' "$prefix/bin/python"
