#!/usr/bin/env bash
# Source this in the vendor training environment before starting Ray on PPUs.

configure_ppu_environment() {
  if [[ -z ${PPU_SDK:-} ]]; then
    echo 'Set PPU_SDK to the SDK matching the vendor Torch and vLLM builds' >&2
    return 2
  fi
  if [[ ${DRY_RUN:-0} != 1 && ! -d $PPU_SDK/CUDA_SDK/lib64 ]]; then
    echo "SDK libraries do not exist at $PPU_SDK/CUDA_SDK/lib64" >&2
    return 2
  fi

  local python_bin=${PYTHON:-python3}
  if [[ $python_bin != */* ]]; then
    python_bin=$(command -v -- "$python_bin") || {
      echo 'Set PYTHON to the interpreter in the vendor training environment' >&2
      return 2
    }
  fi
  if [[ $python_bin != /* ]]; then
    python_bin="$PWD/$python_bin"
  fi
  if [[ ${DRY_RUN:-0} != 1 && ! -x $python_bin ]]; then
    echo "Cannot execute the vendor training interpreter at ${python_bin}" >&2
    return 2
  fi
  if [[ $PPU_SDK != /* ]]; then
    PPU_SDK="$PWD/$PPU_SDK"
  fi

  export PYTHON="$python_bin"
  export PPU_SDK
  export PPU_PATH="$PPU_SDK" PPU_HOME="$PPU_SDK" CUDA_HOME="$PPU_SDK/CUDA_SDK"
  export CUDA_PATH="$CUDA_HOME" CUDA_SDK="$CUDA_HOME" CUDA_TOOLKIT_ROOT="$CUDA_HOME"
  export CUDNN_HOME="$CUDA_HOME" CUDACXX="$CUDA_HOME/bin/nvcc"
  export CUDA_SDK_VER=${PPU_CUDA_SDK_VER:-cuda-13.0}

  local python_dir path_prefix library_prefix
  python_dir=$(dirname -- "$PYTHON")
  path_prefix="$python_dir:$CUDA_HOME/bin:$PPU_SDK/bin:$PPU_SDK/ppu-smi/bin"
  library_prefix="$CUDA_HOME/lib64:$PPU_SDK/lib:$python_dir/../lib"
  if [[ ${PATH:-} != "$path_prefix" && ${PATH:-} != "$path_prefix:"* ]]; then
    export PATH="$path_prefix${PATH:+:$PATH}"
  fi
  if [[ ${LD_LIBRARY_PATH:-} != "$library_prefix" && ${LD_LIBRARY_PATH:-} != "$library_prefix:"* ]]; then
    export LD_LIBRARY_PATH="$library_prefix${LD_LIBRARY_PATH:+:$LD_LIBRARY_PATH}"
  fi
  export LIBRARY_PATH="$LD_LIBRARY_PATH" TRITON_LIBCUDA_PATH="$CUDA_HOME/lib64"

  export VLLM_WORKER_MULTIPROC_METHOD=spawn VLLM_USE_V2_MODEL_RUNNER=0 VLLM_USE_FLASHINFER_SAMPLER=0
  export VLLM_NO_USAGE_STATS=1 TOKENIZERS_PARALLELISM=false
  export OMP_NUM_THREADS=${OMP_NUM_THREADS:-1} OPENBLAS_NUM_THREADS=${OPENBLAS_NUM_THREADS:-1}
  export MKL_NUM_THREADS=${MKL_NUM_THREADS:-1} NCCL_IB_DISABLE=${NCCL_IB_DISABLE:-1}
  export GLOO_SOCKET_IFNAME=${GLOO_SOCKET_IFNAME:-lo} VLLM_HOST_IP=${VLLM_HOST_IP:-127.0.0.1}
  export CUDA_DEVICE_ORDER=${CUDA_DEVICE_ORDER:-PCI_BUS_ID}
}

configure_ppu_environment
