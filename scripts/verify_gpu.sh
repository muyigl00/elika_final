#!/usr/bin/env bash
set -Eeuo pipefail
ROOT_DIR="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")/.." && pwd)"
export SIM_USE_GPU=1
nvidia-smi --query-gpu=index,name,driver_version,memory.total --format=csv
exec bash "${ROOT_DIR}/scripts/native_exec.sh" python -c \
  'import torch; assert torch.cuda.is_available(), "CUDA unavailable"; x=torch.rand((2048,2048),device="cuda"); y=x@x; torch.cuda.synchronize(); print("GPU_OK",torch.__version__,torch.version.cuda,torch.cuda.get_device_name(0),float(y[0,0]))'
