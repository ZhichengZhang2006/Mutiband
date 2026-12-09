#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")"
mkdir -p logs
exec 9>logs/queue.lock
flock -n 9

export CUDA_VISIBLE_DEVICES="${CUDA_VISIBLE_DEVICES:-0}"
export TORCH_HOME=/home/user/.cache/torch
export PYTHONUNBUFFERED=1 PYTHONDONTWRITEBYTECODE=1 OMP_NUM_THREADS=4
export A0_SOURCE_COMMIT="$(cat SOURCE_COMMIT)"
sha256sum -c DEPLOY_SHA256SUMS
nvidia-smi --query-gpu=index,name,memory.used,memory.total,utilization.gpu --format=csv
py=/home/user/Conda/CDF_FFT/bin/python
"$py" -u run_a0.py --smoke
"$py" -u run_a0.py
