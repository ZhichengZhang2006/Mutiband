#!/usr/bin/env bash
set -euo pipefail
cd /home/user/multiband_research
mkdir -p logs
export TORCH_HOME=/home/user/.cache/torch
export PYTHONPATH=.
export PYTHONUNBUFFERED=1
PY=/home/user/Conda/CDF_FFT/bin/python

COMMON_ARGS=(
  --exp-name dm_obnet_v3
  --seed 42
  --width 64
  --num-bins 8
  --no-norm-film
  --no-half-res-bridge
  --no-micro-res
  --no-bound-ops
  --soft-bound-ops
  --use-parallel-refiner
  --refiner-width 32
  --cutmix-prob 0.0
  --w-log-mse 1.0
  --log-eps 1e-4
  --w-mse 2.0
  --w-charb 2.0
  --w-ssim5 0.5
  --w-ssim11 1.0
  --w-edge 1.0
  --w-amp 0.05
  --w-phase 0.05
  --w-j1 0.15
  --w-op-tv 0.01
  --w-perc 0.0
  --eval-after
)

echo "=== START UFO ==="
"$PY" -u -m src.train_exp --dataset UFO --epochs 160 --batch-size 12 --lr 1.4e-3 "${COMMON_ARGS[@]}"
echo "=== DONE UFO ==="

echo "=== START EUVP-s ==="
"$PY" -u -m src.train_exp --dataset EUVP-s --epochs 160 --batch-size 12 --lr 1.4e-3 "${COMMON_ARGS[@]}"
echo "=== DONE EUVP-s ==="

echo "=== START LSUI ==="
"$PY" -u -m src.train_exp --dataset LSUI --epochs 220 --batch-size 16 --lr 1.5e-3 "${COMMON_ARGS[@]}"
echo "=== DONE LSUI ==="

echo "=== START EUVP-d ==="
"$PY" -u -m src.train_exp --dataset EUVP-d --epochs 120 --batch-size 16 --lr 1.5e-3 "${COMMON_ARGS[@]}"
echo "=== DONE EUVP-d ==="

echo "ALL4_DONE"
