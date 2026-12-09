#!/usr/bin/env bash
set -euo pipefail
cd /home/user/multiband_research
mkdir -p logs
export TORCH_HOME=/home/user/.cache/torch
export PYTHONPATH=.
export PYTHONUNBUFFERED=1
PY=/home/user/Conda/CDF_FFT/bin/python

COMMON_ARGS=(
  --exp-name dm_obnet_v4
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
  --fft-bottleneck
  --refiner-guided
  --cutmix-prob 0.0
  --w-log-mse 1.0
  --log-eps 2e-4
  --w-mse 12.0
  --w-charb 2.0
  --w-ssim5 1.5
  --w-ssim11 1.5
  --w-edge 1.0
  --w-amp 0.06
  --w-phase 0.06
  --w-j1 0.15
  --w-op-tv 0.01
  --w-perc 0.0
  --val-ssim-weight 20.0
  --eval-after
)

echo "=== START V4 UIEB ==="
"$PY" -u -m src.train_exp --dataset UIEB --epochs 140 --batch-size 12 --lr 1.4e-3 "${COMMON_ARGS[@]}"
echo "=== DONE V4 UIEB ==="

echo "=== RUN V4 UIEB NR & KEYPOINTS ==="
"$PY" -u -m src.eval_nr --checkpoint runs/dm_obnet_v4/UIEB/s42/best.pt --datasets CH60 U45 EUVP --out-dir runs/dm_obnet_v4/UIEB/s42/nr_exact --device cuda:0
"$PY" -u scripts/eval_keypoints_ch60.py --checkpoint runs/dm_obnet_v4/UIEB/s42/best.pt --out-json runs/dm_obnet_v4/UIEB/s42/keypoints_ch60.json --device cuda:0
echo "=== DONE V4 UIEB NR & KEYPOINTS ==="

echo "=== START V4 UFO ==="
"$PY" -u -m src.train_exp --dataset UFO --epochs 180 --batch-size 12 --lr 1.4e-3 "${COMMON_ARGS[@]}"
echo "=== DONE V4 UFO ==="

echo "=== START V4 EUVP-s ==="
"$PY" -u -m src.train_exp --dataset EUVP-s --epochs 180 --batch-size 12 --lr 1.4e-3 "${COMMON_ARGS[@]}"
echo "=== DONE V4 EUVP-s ==="

echo "=== START V4 EUVP-d ==="
"$PY" -u -m src.train_exp --dataset EUVP-d --epochs 140 --batch-size 16 --lr 1.5e-3 "${COMMON_ARGS[@]}"
echo "=== DONE V4 EUVP-d ==="

echo "=== START V4 LSUI ==="
"$PY" -u -m src.train_exp --dataset LSUI --epochs 220 --batch-size 16 --lr 1.5e-3 "${COMMON_ARGS[@]}"
echo "=== DONE V4 LSUI ==="

echo "ALL5_V4_DONE"
