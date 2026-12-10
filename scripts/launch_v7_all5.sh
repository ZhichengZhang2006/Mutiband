#!/usr/bin/env bash
set -euo pipefail
cd /home/user/multiband_research
mkdir -p logs
export TORCH_HOME=/home/user/.cache/torch
export PYTHONPATH=.
export PYTHONUNBUFFERED=1
export OMP_NUM_THREADS=4
export MKL_NUM_THREADS=4
PY=/home/user/Conda/CDF_FFT/bin/python

COMMON_ARGS=(
  --exp-name dm_obnet_v7
  --seed 42
  --width 60
  --num-bins 8
  --no-norm-film
  --no-half-res-bridge
  --no-micro-res
  --no-bound-ops
  --soft-bound-ops
  --sep-down
  --use-optical-anchors
  --use-full-res-skip
  --hybrid-gated-refiner
  --u-refiner
  --u-refiner-compact
  --refiner-width 44
  --full-res-head
  --full-res-width 16
  --cutmix-prob 0.0
  --crop-prob 0.50
  --crop-min-scale 0.75
  --weight-decay 1e-3
  --w-log-mse 1.0
  --log-eps 1e-4
  --w-mse 3.0
  --w-charb 2.0
  --w-ssim5 1.0
  --w-ssim11 1.5
  --w-edge 1.0
  --w-amp 0.06
  --w-phase 0.06
  --w-lab 0.25
  --w-j1 0.20
  --w-op-tv 0.01
  --w-perc 0.0
  --val-ssim-weight 8.0
  --eval-after
)

echo "=== START V7 UIEB ==="
"$PY" -u -m src.train_exp --dataset UIEB --epochs 140 --batch-size 12 --lr 1.2e-3 "${COMMON_ARGS[@]}"
echo "=== DONE V7 UIEB ==="

echo "=== RUN V7 UIEB NR (CH60, U45) & KEYPOINTS ==="
"$PY" -u -m src.eval_nr --checkpoint runs/dm_obnet_v7/UIEB/s42/best.pt --datasets CH60 U45 --out-dir runs/dm_obnet_v7/UIEB/s42/nr_exact --device cuda:0
"$PY" -u scripts/eval_keypoints_ch60.py --checkpoint runs/dm_obnet_v7/UIEB/s42/best.pt --out-json runs/dm_obnet_v7/UIEB/s42/keypoints_ch60.json --device cuda:0
echo "=== DONE V7 UIEB NR & KEYPOINTS ==="

echo "=== START V7 UFO ==="
"$PY" -u -m src.train_exp --dataset UFO --epochs 180 --batch-size 12 --lr 1.2e-3 "${COMMON_ARGS[@]}"
echo "=== DONE V7 UFO ==="

echo "=== START V7 EUVP-s ==="
"$PY" -u -m src.train_exp --dataset EUVP-s --epochs 180 --batch-size 12 --lr 1.2e-3 "${COMMON_ARGS[@]}"
echo "=== DONE V7 EUVP-s ==="

echo "=== START V7 EUVP-d ==="
"$PY" -u -m src.train_exp --dataset EUVP-d --epochs 100 --batch-size 16 --lr 1.5e-3 "${COMMON_ARGS[@]}"
echo "=== DONE V7 EUVP-d ==="

echo "=== START V7 LSUI ==="
"$PY" -u -m src.train_exp --dataset LSUI --epochs 220 --batch-size 16 --lr 1.5e-3 "${COMMON_ARGS[@]}"
echo "=== DONE V7 LSUI ==="

echo "=== RUN V7 UIEB NR (EUVP) ==="
"$PY" -u -m src.eval_nr --checkpoint runs/dm_obnet_v7/UIEB/s42/best.pt --datasets EUVP --out-dir runs/dm_obnet_v7/UIEB/s42/nr_euvp --device cuda:0
echo "ALL5_V7_DONE"
