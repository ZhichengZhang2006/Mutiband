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
  --exp-name dm_obnet_v9
  --arch unified_v9
  --seed 42
  --c0 24
  --c1 40
  --c2 60
  --c3 80
  --film-dim 32
  --num-bins 8
  --use-optical-anchors
  --cutmix-prob 0.0
  --crop-prob 0.30
  --crop-min-scale 0.80
  --crop-stop-frac 0.50
  --prefer-ema
  --weight-decay 1e-3
  --ema-decay 0.999
  --w-log-mse 1.0
  --log-eps 1e-4
  --w-mse 8.0
  --w-charb 2.0
  --w-ssim5 1.0
  --w-ssim11 1.5
  --w-edge 0.8
  --w-grad 0.15
  --w-amp 0.06
  --w-phase 0.06
  --w-lab 0.25
  --w-perc 0.0
  --w-j0 0.20
  --w-j0-mse 1.0
  --w-dc 0.0
  --w-j1 0.15
  --w-op-tv 0.01
  --val-ssim-weight 6.0
  --eval-after
)

echo "=== START V9 UIEB ==="
"$PY" -u -m src.train_exp --dataset UIEB --epochs 150 --batch-size 12 --lr 1.2e-3 "${COMMON_ARGS[@]}"
echo "=== DONE V9 UIEB ==="

echo "=== RUN V9 UIEB NR (CH60, U45) & KEYPOINTS ==="
"$PY" -u -m src.eval_nr --checkpoint runs/dm_obnet_v9/UIEB/s42/best.pt --datasets CH60 U45 --out-dir runs/dm_obnet_v9/UIEB/s42/nr_exact --device cuda:0
"$PY" -u scripts/eval_keypoints_ch60.py --checkpoint runs/dm_obnet_v9/UIEB/s42/best.pt --out-json runs/dm_obnet_v9/UIEB/s42/keypoints_ch60.json --device cuda:0
echo "=== DONE V9 UIEB NR & KEYPOINTS ==="

echo "=== START V9 UFO ==="
"$PY" -u -m src.train_exp --dataset UFO --epochs 180 --batch-size 12 --lr 1.2e-3 "${COMMON_ARGS[@]}"
echo "=== DONE V9 UFO ==="

echo "=== START V9 EUVP-s ==="
"$PY" -u -m src.train_exp --dataset EUVP-s --epochs 180 --batch-size 12 --lr 1.2e-3 "${COMMON_ARGS[@]}"
echo "=== DONE V9 EUVP-s ==="

echo "=== START V9 EUVP-d ==="
"$PY" -u -m src.train_exp --dataset EUVP-d --epochs 100 --batch-size 16 --lr 1.5e-3 "${COMMON_ARGS[@]}"
echo "=== DONE V9 EUVP-d ==="

echo "=== START V9 LSUI ==="
"$PY" -u -m src.train_exp --dataset LSUI --epochs 220 --batch-size 16 --lr 1.5e-3 "${COMMON_ARGS[@]}"
echo "=== DONE V9 LSUI ==="

echo "=== RUN V9 UIEB NR (EUVP) ==="
"$PY" -u -m src.eval_nr --checkpoint runs/dm_obnet_v9/UIEB/s42/best.pt --datasets EUVP --out-dir runs/dm_obnet_v9/UIEB/s42/nr_euvp --device cuda:0
echo "ALL5_V9_DONE"
