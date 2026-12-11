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

SHARED_LOSS_AND_TRAIN=(
  --seed 42
  --epochs 160
  --batch-size 8
  --lr 5e-4
  --min-lr 1e-5
  --weight-decay 1e-4
  --ema-decay 0.999
  --prefer-ema
  --val-ssim-weight 6.0
  --cutmix-prob 0.0
  --crop-prob 0.0
  --w-log-mse 0.0
  --w-charb 2.0
  --w-mse 6.0
  --w-ssim5 0.6
  --w-ssim11 1.0
  --w-lab 0.30
  --w-grad 0.15
  --w-edge 0.30
  --w-amp 0.04
  --w-phase 0.04
  --w-perc 0.06
  --perc-mode relu3_3
  --w-j0 0.15
  --w-j0-mse 1.0
  --w-dc 0.0
  --w-j1 0.15
  --w-op-tv 0.01
  --eval-after
)

echo "=== START V10_u UIEB ==="
"$PY" -u -m src.train_exp --exp-name dm_obnet_v10_u --dataset UIEB --arch unified_v9 --c0 24 --c1 40 --c2 60 --c3 80 --film-dim 32 --num-bins 8 --use-optical-anchors --anchor-in-rad "${SHARED_LOSS_AND_TRAIN[@]}"
"$PY" -u -m src.eval_nr --checkpoint runs/dm_obnet_v10_u/UIEB/s42/best.pt --datasets CH60 U45 --out-dir runs/dm_obnet_v10_u/UIEB/s42/nr_exact --device cuda:0
"$PY" -u scripts/eval_keypoints_ch60.py --checkpoint runs/dm_obnet_v10_u/UIEB/s42/best.pt --out-json runs/dm_obnet_v10_u/UIEB/s42/keypoints_ch60.json --device cuda:0
echo "=== DONE V10_u UIEB ==="

echo "=== START V10_d UIEB ==="
"$PY" -u -m src.train_exp --exp-name dm_obnet_v10_d --dataset UIEB --arch legacy --width 64 --film-dim 32 --num-bins 8 --no-norm-film --no-half-res-bridge --no-micro-res --no-bound-ops --soft-bound-ops --sep-down --use-optical-anchors --use-macro-unroll --s1-d1-blocks 2 --use-full-res-skip --hi-skip-ch 12 --hybrid-gated-refiner --u-refiner --u-refiner-compact --refiner-width 52 --ur-dw-kernel 5 --full-res-head --gated-full-head --full-res-width 24 --num-iters 1 "${SHARED_LOSS_AND_TRAIN[@]}"
"$PY" -u -m src.eval_nr --checkpoint runs/dm_obnet_v10_d/UIEB/s42/best.pt --datasets CH60 U45 --out-dir runs/dm_obnet_v10_d/UIEB/s42/nr_exact --device cuda:0
"$PY" -u scripts/eval_keypoints_ch60.py --checkpoint runs/dm_obnet_v10_d/UIEB/s42/best.pt --out-json runs/dm_obnet_v10_d/UIEB/s42/keypoints_ch60.json --device cuda:0
echo "=== DONE V10_d UIEB ==="
echo "V10_AB_DONE"
