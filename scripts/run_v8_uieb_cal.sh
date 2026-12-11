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

ARCH_AND_LOSS=(
  --seed 42
  --width 64
  --film-dim 32
  --num-bins 8
  --no-norm-film
  --no-half-res-bridge
  --no-micro-res
  --no-bound-ops
  --soft-bound-ops
  --sep-down
  --use-optical-anchors
  --use-macro-unroll
  --s1-d1-blocks 2
  --use-full-res-skip
  --hi-skip-ch 12
  --hybrid-gated-refiner
  --u-refiner
  --u-refiner-compact
  --refiner-width 52
  --ur-dw-kernel 5
  --full-res-head
  --gated-full-head
  --full-res-width 24
  --num-iters 1
  --cutmix-prob 0.0
  --crop-prob 0.0
  --weight-decay 1e-3
  --w-log-mse 1.0
  --log-eps 1e-4
  --w-mse 10.0
  --w-charb 2.0
  --w-ssim5 1.2
  --w-ssim11 1.5
  --w-edge 0.8
  --w-grad 0.15
  --w-amp 0.06
  --w-phase 0.06
  --w-lab 0.25
  --w-j0 0.20
  --w-j0-mse 2.0
  --w-dc 0.5
  --w-j1 0.20
  --w-op-tv 0.01
  --val-ssim-weight 5.0
  --eval-after
)

echo "=== START V8b UIEB (w_perc=0.02) ==="
"$PY" -u -m src.train_exp --exp-name dm_obnet_v8b --dataset UIEB --epochs 140 --batch-size 12 --lr 1.2e-3 --w-perc 0.02 "${ARCH_AND_LOSS[@]}"
"$PY" -u -m src.eval_nr --checkpoint runs/dm_obnet_v8b/UIEB/s42/best.pt --datasets CH60 U45 --out-dir runs/dm_obnet_v8b/UIEB/s42/nr_exact --device cuda:0
"$PY" -u scripts/eval_keypoints_ch60.py --checkpoint runs/dm_obnet_v8b/UIEB/s42/best.pt --out-json runs/dm_obnet_v8b/UIEB/s42/keypoints_ch60.json --device cuda:0
echo "=== DONE V8b UIEB ==="

echo "=== START V8c UIEB (w_perc=0.0) ==="
"$PY" -u -m src.train_exp --exp-name dm_obnet_v8c --dataset UIEB --epochs 140 --batch-size 12 --lr 1.2e-3 --w-perc 0.0 "${ARCH_AND_LOSS[@]}"
"$PY" -u -m src.eval_nr --checkpoint runs/dm_obnet_v8c/UIEB/s42/best.pt --datasets CH60 U45 --out-dir runs/dm_obnet_v8c/UIEB/s42/nr_exact --device cuda:0
"$PY" -u scripts/eval_keypoints_ch60.py --checkpoint runs/dm_obnet_v8c/UIEB/s42/best.pt --out-json runs/dm_obnet_v8c/UIEB/s42/keypoints_ch60.json --device cuda:0
echo "=== DONE V8c UIEB ==="
echo "V8_CAL_DONE"
