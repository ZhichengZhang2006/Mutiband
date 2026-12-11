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
  --exp-name dm_obnet_v8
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
  --w-log-mse 0.45
  --log-eps 5e-4
  --w-mse 18.0
  --w-charb 2.5
  --w-ssim5 1.5
  --w-ssim11 1.5
  --w-edge 0.8
  --w-grad 0.25
  --w-amp 0.06
  --w-phase 0.06
  --w-lab 0.30
  --w-perc 0.06
  --w-j0 0.25
  --w-j0-mse 4.0
  --w-dc 1.5
  --w-j1 0.20
  --w-op-tv 0.01
  --val-ssim-weight 10.0
  --eval-after
)

echo "=== START V8 UIEB ==="
"$PY" -u -m src.train_exp --dataset UIEB --epochs 140 --batch-size 12 --lr 1.2e-3 "${COMMON_ARGS[@]}"
echo "=== DONE V8 UIEB ==="

echo "=== RUN V8 UIEB NR (CH60, U45) & KEYPOINTS ==="
"$PY" -u -m src.eval_nr --checkpoint runs/dm_obnet_v8/UIEB/s42/best.pt --datasets CH60 U45 --out-dir runs/dm_obnet_v8/UIEB/s42/nr_exact --device cuda:0
"$PY" -u scripts/eval_keypoints_ch60.py --checkpoint runs/dm_obnet_v8/UIEB/s42/best.pt --out-json runs/dm_obnet_v8/UIEB/s42/keypoints_ch60.json --device cuda:0
echo "=== DONE V8 UIEB NR & KEYPOINTS ==="

echo "=== START V8 UFO ==="
"$PY" -u -m src.train_exp --dataset UFO --epochs 180 --batch-size 12 --lr 1.2e-3 "${COMMON_ARGS[@]}"
echo "=== DONE V8 UFO ==="

echo "=== START V8 EUVP-s ==="
"$PY" -u -m src.train_exp --dataset EUVP-s --epochs 180 --batch-size 12 --lr 1.2e-3 "${COMMON_ARGS[@]}"
echo "=== DONE V8 EUVP-s ==="

echo "=== START V8 EUVP-d ==="
"$PY" -u -m src.train_exp --dataset EUVP-d --epochs 100 --batch-size 16 --lr 1.5e-3 "${COMMON_ARGS[@]}"
echo "=== DONE V8 EUVP-d ==="

echo "=== START V8 LSUI ==="
"$PY" -u -m src.train_exp --dataset LSUI --epochs 220 --batch-size 16 --lr 1.5e-3 "${COMMON_ARGS[@]}"
echo "=== DONE V8 LSUI ==="

echo "=== RUN V8 UIEB NR (EUVP) ==="
"$PY" -u -m src.eval_nr --checkpoint runs/dm_obnet_v8/UIEB/s42/best.pt --datasets EUVP --out-dir runs/dm_obnet_v8/UIEB/s42/nr_euvp --device cuda:0
echo "ALL5_V8_DONE"
