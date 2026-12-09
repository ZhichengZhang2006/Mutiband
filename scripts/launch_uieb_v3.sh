#!/usr/bin/env bash
set -euo pipefail
cd /home/user/multiband_research
mkdir -p logs
export TORCH_HOME=/home/user/.cache/torch
export PYTHONPATH=.
export PYTHONUNBUFFERED=1
PY=/home/user/Conda/CDF_FFT/bin/python

"$PY" -u -m src.train_exp \
  --exp-name dm_obnet_v3 \
  --dataset UIEB \
  --seed 42 \
  --epochs 150 \
  --batch-size 8 \
  --lr 1.2e-3 \
  --width 64 \
  --num-bins 8 \
  --no-norm-film \
  --no-half-res-bridge \
  --no-micro-res \
  --no-bound-ops \
  --soft-bound-ops \
  --use-parallel-refiner \
  --refiner-width 32 \
  --cutmix-prob 0.0 \
  --w-log-mse 1.0 \
  --log-eps 1e-4 \
  --w-mse 2.0 \
  --w-charb 2.0 \
  --w-ssim5 0.5 \
  --w-ssim11 1.0 \
  --w-edge 1.0 \
  --w-amp 0.05 \
  --w-phase 0.05 \
  --w-j1 0.15 \
  --w-op-tv 0.01 \
  --w-perc 0.0 \
  --eval-after

"$PY" -u -m src.eval_nr \
  --checkpoint runs/dm_obnet_v3/UIEB/s42/best.pt \
  --dataset-root /home/user/UnderWaterDataset \
  --datasets U45 CH60 EUVP \
  --out-dir runs/dm_obnet_v3/UIEB/s42/nr_eval

echo "DONE"
