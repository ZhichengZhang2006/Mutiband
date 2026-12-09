#!/usr/bin/env bash
set -euo pipefail
cd /home/user/multiband_research
mkdir -p logs
export TORCH_HOME=/home/user/.cache/torch
export PYTHONPATH=.
export PYTHONUNBUFFERED=1
PY=/home/user/Conda/CDF_FFT/bin/python

"$PY" -u -m src.train_exp \
  --exp-name dm_obnet_v2 \
  --dataset UIEB \
  --seed 42 \
  --epochs 200 \
  --batch-size 8 \
  --lr 1.2e-3 \
  --width 60 \
  --width-hi 32 \
  --cutmix-prob 0.30 \
  --w-log-mse 0.5 \
  --log-eps 1e-3 \
  --w-mse 10.0 \
  --w-charb 2.0 \
  --w-ssim5 0.8 \
  --w-ssim11 1.2 \
  --w-edge 1.0 \
  --w-amp 0.08 \
  --w-phase 0.08 \
  --w-j1 0.20 \
  --w-op-tv 0.015 \
  --w-perc 0.05 \
  --eval-after

"$PY" -u -m src.eval_nr \
  --checkpoint runs/dm_obnet_v2/UIEB/s42/best.pt \
  --dataset-root /home/user/UnderWaterDataset \
  --datasets U45 CH60 EUVP \
  --out-dir runs/dm_obnet_v2/UIEB/s42/nr_eval

echo "DONE"
