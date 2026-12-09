#!/usr/bin/env bash
set -euo pipefail
cd /home/user/multiband_research
mkdir -p logs
export TORCH_HOME=/home/user/.cache/torch
export PYTHONPATH=.
export PYTHONUNBUFFERED=1
PY=/home/user/Conda/CDF_FFT/bin/python

"$PY" -u -m src.train_exp \
  --exp-name dm_obnet_v1 \
  --dataset UIEB \
  --seed 42 \
  --epochs 200 \
  --batch-size 8 \
  --lr 1.2e-3 \
  --eval-after

"$PY" -u -m src.eval_nr \
  --checkpoint runs/dm_obnet_v1/UIEB/s42/best.pt \
  --dataset-root /home/user/UnderWaterDataset \
  --datasets U45 CH60 EUVP \
  --out-dir runs/dm_obnet_v1/UIEB/s42/nr_eval

echo "DONE"
