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

echo "=== [1/2] CRGNet v12 UIEB independent VAL + exact NR (CH60, U45, EUVP) screen ==="
$PY -u -m src.train_crg \
  --exp-name crgnet_v12 \
  --dataset UIEB \
  --seed 42 \
  --epochs 200 \
  --batch-size 8 \
  --lr 4e-4 \
  --min-lr 1e-5 \
  --weight-decay 3e-4 \
  --warmup-epochs 5 \
  --ema-decay 0.996 \
  --crop-prob 0.35 \
  --crop-min-scale 0.80 \
  --mixup-prob 0.0 \
  --cutmix-prob 0.0 \
  --aug-stop-frac 0.80 \
  --val-ssim-weight 10.0 \
  --val-mse-weight 0.003 \
  --c0 32 --c1 56 --c2 88 --c3 120 \
  --enc-blocks 2,2,2 --mid-blocks 2 --dec-blocks 2,2,2 --ref-blocks 2 \
  --film-dim 32 --cre-hidden 24 --ffn-expand 1 --drop-path 0.05 \
  --w-charb 1.5 --w-mse 5.0 --w-log-mse 0.35 --log-eps 1e-3 \
  --w-ssim 0.8 --w-fft 0.05 --w-perc 0.06 --w-lab 0.20 \
  --w-rel 0.20 --w-color 0.20 --w-rel-tv 0.01 --rel-gamma 4.0 \
  --eval-nr --nr-datasets CH60 U45 EUVP --save-nr-preds

echo "=== [2/2] CRGNet v12 UFO independent VAL screen ==="
$PY -u -m src.train_crg \
  --exp-name crgnet_v12 \
  --dataset UFO \
  --seed 42 \
  --epochs 200 \
  --batch-size 12 \
  --lr 4e-4 \
  --min-lr 1e-5 \
  --weight-decay 3e-4 \
  --warmup-epochs 5 \
  --ema-decay 0.996 \
  --crop-prob 0.35 \
  --crop-min-scale 0.80 \
  --mixup-prob 0.0 \
  --cutmix-prob 0.0 \
  --aug-stop-frac 0.80 \
  --val-ssim-weight 10.0 \
  --val-mse-weight 0.003 \
  --c0 32 --c1 56 --c2 88 --c3 120 \
  --enc-blocks 2,2,2 --mid-blocks 2 --dec-blocks 2,2,2 --ref-blocks 2 \
  --film-dim 32 --cre-hidden 24 --ffn-expand 1 --drop-path 0.05 \
  --w-charb 1.5 --w-mse 5.0 --w-log-mse 0.35 --log-eps 1e-3 \
  --w-ssim 0.8 --w-fft 0.05 --w-perc 0.06 --w-lab 0.20 \
  --w-rel 0.20 --w-color 0.20 --w-rel-tv 0.01 --rel-gamma 4.0

echo "=== V12_SCREEN_DONE ==="
