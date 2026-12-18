#!/usr/bin/env bash
set -euo pipefail
cd /home/user/multiband_research
mkdir -p logs
export TORCH_HOME=/home/user/.cache/torch
export PYTHONPATH=.
export PYTHONUNBUFFERED=1
export OMP_NUM_THREADS=2
export MKL_NUM_THREADS=2
PY=/home/user/Conda/CDF_FFT/bin/python

echo "=== [1/2] CRGNet v14 UIEB independent VAL + exact NR (CH60, U45, EUVP) screen ==="
$PY -u -m src.train_crg \
  --exp-name crgnet_v14 \
  --dataset UIEB \
  --seed 42 \
  --epochs 160 \
  --batch-size 8 \
  --lr 6e-4 \
  --min-lr 1.5e-5 \
  --weight-decay 2e-4 \
  --warmup-epochs 5 \
  --ema-decay 0.997 \
  --crop-prob 0.35 \
  --crop-min-scale 0.80 \
  --mixup-prob 0.0 \
  --cutmix-prob 0.0 \
  --aug-stop-frac 0.80 \
  --val-ssim-weight 10.0 \
  --val-mse-weight 0.003 \
  --c0 28 --c1 52 --c2 84 --c3 116 \
  --enc-blocks 2,2,2 --mid-blocks 2 --dec-blocks 2,2,2 --ref-blocks 2 \
  --film-dim 32 --cre-hidden 24 --bilat-width 44 --num-bins 8 --ffn-expand 1 --drop-path 0.03 --delta-scale 1.0 \
  --w-charb 1.2 --w-mse 5.0 --w-log-mse 0.08 --log-eps 1e-3 \
  --w-ssim 1.2 --w-edge 0.0 --w-fft 0.06 --w-perc 0.055 --w-lab 0.30 \
  --w-rel 0.20 --w-rad 0.25 --w-rel-tv 0.01 --w-op-tv 0.01 --rel-gamma 4.0 \
  --resume

echo "=== V14_SCREEN_DONE ===" --eval-nr --nr-datasets CH60 U45 EUVP --save-nr-preds

echo "=== [2/2] CRGNet v14 UFO independent VAL screen ==="
$PY -u -m src.train_crg \
  --exp-name crgnet_v14 \
  --dataset UFO \
  --seed 42 \
  --epochs 160 \
  --batch-size 12 \
  --lr 6e-4 \
  --min-lr 1.5e-5 \
  --weight-decay 2e-4 \
  --warmup-epochs 5 \
  --ema-decay 0.997 \
  --crop-prob 0.35 \
  --crop-min-scale 0.80 \
  --mixup-prob 0.0 \
  --cutmix-prob 0.0 \
  --aug-stop-frac 0.80 \
  --val-ssim-weight 10.0 \
  --val-mse-weight 0.003 \
  --c0 28 --c1 52 --c2 84 --c3 116 \
  --enc-blocks 2,2,2 --mid-blocks 2 --dec-blocks 2,2,2 --ref-blocks 2 \
  --film-dim 32 --cre-hidden 24 --bilat-width 44 --num-bins 8 --ffn-expand 1 --drop-path 0.03 --delta-scale 1.0 \
  --w-charb 1.2 --w-mse 5.0 --w-log-mse 0.08 --log-eps 1e-3 \
  --w-ssim 1.2 --w-edge 0.0 --w-fft 0.06 --w-perc 0.055 --w-lab 0.30 \
  --w-rel 0.20 --w-rad 0.25 --w-rel-tv 0.01 --w-op-tv 0.01 --rel-gamma 4.0 \
  --resume

echo "=== V14_SCREEN_DONE ==="
