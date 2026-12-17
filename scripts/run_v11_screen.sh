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

echo "=== [1/3] Baseline VAL metrics (v10_d & v7) for apples-to-apples screening ==="
$PY -m src.eval_model --dataset UIEB --split val --checkpoint runs/dm_obnet_v10_d/UIEB/s42/best.pt --out-dir runs/dm_obnet_v10_d/UIEB/s42/eval_val
$PY -m src.eval_model --dataset UIEB --split val --checkpoint runs/dm_obnet_v7/UIEB/s42/best.pt --out-dir runs/dm_obnet_v7/UIEB/s42/eval_val
$PY -m src.eval_model --dataset UFO  --split val --checkpoint runs/dm_obnet_v7/UFO/s42/best.pt  --out-dir runs/dm_obnet_v7/UFO/s42/eval_val
$PY -m src.eval_nr --checkpoint runs/dm_obnet_v10_d/UIEB/s42/best.pt --datasets CH60 U45 EUVP --out-dir runs/dm_obnet_v10_d/UIEB/s42/nr_exact_all

echo "=== [2/3] CRGNet v11 UIEB independent VAL + exact NR (CH60, U45, EUVP) screen ==="
$PY -u -m src.train_crg \
  --exp-name crgnet_v11 \
  --dataset UIEB \
  --seed 42 \
  --epochs 200 \
  --batch-size 8 \
  --lr 6e-4 \
  --min-lr 1e-5 \
  --weight-decay 1e-4 \
  --warmup-epochs 5 \
  --ema-decay 0.998 \
  --crop-prob 0.35 \
  --crop-min-scale 0.80 \
  --mixup-prob 0.10 \
  --cutmix-prob 0.10 \
  --aug-stop-frac 0.80 \
  --val-ssim-weight 8.0 \
  --val-mse-weight 0.002 \
  --c0 32 --c1 56 --c2 88 --c3 120 \
  --enc-blocks 2,2,2 --mid-blocks 2 --dec-blocks 2,2,2 --ref-blocks 2 \
  --film-dim 32 --cre-hidden 24 --ffn-expand 1 \
  --w-charb 1.0 --w-mse 4.0 --w-ssim 0.6 --w-fft 0.04 --w-perc 0.04 --w-lab 0.15 \
  --w-rel 0.20 --w-phys 0.10 --w-rel-tv 0.01 --rel-gamma 4.0 \
  --eval-nr --nr-datasets CH60 U45 EUVP --save-nr-preds

echo "=== [3/3] CRGNet v11 UFO independent VAL screen ==="
$PY -u -m src.train_crg \
  --exp-name crgnet_v11 \
  --dataset UFO \
  --seed 42 \
  --epochs 200 \
  --batch-size 12 \
  --lr 6e-4 \
  --min-lr 1e-5 \
  --weight-decay 1e-4 \
  --warmup-epochs 5 \
  --ema-decay 0.998 \
  --crop-prob 0.35 \
  --crop-min-scale 0.80 \
  --mixup-prob 0.10 \
  --cutmix-prob 0.10 \
  --aug-stop-frac 0.80 \
  --val-ssim-weight 8.0 \
  --val-mse-weight 0.002 \
  --c0 32 --c1 56 --c2 88 --c3 120 \
  --enc-blocks 2,2,2 --mid-blocks 2 --dec-blocks 2,2,2 --ref-blocks 2 \
  --film-dim 32 --cre-hidden 24 --ffn-expand 1 \
  --w-charb 1.0 --w-mse 4.0 --w-ssim 0.6 --w-fft 0.04 --w-perc 0.04 --w-lab 0.15 \
  --w-rel 0.20 --w-phys 0.10 --w-rel-tv 0.01 --rel-gamma 4.0

echo "=== V11_SCREEN_DONE ==="
