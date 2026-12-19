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

COMMON_ARGS="\
  --exp-name crgnet_v16 \
  --seed 42 \
  --epochs 140 \
  --batch-size 12 \
  --lr 6e-4 \
  --min-lr 1.5e-5 \
  --weight-decay 5e-4 \
  --warmup-epochs 5 \
  --ema-decay 0.997 \
  --crop-prob 0.35 \
  --crop-min-scale 0.80 \
  --mixup-prob 0.0 \
  --cutmix-prob 0.0 \
  --aug-stop-frac 0.75 \
  --val-ssim-weight 10.0 \
  --val-mse-weight 0.003 \
  --c0 24 --c1 48 --c2 76 --c3 104 \
  --enc-blocks 2,2,2 --mid-blocks 2 --dec-blocks 2,2,2 --ref-blocks 1 \
  --film-dim 32 --cre-hidden 24 --bilat-width 56 --num-bins 8 --ffn-expand 1 --drop-path 0.04 --delta-scale 0.65 \
  --w-charb 1.5 --w-mse 5.0 --w-log-mse 0.12 --log-eps 1e-3 \
  --w-ssim 2.0 --w-edge 0.0 --w-fft 0.06 --w-perc 0.055 --w-lab 0.30 \
  --w-rel 0.20 --w-rad 0.50 --w-rel-tv 0.01 --w-op-tv 0.01 --rel-gamma 4.0 \
  --resume --eval-test"

echo "=== [1/6] Evaluate locked TEST splits on already-trained UIEB & UFO ==="
$PY -m src.eval_model --dataset UIEB --split test --checkpoint runs/crgnet_v16/UIEB/s42/best.pt --out-dir runs/crgnet_v16/UIEB/s42/eval
$PY -m src.eval_model --dataset UFO  --split test --checkpoint runs/crgnet_v16/UFO/s42/best.pt  --out-dir runs/crgnet_v16/UFO/s42/eval

echo "=== [2/6] Train & TEST CRGNet v16 on LSUI (unified protocol) ==="
$PY -u -m src.train_crg --dataset LSUI $COMMON_ARGS

echo "=== [3/6] Train & TEST CRGNet v16 on EUVP-s (unified protocol) ==="
$PY -u -m src.train_crg --dataset EUVP-s $COMMON_ARGS

echo "=== [4/6] Train & TEST CRGNet v16 on EUVP-d (unified protocol) ==="
$PY -u -m src.train_crg --dataset EUVP-d $COMMON_ARGS

echo "=== [5/6] Downstream CH60 SIFT keypoint matching & paper interpretability grids ==="
$PY scripts/eval_keypoints_ch60.py --checkpoint runs/crgnet_v16/UIEB/s42/best_ema.pt --out-json runs/crgnet_v16/UIEB/s42/keypoints_ch60.json --device cuda || true
$PY scripts/generate_paper_figures.py --crgnet-ckpt runs/crgnet_v16/UIEB/s42/best_ema.pt --out-dir runs/crgnet_v16/vis_paper || true

echo "=== [6/6] Official Scorecards (MambaCue + Baseline protocols) ==="
$PY scripts/scorecard.py --exp-dir runs/crgnet_v16 --protocol mambacue --nr-json runs/crgnet_v16/UIEB/s42/nr_exact_ema/nr_summary.json --kp-json runs/crgnet_v16/UIEB/s42/keypoints_ch60.json
$PY scripts/scorecard.py --exp-dir runs/crgnet_v16 --protocol baseline --nr-json runs/crgnet_v16/UIEB/s42/nr_exact_ema/nr_summary.json --kp-json runs/crgnet_v16/UIEB/s42/keypoints_ch60.json

echo "=== V16_FULL5_DONE ==="
