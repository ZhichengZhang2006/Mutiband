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

DATA_ROOT=/home/user/UnderWasterDataset
MAMBA_DIR=/home/user/DualDiffusion/metric_deps

echo "=== [0/7] Build 256x256 .npy cache from locked manifests ==="
$PY -u scripts/build_cache_from_manifests.py \
  --dataset-root "$DATA_ROOT" \
  --datasets UIEB UFO LSUI EUVP-s EUVP-d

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
  --dataset-root $DATA_ROOT \
  --mambacue-dir $MAMBA_DIR \
  --resume --eval-test"

echo "=== [1/7] Train & TEST CRGNet v16 on UIEB + exact NR (CH60, U45, EUVP) ==="
$PY -u -m src.train_crg --dataset UIEB $COMMON_ARGS --eval-nr --nr-datasets CH60 U45 EUVP --save-nr-preds
$PY -m src.eval_nr --checkpoint runs/crgnet_v16/UIEB/s42/best_ema.pt --dataset-root "$DATA_ROOT" --mambacue-dir "$MAMBA_DIR" --datasets CH60 U45 EUVP --out-dir runs/crgnet_v16/UIEB/s42/nr_exact_ema

echo "=== [2/7] Train & TEST CRGNet v16 on UFO ==="
$PY -u -m src.train_crg --dataset UFO $COMMON_ARGS

echo "=== [3/7] Train & TEST CRGNet v16 on LSUI ==="
$PY -u -m src.train_crg --dataset LSUI $COMMON_ARGS

echo "=== [4/7] Train & TEST CRGNet v16 on EUVP-s ==="
$PY -u -m src.train_crg --dataset EUVP-s $COMMON_ARGS

echo "=== [5/7] Train & TEST CRGNet v16 on EUVP-d ==="
$PY -u -m src.train_crg --dataset EUVP-d $COMMON_ARGS

echo "=== [6/7] Downstream CH60 SIFT keypoints + Cross-Dataset Zero-Shot + Paper Figures ==="
$PY scripts/eval_keypoints_ch60.py --checkpoint runs/crgnet_v16/UIEB/s42/best_ema.pt --dataset-dir "$DATA_ROOT/CH60/test" --out-json runs/crgnet_v16/UIEB/s42/keypoints_ch60.json --device cuda || true
$PY scripts/eval_cross_dataset.py --checkpoint runs/crgnet_v16/UIEB/s42/best_ema.pt --source-dataset UIEB --target-datasets LSUI UFO EUVP-s EUVP-d --split test --out-dir runs/crgnet_v16/cross_dataset || true
$PY scripts/generate_paper_figures.py --crgnet-ckpt runs/crgnet_v16/UIEB/s42/best_ema.pt --dataset-root "$DATA_ROOT" --out-dir runs/crgnet_v16/vis_paper || true

echo "=== [7/7] Official Scorecards (MambaCue + Baseline protocols) ==="
$PY scripts/scorecard.py --exp-dir runs/crgnet_v16 --protocol mambacue --nr-json runs/crgnet_v16/UIEB/s42/nr_exact_ema/nr_summary.json --kp-json runs/crgnet_v16/UIEB/s42/keypoints_ch60.json
$PY scripts/scorecard.py --exp-dir runs/crgnet_v16 --protocol baseline --nr-json runs/crgnet_v16/UIEB/s42/nr_exact_ema/nr_summary.json --kp-json runs/crgnet_v16/UIEB/s42/keypoints_ch60.json

echo "=== V16_GPU2_FULL5_DONE ==="
