#!/bin/bash
set -euo pipefail
cd /zr/YCB/LEAP/decoder
PY=/opt/conda/envs/splitjepa/bin/python
mkdir -p full/cls full/conv

CUDA_VISIBLE_DEVICES=0 nohup "$PY" train_full.py \
  --variant cls --epochs 50 --batch-size 128 \
  --device cuda:0 --output-dir full/cls \
  > full/cls/train.log 2>&1 < /dev/null &
echo $! > full/cls/train.pid

CUDA_VISIBLE_DEVICES=1 nohup "$PY" train_full.py \
  --variant conv --epochs 10 --batch-size 128 \
  --device cuda:0 --output-dir full/conv \
  > full/conv/train.log 2>&1 < /dev/null &
echo $! > full/conv/train.pid

echo "started cls=$(cat full/cls/train.pid) conv=$(cat full/conv/train.pid)"
