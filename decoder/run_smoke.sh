#!/bin/bash
set -euo pipefail
cd /zr/YCB/LEAP/decoder
PY=/opt/conda/envs/splitjepa/bin/python
mkdir -p smoke/cls smoke/conv

CUDA_VISIBLE_DEVICES=0 "$PY" train_smoke.py \
  --variant cls --epochs 100 --batch-size 32 \
  --device cuda:0 --output-dir smoke/cls \
  > smoke/cls/train.log 2>&1 &
P1=$!

CUDA_VISIBLE_DEVICES=1 "$PY" train_smoke.py \
  --variant conv --epochs 100 --batch-size 32 \
  --device cuda:0 --output-dir smoke/conv \
  > smoke/conv/train.log 2>&1 &
P2=$!

set +e
wait "$P1"; S1=$?
wait "$P2"; S2=$?
set -e
echo "cls exit=$S1 conv exit=$S2"
tail -20 smoke/cls/train.log
echo "====="
tail -20 smoke/conv/train.log
