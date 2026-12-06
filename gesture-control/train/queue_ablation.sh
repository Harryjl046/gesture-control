#!/bin/bash
# E1/E2 消融串行队列：s@640, m@640, n@320, n@480
cd ~/lab/final/train || exit 1
PY=~/miniconda3/envs/dl/bin/python
for spec in "s 640 32" "m 640 16" "n 320 32" "n 480 32"; do
    set -- $spec
    echo "=== START yolo11$1_$2 batch=$3 $(date) ==="
    $PY -u train.py --model "$1" --imgsz "$2" --batch "$3"
    echo "=== END yolo11$1_$2 $(date) ==="
done
echo "=== ABLATION QUEUE DONE ==="