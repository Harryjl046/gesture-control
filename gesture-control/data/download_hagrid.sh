#!/usr/bin/env bash
# Download the HaGRIDv2 512px YOLO-format subset (10.6GB) + val.zip via hf-mirror.
# Resumable: rerun to continue a partial download.
# Usage: bash download_hagrid.sh [dest_dir]   (default ~/lab/final/datasets/hagrid)
BASE="https://hf-mirror.com/datasets/testdummyvt/hagRIDv2_512px_10GB/resolve/main"
DEST="${1:-$HOME/lab/final/datasets/hagrid}"
mkdir -p "$DEST" && cd "$DEST"
for f in val.zip yolo_format.zip; do
  echo "[$(date +%T)] start $f"
  curl -L -C - --retry 10 --retry-delay 5 --progress-bar -o "$f" "$BASE/$f"
  echo "[$(date +%T)] exit=$? size=$(stat -c %s "$f") $f"
done
echo "[$(date +%T)] ALL DONE"
