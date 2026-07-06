#!/usr/bin/env bash
# Tier-3 segmentation on VOC2012's mask subset (~3-4 h on 8-16 GB GPU).
set -euo pipefail
cd "$(dirname "$0")/.."

# VOC2012 download (~2 GB) + segmentation subset lists
python src/data/download_voc.py --config configs/data.yaml --year 2012 \
    --image-set train --segmentation

python src/training/train_segmentation.py --config configs/segmentation.yaml
python src/evaluation/evaluate_segmentation.py
python src/inference/export_onnx.py --task segmentation \
    --checkpoint models/checkpoints/segmentation_best.pt
python src/evaluation/benchmark.py --task segmentation --backend onnxruntime

echo "Tier 3 complete — restart the API to pick up models/onnx/segmentation.onnx"
