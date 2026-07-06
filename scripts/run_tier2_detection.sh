#!/usr/bin/env bash
# Tier-2 detection: the most expensive run in the project (~4-6 h on 8-16 GB GPU).
# Requires Tier 1's dataset + split to exist.
set -euo pipefail
cd "$(dirname "$0")/.."

python src/training/train_detection.py --config configs/detection.yaml
python src/evaluation/evaluate_detection.py
python src/inference/export_onnx.py --task detection \
    --checkpoint models/checkpoints/detection_best.pt
python src/evaluation/benchmark.py --task detection --backend onnxruntime

echo "Tier 2 complete — restart the API to pick up models/onnx/detection.onnx"
