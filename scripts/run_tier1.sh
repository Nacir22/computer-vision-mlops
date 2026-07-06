#!/usr/bin/env bash
# Full Tier-1 pipeline: data → validate → EDA stats → split → train → export →
# benchmark → serve. ~45-75 min with an 8-16 GB GPU; several hours CPU-only.
set -euo pipefail
cd "$(dirname "$0")/.."

python src/data/download_voc.py --config configs/data.yaml
python src/data/validate_dataset.py --config configs/data.yaml
python src/data/dataset_stats.py --config configs/data.yaml
python src/data/preprocessing.py --config configs/data.yaml
python src/training/train_classification.py --config configs/classification.yaml
python src/evaluation/evaluate_classification.py
python src/inference/export_onnx.py --task classification \
    --checkpoint models/checkpoints/classification_best.pt
python src/evaluation/benchmark.py --task classification --backend both \
    --checkpoint models/checkpoints/classification_best.pt \
    --model models/onnx/classification.onnx
python src/evaluation/error_analysis.py

echo "Tier 1 complete. Serve with:"
echo "  uvicorn src.api.main:app --host 0.0.0.0 --port 8000"
echo "Inspect runs with:"
echo "  mlflow ui --host 0.0.0.0 --port 5000"
