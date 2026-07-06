#!/usr/bin/env bash
# End-to-end smoke test on a tiny VOC subset (~200 images, ~10 min on CPU).
# Run this FIRST on your machine before committing to full training runs.
set -euo pipefail
cd "$(dirname "$0")/.."

echo "=== 1/7 unit tests ==="
pytest tests/ -q

echo "=== 2/7 dataset (200-image subset) ==="
python src/data/download_voc.py --config configs/data.yaml --subset-size 200

echo "=== 3/7 validation ==="
python src/data/validate_dataset.py --config configs/data.yaml

echo "=== 4/7 stats + split ==="
python src/data/dataset_stats.py --config configs/data.yaml
python src/data/preprocessing.py --config configs/data.yaml

echo "=== 5/7 1-epoch training sanity run ==="
python src/training/train_classification.py --config configs/classification.yaml \
    --epochs 1 --max-batches 4

echo "=== 6/7 ONNX export + parity check ==="
python src/inference/export_onnx.py --task classification \
    --checkpoint models/checkpoints/classification_best.pt

echo "=== 7/7 benchmark + API check ==="
python src/evaluation/benchmark.py --task classification --backend both \
    --checkpoint models/checkpoints/classification_best.pt \
    --model models/onnx/classification.onnx
uvicorn src.api.main:app --port 8000 &
API_PID=$!
sleep 5
curl -sf http://localhost:8000/health && echo " <- API healthy"
kill $API_PID

echo
echo "Smoke test PASSED — safe to run full training:"
echo "  python src/data/download_voc.py --config configs/data.yaml   # full 5k subset"
echo "  python src/data/preprocessing.py --config configs/data.yaml"
echo "  python src/training/train_classification.py --config configs/classification.yaml"
