#!/usr/bin/env bash
# Initialize the repo with phase-wise commits (mirrors the development order).
# Run once from the repo root: bash scripts/init_git_history.sh
set -euo pipefail
cd "$(dirname "$0")/.."

if [ -d .git ]; then
    echo ".git already exists — aborting to avoid rewriting history."
    exit 1
fi

git init -b main
git add .gitignore .env.example requirements.txt requirements-serve.txt pyproject.toml \
    configs/ src/__init__.py src/utils/ .github/ 2>/dev/null || true
git commit -m "phase 1: project skeleton, configs, utils, environment setup"

git add data/ src/data/download_voc.py src/data/voc_parsing.py \
    src/data/validate_dataset.py src/data/dataset_stats.py notebooks/01_dataset_exploration.ipynb
git commit -m "phase 2: VOC download with subset capping, dataset validation, stats/EDA"

git add src/data/
git commit -m "phase 3: dataset classes, stratified split, bbox/mask-safe augmentations"

git add src/models/ src/training/losses.py src/training/metrics.py \
    src/training/optimizer.py src/training/scheduler.py src/training/common.py \
    src/training/train_classification.py src/training/__init__.py src/models/__init__.py
git commit -m "phase 4: classification model, training loop with MLflow, metrics"

git add src/inference/ src/evaluation/benchmark.py src/api/ Dockerfile docker-compose.yml \
    src/evaluation/__init__.py src/inference/__init__.py src/api/__init__.py
git commit -m "phase 5: ONNX export+parity, benchmark, FastAPI service, Docker (Tier 1 deployable)"

git add src/training/ src/evaluation/evaluate_classification.py src/evaluation/evaluate_detection.py
git commit -m "phase 6-7: Faster R-CNN training, mAP evaluation (Tier 2)"

git add src/evaluation/ notebooks/
git commit -m "phase 8-9: segmentation eval, error analysis, results notebooks (Tier 3)"

git add deployment/ pipelines/
git commit -m "phase 10: Kubernetes manifests (local cluster), Kubeflow pipeline (Tier 4)"

git add tests/ scripts/ models/
git commit -m "phase 11: pytest suite (torch-free + torch-gated), smoke/run scripts"

git add README.md
git add -A
git commit -m "phase 12: README with honest scope, results templates, interview section"

git log --oneline
echo
echo "Done. Add your remote and push:"
echo "  git remote add origin <url> && git push -u origin main"
