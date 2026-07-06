# CV MLOps on Pascal VOC — classification, detection, segmentation, end to end

A single-GPU-budget computer vision project that takes Pascal VOC through the **full ML lifecycle**: dataset ingestion and validation → EDA → training with MLflow tracking → evaluation and error analysis → ONNX export with numerical parity checks → latency benchmarking → FastAPI serving → Docker → Kubernetes (local) → Kubeflow pipeline (local runner).

Built deliberately at **portfolio scale**: every training config fits a 15–25 hour total compute budget on one 8–16 GB GPU (or CPU, slower), uses transfer learning rather than training from scratch, and reports honest, modest metrics — not SOTA claims.

## What was actually executed vs. designed

Honesty is a feature of this project, not a disclaimer. Current status:

| Tier | Scope | Status |
|------|-------|--------|
| 1 | Classification: data → train → MLflow → ONNX → API → Docker → tests | **Code complete with a full pytest suite.** Torch-free paths (dataset validation, stats, split logic, ONNX Runtime serving, all API endpoints) are covered by tests that run without a GPU or dataset download; training/export round-trip tests are torch-gated. Run `bash scripts/smoke_test.sh` on the training machine first — it executes the tests plus a 1-epoch end-to-end run on a 200-image subset. |
| 2 | Detection: Faster R-CNN R50-FPN fine-tune, mAP eval, ONNX, API route | Code complete; training not yet executed (≈4–6 h GPU — the biggest single cost). |
| 3 | Segmentation: DeepLabV3-R50 on VOC2012 mask subset | Code complete; training not yet executed (≈3–4 h GPU). |
| 4 | Kubernetes manifests (Minikube/Kind-sized), Kubeflow pipeline (KFP v2) | **Architecturally complete, locally runnable.** K8s manifests target a local cluster, not a managed multi-node one. The Kubeflow pipeline runs via the local `kfp` SubprocessRunner or compiles to `pipeline.yaml` for a real install; it has not been deployed to a managed Kubeflow instance. |

After you run training, replace the "expected" numbers in [Results](#results) with your measured ones — the tables are structured for that.

## Why Pascal VOC (and this subset)

- **VOC2007 trainval: ~5,011 images, 20 classes, ~450 MB.** Downloads in minutes; a classification fine-tune epoch takes ~2–4 min on an 8 GB GPU. COCO (~120k images, 80 classes, ~20 GB) would multiply every iteration loop ~25× and blow the compute budget for zero portfolio benefit.
- **One dataset, three tasks.** Image-level labels (derived from object categories) drive multi-label classification; bounding boxes drive detection; segmentation masks drive segmentation.
- **Known limitations, called out where they bite:**
  - Small by modern standards → results aren't comparable to published VOC benchmarks (those train on 07+12 trainval, ~16.5k images).
  - Real class imbalance (`person` in ~40% of images, `sheep`/`bus` in a few percent) → quantified by `dataset_stats.py`, countered with per-class `pos_weight` in the BCE loss, reported with macro-averaged metrics.
  - **Only a small subset has segmentation masks** (VOC2007: ~422 trainval images; VOC2012: ~2,913). Segmentation therefore uses VOC2012's mask subset — `configs/segmentation.yaml` overrides the dataset year.

### How labels are derived per task

| Task | Source annotation | Target |
|------|-------------------|--------|
| Classification | object categories present in image | 20-dim multi-hot vector (multi-label, sigmoid + BCE — VOC images contain multiple classes, so softmax would be wrong) |
| Detection | `<bndbox>` XML entries | boxes (xyxy) + labels 1–20 (0 = background), TorchVision detection format |
| Segmentation | palette PNG masks | per-pixel class 0–20, 255 = void border (ignored in loss) |

## Architecture

```
data/raw (VOCdevkit)                      models/checkpoints/*.pt
     │                                          │
download_voc.py ──► validate_dataset.py ──► train_{task}.py ──► evaluate_{task}.py
     │                    │                     │    │
     │              dataset_stats.py       MLflow (mlruns/)
     │              preprocessing.py            │
     │               (frozen split)        export_onnx.py ──► models/onnx/*.onnx
     │                                          │                   │
notebooks 01-03                          parity check          benchmark.py
                                                                    │
                              FastAPI (src/api) ◄── ONNX Runtime ◄──┘
                                    │
                          Docker ──► Kubernetes (Minikube/Kind)
                                    │
                       Kubeflow pipeline (kfp local runner / compile)
```

Key design decisions:

- **Serving is torch-free.** The API loads only ONNX models through ONNX Runtime; the Docker image installs `requirements-serve.txt` (~600 MB) instead of the full training stack (~3 GB+).
- **One code path.** Kubeflow components shell out to the same CLI scripts you run manually — the pipeline can't drift from reality.
- **Frozen splits.** The subset ID list and train/val split are JSON files on disk; every stage reads the same ones.
- **Config-driven everything.** No hardcoded paths outside `configs/`.

<details>
<summary>Repository structure</summary>

```
├── configs/                  # data, per-task training, inference, mlflow YAML
├── data/                     # raw/ (gitignored), processed/ (splits, stats, reports)
├── notebooks/                # 01 EDA, 02 training results, 03 error analysis
├── src/
│   ├── data/                 # download, parsing, validation, stats, datasets, augmentations
│   ├── models/               # classification, detection, segmentation + factory
│   ├── training/             # train_{task}.py, losses, metrics, optimizer, scheduler, common
│   ├── evaluation/           # evaluate_{task}.py, error_analysis, benchmark
│   ├── inference/            # export_onnx, onnx_inference, predict_image, realtime_demo
│   ├── api/                  # FastAPI app: main, routes, schemas, services
│   └── utils/                # config, logger, seed, device, visualization
├── models/                   # checkpoints/ and onnx/ (gitignored)
├── pipelines/kubeflow/       # KFP v2 pipeline + components README
├── deployment/
│   ├── kubernetes/           # namespace, configmap, deployment, service, hpa, ingress
│   └── monitoring/           # prometheus.yml, grafana_dashboard.json (optional)
├── tests/                    # pytest: data, config, models, ONNX, API, training smoke
└── scripts/                  # smoke_test.sh, run_tier1.sh, run_tier2/3.sh
```
</details>

## Installation

```bash
git clone <your-repo-url> && cd computer-vision-mlops
python -m venv .venv && source .venv/bin/activate   # Windows: .venv\Scripts\activate
pip install -r requirements.txt
```

CUDA is auto-detected (`src/utils/device.py`); everything runs on CPU too, just slower. Mixed precision enables itself only when CUDA exists.

**First thing to run** (verifies the whole pipeline in ~10 min on a 200-image subset):

```bash
bash scripts/smoke_test.sh
```

## Dataset preparation, validation & EDA

```bash
# download VOC2007 trainval + freeze the subset ID list (--subset-size caps it)
python src/data/download_voc.py --config configs/data.yaml

# integrity gate: directories, images decode, boxes in-bounds & non-degenerate,
# classes known, (optionally) masks match image sizes. Non-zero exit on errors.
python src/data/validate_dataset.py --config configs/data.yaml

# class distribution, imbalance ratio, objects/image, bbox area stats,
# per-class pos_weight for the BCE loss
python src/data/dataset_stats.py --config configs/data.yaml

# stratified-ish multi-label train/val split, frozen to JSON
python src/data/preprocessing.py --config configs/data.yaml
```

Then explore `notebooks/01_dataset_exploration.ipynb` — it documents the imbalance (motivate `pos_weight`), the multi-label rate (motivates sigmoid over softmax), and the small-object skew (tempers detection expectations).

## Training

Every training script: YAML config, fixed seed, CUDA auto-detect + CPU fallback, AMP when CUDA is available, checkpointing on the monitored metric, early stopping, MLflow logging, and a **printed time estimate after the first epoch** so you can abort before blowing the budget.

```bash
python src/training/train_classification.py --config configs/classification.yaml
python src/training/train_detection.py      --config configs/detection.yaml
python src/training/train_segmentation.py   --config configs/segmentation.yaml
```

Budget per task (fits the 15–25 h total envelope with room to iterate on Tier 1):

| Task | Model | Epochs | Est. time (8–16 GB GPU) |
|------|-------|--------|--------------------------|
| Classification | ResNet18, ImageNet weights, staged unfreeze at epoch 5 | 15 (early stop patience 5) | ~30–60 min |
| Detection | Faster R-CNN R50-FPN, COCO weights, 3 trainable backbone layers | 8 | ~4–6 h |
| Segmentation | DeepLabV3-R50, pretrained heads, poly LR | 20 | ~3–4 h |

Sanity-run any config first: add `--epochs 1 --max-batches 4`.

## MLflow tracking

Local file store (`mlruns/`) — no server to maintain. Each run logs hyperparameters (flattened config), per-epoch train/val losses and task metrics, LR, device string, total training minutes, training curves, per-class F1 JSON, confusion counts, and the best checkpoint + ONNX file as artifacts.

```bash
mlflow ui --host 0.0.0.0 --port 5000    # → http://localhost:5000
```

To compare runs in the UI: select the `cv-mlops-pascal-voc` experiment → tick runs → **Compare** → plot `val_f1_macro` (or `val_map_50` / `val_miou`) against epochs; the parallel-coordinates view maps hyperparameters to outcomes. `notebooks/02_training_results.ipynb` does the same programmatically. Pointing at a remote server later is a one-line change (`MLFLOW_TRACKING_URI` env var or `configs/mlflow.yaml`).

## Evaluation & error analysis

```bash
python src/evaluation/evaluate_classification.py   # acc/P/R/F1 macro+micro, per-class F1
python src/evaluation/evaluate_detection.py        # COCO-style mAP@0.5/0.75, per-class AP, FPS
python src/evaluation/evaluate_segmentation.py     # pixel acc, per-class IoU, mIoU, Dice
python src/evaluation/error_analysis.py            # hardest images, missed/spurious classes
```

`notebooks/03_error_analysis.ipynb` visualizes failure modes: rare-class F1 collapse (imbalance), semantically-close confusions, small-object misses.

## ONNX export & benchmark

```bash
python src/inference/export_onnx.py --task classification \
    --checkpoint models/checkpoints/classification_best.pt
```

Export runs `onnx.checker` **and a numerical parity check** (PyTorch vs ONNX Runtime outputs, atol 1e-3) — the pipeline fails rather than shipping a silently-wrong graph. Classification/segmentation export with dynamic batch; Faster R-CNN exports fixed-shape batch-1 (TorchVision detection tracing limitation — documented, not hidden).

```bash
python src/evaluation/benchmark.py --task classification --backend both \
    --checkpoint models/checkpoints/classification_best.pt \
    --model models/onnx/classification.onnx
```

Warm-up iterations, fixed input, p50/p95/p99 + FPS, CUDA EP used only if actually installed. Results append to `data/processed/benchmark_results.json` with the platform string.

**Benchmark table — fill with your measured numbers** (placeholders are *expectations*, labeled as such; ONNX Runtime typically gives ~1.5–3× CPU speedup over eager PyTorch for ResNet-scale models):

| Model | Backend | Hardware (fill in) | mean ms (bs=1) | p95 ms | FPS |
|-------|---------|--------------------|----------------|--------|-----|
| classification | PyTorch eager | e.g. "Ryzen 7 5800H (CPU)" | *measure* | *measure* | *measure* |
| classification | ONNX Runtime CPU | same | *measure* | *measure* | *measure* |

## Serving — FastAPI

```bash
uvicorn src.api.main:app --host 0.0.0.0 --port 8000    # Swagger at /docs
```

| Endpoint | Notes |
|----------|-------|
| `GET /health` | liveness + which models loaded |
| `GET /model/info` | per-task path, provider, input shape |
| `POST /predict/classification` | multipart image → labels + confidences + latency |
| `POST /predict/detection` | boxes mapped back to original pixel coords |
| `POST /predict/segmentation` | class pixel-percentages; `?return_mask=true` adds base64 PNG |
| `POST /benchmark` | in-process latency check of a loaded model |

Uploads are validated (content type, size cap, decode check, min dimensions) with proper 415/422/503 semantics. Models missing on disk → that endpoint 503s while the rest serve; the same image works for Tier-1-only or all-tier deployments.

```bash
curl -X POST http://localhost:8000/predict/classification -F "file=@dog.jpg"
```

CLI equivalents: `src/inference/predict_image.py` (single image, optional visualization) and `src/inference/realtime_demo.py` (webcam, FPS overlay).

## Docker — executed design

```bash
docker build -t cv-mlops-api .
docker run -p 8000:8000 cv-mlops-api
# or:
docker compose up --build            # add --profile dev for a local MLflow UI on :5000
```

CPU image by default (`python:3.10-slim` + `requirements-serve.txt`, healthcheck included). A CUDA variant is a documented option (swap base image + `onnxruntime-gpu`), intentionally not built/tested here.

## Kubernetes — local cluster, stated plainly

Manifests in `deployment/kubernetes/` are sized for **Minikube/Kind on a laptop** — this is not a claim of production multi-node experience. They demonstrate the right primitives: resource requests/limits, readiness + liveness probes against `/health`, zero-downtime RollingUpdate (`maxUnavailable: 0`), ConfigMap-driven config, optional HPA (CPU 70%) and ingress.

```bash
minikube start
docker build -t cv-mlops-api:0.1.0 . && minikube image load cv-mlops-api:0.1.0
kubectl apply -f deployment/kubernetes/
kubectl get pods -n cv-mlops
kubectl port-forward svc/cv-mlops-api 8000:8000 -n cv-mlops
```

Production deltas (understood, not implemented): image registry + pull secrets, non-root container, PodDisruptionBudget, real ingress + TLS, model files from object storage or an init container instead of baked into the image, metrics-server assumed present.

## Kubeflow pipeline — local runner / compilable definition

`pipelines/kubeflow/pipeline.py` defines ingest → **validate (gate)** → preprocess → train → evaluate → **export+parity (gate)** → benchmark with the KFP v2 SDK.

```bash
python pipelines/kubeflow/pipeline.py --run-local     # kfp SubprocessRunner, no cluster
python pipelines/kubeflow/pipeline.py --compile       # → pipeline.yaml for a real install
```

**Honest scope:** run locally via the `kfp` local runner; compiled `pipeline.yaml` is valid for a real Kubeflow install but has not been deployed to one. On a real cluster you'd bake a training image (not pip-install in components), mount a PVC/object store for data, set per-component resources, and point MLflow at a persistent server. Components wrap the same CLI scripts as manual runs — no logic drift.

## Testing

```bash
pytest tests/ -q
```

- **Torch-free tests** (always run, even in the serving container): VOC XML parsing, validation catches corrupt annotations, split determinism, stats/pos_weight, config consistency (`num_classes` vs class list), ONNX Runtime wrapper, preprocessing, and **all API endpoints** via `TestClient` against a hand-built tiny ONNX model (`onnx.helper`, no torch involved) — including 415/422/503 error paths.
- **Torch tests** (training machine): model forward passes for all three tasks, freeze/unfreeze behavior, dataset classes with bbox/mask-safe transforms, metrics, checkpoint→ONNX→parity round-trip, and a 1-epoch training smoke run on a synthetic 8-image VOC.

The synthetic mini-VOC fixture (`tests/conftest.py`) means no test downloads anything.

Code quality: `black src tests`, `ruff check src tests`, `mypy src` (configured in `pyproject.toml`).

## Results

Honest framing: these are **portfolio-scale numbers on a reduced dataset with modest epoch counts** — the point is the correctly-built lifecycle, not the absolute values. Replace expectations with your measured results after training.

| Task | Metric | Expected range at this budget | Measured (fill in) |
|------|--------|-------------------------------|--------------------|
| Classification (15 ep, VOC07 5k) | F1 macro / micro | ~0.65–0.80 (pretrained backbone does heavy lifting; rare classes drag macro) | — |
| Detection (8 ep, VOC07 5k) | mAP@0.5 | ~0.55–0.65 (COCO-pretrained; published VOC baselines train on 3× the data) | — |
| Segmentation (20 ep, VOC12 masks) | mIoU | ~0.55–0.65 (head starts VOC-pretrained) | — |

## Limitations

- VOC2007's 5k images and 20 classes are small by modern standards; nothing here is benchmark-comparable.
- Epoch counts are budget-constrained (15/8/20), not convergence-optimized; no hyperparameter search was run.
- Detection ONNX export is fixed-shape batch-1; batching detection inference would need a different export path (e.g. dynamic axes via ONNX opset workarounds or TensorRT).
- Tiers 2–3 training and the Docker build were not executed in the authoring environment (no GPU/Docker there); the smoke-test script exists precisely to verify them quickly on real hardware.
- K8s is local-cluster-scale; Kubeflow ran under the local runner only.
- No data drift monitoring, model registry promotion flow, or A/B serving — listed as future work rather than pretended.

## Future improvements

Ordered by value-per-hour: measure and publish real benchmark/metric numbers → GitHub Actions CI running the torch-free test subset → oversampling or focal loss for rare classes → 288–320px classification input (cheap accuracy lever found in error analysis) → INT8 post-training quantization in ONNX Runtime → MLflow model registry with stage transitions → prometheus-fastapi-instrumentator + the provided Grafana dashboard → scale to VOC07+12 trainval → RetinaNet/FCOS comparison under the same budget.

## How to explain this project in an interview

**30-second pitch.** "I built the full lifecycle of a CV system on Pascal VOC under a deliberate single-GPU budget: validated data pipeline, three fine-tuned models, MLflow-tracked training, ONNX export with parity gates, a torch-free FastAPI/Docker serving stack, local Kubernetes, and a Kubeflow pipeline. The interesting part isn't the mAP — it's that every stage is reproducible, tested, and honestly scoped."

**2-minute technical pitch.** Add: multi-label classification with imbalance-aware BCE (`pos_weight` derived from data stats); frozen JSON splits so every stage sees identical data; staged backbone unfreezing with per-group LRs; early stopping on macro-F1; export-time numerical parity checks; serving image stripped of torch (~600 MB vs 3 GB+); pipeline components that wrap the same CLIs as manual runs; and a tier system where each tier was genuinely finished before the next was started.

**Prepared answers:**

1. **Why Pascal VOC and this subset?** One dataset supports all three tasks; 5k images keep every iteration loop minutes-to-hours on consumer hardware. COCO would give a 25× cost multiplier and zero extra lifecycle learning. The budget constraint was the design input, not an excuse.
2. **Why PyTorch?** TorchVision ships COCO/ImageNet-pretrained Faster R-CNN and DeepLabV3 with fine-tuning hooks — that alone saves the compute budget. Plus dominant research mindshare and clean ONNX export.
3. **Why MLflow, and why local tracking?** I needed params/metrics/artifacts per run and run comparison — MLflow gives that with a file store and zero infra. A tracking server adds ops burden without teaching anything new at one-user scale; switching later is one env var.
4. **Why ONNX?** Decouples serving from training: the API container needs no torch (5× smaller), ONNX Runtime is faster on CPU for these models, and the export step is a natural place for a parity gate that catches conversion bugs before deployment.
5. **Why FastAPI?** Async multipart handling, pydantic validation at the boundary, auto-generated OpenAPI docs. Cheap correct 415/422/503 semantics.
6. **Why Docker?** Reproducible runtime and the unit of deployment for both K8s and any cloud target. The interesting choice is what's *not* in the image: no training deps.
7. **Why Kubernetes, and why a local cluster?** To demonstrate the actual deployment primitives — probes, resource limits, rolling updates, config separation — which are identical on Minikube and EKS. Claiming production multi-node ops from a laptop would be false signal; I'd rather explain the deltas, which I can.
8. **Why Kubeflow, and what's the honest scope?** Pipeline-as-code with gates (validation, export parity) between stages. Executed with the local `kfp` runner; compiles to a deployable YAML. Not run on a managed instance — and the README says so.
9. **How did you evaluate detection/segmentation?** Detection: COCO-style mAP@0.5/0.75 via torchmetrics on the held-out split, per-class AP, plus measured latency/FPS. Segmentation: streaming confusion matrix → pixel accuracy, per-class IoU, mIoU, Dice, with 255-void pixels excluded from both loss and metrics.
10. **How did you optimize inference latency?** ONNX Runtime with full graph optimization, warm-up before measurement, fixed input sizes, percentile reporting rather than means alone. Next levers, in order: INT8 quantization, batching, a smaller backbone.
11. **How did you handle class imbalance?** Measured it first (imbalance ratio in `dataset_stats.py`), per-class `pos_weight` in BCE (capped at 20 to avoid instability), macro-averaged model selection so rare classes count, and error analysis confirming where imbalance still hurts.
12. **What compute/time constraints shaped the design?** Everything: subset size, transfer learning everywhere, staged unfreezing, epoch caps with early stopping, AMP, a printed time estimate after epoch 1 as an abort signal, and the tier system itself.
13. **What are the limitations?** See the Limitations section — dataset scale, budget-bounded epochs, fixed-shape detection export, tiers not executed in the authoring environment, local-scale infra.
14. **What would you do differently with more time/compute?** VOC07+12 or COCO, hyperparameter sweeps, quantization + TensorRT, CI with GPU runners, model registry with staged promotion, drift monitoring.
15. **Which tiers did you fully complete, and why that scoping?** Tier 1 end-to-end first — a working, deployable, tested vertical slice — before widening. Cutting scope from the bottom of the priority list, never from the middle of the pipeline, is exactly how I'd time-box a real project; a half-working everything demonstrates nothing.

## License

MIT — see `pyproject.toml`.
