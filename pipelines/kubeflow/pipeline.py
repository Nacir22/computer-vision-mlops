"""Kubeflow pipeline: ingest → validate → split → train → evaluate → export → benchmark.

HONEST SCOPE (also stated in the README): this pipeline is defined with the
KFP v2 SDK and is runnable in two ways:

  1. Local subprocess runner (no cluster needed) — what this project actually runs:
        python pipelines/kubeflow/pipeline.py --run-local
  2. Compiled to pipeline.yaml for a real Kubeflow install:
        python pipelines/kubeflow/pipeline.py --compile
     Then upload pipeline.yaml via the Kubeflow UI/SDK. On a real cluster you'd
     additionally: push the component base image to a registry, mount a PVC or
     object store for the dataset instead of downloading per-step, pin
     resource requests per component, and pass MLflow's tracking URI as a
     pipeline parameter pointing at a persistent server (not local files).

Components are thin wrappers that shell out to the project's CLI scripts, so
the pipeline and manual runs share one code path (no logic drift).
"""
from __future__ import annotations

import argparse

from kfp import dsl

BASE_IMAGE = "python:3.10-slim"
# On a real cluster, bake a project image instead (Dockerfile.train, pushed to
# a registry) so components don't pip-install at runtime.
PROJECT_PIP = ["torch", "torchvision", "albumentations", "mlflow", "onnx",
               "onnxruntime", "opencv-python-headless", "scikit-learn",
               "torchmetrics", "pyyaml", "matplotlib", "pandas"]


@dsl.component(base_image=BASE_IMAGE)
def ingest(subset_size: int, repo_dir: str) -> str:
    """Download VOC + freeze the subset ID list."""
    import subprocess

    subprocess.run(
        ["python", "src/data/download_voc.py", "--config", "configs/data.yaml",
         "--subset-size", str(subset_size)],
        cwd=repo_dir, check=True)
    return "ingested"


@dsl.component(base_image=BASE_IMAGE)
def validate(upstream: str, repo_dir: str) -> str:
    """Gate: fails the pipeline on corrupt images/annotations."""
    import subprocess

    subprocess.run(
        ["python", "src/data/validate_dataset.py", "--config", "configs/data.yaml"],
        cwd=repo_dir, check=True)
    return "validated"


@dsl.component(base_image=BASE_IMAGE)
def preprocess(upstream: str, repo_dir: str) -> str:
    """Stats (pos_weight) + persisted train/val split."""
    import subprocess

    subprocess.run(["python", "src/data/dataset_stats.py", "--config", "configs/data.yaml"],
                   cwd=repo_dir, check=True)
    subprocess.run(["python", "src/data/preprocessing.py", "--config", "configs/data.yaml"],
                   cwd=repo_dir, check=True)
    return "preprocessed"


@dsl.component(base_image=BASE_IMAGE)
def train(upstream: str, repo_dir: str, task: str, epochs: int) -> str:
    """Train with MLflow logging (tracking URI from configs/mlflow.yaml)."""
    import subprocess

    subprocess.run(
        ["python", f"src/training/train_{task}.py", "--config", f"configs/{task}.yaml",
         "--epochs", str(epochs)],
        cwd=repo_dir, check=True)
    return f"models/checkpoints/{task}_best.pt"


@dsl.component(base_image=BASE_IMAGE)
def evaluate(checkpoint: str, repo_dir: str, task: str) -> str:
    import subprocess

    subprocess.run(
        ["python", f"src/evaluation/evaluate_{task}.py", "--checkpoint", checkpoint,
         "--config", f"configs/{task}.yaml"],
        cwd=repo_dir, check=True)
    return f"data/processed/eval_{task}.json"


@dsl.component(base_image=BASE_IMAGE)
def export_onnx(checkpoint: str, repo_dir: str, task: str) -> str:
    import subprocess

    subprocess.run(
        ["python", "src/inference/export_onnx.py", "--task", task,
         "--checkpoint", checkpoint],
        cwd=repo_dir, check=True)
    return f"models/onnx/{task}.onnx"


@dsl.component(base_image=BASE_IMAGE)
def benchmark(onnx_model: str, repo_dir: str, task: str) -> str:
    import subprocess

    subprocess.run(
        ["python", "src/evaluation/benchmark.py", "--task", task,
         "--model", onnx_model, "--backend", "onnxruntime"],
        cwd=repo_dir, check=True)
    return "data/processed/benchmark_results.json"


@dsl.pipeline(name="cv-mlops-pascal-voc",
              description="VOC classification end-to-end: data → train → eval → ONNX → benchmark")
def cv_pipeline(repo_dir: str = ".", task: str = "classification",
                subset_size: int = 5011, epochs: int = 15):
    ingested = ingest(subset_size=subset_size, repo_dir=repo_dir)
    validated = validate(upstream=ingested.output, repo_dir=repo_dir)
    preprocessed = preprocess(upstream=validated.output, repo_dir=repo_dir)
    trained = train(upstream=preprocessed.output, repo_dir=repo_dir, task=task, epochs=epochs)
    evaluate(checkpoint=trained.output, repo_dir=repo_dir, task=task)
    exported = export_onnx(checkpoint=trained.output, repo_dir=repo_dir, task=task)
    benchmark(onnx_model=exported.output, repo_dir=repo_dir, task=task)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--compile", action="store_true",
                        help="Compile to pipelines/kubeflow/pipeline.yaml")
    parser.add_argument("--run-local", action="store_true",
                        help="Execute with the local subprocess runner (no cluster)")
    parser.add_argument("--task", default="classification")
    parser.add_argument("--epochs", type=int, default=15)
    parser.add_argument("--subset-size", type=int, default=5011)
    args = parser.parse_args()

    if args.compile:
        from kfp import compiler

        compiler.Compiler().compile(cv_pipeline, "pipelines/kubeflow/pipeline.yaml")
        print("Compiled → pipelines/kubeflow/pipeline.yaml (upload to a Kubeflow install)")
    elif args.run_local:
        import os

        from kfp import local

        local.init(runner=local.SubprocessRunner(use_venv=False))
        cv_pipeline(repo_dir=os.getcwd(), task=args.task,
                    subset_size=args.subset_size, epochs=args.epochs)
    else:
        print(__doc__)
        print("Use --compile or --run-local.")


if __name__ == "__main__":
    main()
