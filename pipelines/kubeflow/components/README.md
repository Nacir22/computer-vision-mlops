# Pipeline components

Components live inline in `../pipeline.py` (KFP v2 `@dsl.component` decorators)
rather than as separate YAML files — at this project's scale, one file keeps the
DAG readable and avoids drift between component specs and implementations.

Each component wraps a CLI script from `src/`, so the pipeline shares one code
path with manual runs:

| Component   | Wraps                                  | Gate behavior            |
|-------------|----------------------------------------|--------------------------|
| ingest      | `src/data/download_voc.py`             | fails on download error  |
| validate    | `src/data/validate_dataset.py`         | **fails on bad data**    |
| preprocess  | `src/data/dataset_stats.py` + `preprocessing.py` | —              |
| train       | `src/training/train_<task>.py`         | fails on divergence      |
| evaluate    | `src/evaluation/evaluate_<task>.py`    | —                        |
| export_onnx | `src/inference/export_onnx.py`         | **fails on parity mismatch** |
| benchmark   | `src/evaluation/benchmark.py`          | —                        |

To split into reusable YAML components later: `kfp.components.create_component_from_func`
or compile each `@dsl.component` individually.
