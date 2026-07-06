"""Dataset pipeline tests: parsing, validation, stats, split (torch-free)."""
from __future__ import annotations

import json

from src.data.voc_parsing import CLASS_TO_IDX, parse_annotation, voc_paths


def test_parse_annotation(mini_voc):
    paths = voc_paths(mini_voc, "2007")
    ann = parse_annotation(paths["annotations"] / "000000.xml")
    assert ann.width == 200 and ann.height == 150
    assert len(ann.objects) == 1
    assert ann.objects[0].name == "dog"
    x1, y1, x2, y2 = ann.objects[0].bbox
    assert x1 < x2 and y1 < y2
    assert ann.labels == [CLASS_TO_IDX["dog"]]


def test_validation_passes_on_clean_data(mini_voc, mini_split, tmp_path):
    import yaml

    from src.data.validate_dataset import validate

    cfg = {
        "dataset": {"name": "pascal_voc", "root": str(mini_voc), "year": "2007",
                    "image_set": "trainval", "subset_size": None, "download": False},
        "split": {"val_fraction": 0.25, "seed": 42, "output_dir": str(mini_split)},
        "validation": {"min_image_size": 32, "max_aspect_ratio": 6.0, "min_bbox_size": 2},
    }
    cfg_path = tmp_path / "data.yaml"
    cfg_path.write_text(yaml.safe_dump(cfg))

    report = validate(str(cfg_path), check_masks=True,
                      split_json=str(mini_split / "voc2007_trainval_subset.json"))
    assert report["errors"] == []
    assert report["checked_images"] == 8
    assert report["checked_boxes"] > 0
    assert report["checked_masks"] == 8


def test_validation_catches_corrupt_annotation(mini_voc, mini_split, tmp_path):
    import shutil

    import yaml

    from src.data.validate_dataset import validate

    # copy the dataset and break one XML
    broken_root = tmp_path / "broken_voc"
    shutil.copytree(mini_voc, broken_root)
    xml = broken_root / "VOCdevkit" / "VOC2007" / "Annotations" / "000001.xml"
    xml.write_text(xml.read_text().replace("<xmax>60</xmax>", "<xmax>5</xmax>"))

    cfg = {
        "dataset": {"root": str(broken_root), "year": "2007", "image_set": "trainval",
                    "subset_size": None, "download": False},
        "split": {"val_fraction": 0.25, "seed": 42, "output_dir": str(mini_split)},
        "validation": {"min_image_size": 32, "max_aspect_ratio": 6.0, "min_bbox_size": 2},
    }
    cfg_path = tmp_path / "data.yaml"
    cfg_path.write_text(yaml.safe_dump(cfg))
    report = validate(str(cfg_path),
                      split_json=str(mini_split / "voc2007_trainval_subset.json"))
    assert any("000001" in e for e in report["errors"])


def test_stratified_split_reproducible(mini_voc):
    from src.data.preprocessing import stratified_multilabel_split
    from src.data.voc_parsing import voc_paths

    paths = voc_paths(mini_voc, "2007")
    ids = [f"00000{i}" for i in range(8)]
    labels = {i: parse_annotation(paths["annotations"] / f"{i}.xml").labels for i in ids}

    t1, v1 = stratified_multilabel_split(ids, labels, 0.25, seed=42)
    t2, v2 = stratified_multilabel_split(ids, labels, 0.25, seed=42)
    assert sorted(t1) == sorted(t2) and sorted(v1) == sorted(v2)  # deterministic
    assert set(t1).isdisjoint(v1)
    assert len(t1) + len(v1) == 8


def test_dataset_stats(mini_voc, mini_split, tmp_path):
    import yaml

    from src.data.dataset_stats import compute_stats

    cfg = {
        "dataset": {"root": str(mini_voc), "year": "2007", "image_set": "trainval",
                    "subset_size": None, "download": False},
        "split": {"val_fraction": 0.25, "seed": 42, "output_dir": str(mini_split)},
        "validation": {"min_image_size": 32, "max_aspect_ratio": 6.0, "min_bbox_size": 2},
    }
    cfg_path = tmp_path / "data.yaml"
    cfg_path.write_text(yaml.safe_dump(cfg))

    stats = compute_stats(str(cfg_path),
                          split_json=str(mini_split / "voc2007_trainval_subset.json"))
    assert stats["num_images"] == 8
    assert stats["num_objects"] > 0
    assert set(stats["pos_weight"].keys()) == set(CLASS_TO_IDX.keys())
    assert all(1.0 <= w <= 20.0 for w in stats["pos_weight"].values())
