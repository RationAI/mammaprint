import csv

import numpy as np
import pyarrow as pa
import pyarrow.parquet as pq
import pytest
import torch

from scripts.ml import benchmark_l2_cached_means as benchmark
from scripts.ml.render_e517_cached_mean_job import render


def test_exact_paired_mean_and_training_parity(tmp_path):
    torch.set_num_threads(2)
    slides = {"train": [f"train-{i}" for i in range(8)], "val": ["val-0", "val-1"]}
    labels = {slide: 0.1 * i for i, slide in enumerate(slides["train"] + slides["val"])}
    rng = np.random.default_rng(42)
    paths = {}
    for split, names in slides.items():
        for slide in names:
            for view in ("clean", "augmented") if split == "train" else ("clean",):
                path = tmp_path / f"{slide}-{view}.parquet"
                paths[slide, view] = path
                vectors = pa.FixedSizeListArray.from_arrays(
                    pa.array(rng.normal(size=7 * 2560).astype(np.float32)), 2560
                )
                pq.write_table(
                    pa.table({"x": range(7), "y": range(7), "embedding": vectors}), path
                )
    benchmark.verify_view_coordinates(slides, paths)

    def raw(key):
        return benchmark.read_bag_mean(paths[key])

    cache = {key: raw(key) for key in paths}
    report = benchmark.compare(slides, labels, raw, cache)
    assert set(report) == {"clean", "clean_or_augmented"}
    for arm, trials in report.items():
        assert [trial["timing_order"][0] for trial in trials] == [
            "full_bag",
            "cached_mean",
        ]
        assert all(trial["max_prediction_abs_delta"] == 0 for trial in trials)
        assert all(trial["max_loss_abs_delta"] == 0 for trial in trials)
        assert all(trial["full_bag"]["data_seconds"] > 0 for trial in trials)
        assert (sum(trial["augmented_steps"] for trial in trials) > 0) == (
            arm == "clean_or_augmented"
        )
    cache[slides["val"][0], "clean"] += 1
    with pytest.raises(ValueError, match="numerical parity"):
        benchmark.compare(slides, labels, raw, cache)


def test_frozen_selection_is_reproducible_and_never_uses_test_labels(tmp_path):
    roster = tmp_path / "roster.csv"
    mapping = tmp_path / "mapping.csv"
    rows = [
        (f"{split}-{i}", split)
        for split, count in (("train", 1428), ("val", 304), ("test", 2))
        for i in range(count)
    ]
    with roster.open("w", newline="") as stream:
        writer = csv.writer(stream)
        writer.writerow(["slide_id", "split"])
        writer.writerows(rows)
    with mapping.open("w", newline="") as stream:
        writer = csv.writer(stream)
        writer.writerow(["path", "split", "mammaprint_index"])
        writer.writerows(
            (f"{slide}.tiff", split, 0.25 if split != "test" else "unreadable")
            for slide, split in rows
        )
    chosen, labels = benchmark.select_train_val(roster, mapping)
    assert benchmark.select_train_val(roster, mapping) == (chosen, labels)
    assert {split: len(values) for split, values in chosen.items()} == benchmark.COUNTS
    assert len(labels) == 128


def test_job_uses_only_readonly_narrow_project_inputs_and_cpu():
    job = render()
    assert job["spec"]["backoffLimit"] == 0
    pod = job["spec"]["template"]["spec"]
    (container,) = pod["containers"]
    assert set(container["resources"]["limits"]) == {
        "cpu",
        "memory",
        "ephemeral-storage",
    }
    assert {
        mount["mountPath"]
        for mount in container["volumeMounts"]
        if not mount.get("readOnly")
    } == {"/scratch"}
    assert container["securityContext"]["readOnlyRootFilesystem"]
