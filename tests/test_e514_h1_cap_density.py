import base64
import gzip
import hashlib
import json

import numpy as np
import pytest

from scripts.ml import render_e514_h1_cap_density_job as job
from scripts.ml import run_e492_nested_optimus_mitosis as e492
from scripts.ml import run_e514_h1_cap_density as e514
from scripts.ml.render_magnification_mask_screen_jobs import CONFIG_NAME, PAYLOAD_ENV


@pytest.fixture
def train():
    rng = np.random.default_rng(42)
    index = np.arange(60)
    years = 2023 + index % 4
    records = np.array(
        [f"{year}/{i:04d}-1" for i, year in zip(index, years, strict=True)]
    )
    records[18] = "2025/0002-2"
    records[38] = "2025/0002-3"
    return {
        "ids": np.array([f"synthetic_{i:03d}" for i in index]),
        "records": records,
        "folds": index // 12 + 1,
        "target": rng.uniform(0.1, 0.9, len(index)) * np.where(index % 2, 1, -1),
        "format": np.where(index % 3, "mrxs", "tiff"),
        "years": years,
        "density": rng.gamma(3, 0.2, len(index)),
        **{
            key: rng.normal(size=(len(index), 5)).astype(np.float32)
            for key in e492.WIDTHS
        },
    }


def test_full_cap_pair_matches_e492_held_scores(train):
    data = e492.training_arrays(train, production=False)
    reference, _ = e492.fit_nested_optimus_mitosis(data)
    feature = data.features["l1_optimus_1"]
    scores = dict(
        zip(
            (e514.FULL_BASE, e514.FULL_DENSITY),
            e514.fit_pair(
                feature,
                data.target,
                data.families,
                data.folds,
                data.formats,
                data.years,
                data.density,
            ),
            strict=True,
        )
    )
    parity = e514.verify_predictions(scores, reference)
    assert max(parity["max_absolute_difference"].values()) < 1e-14
    scores[e514.FULL_DENSITY] = scores[e514.FULL_DENSITY].copy()
    scores[e514.FULL_DENSITY][0] += 1e-6
    with pytest.raises(ValueError, match="differs rowwise"):
        e514.verify_predictions(scores, reference)


def test_interaction_uses_paired_density_increments_and_equal_coverage(train):
    data = e492.training_arrays(train, production=False)
    rng = np.random.default_rng(51)
    scores = {
        arm: data.target + rng.normal(0, 0.35, len(data.target)) for arm in e514.ARMS
    }
    counts = np.asarray([800, 1700, 3000] * 20)
    report = e514.compare(
        data.ids, data.target, data.families, scores, counts, draws_count=31
    )
    for metric in ("auroc", "index_mae"):
        delta = f"delta_{metric}"
        cap = report["contrasts"][f"{e514.CAP_DENSITY}_vs_{e514.CAP_BASE}"][delta]
        full = report["contrasts"][f"{e514.FULL_DENSITY}_vs_{e514.FULL_BASE}"][delta]
        assert report["density_by_tile_cap_interaction"][delta] == pytest.approx(
            cap - full
        )
    assert {row["answered"] for row in report["matched_coverage"].values()} == {27}
    assert report["tile_budget"]["cap_1000_tiles"] == 56000
    assert report["tile_budget"]["cap_3000_tiles"] == 110000
    assert report["tile_budget"]["bags_affected"] == 40


def test_job_mounts_only_training_comparison_inputs_and_requests_cpu():
    manifest = job.render()
    annotations = manifest["metadata"]["annotations"]
    pod = manifest["spec"]["template"]["spec"]
    (container,) = pod["containers"]
    valid_resources = {"cpu", "memory", "ephemeral-storage"}
    assert set(container["resources"]["requests"]) == valid_resources
    assert set(container["resources"]["limits"]) == valid_resources
    assert not pod.get("initContainers")
    mounts = {m["mountPath"]: m for m in container["volumeMounts"]}
    assert set(mounts) == {
        "/fit-input/roster.csv",
        "/fit-input/data_mapping.csv",
        "/e492-fit",
        "/fit-output",
        "/scratch",
    }
    assert all(
        mounts[name]["readOnly"]
        for name in mounts
        if name not in {"/fit-output", "/scratch"}
    )
    parts = [
        row["value"]
        for row in container["env"]
        if row["name"].startswith(f"{PAYLOAD_ENV}_")
    ]
    compressed = base64.b64decode("".join(parts), validate=True)
    assert (
        hashlib.sha256(compressed).hexdigest()
        == annotations["mammaprint.rationai.org/source-payload-sha256"]
    )
    payload = json.loads(gzip.decompress(compressed))
    assert hashlib.sha256(payload[job.LOCK].encode()).hexdigest() == job.LOCK_SHA
    assert json.loads(payload[CONFIG_NAME])["e492_fit"] == "/e492-fit"
