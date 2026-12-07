import base64
import gzip
import hashlib
import json
from dataclasses import replace

import numpy as np
import pytest

from scripts.ml import render_e516_cross_scale_density_job as job
from scripts.ml import run_e492_nested_optimus_mitosis as e492
from scripts.ml import run_e516_cross_scale_density as e516


@pytest.fixture
def data():
    rng = np.random.default_rng(42)
    n = 60
    records = np.array([f"2024/{i:04d}-1" for i in range(n)])
    records[18] = "2024/0002-2"
    records[38] = "2024/0002-3"
    return e492.training_arrays(
        {
            "ids": np.array([f"synthetic-{i}" for i in range(n)]),
            "records": records,
            "folds": np.repeat(np.arange(1, 6), 12),
            "target": rng.uniform(0.35, 0.9, n) * np.tile([-1, 1], n // 2),
            "format": np.where(np.arange(n) % 3, "mrxs", "tiff"),
            "years": np.tile(np.arange(2023, 2027), n // 4),
            "density": rng.uniform(0, 3, n),
            **{key: rng.normal(size=(n, 8)).astype(np.float32) for key in e492.WIDTHS},
        },
        production=False,
    )


def test_original_three_arms_reproduce_and_new_arms_exclude_held_family(data):
    original, _ = e492.fit_nested_optimus_mitosis(data)
    reference = {
        arm: original[arm] for arm in (e516.INCUMBENT, e516.BASE, e516.DENSITY)
    }
    predictions = e516.fit(data)
    assert set(
        e516.verify_parity(predictions, reference, data.ids)["max_absolute_difference"]
    ) == set(reference)
    assert not np.allclose(predictions[e516.FUSION], predictions[e516.BASE])
    assert not np.allclose(predictions[e516.FUSION_DENSITY], predictions[e516.DENSITY])
    for k in range(1, 6):
        held = data.folds == k
        excluded = np.isin(data.families, data.families[held])
        target = np.where(excluded, data.target * 11, data.target)
        changed = e516.fit(replace(data, target=target))
        for arm in e516.ARMS:
            np.testing.assert_array_equal(predictions[arm][held], changed[arm][held])
    reference[e516.BASE] = reference[e516.BASE] + 1e-8
    with pytest.raises(ValueError, match="Replayed E492 scores"):
        e516.verify_parity(predictions, reference, data.ids)


def test_promotion_cannot_hide_new_strong_misses_at_matched_coverage(data):
    high = np.flatnonzero(data.target < 0)
    base = data.target.copy()
    base[high[2]] = 0.01
    density = base.copy()
    density[high[:9]] = 0.95
    candidate = base.copy()
    candidate[high[2]] = 0.99
    predictions = dict.fromkeys(e516.ARMS, base) | {
        e516.DENSITY: density,
        e516.FUSION_DENSITY: candidate,
    }
    results = e516.evaluate(data, predictions, draws_count=101)
    gates = results["promotion_gates"]
    assert gates["primary_auroc_gain_and_positive_ci"]
    assert gates["zero_fewer_strong_high_risk_misses_vs_density"]
    assert gates["zero_no_introduced_strong_high_risk_misses_vs_base"]
    assert not gates["coverage_no_introduced_strong_high_risk_misses_vs_base"]
    assert not results["passes_promotion"]
    assert (
        results["contrasts"][f"{e516.FUSION_DENSITY}_vs_{e516.DENSITY}"]["priority"]
        == "primary"
    )


def test_render_pins_training_and_keeps_all_input_mounts_read_only():
    manifest = job.render()
    pod = manifest["spec"]["template"]["spec"]
    container = pod["containers"][0]
    assert manifest["metadata"]["namespace"] == "rationai-jobs-ns"
    assert "nvidia.com/gpu" not in container["resources"]["requests"]
    assert not pod["automountServiceAccountToken"]
    project_mounts = [
        mount for mount in container["volumeMounts"] if mount["name"] == "results"
    ]
    assert len(project_mounts) == 6
    assert all(mount["readOnly"] for mount in project_mounts)
    assert f"/scratch/{job.OUTPUT}" in container["args"][0]
    env = {item["name"]: item["value"] for item in container["env"]}
    payload = base64.b64decode(
        "".join(env[name] for name in sorted(env) if name.startswith(job.PAYLOAD_ENV))
    )
    annotations = manifest["metadata"]["annotations"]
    assert (
        hashlib.sha256(payload).hexdigest()
        == annotations["mammaprint.rationai.org/source-payload-sha256"]
    )
    files = json.loads(gzip.decompress(payload))
    assert files[job.ENTRY.replace(".", "/") + ".py"]
    assert hashlib.sha256(files[job.LOCK].encode()).hexdigest() == job.LOCK_SHA
