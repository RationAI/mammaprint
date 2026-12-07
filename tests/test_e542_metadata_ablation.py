import base64
import gzip
import hashlib
import json
import subprocess
import sys
from dataclasses import replace
from pathlib import Path

import numpy as np
import pytest

from scripts.ml import render_e542_metadata_ablation_job as renderer
from scripts.ml import run_e492_nested_optimus_mitosis as e492
from scripts.ml import run_e542_metadata_ablation as worker


@pytest.fixture
def training():
    rng = np.random.default_rng(42)
    n = 75
    index = np.arange(n)
    y = rng.uniform(0.35, 0.9, n) * np.where(index % 2, 1, -1)
    families = np.array([f"family-{i}" for i in index])
    families[[16, 33]] = families[0]
    return e492.Training(
        np.array([f"synthetic-{i}" for i in index]),
        families,
        index // 15 + 1,
        y,
        np.where(index % 3, "mrxs", "tiff"),
        2023 + index % 4,
        rng.gamma(3, 0.2, n),
        {name: rng.normal(size=(n, 8)).astype(np.float32) for name in e492.WIDTHS},
    )


def test_all_original_arms_and_matched_coverage(training):
    scores, receipts, calibration = worker.fit_ablation(training)
    expected, _ = e492.fit_nested_optimus_mitosis(training)
    for arm, original in expected.items():
        name = arm if arm == e492.INCUMBENT else worker.model(arm, "both")
        np.testing.assert_array_equal(scores[name], original)
    assert len(scores) == 25
    assert len(receipts) == 5
    assert all(len(receipt["inner"]) == 4 for receipt in receipts)
    assert receipts[0]["purged_rows"] == 2
    report = worker.evaluate(training, scores, calibration, draws_count=20)
    json.dumps(report, allow_nan=False)
    assert "synthetic-" not in json.dumps(report)
    interactions = [
        row
        for row in report["paired_zero_cutoff_contrasts"]
        if row["contrast"] == "density_by_encoder_interaction"
    ]
    assert len(interactions) == 4
    assert {row["candidate"].split("__")[1] for row in interactions} == set(
        worker.METADATA
    )
    for summary, arm_count in (
        (report["global_matched_coverage"], 25),
        (report["h1_symmetric_and_asymmetric_at_fold_matched_coverage"], 8),
    ):
        assert len(summary["arms"]) == arm_count
        assert {arm["answered"] for arm in summary["arms"].values()} == {34}


def test_metadata_free_predictions_and_calibration_ignore_metadata(training):
    scores, _, calibration = worker.fit_ablation(training)
    changed = replace(
        training,
        formats=np.roll(training.formats, 1),
        years=np.roll(training.years, 2),
    )
    alternative, _, alternate_calibration = worker.fit_ablation(changed)
    for arm in worker.STACKERS:
        key = worker.model(arm, "neither")
        np.testing.assert_array_equal(scores[key], alternative[key])
        key = worker.model(arm, "both")
        assert not np.allclose(scores[key], alternative[key])
    for original, retrained in zip(calibration, alternate_calibration, strict=True):
        for arm in worker.H1_ARMS:
            key = worker.model(arm, "neither")
            np.testing.assert_array_equal(original[3][0][key], retrained[3][0][key])


def test_outer_hold_and_related_family_outcomes_are_excluded(training):
    scores, _, calibration = worker.fit_ablation(training)
    held = training.folds == 1
    held_families = np.isin(training.families, training.families[held])
    modified = replace(
        training, target=training.target * np.where(held_families, 21, 1)
    )
    changed, _, changed_calibration = worker.fit_ablation(modified)
    for name in scores:
        np.testing.assert_array_equal(scores[name][held], changed[name][held])
    for name, scores in calibration[0][3][0].items():
        np.testing.assert_array_equal(scores, changed_calibration[0][3][0][name])


def test_manifest_contains_runnable_reviewed_source_and_exact_read_only_mounts(
    tmp_path,
):
    job = renderer.render()
    manifest = (
        renderer.ROOT
        / "outputs/experiment-overview/evidence/e542-metadata-ablation.job.json"
    )
    assert manifest.read_text() == json.dumps(job, indent=2) + "\n"
    assert job["metadata"]["namespace"] == "rationai-jobs-ns"
    annotations = job["metadata"]["annotations"]
    assert annotations["mammaprint.rationai.org/target-context"] == "kubas-cluster"
    spec = job["spec"]
    pod = spec["template"]["spec"]
    (container,) = pod["containers"]
    assert "activeDeadlineSeconds" not in spec and "activeDeadlineSeconds" not in pod
    assert spec["backoffLimit"] == 0
    assert pod["volumes"][1] == {"name": "scratch", "emptyDir": {}}
    assert pod["volumes"][0]["persistentVolumeClaim"]["readOnly"] is True
    assert not pod["automountServiceAccountToken"]
    assert container["resources"] == {
        key: {"cpu": "4", "memory": "6Gi"} for key in ("requests", "limits")
    }
    pvs = container["volumeMounts"][:-1]
    assert len(pvs) == 8 and all(mount["readOnly"] for mount in pvs)
    assert {mount["subPath"] for mount in pvs} == {
        *(source for _, source in renderer.e492.SOURCE_MOUNTS.values()),
        *(f"{renderer.FIT_PATH}/{name}" for name in renderer.FIT_FILES),
    }
    parts = [
        env["value"]
        for env in container["env"]
        if env["name"].startswith(renderer.PAYLOAD_ENV)
    ]
    payload = base64.b64decode("".join(parts), validate=True)
    assert (
        hashlib.sha256(payload).hexdigest()
        == annotations["mammaprint.rationai.org/source-payload-sha256"]
    )
    for member, content in json.loads(gzip.decompress(payload)).items():
        path = tmp_path / member
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(content)
        if member != renderer.CONFIG_NAME:
            assert (renderer.ROOT / member).read_bytes() == path.read_bytes()
    assert not (
        tmp_path / Path("scripts/ml/run_e541_h1_asymmetric_margins.py")
    ).exists()
    check = subprocess.run(
        [sys.executable, "-m", renderer.ENTRY, "--help"],
        cwd=tmp_path,
        capture_output=True,
        check=True,
    )
    assert b"--config" in check.stdout and b"--scratch" in check.stdout
