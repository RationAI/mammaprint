import base64
import gzip
import hashlib
import json
import subprocess
import sys
from dataclasses import replace

import numpy as np
import pyarrow as pa
import pyarrow.parquet as pq
import pytest

from scripts.ml import render_e523_h1_density_exposure_job as job
from scripts.ml import run_e492_nested_optimus_mitosis as e492
from scripts.ml import run_e523_h1_density_exposure as worker


@pytest.fixture
def fold_data():
    rng = np.random.default_rng(42)
    n = 75
    records = np.array([f"2024/{i:04d}-1" for i in range(n)])
    records[[18, 38]] = ["2024/0002-2", "2024/0002-3"]
    measures = np.empty(n, dtype=worker.binder.DETECTOR_DTYPE)
    measures["count"] = np.resize([0, 0, 40, 4, 12], n)
    measures["sample_area"] = np.resize([1.0, 8.0, 9.0, 2.0, 6.0], n)
    measures["density"] = measures["count"] / measures["sample_area"]
    data = e492.training_arrays(
        {
            "ids": np.array([f"synthetic-{i}" for i in range(n)]),
            "records": records,
            "folds": np.repeat(np.arange(1, 6), 15),
            "target": rng.uniform(0.1, 0.9, n) * np.where(np.arange(n) % 2, 1, -1),
            "format": np.where(np.arange(n) % 3, "mrxs", "tiff"),
            "years": np.resize(np.arange(2023, 2027), n),
            "density": measures["density"],
            **{key: rng.normal(size=(n, 8)).astype(np.float32) for key in e492.WIDTHS},
        },
        production=False,
    )
    return data, measures


def test_exposure_moments_and_inverse_support_shrinkage():
    prior = worker.exposure_prior(1, np.array([0, 20]), np.array([1.0, 4.0]))
    assert prior["qualification"] == "qualified"
    assert prior["mean_per_mm2"] == 4.0
    assert prior["excess_variance_per_mm2_squared"] == pytest.approx(12 / 17)
    b = prior["prior_exposure_mm2"]
    assert b == pytest.approx(17 / 3)
    raw = np.array([1.0, 1.0, 8.0, 8.0])
    area = np.array([1.0, 10.0, 1.0, 10.0])
    posterior = np.expm1(worker.adjusted_log_density(raw, area, 4.0, b))
    np.testing.assert_allclose(posterior, (raw * area + 4 * b) / (area + b))
    assert posterior[0] > posterior[1] and posterior[2] < posterior[3]
    np.testing.assert_array_equal(
        worker.adjusted_log_density(raw, np.full(4, 2.0), 4.0, b),
        worker.adjusted_log_density(raw, 2.0, 4.0, b),
    )


def test_degenerate_prior_has_explicit_stop_status():
    area = np.array([1.0, 2.0])
    for counts, reason in (
        (np.zeros(2), "invalid_count_rate_mean"),
        (np.array([4.0, 8.0]), "poisson_limit_or_invalid_excess_variance"),
    ):
        prior = worker.exposure_prior(1, counts, area)
        assert prior["qualification"] == reason
        assert prior["prior_exposure_mm2"] is None


def test_frozen_numeric_witness_checks_count_and_area_with_unchanged_density(tmp_path):
    source = tmp_path / "synthetic-summary.parquet"
    ids = np.array([f"synthetic-{i}" for i in range(64)])
    measures = np.empty(len(ids), dtype=worker.binder.DETECTOR_DTYPE)
    measures["count"] = np.arange(1, len(ids) + 1)
    measures["sample_area"] = 2.0
    measures["density"] = measures["count"] / measures["sample_area"]

    def write_summary(rows):
        pq.write_table(
            pa.table(
                {
                    "slide_id": ids,
                    "split": ["train"] * len(ids),
                    "density_per_mm2": rows["density"],
                    "sample_mitoses": rows["count"],
                    "sample_cancer_mm2": rows["sample_area"],
                }
            ),
            source,
        )
        return hashlib.sha256(source.read_bytes()).hexdigest()

    lock = {
        "detector_full_summary_sha256": write_summary(measures),
        "detector_shards": [
            {
                "shard": idx,
                "numeric_witness_sha256": worker.binder.array_digest(measures[idx::32]),
            }
            for idx in range(32)
        ],
        "detector_training_numeric_witness_sha256": worker.binder.array_digest(
            measures
        ),
    }
    bound = worker.binder.detector_measurements(ids, lock, source)
    np.testing.assert_array_equal(bound, measures)
    np.testing.assert_array_equal(
        worker.binder.detector(ids, lock, source), measures["density"]
    )
    mutated = measures.copy()
    mutated["count"][0] *= 2
    mutated["sample_area"][0] *= 2
    lock["detector_full_summary_sha256"] = write_summary(mutated)
    with pytest.raises(ValueError, match="per-shard witnesses"):
        worker.binder.detector_measurements(ids, lock, source)


def test_reference_parity_and_fit_family_exclusion(fold_data):
    data, measures = fold_data
    scores, designs = worker.replay_reference_designs(data)
    original, _ = e492.fit_nested_optimus_mitosis(data)
    sealed = {arm: original[arm] for arm in scores}
    worker.verify_parity(scores, sealed, data.ids)
    priors = [
        worker.exposure_prior(
            fold, measures["count"][fit], measures["sample_area"][fit]
        )
        for fold, fit, _, _, _ in designs
    ]
    assert all(p["qualification"] == "qualified" for p in priors)
    preds, _ = worker.fit_adjustment(data, measures, designs, priors, sealed)
    assert not np.allclose(preds[worker.CANDIDATE], preds[worker.CONTROL])
    for k in range(1, 6):
        held = data.folds == k
        excluded = np.isin(data.families, data.families[held])
        changed_target = np.where(excluded, -5 * data.target, data.target)
        changed_data = replace(data, target=changed_target)
        changed_scores, changed_designs = worker.replay_reference_designs(changed_data)
        changed, _ = worker.fit_adjustment(
            changed_data, measures, changed_designs, priors, sealed
        )
        for arm, expected in (scores | preds).items():
            np.testing.assert_array_equal(
                (changed_scores | changed)[arm][held], expected[held]
            )
        fold, fit, _, _, _ = designs[k - 1]
        assert not excluded[fit].any()
        perturbed = measures.copy()
        perturbed["count"][excluded] += 91
        perturbed["sample_area"][excluded] *= 0.1
        assert (
            worker.exposure_prior(
                fold, perturbed["count"][fit], perturbed["sample_area"][fit]
            )
            == priors[k - 1]
        )


def test_count_qualification_failure_stops_after_reference_parity(
    fold_data, monkeypatch, tmp_path
):
    data, measures = fold_data
    measures["sample_area"] = 2
    measures["count"] = np.resize([5, 6, 7], len(data.ids))
    measures["density"] = measures["count"] / measures["sample_area"]
    data = replace(data, density=measures["density"])
    replay, _ = worker.replay_reference_designs(data)
    monkeypatch.setattr(worker, "bind_inputs", lambda *_: ({}, measures, "numeric-pin"))
    monkeypatch.setattr(e492, "load_inputs", lambda *_: (data, worker.binder.LOCK_SHA))
    monkeypatch.setattr(worker, "verify_reference", lambda *_: (replay, {}))
    monkeypatch.setattr(
        worker, "fit_adjustment", lambda *_: pytest.fail("candidate fitted")
    )
    output = tmp_path / "aggregate.json"
    worker.run({"e492_fit": str(tmp_path)}, output, tmp_path)
    report = json.loads(output.read_text())
    assert not report["candidate_fit_performed"] and not report["passes_promotion"]
    assert report["promotion_gates"] == {"count_model_qualified": False}
    assert (
        max(report["e492_rowwise_parity"]["max_absolute_difference"].values()) <= 1e-10
    )
    assert all(
        p["qualification"] == "poisson_limit_or_invalid_excess_variance"
        for p in report["fold_count_model"]
    )


def test_promotion_tests_both_directions_at_exact_coverage():
    n = 1428
    ids = np.array([f"synthetic-{i}" for i in range(n)])
    target = np.where(np.arange(n) % 2, 0.5, -0.5)
    data = e492.Training(ids, ids, None, target, None, None, None, {})
    base = target.copy()
    base[:100] = 2 * -target[:100]
    density = target.copy()
    density[:10] = 2 * -target[:10]
    scores = {
        worker.INCUMBENT: base,
        worker.BASE: base,
        worker.DENSITY: density,
        worker.CANDIDATE: target,
        worker.CONTROL: base,
    }
    clean = worker.evaluate(data, scores, draws_count=101)
    assert clean["passes_promotion"]
    assert all(a["answered"] == 662 for a in clean["matched_coverage"].values())
    assert f"{worker.CANDIDATE}_vs_{worker.CONTROL}" in clean["paired_index_contrasts"]
    candidate = target.copy()
    candidate[102:104] = -2 * target[102:104]
    reports = worker.evaluate(
        data, scores | {worker.CANDIDATE: candidate}, draws_count=101
    )
    assert reports["promotion_gates"]["auroc_gain_and_positive_ci_vs_h1"]
    assert not reports["passes_promotion"]
    for policy in ("zero_cutoff", "coverage_662"):
        for risk in (worker.HIGH, worker.LOW):
            assert not reports["promotion_gates"][
                f"{policy}_no_introduced_{risk}_miss_vs_h1"
            ]


def test_package_pins_exact_inputs_and_runs_offline(tmp_path):
    manifest = job.render()
    pod = manifest["spec"]["template"]["spec"]
    container = pod["containers"][0]
    assert manifest["metadata"]["namespace"] == "rationai-jobs-ns"
    assert pod["volumes"][0]["persistentVolumeClaim"]["readOnly"]
    assert "nvidia.com/gpu" not in container["resources"]["requests"]
    assert not pod["automountServiceAccountToken"]
    mounts = container["volumeMounts"]
    assert len(mounts) == 7
    assert all(mount["readOnly"] for mount in mounts if mount["name"] == "results")
    assert job.OUTPUT in container["args"][0]
    env = {item["name"]: item["value"] for item in container["env"]}
    payload = base64.b64decode(
        "".join(env[name] for name in sorted(env) if name.startswith(job.PAYLOAD_ENV))
    )
    assert (
        hashlib.sha256(payload).hexdigest()
        == manifest["metadata"]["annotations"][
            "mammaprint.rationai.org/source-payload-sha256"
        ]
    )
    package = json.loads(gzip.decompress(payload))
    assert hashlib.sha256(package[job.LOCK].encode()).hexdigest() == job.LOCK_SHA
    for name, source in package.items():
        path = tmp_path / name
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(source)
    subprocess.run(
        [sys.executable, "-m", job.ENTRY, "--help"],
        cwd=tmp_path,
        capture_output=True,
        check=True,
    )
