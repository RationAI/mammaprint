import base64
import gzip
import hashlib
import json
import os
import subprocess
import sys

import numpy as np
import pyarrow as pa
import pyarrow.parquet as pq
import pytest

from scripts.ml import render_e543_retained_piqe_metadata_job as renderer
from scripts.ml import run_e543_retained_piqe_metadata as worker
from scripts.ml.e147_cluster_feature_contract import Training


def test_factorial_reproduces_legacy_solvers_and_excludes_format_from_primary():
    rng = np.random.default_rng(543)
    n = 50
    family = np.array([f"family{i}" for i in range(n)])
    family[10], family[40] = family[0], family[1]
    data = Training(
        np.array([f"slide{i}" for i in range(n)]),
        family,
        np.repeat([1, 2, 3, 4, 5], 10),
        rng.normal(size=(n, 6)).astype(np.float32),
        np.arange(10, 10 + n),
    )
    y = rng.normal(size=n)
    covariates = np.column_stack((np.log(data.counts), rng.normal(size=(n, 3))))
    formats = np.tile([".mrxs", ".tiff"], n // 2)
    partitions = worker.original.compile_partitions(data)
    means = data.mean.astype(np.float64)
    gram = means @ means.T
    raw = worker.original.fixed_baseline(gram, partitions, y)
    scores, ledger = worker.fit(data, covariates, formats, y, partitions, gram, raw)
    original, _ = worker.base.fit(data, covariates, y, partitions)
    count_and_format, conditioned, _ = worker.historical.fit(
        data, covariates, formats, y, partitions, gram
    )
    for arm, expected in (
        (worker.RAW, original["raw"]),
        (worker.COUNT, original["count"]),
        (worker.POOLED, original["count_and_piqe"]),
        (worker.COUNT_FORMAT, count_and_format),
        (worker.CONDITIONED_FORMAT, conditioned),
    ):
        np.testing.assert_allclose(scores[arm], expected, atol=1e-14, rtol=0)
    assert [row["related_training_rows_purged"] for row in ledger] == [2, 1, 0, 0, 1]

    changed, _ = worker.fit(
        data, covariates, rng.permutation(formats), y, partitions, gram, raw
    )
    for arm in (worker.RAW, worker.COUNT, worker.POOLED):
        assert np.array_equal(scores[arm], changed[arm])
    for arm in (worker.POOLED_FORMAT, worker.CONDITIONED, worker.CONDITIONED_FORMAT):
        assert not np.allclose(scores[arm], changed[arm])

    report = worker.summarize(y, data.families, scores)
    metrics = report["metrics"]
    delta = report["comparisons"]["pooled_piqe_without_format"]["paired"]["auroc"]
    assert (
        delta["delta"]
        == metrics[worker.POOLED]["val_auroc"] - metrics[worker.COUNT]["val_auroc"]
    )
    assert len(delta["paired_95"]) == 2
    signs = report["comparisons"]["pooled_piqe_without_format"]["signs"]
    high_risk, low_risk = y <= -0.30, y >= 0.30
    assert signs["low"]["slides"] == high_risk.sum()
    assert signs["high"]["slides"] == low_risk.sum()
    assert (
        signs["low"]["candidate_misses"]
        == (high_risk & (scores[worker.POOLED] >= 0)).sum()
    )
    assert (
        signs["high"]["candidate_misses"]
        == (low_risk & (scores[worker.POOLED] < 0)).sum()
    )
    assert "slide0" not in json.dumps(report)


def test_piqe_replays_expected_csv_and_filters_other_splits(tmp_path, monkeypatch):
    ids = np.asarray([f"synthetic_{i:04d}" for i in range(1428)])
    families = np.asarray([f"group_{i:04d}" for i in range(len(ids))])
    folds = np.resize([1, 2, 3, 4, 5], len(ids))
    formats = np.asarray(["mrxs"] * 1198 + ["tiff"] * 230, dtype="<U4")
    data = Training(ids, families, folds, np.empty((len(ids), 0)), np.full(len(ids), 3))
    n = len(ids) + 1
    native_ids = np.asarray([f"tiler_{i}" for i in range(n)])
    slide_file = tmp_path / "slides.parquet"
    pq.write_table(
        pa.table(
            {
                "id": native_ids,
                "path": [
                    f"/{slide}.{fmt}" for slide, fmt in zip(ids, formats, strict=True)
                ]
                + ["/excluded.tiff"],
                "level": [2] * n,
                "stride_x": [112] * n,
                "stride_y": [112] * n,
                "tile_extent_x": [224] * n,
                "tile_extent_y": [224] * n,
            }
        ),
        slide_file,
    )
    monkeypatch.setattr(
        worker.historical,
        "MANIFEST_SHA",
        hashlib.sha256(slide_file.read_bytes()).hexdigest(),
    )
    pq.write_table(
        pa.table(
            {
                "slide_id": np.repeat(native_ids, 3),
                "x": np.tile([0, 112, 224], n),
                "y": np.zeros(n * 3, dtype=np.int64),
                "blur_overlap": [0.55, 0.60, 0.80] * len(ids) + [0.0, 0.0, 0.0],
                "folding_overlap": [1.0] * n * 3,
                "residual_overlap": [1.0] * n * 3,
            }
        ),
        tmp_path / "tiles.parquet",
    )
    header = (
        "slide_id,normalized_family,held_fold,n_original_retained_cm5_tiles,"
        + ",".join(worker.base.PIQE)
    )
    expected = (
        header
        + "\n"
        + "".join(
            f"{slide},{family},{fold},3,0.65,0.56,0.3333333333333333\n"
            for slide, family, fold in zip(ids, families, folds, strict=True)
        )
    )
    monkeypatch.setattr(
        worker.historical, "QC_SHA", hashlib.sha256(expected.encode()).hexdigest()
    )
    covariates, observed_formats = worker.replay_piqe(
        tmp_path, data, {"format_array_sha256": worker.array_digest(formats)}
    )
    np.testing.assert_allclose(
        covariates, np.tile((np.log(3), 0.65, 0.56, 1 / 3), (len(ids), 1))
    )
    assert np.array_equal(observed_formats, np.char.add(".", formats))
    staged = tmp_path / "piqe-retained-cm5.training.private.csv"
    assert staged.read_text() == expected
    staged.unlink()
    monkeypatch.setattr(worker.historical, "QC_SHA", "0" * 64)
    with pytest.raises(ValueError, match="Sealed L2 input differs"):
        worker.replay_piqe(
            tmp_path, data, {"format_array_sha256": worker.array_digest(formats)}
        )


def test_job_uses_exact_read_only_inputs_and_isolated_source(tmp_path):
    job = renderer.render()
    assert job == renderer.render()
    assert job["metadata"]["namespace"] == "rationai-jobs-ns"
    annotations = job["metadata"]["annotations"]
    prefix = "mammaprint.rationai.org/"
    assert annotations[prefix + "target-context"] == "kubas-cluster"
    assert "activeDeadlineSeconds" not in job["spec"]
    assert job["spec"]["backoffLimit"] == 0
    pod = job["spec"]["template"]["spec"]
    assert "activeDeadlineSeconds" not in pod
    assert not pod["automountServiceAccountToken"]
    assert pod["volumes"] == [
        {
            "name": "results",
            "persistentVolumeClaim": {"claimName": "projects-rw", "readOnly": True},
        },
        {"name": "scratch", "emptyDir": {}},
    ]
    (container,) = pod["containers"]
    assert container["resources"] == {
        "limits": renderer.RESOURCE,
        "requests": renderer.RESOURCE,
    }
    assert container["securityContext"]["readOnlyRootFilesystem"]
    assert container["volumeMounts"] == [
        {
            "name": "results",
            "mountPath": str(worker.PROTECTED[role]),
            "subPath": path,
            "readOnly": True,
        }
        for role, path in renderer.MOUNTS.items()
    ] + [{"name": "scratch", "mountPath": "/scratch"}]
    pieces = [
        entry["value"]
        for entry in container["env"]
        if entry["name"].startswith(renderer.PAYLOAD_ENV)
    ]
    payload = base64.b64decode("".join(pieces), validate=True)
    assert (
        hashlib.sha256(payload).hexdigest()
        == annotations[prefix + "source-payload-sha256"]
    )
    sources = json.loads(gzip.decompress(payload))
    assert set(sources) == {*renderer.SOURCES, renderer.WORKER, renderer.PROTOCOL}
    original = "scripts/ml/fit_e147_cluster_conditional_ridge.py"
    assert sources[original].encode() == subprocess.check_output(
        ["git", "show", f"{renderer.BASE_REVISION}:{original}"], cwd=renderer.ROOT
    )
    for name, content in sources.items():
        destination = tmp_path / name
        destination.parent.mkdir(exist_ok=True, parents=True)
        destination.write_text(content)
    result = subprocess.run(
        [
            sys.executable,
            "-c",
            "from scripts.ml.run_e543_retained_piqe_metadata import run, PROTECTED; from pathlib import Path; print(run(Path.cwd(), {k: Path.cwd() / v.name for k, v in PROTECTED.items()}))",
        ],
        cwd=tmp_path,
        env=dict(os.environ, PYTHONPATH=""),
        check=True,
        capture_output=True,
        text=True,
    )
    assert "'stage': 'protected_training_inputs'" in result.stdout
    assert "'requests': 0" in result.stdout


def test_reference_mismatch_stops_before_transport(tmp_path, monkeypatch):
    y = np.array([-0.5, 0.5])
    data = Training(
        np.array(["a", "b"]),
        np.array(["a", "b"]),
        np.array([1, 2]),
        np.eye(2),
        np.ones(2),
    )
    monkeypatch.setattr(worker, "load_training", lambda *_: (data, y, y))
    monkeypatch.setattr(worker.original, "compile_partitions", lambda *_: {})
    monkeypatch.setattr(worker.original, "fixed_baseline", lambda *_: -y)

    def unexpected_fetch(*_):
        pytest.fail("A failed parity gate must never open the transport")

    result = worker.run(tmp_path, fetch=unexpected_fetch)
    assert result["stage"] == "archived_raw_held_score_parity"
    assert result["tiler_transport"]["requests"] == 0
