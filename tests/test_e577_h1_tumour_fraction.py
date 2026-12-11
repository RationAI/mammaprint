"""Synthetic tests for the E577 tumour-fraction covariate worker and its offline Job."""

import base64
import gzip
import hashlib
import json

import numpy as np
import pyarrow as pa
import pyarrow.parquet as pq
import pytest

from preprocessing.slide_statistics import file_digest
from scripts.ml import run_e577_h1_tumour_fraction as worker
from scripts.ml.fit_optimus_l1_benchmark import dual_predictions
from scripts.ml.render_e577_h1_tumour_fraction_job import (
    E563_INPUT,
    JOB,
    LAB_INPUT,
    LAB_JOB,
    MANIFEST,
    PAYLOAD_LIMIT,
    WITNESS,
    render,
)
from scripts.ml.render_magnification_mask_screen_jobs import (
    CONFIG_NAME,
    PAYLOAD_ENV,
    ROOT,
)
from tests.test_e586_h1_fold_ensemble import (
    DRAWS,
    PRIVATE,
    WIDTH,
    synthetic,
    write_e563,
)


def write_bag(path, xy):
    pq.write_table(
        pa.table(
            {
                "x": pa.array(xy[:, 0], pa.int64()),
                "y": pa.array(xy[:, 1], pa.int64()),
                "embedding": pa.array(
                    [[0.5, 0.25]] * len(xy), pa.list_(pa.float32(), 2)
                ),
            }
        ),
        path,
    )


def write_bags(root, ids, splits, seed=1):
    """Tissue bags on a 112-pixel grid and CM5 bags that are subsets of them."""
    rng = np.random.default_rng(seed)
    uris, expected = {}, {}
    for bag in worker.BAGS:
        uris[bag] = {"uris": {}}
        for scope in ("train", "val"):
            (root / bag / scope).mkdir(parents=True)
            uris[bag]["uris"][scope] = str(root / bag / scope)
    for slide, split in zip(ids, splits, strict=True):
        n = int(rng.integers(10, 40))
        grid = np.array([(i, j) for i in range(8) for j in range(8)])[:n] * 112 + 7
        kept = np.sort(rng.choice(n, size=int(rng.integers(1, n + 1)), replace=False))
        write_bag(root / "tissue_residual90" / split / f"{slide}.parquet", grid)
        write_bag(root / "cm5_residual90" / split / f"{slide}.parquet", grid[kept])
        expected[slide] = len(kept) / n
    return uris, expected


def patch(monkeypatch, ids, splits, families, folds, target):
    """Synthetic roster and mapping; every other file keeps its real digest check."""
    roster = {
        s: {"split": sp, "record_num": f, "fold": int(k)}
        for s, sp, f, k in zip(ids, splits, families, folds, strict=True)
    }
    members = {
        s: type("M", (), {"split": sp, "record_num": f, "target": float(t)})()
        for s, sp, f, t in zip(ids, splits, families, target, strict=True)
    }
    counts = {
        "train": int((splits == "train").sum()),
        "val": int((splits == "val").sum()),
    }
    real = worker.check_file
    monkeypatch.setattr(worker, "SPLIT_COUNTS", counts)
    monkeypatch.setattr(worker, "WIDTHS", {"h_optimus_1": WIDTH})
    monkeypatch.setattr(worker, "DRAWS", DRAWS)
    monkeypatch.setattr(worker, "load_reference_roster", lambda config: roster)
    monkeypatch.setattr(worker, "load_membership", lambda path, labels: members)
    monkeypatch.setattr(
        worker,
        "check_file",
        lambda spec: spec["path"] if spec["path"] == "mapping" else real(spec),
    )
    monkeypatch.setattr(worker, "canonical_family", lambda record: record)
    monkeypatch.setattr(worker, "refuse_unpublished", lambda bags: None)


@pytest.fixture
def saved(tmp_path, monkeypatch):
    data = synthetic()
    ids, splits, families, folds, target, _ = data
    patch(monkeypatch, ids, splits, families, folds, target)
    config = write_e563(tmp_path / "e563", *data)
    config["bags"], expected = write_bags(tmp_path / "bags", ids, splits)
    return config, data, expected, tmp_path


def lab_table(path, ids, rng, extra=None):
    lines = ["slide_id,tumour_cell_fraction,source_workbook"]
    for i, slide in enumerate(ids):
        value = "" if i % 7 == 0 else str(int(rng.integers(20, 90)))
        lines.append(f"{slide},{value},{'wb-a' if i % 2 else 'wb-b'}")
    if extra:
        lines.append(f"{extra},50,wb-a")
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")
    return {"path": str(path), "sha256": file_digest(path)}


# ------------------------------------------------------------------ end to end


def test_run_replays_e563_counts_bags_and_scores_the_mask_arm(saved):
    config, (ids, *_), expected, tmp = saved
    output = tmp / "out"
    aggregate = worker.run(config, output, tmp)
    assert PRIVATE not in json.dumps(aggregate, allow_nan=False)
    assert aggregate["test_inputs"] == []
    assert aggregate["arms"] == [worker.MASK]
    assert aggregate["decision_arm"] == worker.MASK
    assert aggregate["lab_fraction"]["status"] == "blocked"
    for replay in aggregate["e563_replay"].values():
        assert replay["metric_max_abs_difference"] <= worker.TOL
        assert replay["score_max_abs_difference"] <= worker.TOL
    primary = aggregate["cohorts"]["grouped_oof_1428"]
    assert set(primary["arm_metrics"]) == {worker.BASELINE, worker.MASK}
    assert set(primary["decision"]) == {worker.MASK}
    contrast = primary["contrasts"]["mask_fraction_minus_e563"]
    assert len(contrast["delta_auroc_ci"]) == 2
    assert {"strong_high_risk_misses_corrected", "sign_disagreements"} <= set(contrast)
    heads = aggregate["covariate_heads"][worker.MASK]
    assert [h["fold"] for h in heads] == [1, 2, 3, 4, 5, "validation"]
    assert set(heads[0]) == {"fold", "fit_slides", "mask_fraction"}
    with np.load(output / worker.COUNTS) as data:
        assert np.array_equal(data["slide_ids"], ids)
        ratio = data["cm5_residual90"] / data["tissue_residual90"]
    assert np.allclose(ratio, [expected[s] for s in ids])
    manifest = json.loads((output / "manifest.json").read_bytes())
    assert manifest["artifacts"][worker.COUNTS] == file_digest(output / worker.COUNTS)
    assert aggregate["counts_sha256"] == file_digest(output / worker.COUNTS)
    assert aggregate["l2_counts"]["cm5_residual90"]["slides_at_3000"] == 0


def test_saved_counts_reproduce_the_bag_run_without_reading_bags(saved):
    config, _, _, tmp = saved
    first = worker.run(config, tmp / "first", tmp)
    config["counts"] = {
        "path": str(tmp / "first" / worker.COUNTS),
        "sha256": first["counts_sha256"],
    }
    config["bags"] = None
    again = worker.run(config)
    assert again["cohorts"] == first["cohorts"]
    config["counts"]["sha256"] = "0" * 64
    with pytest.raises(ValueError, match="Checksum mismatch"):
        worker.run(config)


def test_lab_arm_needs_a_pinned_development_only_table(saved):
    config, (ids, *_), _, tmp = saved
    rng = np.random.default_rng(3)
    config["lab_fraction"] = lab_table(tmp / "lab.csv", ids, rng)
    aggregate = worker.run(config)
    assert aggregate["arms"] == [worker.MASK, worker.LAB, worker.BOTH]
    assert aggregate["decision_arm"] == worker.BOTH
    assert aggregate["lab_fraction"]["status"] == "pinned"
    checks = aggregate["cohorts"]["grouped_oof_1428"]["lab_fraction_checks"]
    assert checks["recorded"] < checks["slides"]
    assert set(checks["missing_by_recorded_sign"]) <= {
        "recorded_low_risk",
        "recorded_high_risk",
    }
    assert set(checks["missing_by_source_workbook"]) == {"wb-a", "wb-b"}
    heads = aggregate["covariate_heads"][worker.BOTH][0]
    assert {"mask_fraction", "lab_fraction_imputed", "lab_fraction_missing"} <= set(
        heads
    )
    assert PRIVATE not in json.dumps(aggregate, allow_nan=False)
    # A table that names a slide outside the development roster is refused.
    config["lab_fraction"] = lab_table(tmp / "extra.csv", ids, rng, extra="other-slide")
    with pytest.raises(ValueError, match="exactly the development roster"):
        worker.run(config)
    # So is a table without a pinned digest, or one whose digest differs.
    config["lab_fraction"] = {"path": str(tmp / "lab.csv"), "sha256": None}
    with pytest.raises(ValueError, match="pinned SHA-256"):
        worker.run(config)
    config["lab_fraction"]["sha256"] = "f" * 64
    with pytest.raises(ValueError, match="Checksum mismatch"):
        worker.run(config)


def test_tampered_e563_artifact_or_manifest_is_refused(saved):
    config, *_ = saved
    path = f"{config['e563']['directory']}/predictions.private.npz"
    with open(path, "ab") as stream:
        stream.write(b"tampered")
    with pytest.raises(ValueError, match="digest mismatch"):
        worker.run(config)
    config["e563"]["manifest_sha256"] = "0" * 64
    with pytest.raises(ValueError, match="pinned digest"):
        worker.run(config)


def test_replay_rejects_saved_scores_off_by_more_than_the_tolerance(saved):
    config, (_, splits, families, folds, target, x), *_ = saved
    train, val = np.flatnonzero(splits == "train"), np.flatnonzero(splits == "val")
    with np.load(f"{config['e563']['directory']}/predictions.private.npz") as data:
        predictions = {c: data[f"h1_residual90__{c}"].copy() for c in worker.COHORTS}
    worker.replay(
        x, target, families, folds, train, val, predictions, config["witnesses"]
    )
    predictions["grouped_oof_1428"][0] += 1e-9
    with pytest.raises(ValueError, match="grouped_oof_1428 replay failed"):
        worker.replay(
            x, target, families, folds, train, val, predictions, config["witnesses"]
        )


def test_replay_gate_runs_before_the_bags_are_read(saved):
    config, *_ = saved
    config["witnesses"]["validation_304"]["auroc"] += 1e-6
    config["bags"] = None  # Reading bags would fail; the witness check fails first.
    with pytest.raises(ValueError, match="differs from the validation_304 witness"):
        worker.run(config)


# ------------------------------------------------------------------ counts


def test_count_gates_refuse_capped_or_inconsistent_counts():
    splits = np.array(["train"] * 98 + ["val"] * 2)
    tissue = np.arange(5000, 5100)
    cm5 = tissue // 2
    report = worker.check_counts(
        {"cm5_residual90": cm5, "tissue_residual90": tissue}, splits
    )
    assert report["tissue_residual90"]["slides_above_3000"] == 100
    capped = tissue.copy()
    capped[:2] = worker.CAP
    with pytest.raises(ValueError, match="pile up"):
        worker.check_counts(
            {"cm5_residual90": np.minimum(cm5, 2000), "tissue_residual90": capped},
            splits,
        )
    one = capped.copy()
    one[1] = 4000
    worker.check_counts(
        {"cm5_residual90": np.minimum(cm5, 2000), "tissue_residual90": one}, splits
    )
    with pytest.raises(ValueError, match="exceeds its tissue"):
        worker.check_counts(
            {"cm5_residual90": tissue + 1, "tissue_residual90": tissue}, splits
        )
    with pytest.raises(ValueError, match="both residual90 bags"):
        worker.check_counts(
            {"cm5_residual90": cm5 * 0, "tissue_residual90": tissue}, splits
        )


def test_a_cm5_tile_outside_the_tissue_bag_stops_the_count(tmp_path, monkeypatch):
    ids = ["a", "b"]
    roster = {"a": {"split": "train"}, "b": {"split": "val"}}
    bags = {}
    for bag in worker.BAGS:
        bags[bag] = {"uris": {}}
        for scope in ("train", "val"):
            (tmp_path / bag / scope).mkdir(parents=True)
            bags[bag]["uris"][scope] = str(tmp_path / bag / scope)
    grid = np.array([[0, 0], [112, 0], [224, 0]])
    for slide, scope in (("a", "train"), ("b", "val")):
        write_bag(tmp_path / "tissue_residual90" / scope / f"{slide}.parquet", grid)
    write_bag(tmp_path / "cm5_residual90" / "train" / "a.parquet", grid[:2])
    write_bag(tmp_path / "cm5_residual90" / "val" / "b.parquet", np.array([[336, 0]]))
    monkeypatch.setattr(worker, "refuse_unpublished", lambda bags: None)
    with pytest.raises(ValueError, match="1 CM5 tiles on 1 slides"):
        worker.count_bags(bags, ids, roster, tmp_path)


def test_published_uris_must_name_train_and_validation_archives():
    run = "0" * 32
    good = {
        "cm5": {
            "uris": {
                s: f"mlflow-artifacts:/3/{run}/artifacts/embeddings_{s}"
                for s in ("train", "val")
            }
        }
    }
    worker.refuse_unpublished(good)
    bad = json.loads(json.dumps(good))
    bad["cm5"]["uris"]["val"] = f"mlflow-artifacts:/3/{run}/artifacts/embeddings_test"
    with pytest.raises(ValueError, match="unpublished or unexpected"):
        worker.refuse_unpublished(bad)


# ------------------------------------------------------------------ scoring


def test_no_covariates_reproduce_dual_predictions_exactly():
    ids, *_, target, x = synthetic()
    x = x.astype(np.float64)
    gram = x @ x.T
    fit, held = np.arange(0, 80), np.arange(80, 120)
    expected, *_ = dual_predictions(gram, target, fit, held, worker.ALPHA)
    scores, weights, *_ = worker.augmented_scores(
        gram, np.empty((len(ids), 0)), target, fit, held
    )
    assert np.max(np.abs(scores - expected[:, 0])) <= 1e-12
    assert weights.shape == (0,)


def test_covariate_weight_equals_the_primal_ridge_on_the_augmented_design():
    ids, *_, target, x = synthetic()
    rng = np.random.default_rng(5)
    x = x.astype(np.float64)
    gram = x @ x.T
    raw = np.column_stack(
        (rng.uniform(0.2, 0.9, len(ids)), target + rng.normal(size=len(ids)))
    )
    fit, held = np.arange(0, 90), np.arange(90, 120)
    scores, weights, center, scale = worker.augmented_scores(
        gram, raw, target, fit, held
    )
    xc = x - x[fit].mean(axis=0)
    energy = (xc[fit] ** 2).sum(axis=1).mean()
    design = np.column_stack((xc / np.sqrt(energy), (raw - center) / scale))
    yc = target[fit] - target[fit].mean()
    a = design[fit]
    beta = np.linalg.solve(a.T @ a + worker.ALPHA[0] * np.eye(a.shape[1]), a.T @ yc)
    primal = design[held] @ beta + target[fit].mean()
    assert np.allclose(weights, beta[-2:], atol=1e-8)
    assert np.allclose(scores, primal, atol=1e-8)
    assert np.allclose(center, raw[fit].mean(axis=0)) and np.allclose(
        scale, raw[fit].std(axis=0)
    )


def test_imputation_and_scaling_use_fit_rows_only():
    ids, splits, families, folds, target, x = synthetic()
    x = x.astype(np.float64)
    gram = x @ x.T
    train = np.flatnonzero(splits == "train")
    val = np.flatnonzero(splits == "val")
    rng = np.random.default_rng(7)
    mask = rng.uniform(0.1, 0.9, len(ids))
    lab = rng.uniform(20, 90, len(ids))
    lab[::5] = np.nan
    base, _ = worker.score_arm(
        worker.BOTH, gram, target, families, folds, train, val, mask, lab
    )
    # Moving the labels and covariates of fold 3 cannot move fold 3's own scores.
    held = train[folds[train] == 3]
    target2, mask2, lab2 = target.copy(), mask.copy(), lab.copy()
    target2[held] *= -5
    mask2[held] = 0.01
    lab2[held] = np.where(np.isnan(lab2[held]), 33.0, np.nan)
    again, _ = worker.score_arm(
        worker.BOTH, gram, target2, families, folds, train, val, mask2, lab2
    )
    local = folds[train] == 3
    oof = "grouped_oof_1428"
    assert not np.allclose(
        base[oof][local], again[oof][local]
    )  # own covariates move it
    changed, _ = worker.score_arm(
        worker.BOTH, gram, target2, families, folds, train, val, mask, lab
    )
    assert np.allclose(base[oof][local], changed[oof][local], atol=1e-10)
    # Validation covariates never enter the validation head's fit.
    mask3 = mask.copy()
    mask3[val] = 0.5
    third, heads = worker.score_arm(
        worker.MASK, gram, target, families, folds, train, val, mask3, lab
    )
    first, heads0 = worker.score_arm(
        worker.MASK, gram, target, families, folds, train, val, mask, lab
    )
    assert heads[-1]["mask_fraction"] == heads0[-1]["mask_fraction"]
    assert np.allclose(third[oof], first[oof])


def test_missing_indicator_is_dropped_when_constant_on_the_fit_rows():
    mask = np.linspace(0.1, 0.9, 10)
    lab = np.linspace(10, 90, 10)
    lab[8:] = np.nan
    raw, names = worker.covariates(worker.LAB, mask, lab, np.arange(8))
    assert names == ["lab_fraction_imputed", "lab_fraction_missing"]
    assert np.allclose(raw[8:, 0], np.median(lab[:8]))
    assert raw[:8, 1].std() == 0  # weight zero in augmented_scores
    with pytest.raises(ValueError, match="no recorded"):
        worker.covariates(worker.LAB, mask, lab, np.arange(8, 10))


def test_decision_rule_needs_gain_with_ci_above_zero_and_mae_not_worse():
    good = {
        "delta_auroc": 0.006,
        "delta_auroc_ci": [0.001, 0.011],
        "delta_index_mae": -0.001,
        "delta_index_mae_ci": [-0.002, -0.0001],
    }
    assert worker.decision(good)["go"]
    for key, value in (
        ("delta_auroc", 0.0049),
        ("delta_auroc_ci", [0.0, 0.01]),
        ("delta_index_mae_ci", [-0.002, 0.0005]),
    ):
        assert not worker.decision(good | {key: value})["go"], key


# ------------------------------------------------------------------ manifest


def walk(value):
    if isinstance(value, dict):
        for key, item in value.items():
            yield key, item
            yield from walk(item)
    elif isinstance(value, list):
        for item in value:
            yield from walk(item)


def payload_files(job):
    env = {
        e["name"]: e["value"]
        for e in job["spec"]["template"]["spec"]["containers"][0]["env"]
    }
    assert len(env[PAYLOAD_ENV]) < PAYLOAD_LIMIT
    return json.loads(gzip.decompress(base64.b64decode(env[PAYLOAD_ENV])))


def test_offline_manifest_is_reproducible_and_follows_the_cluster_rules():
    job = render()
    assert (ROOT / MANIFEST).read_text() == json.dumps(job, indent=2) + "\n"
    assert job["metadata"]["name"] == JOB and len(JOB) <= 63
    assert job["metadata"]["namespace"] == "rationai-jobs-ns"
    keys = {key for key, _ in walk(job)}
    assert "activeDeadlineSeconds" not in keys
    assert "ephemeral-storage" not in keys
    assert "sizeLimit" not in keys
    assert not any("gpu" in key.lower() for key in keys)
    assert job["spec"]["backoffLimit"] == 0
    pod = job["spec"]["template"]["spec"]
    assert pod["volumes"][1]["emptyDir"] == {}
    container = pod["containers"][0]
    assert container["resources"]["requests"] == container["resources"]["limits"]
    mounts = container["volumeMounts"]
    inputs = [m for m in mounts if m["mountPath"].startswith("/fit-input")]
    assert all(m["readOnly"] for m in inputs)
    assert not any(m["mountPath"] == LAB_INPUT for m in mounts)
    e563_root = "mammaprint/magnification-mask-screen/mammaprint-e563-h1-l1-cm5-residual90-ridge-20261210/"
    shared = {
        m["mountPath"]: m["subPath"]
        for m in inputs
        if m["mountPath"].startswith(E563_INPUT)
    }
    assert shared == {
        f"{E563_INPUT}/{name}": e563_root + name
        for name in ("manifest.json", *worker.E563_FILES)
    }
    output = [m for m in mounts if m["mountPath"] == "/fit-output"]
    assert output == [
        {
            "name": "results",
            "mountPath": "/fit-output",
            "subPath": "mammaprint/magnification-mask-screen",
        }
    ]
    files = payload_files(job)
    config = json.loads(files[CONFIG_NAME])
    assert "lab_fraction" not in config and "counts" not in config
    for bag in worker.BAGS:
        uris = config["bags"][bag]["uris"]
        assert set(uris) == {"train", "val"}
        assert not any("test" in uri for uri in uris.values())
        worker.refuse_unpublished({bag: {"uris": uris}})
    recorded = json.loads((ROOT / WITNESS).read_bytes())
    assert config["e563"]["manifest_sha256"] == recorded["manifest_sha256"]
    assert config["witnesses"]["grouped_oof_1428"]["auroc"] == 0.8579017264276227
    assert "scripts/ml/run_e577_h1_tumour_fraction.py" in files
    annotations = job["metadata"]["annotations"]
    assert annotations["mammaprint.rationai.org/lab-fraction"] == "blocked"
    assert (
        annotations["mammaprint.rationai.org/source-payload-sha256"]
        == hashlib.sha256(
            base64.b64decode(
                container["env"][
                    [e["name"] for e in container["env"]].index(PAYLOAD_ENV)
                ]["value"]
            )
        ).hexdigest()
    )


def test_lab_follow_up_job_needs_pinned_digests():
    job = render("a" * 64, "b" * 64)
    assert job["metadata"]["name"] == LAB_JOB and len(LAB_JOB) <= 63
    config = json.loads(payload_files(job)[CONFIG_NAME])
    assert config["lab_fraction"] == {"path": LAB_INPUT, "sha256": "a" * 64}
    assert config["counts"]["sha256"] == "b" * 64
    mounts = job["spec"]["template"]["spec"]["containers"][0]["volumeMounts"]
    lab = [m for m in mounts if m["mountPath"] == LAB_INPUT]
    assert lab and lab[0]["readOnly"]
    with pytest.raises(ValueError, match="lowercase SHA-256"):
        render("not-a-digest")
    with pytest.raises(ValueError, match="only by the lab follow-up"):
        render(None, "b" * 64)
