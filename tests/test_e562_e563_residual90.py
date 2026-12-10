"""Synthetic tests for the E562 residual90 filter and the E563 residual90 ridge."""

import base64
import gzip
import json

import numpy as np
import pandas as pd
import pyarrow as pa
import pyarrow.parquet as pq
import pytest

from scripts.ml import render_e563_h1_residual90_ridge_job as render563
from scripts.ml import run_e563_h1_residual90_ridge as e563
from scripts.preprocessing import filter_e562_h1_l1_cm5_residual90 as e562
from scripts.preprocessing import render_e562_h1_residual90_filter_job as render562


WIDTH = 4


def bag(xs, ys, seed=0, width=WIDTH):
    rng = np.random.default_rng(seed)
    vectors = rng.normal(size=(len(xs), width)).astype(np.float32)
    return pa.table(
        {
            "x": pa.array(xs, pa.int64()),
            "y": pa.array(ys, pa.int64()),
            "embedding": pa.array(list(vectors), pa.list_(pa.float32())),
        }
    ), vectors


def scores_for(xs, ys, residual, dtype=np.float32):
    return pd.DataFrame(
        {"x": xs, "y": ys, "residual_overlap": np.asarray(residual, dtype=dtype)}
    )


XS = [0, 224, 448, 672, 896]
YS = [0, 0, 224, 224, 448]
RESIDUAL = [0.95, 0.90, 0.2, 0.91, 1.0]  # the tile at exactly 0.90 is dropped


def card(xs, ys):
    return pd.DataFrame({"x": xs, "y": ys})


# ------------------------------------------------------------------ E562


def test_filter_keeps_strictly_greater_tiles_and_original_vectors():
    table, vectors = bag(XS, YS)
    filtered, counts = e562.filter_bag(
        table,
        scores_for(XS, YS, RESIDUAL),
        card([0, 672, 896], [0, 224, 448]),
        width=WIDTH,
    )
    assert filtered["x"].to_pylist() == [0, 672, 896]
    kept = np.stack(filtered["embedding"].to_pylist())
    assert np.array_equal(kept, vectors[[0, 3, 4]])
    assert counts == {
        "parent_tiles": 5,
        "kept_tiles": 3,
        "card_tiles": 3,
        "tiles_at_cutoff": 1,
    }


def test_filter_is_independent_of_row_order():
    table, vectors = bag(XS, YS)
    order = [4, 2, 0, 3, 1]
    shuffled = scores_for(
        [XS[i] for i in order], [YS[i] for i in order], [RESIDUAL[i] for i in order]
    )
    filtered, _ = e562.filter_bag(
        table, shuffled, card([0, 672, 896], [0, 224, 448]), width=WIDTH
    )
    assert np.array_equal(np.stack(filtered["embedding"].to_pylist()), vectors[[0, 3, 4]])


@pytest.mark.parametrize(
    "card_xy",
    [
        card([0, 672], [0, 224]),  # card holds fewer tiles
        card([0, 672, 896, 224], [0, 224, 448, 0]),  # card keeps the tile at 0.90
        card([0, 672, 999], [0, 224, 448]),  # same count, different coordinate
    ],
)
def test_count_or_coordinate_mismatch_with_the_card_fails(card_xy):
    table, _ = bag(XS, YS)
    with pytest.raises(e562.FilterError, match="differ from the Virchow2"):
        e562.filter_bag(table, scores_for(XS, YS, RESIDUAL), card_xy, width=WIDTH)


def test_absent_card_bag_is_accepted_only_when_nothing_is_kept():
    table, _ = bag(XS[:2], YS[:2])
    empty, counts = e562.filter_bag(
        table, scores_for(XS[:2], YS[:2], [0.5, 0.9]), None, width=WIDTH
    )
    assert empty.num_rows == 0 and counts["kept_tiles"] == 0
    with pytest.raises(e562.FilterError):
        e562.filter_bag(table, scores_for(XS[:2], YS[:2], [0.95, 0.9]), None, width=WIDTH)


def test_scored_and_embedded_coordinates_must_agree():
    table, _ = bag(XS, YS)
    with pytest.raises(e562.FilterError, match="coordinate sets differ"):
        e562.filter_bag(
            table, scores_for(XS[:-1], YS[:-1], RESIDUAL[:-1]), card(XS[:1], YS[:1]), width=WIDTH
        )
    with pytest.raises(e562.FilterError, match="coordinate sets differ"):
        e562.filter_bag(
            table,
            scores_for([*XS, 5000], [*YS, 0], [*RESIDUAL, 0.99]),
            card([0, 672, 896, 5000], [0, 224, 448, 0]),
            width=WIDTH,
        )


def test_vector_contract_and_score_validity():
    wide, _ = bag(XS, YS, width=WIDTH + 1)
    with pytest.raises(e562.FilterError, match="width"):
        e562.filter_bag(wide, scores_for(XS, YS, RESIDUAL), card(XS, YS), width=WIDTH)
    double = pa.table(
        {
            "x": XS,
            "y": YS,
            "embedding": pa.array([[0.0] * WIDTH] * 5, pa.list_(pa.float64())),
        }
    )
    with pytest.raises(e562.FilterError, match="float32"):
        e562.check_vectors(double, WIDTH, "bag")
    table, _ = bag(XS, YS)
    with pytest.raises(e562.FilterError, match="Residual scores"):
        e562.filter_bag(
            table, scores_for(XS, YS, [0.95, np.nan, 0.2, 0.91, 1.0]), card(XS, YS), width=WIDTH
        )
    with pytest.raises(e562.FilterError, match="Residual scores"):
        e562.filter_bag(
            table, scores_for(XS, YS, [0.95, 1.5, 0.2, 0.91, 1.0]), card(XS, YS), width=WIDTH
        )


def test_float32_scores_just_above_the_cutoff_are_kept():
    above = np.nextafter(np.float32(0.9), np.float32(1.0))
    scores = scores_for(XS[:2], YS[:2], [above, np.float32(0.9)])
    assert e562.parent_keep(scores).tolist() == [True, False]


def test_published_config_refuses_placeholders_and_other_rules():
    config = json.loads(render562_config())
    e562.refuse_placeholders(config)
    broken = json.loads(json.dumps(config))
    broken["h1_archive"]["uri"] = "mlflow-artifacts:/3/<run_id>/artifacts/embeddings"
    with pytest.raises(e562.FilterError, match="not a published"):
        e562.refuse_placeholders(broken)
    broken = json.loads(json.dumps(config))
    broken["comparison"] = ">="
    with pytest.raises(e562.FilterError, match="residual_overlap > 0.90"):
        e562.refuse_placeholders(broken)


def render562_config():
    job = render562.render()
    payload = job["metadata"]["annotations"]
    assert payload["mammaprint.rationai.org/scope"].endswith("0.90")
    value = next(
        e["value"]
        for e in job["spec"]["template"]["spec"]["containers"][0]["env"]
        if e["name"] == "MAMMAPRINT_MASK_SCREEN_PAYLOAD"
    )
    files = json.loads(gzip.decompress(base64.b64decode(value)))
    return files["screen-config.json"]


class FakeClient:
    def __init__(self):
        self.uploads = []

    def log_artifact(self, run_id, path, artifact_path):
        self.uploads.append((artifact_path, path))


def local_sources(tmp_path, parent_residual, card_rows):
    table, _ = bag(XS, YS)
    dirs = {name: tmp_path / name for name in ("parent", "card", "h1")}
    for directory in dirs.values():
        directory.mkdir()
    pq.write_table(table, dirs["h1"] / "ABC123.parquet")
    pq.write_table(
        pa.Table.from_pandas(scores_for(XS, YS, parent_residual), preserve_index=False),
        dirs["parent"] / "ABC123.parquet",
    )
    if card_rows is not None:
        pq.write_table(
            pa.Table.from_pandas(card(*card_rows), preserve_index=False),
            dirs["card"] / "ABC123.parquet",
        )
    return {
        key: e562.open_source(str(directory)) for key, directory in dirs.items()
    } | {"h1": e562.open_source(str(dirs["h1"]))}


def test_process_slide_publishes_to_all_and_split_directories(tmp_path):
    sources = local_sources(tmp_path, RESIDUAL, ([0, 672, 896], [0, 224, 448]))
    stage = tmp_path / "stage"
    stage.mkdir()
    # process_slide asks the H1 bag for the full vector width, so use the test width.
    original = e562.WIDTH
    e562.WIDTH = WIDTH
    try:
        client = FakeClient()
        config = {"cutoff": 0.9, "publication": {"prefix": "prefix"}}
        row = e562.process_slide(
            "ABC123", "val", config, sources, tmp_path, stage, client, "run"
        )
    finally:
        e562.WIDTH = original
    assert [part for part, _ in client.uploads] == [
        "prefix/embeddings",
        "prefix/embeddings_val",
    ]
    assert (row["kept_tiles"], row["card_tiles"], row["published"]) == (3, 3, True)
    assert len(row["sha256"]) == 64
    summary = e562.aggregate([row])
    assert summary["totals"]["kept_tiles"] == 3
    assert summary["per_slide_kept_equals_virchow2_card"] is True
    assert "ABC123" not in json.dumps(summary)


def test_process_slide_fails_when_the_card_count_differs(tmp_path):
    sources = local_sources(tmp_path, RESIDUAL, ([0, 672], [0, 224]))
    stage = tmp_path / "stage"
    stage.mkdir()
    original = e562.WIDTH
    e562.WIDTH = WIDTH
    try:
        with pytest.raises(e562.FilterError, match="differ from the Virchow2"):
            e562.process_slide(
                "ABC123",
                "train",
                {"cutoff": 0.9, "publication": {"prefix": "p"}},
                sources,
                tmp_path,
                stage,
                FakeClient(),
                "run",
            )
    finally:
        e562.WIDTH = original


# ------------------------------------------------------------------ E563


def synthetic(n_families=40, per_family=3, seed=0):
    rng = np.random.default_rng(seed)
    families = np.repeat([f"2024/{i}" for i in range(n_families)], per_family)
    fold_by_family = {f: 1 + i % 5 for i, f in enumerate(dict.fromkeys(families))}
    folds = np.array([fold_by_family[f] for f in families])
    latent = rng.normal(size=len(families))
    target = np.where(latent > 0, 1, -1) * (0.05 + np.abs(latent)) * 0.3
    x = rng.normal(size=(len(families), 6))
    x[:, 0] += 3 * latent
    return families, folds, target, x


def test_placeholder_and_test_uris_are_refused():
    published = {
        "uris": {
            "train": "mlflow-artifacts:/3/" + "a" * 32 + "/artifacts/x/embeddings_train",
            "val": "mlflow-artifacts:/3/" + "a" * 32 + "/artifacts/x/embeddings_val",
        }
    }
    e563.refuse_unpublished({"arm": published})
    placeholder = {
        "uris": {
            "train": "mlflow-artifacts:/3/<run_id>/artifacts/x/embeddings_train",
            "val": published["uris"]["val"],
        }
    }
    with pytest.raises(ValueError, match="unpublished"):
        e563.refuse_unpublished({"arm": placeholder})
    test_uri = {
        "uris": {
            "train": "mlflow-artifacts:/3/" + "a" * 32 + "/artifacts/x/test/embeddings_train",
            "val": published["uris"]["val"],
        }
    }
    with pytest.raises(ValueError, match="unpublished"):
        e563.refuse_unpublished({"arm": test_uri})


def test_grouped_oof_folds_are_nested_and_leak_free():
    families, folds, target, x = synthetic()
    gram = x @ x.T
    base = e563.grouped_oof(gram, target, families, folds)
    changed = target.copy()
    changed[folds == 3] = -changed[folds == 3] * 7
    again = e563.grouped_oof(gram, changed, families, folds)
    assert np.allclose(base[folds == 3], again[folds == 3], atol=1e-10)
    assert not np.allclose(base[folds != 3], again[folds != 3])
    # A family that spans two original folds is purged from the fit of each.
    families = families.copy()
    families[np.flatnonzero(folds == 2)[0]] = families[np.flatnonzero(folds == 1)[0]]
    scores = e563.grouped_oof(gram, target, families, folds)
    assert np.isfinite(scores).all()


def test_validation_refit_excludes_overlapping_families():
    families, folds, target, x = synthetic()
    train = np.arange(0, 90)
    val = np.arange(90, 120)
    families = families.copy()
    families[val[0]] = families[train[0]]
    out = e563.score_cohorts(x, target, families, folds, train, val)
    assert out["grouped_oof_1428"].shape == (90,)
    assert out["validation_304"].shape == (30,)
    changed = target.copy()
    changed[train[families[train] == families[val[0]]]] += 5
    again = e563.score_cohorts(x, changed, families, folds, train, val)
    # The overlapping family was purged, so its labels cannot move validation scores.
    assert np.allclose(out["validation_304"], again["validation_304"], atol=1e-9)


def test_head_matches_dual_scores():
    _, _, target, x = synthetic()
    train = np.arange(len(target))
    weights, bias, energy, delta = e563.affine_head(x, target, train)
    assert delta <= e563.TOL and energy > 0
    assert weights.shape == (x.shape[1],) and np.isfinite(bias)


def test_pooling_matches_the_slide_mean_and_hashes_the_tile_set(tmp_path):
    roster = {
        "a": {"split": "train"},
        "b": {"split": "train"},
        "c": {"split": "val"},
    }
    expected = {}
    for split, stems in (("train", ["a", "b"]), ("val", ["c"])):
        directory = tmp_path / split
        directory.mkdir()
        for index, stem in enumerate(stems):
            table, vectors = bag(XS[: 3 + index], YS[: 3 + index], seed=index + len(stem))
            pq.write_table(table, directory / f"{stem}.parquet")
            expected[stem] = vectors.astype(np.float64).mean(axis=0)
    spec = {
        "width": WIDTH,
        "uris": {"train": str(tmp_path / "train"), "val": str(tmp_path / "val")},
    }
    scratch = tmp_path / "scratch"
    scratch.mkdir()
    means, counts, coordinate_sha, receipts = e563.pool_arm(spec, ["a", "b", "c"], roster, scratch)
    for position, stem in enumerate("abc"):
        assert np.allclose(means[position], expected[stem], atol=1e-6)
    assert counts.tolist() == [3, 4, 3]
    assert len(coordinate_sha) == 64 and receipts["train"]["members"] == 2
    # A bag with another vector width is refused.
    other = {"width": WIDTH + 2, "uris": spec["uris"]}
    with pytest.raises(ValueError, match="width differs"):
        e563.pool_arm(other, ["a", "b", "c"], roster, scratch)


def test_matched_tile_sets_and_parent_subset_are_enforced():
    counts = {
        "h1_residual90": np.array([3, 4]),
        "virchow2_residual90": np.array([3, 4]),
    }
    digests = {"h1_residual90": "x", "virchow2_residual90": "x"}
    result = e563.check_matched(counts, digests, np.array([3, 5]))
    assert result["residual90_tiles"] == 7 and result["slides_with_removed_tiles"] == 1
    with pytest.raises(ValueError, match="coordinates differ"):
        e563.check_matched(counts, {**digests, "virchow2_residual90": "y"}, np.array([3, 5]))
    with pytest.raises(ValueError, match="counts differ"):
        e563.check_matched(
            {**counts, "virchow2_residual90": np.array([3, 3])}, digests, np.array([3, 5])
        )
    with pytest.raises(ValueError, match="within the parent"):
        e563.check_matched(counts, digests, np.array([3, 3]))


def test_paired_bootstrap_is_zero_for_identical_scores_and_signed_for_a_better_arm():
    families, _, target, x = synthetic(n_families=60)
    draws = e563.stratified_record_draws(target >= 0, families, 200, e563.SEED)
    rng = np.random.default_rng(1)
    good = target + rng.normal(scale=0.05, size=len(target))
    bad = rng.normal(size=len(target))
    same = e563.paired_contrast(target, good, good, draws)
    assert same["delta_auroc"] == 0 and same["delta_auroc_ci"] == [0.0, 0.0]
    assert same["delta_index_mae_ci"] == [0.0, 0.0]
    better = e563.paired_contrast(target, good, bad, draws)
    assert better["delta_auroc"] > 0 and better["delta_auroc_ci"][0] > 0
    assert better["delta_index_mae"] < 0 and better["delta_index_mae_ci"][1] < 0
    # The same seed gives the same draws for every arm and contrast.
    again = e563.stratified_record_draws(target >= 0, families, 200, e563.SEED)
    assert e563.draw_digest(draws) == e563.draw_digest(again)


def test_arm_metrics_count_strong_cases_at_the_zero_cutoff():
    target = np.array([-0.5, -0.4, -0.1, 0.1, 0.4, 0.5])
    score = np.array([0.1, -0.2, 0.3, -0.3, -0.1, 0.2])
    metrics = e563.arm_metrics(target, score)
    assert metrics["strong_high_risk_eligible"] == 2
    assert metrics["strong_high_risk_misses"] == 1
    assert metrics["strong_low_risk_eligible"] == 2
    assert metrics["strong_low_risk_flags"] == 1
    assert metrics["wrong_signs"] == 4


def test_parity_gate_rejects_a_different_replay():
    target = np.array([-0.4, 0.4, -0.2, 0.2])
    with pytest.raises(ValueError, match="replay failed"):
        e563.verify_replay("grouped_oof_1428", target, np.array([-1.0, 1.0, -1.0, 1.0]))


# ------------------------------------------------------------------ manifests


def walk(value):
    if isinstance(value, dict):
        for key, item in value.items():
            yield key, item
            yield from walk(item)
    elif isinstance(value, list):
        for item in value:
            yield from walk(item)


def assert_manifest_rules(job):
    pairs = list(walk(job))
    keys = {key for key, _ in pairs}
    assert "activeDeadlineSeconds" not in keys
    spec = job["spec"]
    assert "activeDeadlineSeconds" not in spec
    pod = spec["template"]["spec"]
    assert "activeDeadlineSeconds" not in pod
    for resources in pod["containers"][0]["resources"].values():
        assert "ephemeral-storage" not in resources
        assert not any("gpu" in name.lower() for name in resources)
    for volume in pod["volumes"]:
        if "emptyDir" in volume:
            assert "sizeLimit" not in volume["emptyDir"], volume
    assert job["metadata"]["namespace"] == "rationai-jobs-ns"
    assert (
        job["metadata"]["annotations"]["mammaprint.rationai.org/target-context"]
        == "kubas-cluster"
    )
    assert pod["containers"][0]["resources"]["limits"] == pod["containers"][0]["resources"]["requests"]
    mounts = {m["mountPath"] for m in pod["containers"][0]["volumeMounts"]}
    assert "/scratch" in mounts
    assert spec["backoffLimit"] == 0
    assert not any(key == "nvidia.com/gpu" for key, _ in pairs)


def test_e562_manifest_follows_the_cluster_rules():
    job = render562.render()
    assert_manifest_rules(job)
    assert job["spec"]["template"]["spec"]["containers"][0]["resources"]["requests"] == {
        "cpu": "4",
        "memory": "8Gi",
    }
    command = job["spec"]["template"]["spec"]["containers"][0]["args"][0]
    assert "scripts.preprocessing.filter_e562_h1_l1_cm5_residual90" in command
    assert "--require" not in command


def test_e563_manifest_follows_the_cluster_rules_and_marks_draft_status(tmp_path):
    virchow_card = render563.CARDS["virchow2_residual90"][0]
    path = tmp_path / virchow_card
    path.parent.mkdir(parents=True)
    path.write_bytes((render563.ROOT / virchow_card).read_bytes())

    job = render563.render(root=tmp_path)
    assert_manifest_rules(job)
    annotations = job["metadata"]["annotations"]
    assert annotations["mammaprint.rationai.org/input-cards-published"] == "false"
    assert annotations["mammaprint.rationai.org/card-sha256-virchow2-residual90"] != "pending"
    with pytest.raises(ValueError, match="not published"):
        render563.render(require_published=True, root=tmp_path)


def test_e563_renders_published_uris_from_a_card(tmp_path, monkeypatch):
    run = "b" * 32
    path = tmp_path / render563.CARDS["h1_residual90"][0]
    path.parent.mkdir(parents=True)
    path.write_text(
        "uris:\n"
        + "".join(
            f'  {scope}: "mlflow-artifacts:/3/{run}/artifacts/p/embeddings_{scope}"\n'
            for scope in ("train", "val")
        )
    )
    uris, checksum = render563.card_uris("h1_residual90", tmp_path)
    assert run in uris["train"] and len(checksum) == 64


class RecordingClient:
    """Minimal MLflow client double that records uploads and lists them back."""

    def __init__(self):
        self.files = {}
        self.status = None
        self.run_id = "c" * 32

    def create_run(self, experiment, tags, run_name):
        info = type(
            "Info",
            (),
            {
                "run_id": self.run_id,
                "experiment_id": experiment,
                "artifact_uri": f"mlflow-artifacts:/{experiment}/{self.run_id}/artifacts",
            },
        )
        return type("Run", (), {"info": info})()

    def get_run(self, run_id):
        return self.create_run("3", {}, "")

    def log_artifact(self, run_id, path, artifact_path):
        import pathlib

        target = pathlib.Path(path)
        self.files[f"{artifact_path}/{target.name}"] = target.stat().st_size

    def list_artifacts(self, run_id, part):
        return [
            type("Item", (), {"path": key, "is_dir": False, "file_size": size})()
            for key, size in self.files.items()
            if key.rsplit("/", 1)[0] == part
        ]

    def set_terminated(self, run_id, status="FINISHED"):
        self.status = status


def test_run_publishes_all_split_inventories_and_reports_aggregates(tmp_path, monkeypatch):
    monkeypatch.setattr(e562, "refuse_placeholders", lambda config: None)
    monkeypatch.setattr(e562, "WIDTH", WIDTH)
    dirs = {name: tmp_path / name for name in ("parent", "card", "h1")}
    stems = {"s1": "train", "s2": "val", "s3": "test"}
    for directory in dirs.values():
        directory.mkdir()
    for stem in stems:
        table, _ = bag(XS, YS, seed=len(stem))
        pq.write_table(table, dirs["h1"] / f"{stem}.parquet")
        pq.write_table(
            pa.Table.from_pandas(scores_for(XS, YS, RESIDUAL), preserve_index=False),
            dirs["parent"] / f"{stem}.parquet",
        )
        pq.write_table(
            pa.Table.from_pandas(card([0, 672, 896], [0, 224, 448]), preserve_index=False),
            dirs["card"] / f"{stem}.parquet",
        )
    mapping = tmp_path / "mapping.csv"
    mapping.write_text(
        "path,split\n" + "".join(f"/x/{s}.svs,{sp}\n" for s, sp in stems.items())
    )
    config = {
        "h1_archive": {"uri": str(dirs["h1"])},
        "parent_scores": {"uri": str(dirs["parent"])},
        "virchow_residual90": {"uri": str(dirs["card"])},
        "mapping": {"path": str(mapping)},
        "cutoff": 0.9,
        "publication": {"prefix": "pre"},
        "expected": {"slides": 3, "parent_tiles": 15},
    }
    scratch = tmp_path / "scratch"
    client = RecordingClient()
    summary = e562.run(config, tmp_path / "state", scratch, 2, client=client)
    assert client.status == "FINISHED"
    assert summary["totals"]["kept_tiles"] == 9 and summary["totals"]["parent_tiles"] == 15
    assert summary["per_split"]["test"]["slides_published"] == 1
    assert sorted(client.files) == sorted(
        [f"pre/embeddings/{s}.parquet" for s in stems]
        + [f"pre/embeddings_{sp}/{s}.parquet" for s, sp in stems.items()]
        + ["metadata/filter_manifest.json", "metadata/slide_counts.json"]
    )
    # A second call resumes from the journal, publishes no slide again and verifies inventories.
    before = dict(client.files)
    resumed = e562.run(config, tmp_path / "state", scratch, 2, client=client)
    assert resumed["totals"] == summary["totals"]
    assert {k: v for k, v in client.files.items() if k.startswith("pre/")} == {
        k: v for k, v in before.items() if k.startswith("pre/")
    }


def test_e563_run_end_to_end_on_synthetic_slides(tmp_path, monkeypatch):
    families, folds, target, _ = synthetic(n_families=20, per_family=3)
    n = len(families)  # 60 slides: the first 45 train, the last 15 validation
    ids = np.array([f"s{i:03d}" for i in range(n)])
    splits = np.array(["train"] * 45 + ["val"] * 15)
    # Validation families are disjoint from training families in this fixture.
    roster = {
        s: {"split": sp, "record_num": f, "fold": int(k)}
        for s, sp, f, k in zip(ids, splits, families, folds, strict=True)
    }
    members = {
        s: type("M", (), {"split": sp, "record_num": f, "target": float(t)})()
        for s, sp, f, t in zip(ids, splits, families, target, strict=True)
    }
    rng = np.random.default_rng(3)
    latent = target / 0.3
    parent = {
        "h_optimus_1": (rng.normal(size=(n, 4)) + latent[:, None]).astype(np.float32),
        "virchow2": (rng.normal(size=(n, 6)) + latent[:, None]).astype(np.float32),
    }
    monkeypatch.setattr(e563, "SPLIT_COUNTS", {"train": 45, "val": 15})
    monkeypatch.setattr(e563, "load_reference_roster", lambda config: roster)
    monkeypatch.setattr(e563, "load_membership", lambda path, labels: members)
    monkeypatch.setattr(e563, "check_file", lambda spec: spec["path"])
    monkeypatch.setattr(e563, "canonical_family", lambda record: record)
    monkeypatch.setattr(e563, "verify_replay", lambda *a: {"max_abs_difference": 0.0})
    monkeypatch.setattr(
        e563, "load_pool", lambda *a: (parent, np.full(n, 5, dtype=np.int64))
    )
    monkeypatch.setattr(e563, "refuse_unpublished", lambda arms: None)
    for arm, width in (("h1_residual90", 4), ("virchow2_residual90", 6)):
        for scope in ("train", "val"):
            directory = tmp_path / arm / scope
            directory.mkdir(parents=True)
            for i, slide in enumerate(ids[splits == scope]):
                table, _ = bag(XS[:4], YS[:4], seed=i, width=width)
                pq.write_table(table, directory / f"{slide}.parquet")
    config = {
        "reference_roster": {"path": "roster", "sha256": e563.ROSTER_SHA256},
        "data_mapping": {"path": "mapping", "sha256": "0" * 64},
        "e90_pool": {"pool": {"sha256": "1" * 64}, "pool_manifest": {}},
        "arms": {
            arm: {
                "width": width,
                "uris": {s: str(tmp_path / arm / s) for s in ("train", "val")},
            }
            for arm, width in (("h1_residual90", 4), ("virchow2_residual90", 6))
        },
    }
    scratch = tmp_path / "scratch"
    scratch.mkdir()
    out = tmp_path / "out"
    aggregate = e563.run(config, out, scratch, threads=1)
    json.dumps(aggregate, allow_nan=False)
    assert "s000" not in json.dumps(aggregate)
    assert aggregate["matched_tile_sets"]["residual90_tiles"] == 4 * n
    oof = aggregate["cohorts"]["grouped_oof_1428"]
    assert set(oof["arm_metrics"]) == {
        "h1_parent",
        "virchow2_parent",
        "h1_residual90",
        "virchow2_residual90",
    }
    assert "h1_residual90_minus_h1_parent" in oof["contrasts"]
    assert "h1_residual90_minus_virchow2_residual90" in oof["contrasts"]
    head = np.load(out / "reference-head.npz")
    assert head["weights"].shape == (4,) and np.isfinite(head["intercept"])
    assert len(aggregate["head_sha256"]) == 64 and len(aggregate["manifest_sha256"]) == 64
    with pytest.raises(ValueError, match="new output"):
        e563.run(config, out, scratch, threads=1)
