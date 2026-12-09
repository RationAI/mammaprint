import base64
import gzip
import json
from pathlib import Path

import numpy as np
import pytest

from scripts.ml import render_e559_edge_ridge_job as render
from scripts.ml import run_e555_edge_reliance as e555
from scripts.ml import run_e559_edge_ridge as worker
from scripts.ml.run_l2_cm5_assay_weighting import fit_weighted


WIDTH = 12


def synthetic_slide(seed: int, n: int = 60):
    rng = np.random.default_rng(seed)
    x = rng.normal(size=(n, WIDTH)).astype(np.float32)
    edge_outer = rng.uniform(0, 900, n)
    features = np.column_stack(
        (
            rng.uniform(0.8, 1.0, n),  # tissue
            rng.uniform(0.0, 1.0, n),  # blur
            rng.uniform(0.0, 1.0, n),  # folding
            rng.uniform(0.8, 1.0, n),  # residual clean
            rng.uniform(0.0, 1.0, n),  # epithelium
            rng.uniform(0.5, 1.0, n),  # cancer
            edge_outer,
            edge_outer * rng.uniform(0.3, 1.0, n),
        )
    ).astype(np.float32)
    x[edge_outer <= 200] += 0.7  # an edge concept the eraser can find
    xy = np.column_stack((np.arange(n) * 112, np.zeros(n, dtype=np.int64)))
    return xy, x, features


def test_slide_statistics_match_brute_force():
    _, x, features = synthetic_slide(1)
    coef, bias = np.linspace(-1, 1, WIDTH), 0.25
    stats = worker.slide_statistics("slide-a", x, features, (coef, bias))
    assert np.allclose(stats["mean"], x.mean(axis=0, dtype=np.float64))
    for policy in worker.POLICIES:
        drop = e555.drop_mask(policy, features)
        k = int(drop.sum())
        assert stats["dropped"][policy] == k
        if 0 < k < len(x):
            assert np.allclose(stats["policy"][policy], x[~drop].mean(axis=0))
            keep = np.ones(len(x), dtype=bool)
            keep[e555.random_rows("slide-a", policy, 3, len(x), k)] = False
            assert np.allclose(
                stats["controls"][policy][3], x[keep].mean(axis=0), atol=1e-6
            )
    scores = x.astype(np.float64) @ coef + bias
    assert stats["score_mean"] == pytest.approx(stats["score_from_mean"])
    low, high = np.quantile(scores, (0.05, 0.95))
    assert stats["bounded"] == pytest.approx(np.clip(scores, low, high).mean())
    # Exact LOO of a mean model against brute-force removal.
    loo = np.array(
        [scores.mean() - np.delete(scores, i).mean() for i in range(len(scores))]
    )
    edge = e555.drop_mask("edge200_outer", features)
    expected = np.abs(loo[edge]).sum() / np.abs(loo).sum()
    assert stats["full_edge_abs_loo_share"] == pytest.approx(expected)


def test_erasure_commutes_with_the_slide_mean():
    _, x, features = synthetic_slide(2, n=400)
    eraser = e555.Eraser.fit(x, worker.concepts(features))
    assert np.allclose(
        eraser(x).mean(axis=0), eraser(x.mean(axis=0, keepdims=True))[0], atol=1e-5
    )


def make_cohort(tmp_path, n_train=30, n_val=12):
    slides, contract = {}, {}
    rng = np.random.default_rng(7)
    for split, n, prefix in (("train", n_train, "t"), ("val", n_val, "v")):
        ids = np.array([f"{prefix}{i:02d}" for i in range(n)])
        means, counts = [], []
        for i, stem in enumerate(ids):
            slide = synthetic_slide(100 + i + (0 if split == "train" else 500))
            slides[stem] = slide
            means.append(slide[1].mean(axis=0, dtype=np.float64))
            counts.append(len(slide[1]))
        means = np.array(means)
        target = means @ np.linspace(-0.5, 0.5, WIDTH) + rng.normal(0, 0.05, n)
        target -= np.median(target)
        contract[split] = {
            "ids": ids,
            "families": np.array([f"{prefix}-family-{i // 2}" for i in range(n)]),
            "target": target,
            "reference_means": means,
            "counts": np.array(counts),
        }
    folds = np.arange(n_train) // 2 % 5 + 1
    contract["train"]["folds"] = folds
    contract["partitions"] = [
        (k, np.flatnonzero(folds != k), np.flatnonzero(folds == k)) for k in range(1, 6)
    ]
    contract["val_fit"] = np.arange(n_train)
    contract["e492_oof_replay_max_abs_delta"] = 0.0
    contract["label_mapping_check"] = {}
    return slides, contract


def test_ridge_scores_use_the_given_partitions(tmp_path):
    _, contract = make_cohort(tmp_path)
    x = contract["train"]["reference_means"]
    oof, val = worker.ridge_scores(x, contract["val"]["reference_means"], contract)
    target = contract["train"]["target"]
    gram = x @ x.T
    for _, fit, held in contract["partitions"]:
        coef, bias = fit_weighted(
            x[fit], gram[np.ix_(fit, fit)], target[fit], np.ones(len(fit))
        )
        assert np.allclose(oof[held], x[held] @ coef + bias)
    assert val.shape == (len(contract["val"]["ids"]),)


def test_run_end_to_end_on_synthetic_bags(tmp_path, monkeypatch):
    slides, contract = make_cohort(tmp_path)

    class Scan:
        def tile_features(self, stem, xy):
            return slides[stem][2]

    def download(uri, destination, attempts=4):
        path = Path(destination) / Path(uri).name
        path.write_text("bag", encoding="utf-8")
        return path

    def read_bag(path):
        xy, x, _ = slides[Path(path).stem]
        return xy, x

    monkeypatch.setattr(worker, "load_contract", lambda config: contract)
    monkeypatch.setattr(worker, "val_reference_replay", lambda contract: {})
    monkeypatch.setattr(e555.ScanTable, "load", classmethod(lambda cls, *a: Scan()))
    monkeypatch.setattr(e555, "list_bags", lambda uri: dict.fromkeys(slides, 1))
    monkeypatch.setattr(e555, "download", download)
    monkeypatch.setattr(e555, "read_bag", read_bag)
    monkeypatch.setattr(worker, "DRAWS", 50)
    config = {
        "experiment": "E559",
        "output_root": str(tmp_path / "out"),
        "inputs": {
            "embeddings": {"train": "mlflow:/train", "val": "mlflow:/val"},
            "scores": {},
        },
    }
    summary = worker.run(config, tmp_path / "scratch", workers=3)
    out = tmp_path / "out"
    assert {p.name for p in out.iterdir()} == {
        "slides_train.csv",
        "slides_val.csv",
        "means.npz",
        "eraser.npz",
        "summary.json",
    }
    assert summary["bag_mean_max_abs_delta_vs_e87"]["train"] < 1e-6
    assert summary["bag_mean_full_arm_vs_e87_oof_max_abs_delta"] < 1e-8
    assert set(summary["advance"]) == {"edge_gate", "bounded", "erased"}
    assert summary["gates"]["edge_direction_train_oof"] in {
        "edge_tiles_hurt",
        "edge_tiles_carry_signal",
        "neutral",
    }
    oof = summary["comparisons"]["train_oof"]
    assert "edge200_outer_vs_random" in oof and "erased_vs_full" in oof
    assert summary["concept_probes_archived_val"]["before"]["edge"] > 0.6
    loo = summary["edge_loo"]["archived_val"]
    assert np.isfinite(loo["erased_edge_abs_loo_share"])
    saved = json.loads((out / "summary.json").read_text(encoding="utf-8"))
    assert saved["experiment"] == "E559"
    with pytest.raises(ValueError, match="overwrite"):
        worker.run(config, tmp_path / "scratch", workers=3)


def test_bag_mean_parity_stops_the_run(tmp_path, monkeypatch):
    slides, contract = make_cohort(tmp_path)
    contract["train"]["reference_means"] = contract["train"]["reference_means"] + 1e-3
    heads = [(np.zeros(WIDTH), 0.0)] * len(contract["train"]["ids"])

    class Scan:
        def tile_features(self, stem, xy):
            return slides[stem][2]

    monkeypatch.setattr(e555, "list_bags", lambda uri: dict.fromkeys(slides, 1))
    monkeypatch.setattr(
        e555,
        "download",
        lambda uri, destination, attempts=4: Path(destination) / Path(uri).name,
    )
    monkeypatch.setattr(e555, "read_bag", lambda path: slides[Path(path).stem][:2])
    config = {"inputs": {"embeddings": {"train": "mlflow:/train"}}}
    with pytest.raises(ValueError, match="differs from E87"):
        worker.stream_split("train", contract, config, Scan(), heads, tmp_path, 2, None)


def test_rendered_job_is_pinned_and_unlimited(monkeypatch):
    root = render.ROOT

    def show(args, cwd):
        return (root / args[2].split(":", 1)[1]).read_bytes()

    monkeypatch.setattr(render.subprocess, "check_output", show)
    job = render.render("0" * 40)
    dumped = json.dumps(job)
    assert "ephemeral-storage" not in dumped
    assert "activeDeadlineSeconds" not in job["spec"]
    assert "embed_test" not in dumped
    assert len(job["metadata"]["name"]) <= 63
    pod = job["spec"]["template"]["spec"]
    assert pod["volumes"][1] == {"name": "scratch", "emptyDir": {}}
    assert pod["nodeSelector"] == {"kubernetes.io/arch": "amd64"}
    container = pod["containers"][0]
    assert "nvidia.com/gpu" not in json.dumps(container["resources"])
    env = {item["name"]: item["value"] for item in container["env"]}
    assert env["CUDA_VISIBLE_DEVICES"] == ""
    parts = sorted(
        (name for name in env if name.startswith(render.PAYLOAD_ENV + "_")),
        key=lambda name: int(name.rsplit("_", 1)[1]),
    )
    members = json.loads(
        gzip.decompress(base64.b64decode("".join(env[name] for name in parts)))
    )
    assert set(members) == {*render.FILES, render.CONFIG_NAME}
    for name in render.FILES:
        assert members[name] == (root / name).read_text(encoding="utf-8")
    config = json.loads(members[render.CONFIG_NAME])
    assert "checkpoint" not in config["inputs"]
    assert config["output_root"] == render.OUTPUT_ROOT
    assert all(
        path.startswith("/results/magnification-mask-screen/")
        for name, path in config["e521_inputs"].items()
        if name != "lock"
    )
    assert container["args"][0].count(render.ENTRY) == 1
