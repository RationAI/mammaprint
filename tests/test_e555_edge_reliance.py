import base64
import gzip
import json
from pathlib import Path

import numpy as np
import pytest
import torch

from scripts.ml import render_e555_edge_reliance_jobs as render
from scripts.ml import run_e555_edge_reliance as worker
from scripts.ml.render_magnification_mask_screen_jobs import PAYLOAD_ENV


def test_outer_edge_distance_ignores_enclosed_holes():
    cells = [(x, y) for x in range(9) for y in range(9) if (x, y) != (4, 4)]
    candidates = np.array(cells) * 112
    query = np.array([[3 * 112, 4 * 112], [0, 0]])
    outer, any_boundary = worker.edge_distances(candidates, query, 112, 1.0)
    assert any_boundary[0] == pytest.approx(112.0)
    assert outer[0] == pytest.approx(4 * 112.0)
    assert outer[1] == any_boundary[1] == pytest.approx(112.0)


def test_edge_distance_rejects_tiles_outside_the_scan():
    candidates = np.array([[0, 0], [112, 0]])
    with pytest.raises(ValueError, match="subset"):
        worker.edge_distances(candidates, np.array([[224, 0]]), 112, 1.0)


def _model(seed=0, **kwargs):
    torch.manual_seed(seed)
    model = worker.build_model(**kwargs)
    with torch.no_grad():
        for parameter in model.parameters():
            parameter.add_(0.05 * torch.randn_like(parameter))
    return model.eval()


def test_leave_one_out_matches_brute_force_removal():
    model = _model()
    bag = torch.randn(12, worker.WIDTH)
    with torch.no_grad():
        prediction, attention, tiles = model(bag)
        loo = worker.leave_one_out(float(prediction), attention.numpy(), tiles.numpy())
        for i in (0, 5, 11):
            keep = torch.ones(12, dtype=torch.bool)
            keep[i] = False
            removed = float(model(bag[keep])[0])
            assert loo[i] == pytest.approx(float(prediction) - removed, abs=1e-5)


def test_model_matches_repository_attention_mil():
    from ml.models.aggregators import AttentionMIL
    from ml.models.heads import LinearHead

    model = _model(1)
    state = model.state_dict()
    aggregator, head = (
        AttentionMIL(worker.WIDTH, worker.HIDDEN),
        LinearHead(worker.WIDTH, 1, 0.5),
    )
    aggregator.load_state_dict(
        {k[11:]: v for k, v in state.items() if k.startswith("aggregator.")}
    )
    head.load_state_dict({k[5:]: v for k, v in state.items() if k.startswith("head.")})
    aggregator.eval(), head.eval()
    bag = torch.randn(30, worker.WIDTH)
    with torch.no_grad():
        expected = head(aggregator(bag)[0])
        assert float(model(bag)[0]) == pytest.approx(float(expected), abs=1e-5)


def test_bounded_model_without_clipping_matches_the_original():
    bag = torch.randn(25, worker.WIDTH)
    plain, bounded = _model(2), _model(2, bounded_quantile=0.0)
    with torch.no_grad():
        assert float(bounded(bag)[0]) == pytest.approx(float(plain(bag)[0]), abs=1e-5)


def test_eraser_removes_linear_concept_covariance():
    rng = np.random.default_rng(0)
    z = rng.integers(0, 2, size=(4000, 2)).astype(np.float64)
    x = rng.normal(size=(4000, 64)).astype(np.float32)
    x[:, 3] += 3 * z[:, 0]
    x[:, 7] -= 2 * z[:, 1]
    erased = worker.Eraser.fit(x, z, shrinkage=0.0)(x)
    cross = (erased - erased.mean(0)).T @ (z - z.mean(0)) / len(x)
    assert np.abs(cross).max() < 1e-3
    assert np.abs((x - x.mean(0)).T @ (z - z.mean(0)) / len(x)).max() > 0.5


def test_drop_policies_use_the_named_columns():
    features = np.zeros((4, len(worker.FEATURE_COLUMNS)), dtype=np.float32)
    col = worker.FEATURE_COLUMNS.index
    features[:, col("edge_outer_um")] = [100, 300, 500, 900]
    features[:, col("edge_any_um")] = [100, 100, 500, 900]
    features[:, col("residual")] = [1, 1, 0.8, 1]
    features[:, col("tissue")] = [1, 0.5, 1, 1]
    assert worker.drop_mask("edge200_outer", features).tolist() == [
        True,
        False,
        False,
        False,
    ]
    assert worker.drop_mask("edge400_outer", features).tolist() == [
        True,
        True,
        False,
        False,
    ]
    assert worker.drop_mask("edge200_any", features).tolist() == [
        True,
        True,
        False,
        False,
    ]
    assert worker.drop_mask("residual_dirty", features).tolist() == [
        False,
        False,
        True,
        False,
    ]
    assert worker.drop_mask("tissue_partial", features).tolist() == [
        False,
        True,
        False,
        False,
    ]
    assert worker.drop_mask("edge200_outer_or_residual_dirty", features).sum() == 2


def _cache(root: Path, split: str, n: int, rng) -> worker.Cohort:
    directory = root / split
    directory.mkdir(parents=True)
    stems = [f"{split}{i}" for i in range(n)]
    for stem in stems:
        tiles = 6
        np.save(
            directory / f"{stem}.npy",
            rng.normal(size=(tiles, worker.WIDTH)).astype(np.float16),
        )
        np.save(
            directory / f"{stem}.xy.npy", np.arange(tiles * 2).reshape(tiles, 2) * 112
        )
        features = np.ones((tiles, len(worker.FEATURE_COLUMNS)), dtype=np.float32)
        features[:, worker.FEATURE_COLUMNS.index("edge_outer_um")] = [
            100,
            100,
            800,
            800,
            800,
            800,
        ]
        features[:, worker.FEATURE_COLUMNS.index("residual")] = [1, 0.5, 1, 1, 1, 1]
        np.save(directory / f"{stem}.features.npy", features)
    return worker.Cohort(split, stems, rng.normal(size=n).astype(np.float32), "sha")


@pytest.mark.parametrize("arm", ["baseline", "edge_gate", "bounded", "erased"])
def test_training_arm_runs_end_to_end(tmp_path, arm, monkeypatch):
    rng = np.random.default_rng(0)
    cache = tmp_path / "cache"
    cohorts = {
        "train": _cache(cache, "train", 4, rng),
        "val": _cache(cache, "val", 3, rng),
    }
    eraser = (
        worker.fit_eraser(worker.Bags(cache, cohorts["train"]), 200.0)
        if arm == "erased"
        else None
    )
    output = tmp_path / "out"
    record = worker.train_one((arm, 0, 1, cache, cohorts, 200.0, eraser, output))
    assert record["arm"] == arm and len(record["val_predictions"]) == 3
    assert record["loo_edge"]["edge_tile_share"] == pytest.approx(2 / 6)
    assert (output / f"{arm}-seed0" / "best.pt").exists()
    summary = {
        "experiment": "E",
        "arms": [arm],
        "runs": [record],
        "val_slides": cohorts["val"].stems,
        "val_target": cohorts["val"].target.tolist(),
    }
    worker.summarize_arms(summary)
    assert f"{arm}_summary" in summary


def test_rendered_jobs_are_pinned_and_unlimited(monkeypatch):
    text = (Path(worker.__file__)).read_text(encoding="utf-8")
    monkeypatch.setattr(render.subprocess, "check_output", lambda *a, **k: text)
    jobs = render.render_all("0" * 40)
    assert set(jobs) == {
        "e555-ablation",
        "e556-edge-gate",
        "e557-bounded-leverage",
        "e558-edge-erasure",
    }
    for stage, job in jobs.items():
        dumped = json.dumps(job)
        assert "ephemeral-storage" not in dumped
        assert "activeDeadlineSeconds" not in job["spec"]
        assert "embed_test" not in dumped
        pod = job["spec"]["template"]["spec"]
        assert pod["volumes"][1] == {"name": "scratch", "emptyDir": {}}
        assert len(job["metadata"]["name"]) <= 63
        env = {
            e["name"]: e["value"] for e in pod["containers"][0]["env"] if "value" in e
        }
        files = json.loads(gzip.decompress(base64.b64decode(env[PAYLOAD_ENV])))
        config = json.loads(files[render.CONFIG_NAME])
        assert config["output_root"].endswith(stage)
        assert files[render.WORKER] == text
        if stage == "e555-ablation":
            assert "checkpoint" in config["inputs"] and "arms" not in config
        else:
            assert "checkpoint" not in config["inputs"] and config["seeds"] == [0, 1, 2]
