import base64
import gzip
import json
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pandas as pd
import pytest
import torch
from hydra import compose, initialize_config_dir
from hydra.utils import instantiate
from omegaconf import OmegaConf

from scripts.ml import render_mp_jul_pilot_mil_sweep_1_jobs as renderer
from scripts.ml import run_mp_jul_pilot_mil_sweep_1_scores as worker


ROOT = Path(__file__).resolve().parents[1]


def pod(job):
    return job["spec"]["template"]["spec"]


def run_specs(job):
    arguments = [
        value.replace("$$", "$") for value in pod(job)["containers"][0]["args"]
    ]
    return json.loads(arguments[3]), arguments


def assert_policy(job):
    assert "activeDeadlineSeconds" not in job["spec"]
    assert "activeDeadlineSeconds" not in pod(job)
    (container,) = pod(job)["containers"]
    for resources in container["resources"].values():
        assert "ephemeral-storage" not in resources
    (scratch,) = [v for v in pod(job)["volumes"] if v["name"] == "scratch"]
    assert scratch["emptyDir"] == {}
    assert len(job["metadata"]["name"]) <= 61


def test_training_jobs_differ_only_in_level_and_loss():
    manifest = renderer.training_jobs()
    assert manifest["kind"] == "List"
    assert len({job["metadata"]["name"] for job in manifest["items"]}) == 9
    fits = 0
    for job, (level, objective) in zip(
        manifest["items"],
        [(lv, name) for lv in worker.LEVELS for name in worker.OBJECTIVES],
        strict=True,
    ):
        assert_policy(job)
        limits = pod(job)["containers"][0]["resources"]["limits"]
        assert limits["nvidia.com/mig-1g.10gb"] == 1
        spec, arguments = run_specs(job)
        assert arguments[2] == renderer.SOURCE
        assert spec["batch_id"] == worker.batch_id(level, objective)
        assert [run["id"] for run in spec["runs"]] == ["seed-0", "seed-1", "seed-2"]
        fits += len(spec["runs"])
        overrides = [
            value
            for value in spec["runs"][1]["argv"][6:]
            if not value.startswith("hydra.")
        ]
        with initialize_config_dir(config_dir=str(ROOT / "configs"), version_base=None):
            config = compose(config_name="ml", overrides=overrides)
        assert config.seed == 1
        assert list(config.dataset.levels) == [str(level)]
        assert config.dataset.levels[str(level)].uris.val.endswith(
            "shared-embeddings/val"
        )
        assert config.ml.aggregator._target_.endswith("MeanPool")
        assert config.ml.head._target_.endswith("LinearHead")
        assert config.ml.loss._target_.endswith(
            {
                "bce": "BCEWithLogitsLoss",
                "joint": "JointLoss",
                "regression": "MSELoss",
            }[objective]
        )
        assert (
            worker.LOGGED_AUROC[objective].removeprefix("valid/") in config.ml.metrics
        )
        assert config.datamodule.cache_bag_means
        assert not config.test_after_fit and "test" not in config.datamodule
    assert fits == 27


def test_score_job_runs_the_current_worker():
    job = renderer.score_job()
    assert_policy(job)
    script = pod(job)["containers"][0]["command"][2]
    assert f"-m scripts.ml.{renderer.WORKER} --output" in script
    assert "export_h1_mil_validation" not in script
    payload = script.split("printf '%s' ")[1].split(" |")[0]
    source = gzip.decompress(base64.b64decode(payload))
    assert source == Path(worker.__file__).read_bytes()


def test_renderer_refuses_an_unpublished_commit(monkeypatch, tmp_path):
    monkeypatch.setattr(renderer.subprocess, "check_output", lambda *a, **k: "")
    with pytest.raises(ValueError, match="not on any remote branch"):
        renderer.main(["--output-dir", str(tmp_path)])
    assert not list(tmp_path.iterdir())


@pytest.mark.parametrize("count", [0, 2])
def test_scoring_refuses_missing_or_repeated_runs(count):
    runs = [SimpleNamespace(info=SimpleNamespace(run_id="a"))] * count
    client = SimpleNamespace(search_runs=lambda *args: runs)
    with pytest.raises(ValueError, match="expected 1 finished run"):
        worker.find_run(client, 3, "bce", 0)


def test_scoring_refuses_a_stale_checkpoint():
    history = {
        "valid/loss": [(9, 0.7), (19, 0.5), (29, 0.5)],
        "valid/auroc": [(9, 0.6), (19, 0.8), (29, 0.9)],
    }
    client = SimpleNamespace(
        get_metric_history=lambda run_id, key: [
            SimpleNamespace(step=step, value=value) for step, value in history[key]
        ]
    )
    step, auroc = worker.best_epoch(client, "a", "bce")
    assert (step, auroc) == (19, 0.8)
    worker.check_checkpoint(20, step, "fit")
    with pytest.raises(ValueError, match="checkpoint is from step 10"):
        worker.check_checkpoint(10, step, "fit")


class RunClient:
    """Serve nine synthetic fits whose logged AUROC comes from their own weights."""

    def __init__(self, root, bags, index):
        self.root, self.steps = root, 1429
        self.auroc = {}
        for objective, experiment in renderer.EXPERIMENTS.items():
            with initialize_config_dir(
                config_dir=str(ROOT / "configs"), version_base=None
            ):
                config = compose(
                    config_name="ml",
                    overrides=[f"+experiment={experiment}", "feature_dim=4", "seed=0"],
                )
            for seed in worker.SEEDS:
                run = f"{worker.batch_id(3, objective)}/seed-{seed}"
                torch.manual_seed(seed)
                module = instantiate(config.ml).eval()
                scores = [float(module(bag)[0][0]) for bag in bags]
                self.auroc[run] = worker.weighted_auroc(
                    index >= 0, np.array(scores), np.ones(len(scores))
                )
                (root / run).mkdir(parents=True)
                resolved = OmegaConf.to_container(config.ml, resolve=True)
                OmegaConf.save({"ml": resolved}, root / run / "config-resolved.yaml")
                torch.save(
                    {"global_step": self.steps, "state_dict": module.state_dict()},
                    root / run / "checkpoint.ckpt",
                )

    def search_runs(self, experiments, query):
        batch, seed = query.split("'")[1:4:2]
        return [SimpleNamespace(info=SimpleNamespace(run_id=f"{batch}/{seed}"))]

    def get_metric_history(self, run_id, key):
        value = 0.5 if key == "valid/loss" else self.auroc[run_id]
        return [SimpleNamespace(step=self.steps - 1, value=value)]

    def download_artifacts(self, run_id, path, destination):
        return str(self.root / run_id / Path(path).name)


def test_scoring_replays_checkpoints_and_rejects_a_wrong_logged_auroc(
    monkeypatch, tmp_path
):
    rng = np.random.default_rng(2)
    index = np.linspace(-0.9, 1, 12).astype(np.float32)
    bags = [rng.normal(value, 1, (3, 4)).astype(np.float32) for value in index]
    directory = tmp_path / "bags"
    directory.mkdir()
    for slide, bag in enumerate(bags):
        pd.DataFrame({"embedding": list(bag)}).to_parquet(
            directory / f"s{slide}.parquet"
        )
    pd.DataFrame(
        {
            "path": [f"/slides/s{slide}.mrxs" for slide in range(12)],
            "record_num": [f"2024/{slide // 2}-{slide % 2 + 1}" for slide in range(12)],
            "type": ["a luminal" if value >= 0 else "b luminal" for value in index],
            "mammaprint_index": index,
        }
    ).to_csv(tmp_path / "mapping.csv", index=False)
    monkeypatch.setattr(worker, "DATA_MAPPING", str(tmp_path / "mapping.csv"))
    client = RunClient(tmp_path, [torch.tensor(bag) for bag in bags], index)

    rows = worker.score_level(client, 3, directory, tmp_path)
    assert len(rows) == 9 * 12
    assert {row["family"] for row in rows} == {f"2024/{n}" for n in range(6)}

    client.auroc[f"{worker.batch_id(3, 'bce')}/seed-1"] += 0.01
    with pytest.raises(ValueError, match="L3 bce seed 1: replayed AUROC"):
        worker.score_level(client, 3, directory, tmp_path)


def synthetic_rows(noise):
    """Give each loss its own score noise; more noise means a lower AUROC."""
    rng = np.random.default_rng(1)
    index = rng.uniform(-1, 1, 120)
    return [
        {
            "level": level,
            "objective": objective,
            "seed": seed,
            "slide_id": str(slide),
            "family": str(slide // 2),
            "index": index[slide],
            "score": index[slide] + rng.normal(0, noise[objective]),
        }
        for level in worker.LEVELS
        for objective in worker.OBJECTIVES
        for seed in worker.SEEDS
        for slide in range(120)
    ]


@pytest.mark.parametrize(
    ("noise", "supported"),
    [
        ({"bce": 2.0, "joint": 0.3, "regression": 0.3}, True),
        ({"bce": 0.3, "joint": 2.0, "regression": 2.0}, False),
        # Losing to one comparator does not support the advice.
        ({"bce": 0.8, "joint": 0.3, "regression": 2.0}, False),
    ],
)
def test_decision_needs_bce_to_lose_to_both_losses(noise, supported):
    summary = worker.compare(synthetic_rows(noise), draws=200)
    assert summary["stop_pure_bce_supported"] is supported
    assert len(summary["fits"]) == 27 and len(summary["contrasts"]) == 8
    primary = summary["contrasts"][0]
    assert primary["comparator"] == "joint" and primary["levels"] == [3, 4, 5]
    assert len(primary["paired_seed_deltas"]) == 9
    delta = primary["delta_auroc_bce_minus_comparator"]
    assert delta == pytest.approx(np.mean(list(primary["paired_seed_deltas"].values())))
    assert primary["ci_low"] < delta < primary["ci_high"]
    assert "slide_id" not in json.dumps(summary)


def test_comparison_refuses_fits_with_different_slides():
    rows = synthetic_rows(dict.fromkeys(worker.OBJECTIVES, 0.5))
    with pytest.raises(ValueError, match="same validation slides"):
        worker.compare(rows[:-1], draws=10)
