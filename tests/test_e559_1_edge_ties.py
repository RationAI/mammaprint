import base64
import gzip
import json
import shutil
from itertools import combinations
from pathlib import Path

import numpy as np
import pytest

from scripts.ml import render_e559_1_edge_ties_job as render
from scripts.ml import run_e555_edge_reliance as e555
from scripts.ml import run_e559_1_edge_ties as worker
from scripts.ml import run_e559_edge_ridge as e559
from tests.test_e559_edge_ridge import make_cohort


MANIFEST = "outputs/experiment-overview/evidence/e559-1-edge-ties.job.json"


def test_expected_share_averages_over_every_tie_break():
    values = np.array([4.0, 1.0, 0.0, 1.0, 1.0, 5.0, 1.0])
    edge = np.array([1, 1, 1, 0, 0, 0, 0], dtype=bool)
    tied = np.flatnonzero(values == 1.0)
    for k in (1, 2, 3, 5):
        shares = [edge[[2, *pick]].mean() for pick in combinations(tied, k - 1)]
        assert worker.expected_edge_share(values, edge, k) == pytest.approx(
            np.mean(shares)
        )


def test_clipped_edge_share_does_not_depend_on_tile_order():
    rng = np.random.default_rng(0)
    scores = rng.normal(size=3000)
    edge = (scores < np.quantile(scores, 0.2)) & (rng.random(3000) < 0.5)
    low, high = np.quantile(scores, (0.05, 0.95))
    clipped = np.clip(scores, low, high)
    orders = [rng.permutation(3000) for _ in range(5)]

    def shares(summary, values, key):
        return [
            summary(values[o] - values.mean(), edge[o])[f"top1pct_{key}"]
            for o in orders
        ]

    old, new = "lowering_at_edge", "lowering_at_edge_expected"
    # The defect: E559's clipped number changes when only the tile order changes.
    assert np.ptp(shares(e555.loo_summary, clipped, old)) > 0.1
    assert shares(worker.loo_summary, clipped, new) == pytest.approx(
        [edge[scores <= low].mean()] * 5
    )
    assert shares(worker.loo_summary, clipped, "raising_at_edge_expected") == [0.0] * 5
    # Without ties both definitions agree.
    assert shares(worker.loo_summary, scores, new) == pytest.approx(
        shares(e555.loo_summary, scores, old)
    )


@pytest.fixture
def config(tmp_path, monkeypatch):
    slides, contract = make_cohort(tmp_path)

    class Scan:
        def tile_features(self, stem, xy):
            return slides[stem][2]

    def download(uri, destination, attempts=4):
        path = Path(destination) / Path(uri).name
        path.write_text("bag", encoding="utf-8")
        return path

    monkeypatch.setattr(e559, "load_contract", lambda config: contract)
    monkeypatch.setattr(e559, "val_reference_replay", lambda contract: {})
    monkeypatch.setattr(e555.ScanTable, "load", classmethod(lambda cls, *a: Scan()))
    monkeypatch.setattr(e555, "list_bags", lambda uri: dict.fromkeys(slides, 1))
    monkeypatch.setattr(e555, "download", download)
    monkeypatch.setattr(e555, "read_bag", lambda path: slides[Path(path).stem][:2])
    monkeypatch.setattr(e559, "DRAWS", 50)
    return {
        "experiment": "E559",
        "output_root": str(tmp_path / "e559"),
        "inputs": {
            "embeddings": {"train": "mlflow:/train", "val": "mlflow:/val"},
            "scores": {},
        },
    }


def test_rerun_replays_e559_and_adds_the_expected_shares(tmp_path, config):
    e559.run(config, tmp_path / "scratch", 2)
    reference_path = tmp_path / "e559" / "summary.json"
    reference = json.loads(reference_path.read_text(encoding="utf-8"))
    # The archived tie order is not reproducible, so it must not stop the rerun.
    reference["edge_loo"]["train_oof"]["bounded_top1pct_lowering_at_edge"] = 9.0
    reference_path.write_text(json.dumps(reference), encoding="utf-8")
    config |= {
        "experiment": "E559-1",
        "output_root": str(tmp_path / "rerun"),
        "e559_summary": str(reference_path),
    }
    summary = worker.run(config, tmp_path / "scratch", 2)
    assert summary["experiment"] == "E559-1"
    for scope, arms in {
        "train_oof": ("full", "bounded"),
        "archived_val": ("full", "bounded", "erased"),
    }.items():
        for arm in arms:
            for side in ("lowering", "raising"):
                key = f"{arm}_top1pct_{side}_at_edge"
                expected = summary["edge_loo"][scope][f"{key}_expected"]
                assert 0 <= expected <= 1
                if arm != "bounded":
                    assert expected == pytest.approx(summary["edge_loo"][scope][key])
    replay = json.loads((tmp_path / "rerun" / "e559_replay.json").read_text())
    assert replay["max_abs_delta"] <= worker.REPLAY_TOLERANCE
    assert e555.loo_summary is worker.e555_loo_summary

    reference["metrics"]["train_oof"]["bounded"]["auroc"] += 1e-3
    reference_path.write_text(json.dumps(reference), encoding="utf-8")
    config["output_root"] = str(tmp_path / "second")
    with pytest.raises(ValueError, match="does not replay E559"):
        worker.run(config, tmp_path / "scratch", 2)


def unpack(job):
    env = job["spec"]["template"]["spec"]["containers"][0]["env"]
    parts = [i["value"] for i in env if i["name"].startswith(render.PAYLOAD_ENV + "_")]
    return json.loads(gzip.decompress(base64.b64decode("".join(parts))))


def test_job_equals_the_renderer_and_keeps_the_e559_source():
    job = render.render()
    archived = json.loads((render.ROOT / render.E559_JOB).read_bytes())
    assert json.loads((render.ROOT / MANIFEST).read_bytes()) == job

    old, new = unpack(archived), unpack(job)
    assert set(new) - set(old) == {render.WORKER, render.E559_SUMMARY}
    config = json.loads(old.pop(render.CONFIG_NAME))
    assert json.loads(new[render.CONFIG_NAME]) == config | {
        "experiment": "E559-1",
        "output_root": "/results/e559-1-edge-ties",
        "e559_summary": render.E559_SUMMARY,
    }
    assert all(new[name] == text for name, text in old.items())
    # A mismatch in the summary format would only show up at the end of the Job.
    reference = json.loads(new[render.E559_SUMMARY])
    assert worker.e559_replay(reference, reference)["max_abs_delta"] == 0
    # The tests above exercise the same worker code that the Job runs.
    for module in (e555, e559, worker):
        name = module.__name__.replace(".", "/") + ".py"
        assert new[name] == (render.ROOT / name).read_text(encoding="utf-8")

    pod, old_pod = (j["spec"]["template"]["spec"] for j in (job, archived))
    container, old_container = pod.pop("containers")[0], old_pod.pop("containers")[0]
    assert pod == old_pod
    for key in ("image", "resources", "volumeMounts", "securityContext"):
        assert container[key] == old_container[key]
    dumped = json.dumps(job)
    for absent in ("ephemeral-storage", "activeDeadlineSeconds", "sizeLimit"):
        assert absent not in dumped
    assert len(render.JOB) <= 61
    assert "e559-edge-ridge" not in container["args"][0]
    assert container["args"][0].count(f"-m {render.ENTRY} ") == 1


def test_renderer_refuses_missing_or_changed_inputs(tmp_path):
    for name in (render.E559_JOB, render.E559_SUMMARY, render.WORKER):
        (tmp_path / name).parent.mkdir(parents=True, exist_ok=True)
        shutil.copy(render.ROOT / name, tmp_path / name)
    assert render.render(tmp_path) == render.render()

    summary = tmp_path / render.E559_SUMMARY
    summary.write_text('{"experiment": "E558"}', encoding="utf-8")
    with pytest.raises(ValueError, match="E559 summary"):
        render.render(tmp_path)
    summary.unlink()
    with pytest.raises(FileNotFoundError):
        render.render(tmp_path)

    manifest = tmp_path / render.E559_JOB
    job = json.loads(manifest.read_bytes())
    key = render.PREFIX + "source-payload-sha256"
    job["metadata"]["annotations"][key] = "0" * 64
    manifest.write_text(json.dumps(job), encoding="utf-8")
    with pytest.raises(ValueError, match="checksum"):
        render.render(tmp_path)
