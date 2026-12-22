import base64
import copy
import gzip
import hashlib
import json
import os
import subprocess

import numpy as np
import pytest

from scripts.ml import render_e590_1_tumour_area_strata_job as renderer
from scripts.ml import run_e590_1_tumour_area_strata as worker
from scripts.ml import run_e590_h1_error_strata as e590
from scripts.ml import run_e597_h1_isolated_tiles as e597
from scripts.ml.render_e628_h1_panther_epithelial_fcos_job import _minimal_package
from scripts.ml.render_magnification_mask_screen_jobs import (
    CONFIG_NAME,
    PAYLOAD_ENV,
    ROOT,
)
from tests.test_e590_h1_error_strata import synthetic_inputs


EVIDENCE = ROOT / "outputs/experiment-overview/evidence"
TILER = "synthetic-tiler"
PRIMARY = e590.COHORTS[0]


def write_selection(tmp_path, monkeypatch, slides):
    manifest = {
        "level": 1,
        "cap": e590.MAX_TILES,
        "seed": 42,
        "tiling_source": TILER,
        "grid": {"phase": [0, 0]},
        "slides": slides,
    }
    digest = hashlib.sha256(json.dumps(manifest, sort_keys=True).encode()).hexdigest()
    root = tmp_path / "selection"
    root.mkdir()
    path = root / "manifest.json"
    path.write_text(json.dumps(manifest | {"digest": digest}))
    monkeypatch.setattr(e597, "SELECTION_DIGEST", digest)
    monkeypatch.setattr(
        e597, "SELECTION_SHA256", hashlib.sha256(path.read_bytes()).hexdigest()
    )
    return str(root)


@pytest.fixture
def config(tmp_path, monkeypatch):
    """Every slide is capped and the largest errors sit on the largest tumours."""
    config = synthetic_inputs(tmp_path, monkeypatch)
    roster = e590.load_reference_roster(config)
    ids = sorted(roster)
    mapping = e590.load_membership(
        e590.check_file(config["data_mapping"]), labels="dev"
    )
    with np.load(config["e563"]["predictions"]["path"]) as saved:
        error = {
            slide: abs(score - mapping[slide].target)
            for split, cohort in zip(("train", "val"), e590.COHORTS, strict=True)
            for slide, score in zip(
                saved[f"{split}_ids"].tolist(),
                saved[f"{e590.BASELINE}__{cohort}"],
                strict=True,
            )
        }
    grid = {s: 3001 + 50 * i for i, s in enumerate(sorted(ids, key=error.get))}
    entry = {
        "status": "selected",
        "tile_extent_x": 224,
        "tile_extent_y": 224,
        "stride_x": 112,
        "stride_y": 112,
        "tile_count": e590.MAX_TILES,
        "mpp_x": 0.5,
        "mpp_y": 0.5,
    }
    slides = [
        entry | {"slide_id": s, "split": roster[s]["split"], "grid_count": grid[s]}
        for s in ids
    ]
    slides.append(entry | {"slide_id": "hidden", "split": "test", "grid_count": 9999})
    config["selection"] = {
        "uri": write_selection(tmp_path, monkeypatch, slides),
        "tiler": TILER,
        "grid_tiles": {
            split: sum(grid[s] for s in ids if roster[s]["split"] == split)
            for split in e590.SPLIT_COUNTS
        },
        "sampled_tiles": {
            split: count * e590.MAX_TILES for split, count in e590.SPLIT_COUNTS.items()
        },
    }
    recorded = e590.run(config)
    del recorded["elapsed_seconds"]
    config["e590"] = json.loads(json.dumps(recorded))
    return config


def test_recorded_capped_tertiles_sit_at_the_cap():
    recorded = json.loads((ROOT / renderer.E590_RESULT).read_bytes())
    cuts = recorded["strata"][e590.TILE]["training_cut_points"]
    assert cuts == [2985.0, 2997.0]
    lattice = json.loads((ROOT / renderer.E597_RESULT).read_bytes())["calibration"]
    train = lattice["coverage"]["train"]
    # The average slide has far more eligible tiles than the cap keeps.
    assert train["lattice_cm5_cells"] / train["slides"] > 2 * e590.MAX_TILES


def test_uncapped_area_finds_the_errors_that_the_capped_count_misses(config, tmp_path):
    result = worker.run(config, tmp_path)
    text = json.dumps(result, allow_nan=False)
    assert "synthetic-private" not in text and "hidden" not in text
    assert result["experiment"] == "E590-1" and result["rerun_of"] == "E590"
    assert result["test_inputs"] == []

    capped = result["replayed_capped_tile_count"]
    recorded = config["e590"]
    assert capped["strata"] == recorded["strata"][e590.TILE]
    for cohort in e590.COHORTS:
        old = recorded["cohorts"][cohort]["factors"]
        new = result["cohorts"][cohort]["factors"]
        assert capped["factors"][cohort] == old[e590.TILE]
        assert set(new) == {worker.AREA, e590.FORMAT}
        assert new[e590.FORMAT] == old[e590.FORMAT]
    assert capped["heterogeneity"]["index_mae"]["p"] > 0.05

    tests = result["cohorts"][PRIMARY]["heterogeneity"]
    assert set(tests) == {worker.AREA, e590.FORMAT}
    assert tests[worker.AREA]["index_mae"]["p"] == 1 / (e590.PERMUTATIONS + 1)
    # Area takes the tile-count slot, so the Holm family keeps all five factors.
    smallest = min(tests.values(), key=lambda test: test["index_mae"]["p"])
    assert smallest["index_mae"]["holm_p"] == pytest.approx(
        5 * smallest["index_mae"]["p"]
    )
    area = result["strata"][worker.AREA]
    cuts = area["training_cut_points_mm2"]
    assert cuts[0] > 3000 * (224 * 0.5 / 1000) ** 2
    strata = result["cohorts"][PRIMARY]["factors"][worker.AREA]
    assert [strata[t]["slides"] for t in e590.TERTILES] == [30, 30, 30]
    errors = [strata[t]["metrics"]["index_mae"] for t in e590.TERTILES]
    assert errors == sorted(errors)
    assert all(t["slides_over_cap"] == 30 for t in area["training"].values())
    assert area["training_slides_in_another_tertile"]["than_capped_tile_count"] > 20


def test_area_uses_each_slides_own_resolution():
    entries = {"a": {"mpp_x": 0.5, "mpp_y": 0.5}, "b": {"mpp_x": 0.4, "mpp_y": 0.5}}
    area = worker.areas_mm2(entries, ["a", "b"], np.array([10_000, 10_000]))
    assert area == pytest.approx([125.44, 100.352])


def test_refuses_a_changed_e590_result(config, tmp_path):
    tests = config["e590"]["cohorts"][PRIMARY]["heterogeneity"]
    tests[e590.TILE]["auroc"]["p"] += 1e-6
    with pytest.raises(ValueError, match="E590 aggregate did not replay"):
        worker.run(config, tmp_path)


def test_refuses_a_selection_that_does_not_explain_the_bags():
    ids, splits = ["a", "b"], np.array(["train", "val"])
    entries = {
        "a": {"grid_count": 9000, "tile_count": 3000},
        "b": {"grid_count": 700, "tile_count": 700},
    }
    spec = {
        "grid_tiles": {"train": 9000, "val": 700},
        "sampled_tiles": {"train": 3000, "val": 700},
    }
    bags = np.array([2990, 700])
    grid, _ = worker.eligible_tiles(spec, entries, ids, splits, bags)
    assert grid.tolist() == [9000, 700]
    with pytest.raises(ValueError, match="not a capped sample"):
        worker.eligible_tiles(spec, entries, ids, splits, bags + 1)
    with pytest.raises(ValueError, match="grid_tiles differ"):
        worker.eligible_tiles(
            spec | {"grid_tiles": {"train": 1, "val": 1}}, entries, ids, splits, bags
        )


# ------------------------------------------------------------------ manifest


def unpack(value):
    return json.loads(gzip.decompress(base64.b64decode(value, validate=True)))


def test_committed_manifest_is_the_rendered_job():
    text = json.dumps(renderer.render(), indent=2) + "\n"
    file = EVIDENCE / "e590-1-tumour-area-strata.job.json"
    assert file.read_text(encoding="utf-8") == text
    assert "<run_id>" not in text
    for forbidden in ("ephemeral-storage", "sizeLimit", "activeDeadlineSeconds"):
        assert forbidden not in text


def test_job_keeps_the_e590_inputs_and_code():
    job, original = renderer.render(), renderer.e590.render()
    pod, before = (j["spec"]["template"]["spec"] for j in (job, original))
    assert pod["volumes"] == before["volumes"]
    new, old = pod["containers"][0], before["containers"][0]
    for key in ("image", "resources", "volumeMounts", "securityContext"):
        assert new[key] == old[key]
    env = {e["name"]: e["value"] for e in new["env"]}
    old_env = {e["name"]: e["value"] for e in old["env"]}
    assert {k: env[k] for k in old_env} == old_env

    archived, added = unpack(env[PAYLOAD_ENV]), unpack(env[renderer.RERUN_ENV])
    config, old_config = (json.loads(p[CONFIG_NAME]) for p in (added, archived))
    selection, recorded = config.pop("selection"), config.pop("e590")
    assert config == old_config
    # Training and validation totals recorded by E597 and the PARSE custody check.
    assert selection["grid_tiles"] == {"train": 11_124_888, "val": 2_260_206}
    assert selection["sampled_tiles"] == {"train": 4_156_719, "val": 874_536}
    assert recorded["experiment"] == "E590"
    assert set(_minimal_package(renderer.ENTRY)) <= set(archived) | set(added)
    assert not set(archived) & set(added) - {CONFIG_NAME}


def test_bootstrap_unpacks_both_payloads_and_starts_the_worker(tmp_path):
    container = renderer.render()["spec"]["template"]["spec"]["containers"][0]
    fake = tmp_path / "bin/uv"
    fake.parent.mkdir()
    fake.write_text('#!/bin/bash\nprintf "%s\\n" "$@"\n')
    fake.chmod(0o755)
    scratch = tmp_path / "scratch"
    env = {e["name"]: e["value"] for e in container["env"] if "PAYLOAD" in e["name"]}
    done = subprocess.run(
        ["/bin/bash", "-c", container["args"][0].replace("/scratch", str(scratch))],
        env=env | {"PATH": f"{fake.parent}:{os.environ['PATH']}"},
        capture_output=True,
        text=True,
        check=True,
    )
    assert done.stdout.split()[-7:] == [
        "python",
        "-m",
        renderer.ENTRY,
        "--config",
        CONFIG_NAME,
        "--scratch",
        str(scratch / "artifacts"),
    ]
    config = json.loads((scratch / "worker" / CONFIG_NAME).read_text())
    assert {"selection", "e590", "e563", "witness"} <= set(config)
    for path in _minimal_package(renderer.ENTRY):
        assert (scratch / "worker" / path).read_bytes() == (ROOT / path).read_bytes()


def test_renderer_refuses_missing_or_pending_inputs(tmp_path, monkeypatch):
    with monkeypatch.context() as patch:
        patch.setattr(renderer, "E590_RESULT", str(tmp_path / "missing.json"))
        with pytest.raises(FileNotFoundError):
            renderer.render()
    card = tmp_path / "l1.yaml"
    card.write_text(
        'raw_uris:\n  all: "mlflow-artifacts:/3/<run_id>/artifacts/mou_1_224"\n'
    )
    with monkeypatch.context() as patch:
        patch.setitem(renderer.TILER_CARDS, "tiler", str(card))
        with pytest.raises(ValueError, match="does not name a published"):
            renderer.render()
    changed = copy.deepcopy(json.loads((ROOT / renderer.E597_RESULT).read_bytes()))
    changed["selection"]["digest"] = "0" * 64
    other = tmp_path / "e597.json"
    other.write_text(json.dumps(changed))
    monkeypatch.setattr(renderer, "E597_RESULT", str(other))
    with pytest.raises(ValueError, match="did not verify this selection"):
        renderer.render()
