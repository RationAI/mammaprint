import base64
import functools
import gzip
import json
import subprocess
from hashlib import sha256
from pathlib import Path

import pytest

from scripts.ml import l3_a40_efficacy as fit
from scripts.ml import l3_a40_pilot_configs as pilot_config
from scripts.ml import l3_a40_pilot_telemetry as telemetry
from scripts.ml import render_l3_a40_coordinate_shuffle_job as original
from scripts.ml import render_mp_l3_spatial_1_learnable_jobs as renderer
from scripts.ml import run_mp_l3_spatial_1_learnable as rerun
from scripts.ml.diagnose_l3_spatial_learning import train
from scripts.ml.l3_a40_pilot_inputs import PilotInputError


CONFIGS = original.ROOT / "configs"
PATHS = (Path("/stage"), Path("/admitted"), "f" * 64, Path("/out"))
MANIFEST = original.EVIDENCE / "mp-l3-spatial-transformer-mil-1-learnable.job.json"


compose_config = pilot_config.resolve


@functools.cache
def composed(overrides):
    return json.dumps(compose_config(CONFIGS, overrides))


def resolve_cli(argv):
    return json.loads(composed(tuple(argv[2:])))


@pytest.fixture(autouse=True)
def cached_configs(monkeypatch):
    monkeypatch.setattr(
        pilot_config,
        "resolve",
        lambda _, overrides: json.loads(composed(tuple(overrides))),
    )


@pytest.mark.parametrize("seed", [0, 1, 2])
def test_recorded_recipe_fails_the_gate_and_the_rerun_recipe_passes(seed):
    before = train(64, seed, epochs=4)
    after = train(
        64,
        seed,
        epochs=4,
        lr=rerun.TRAINING_CHANGE["ml.optimizer.lr"],
        head_dropout=rerun.TRAINING_CHANGE["ml.head.dropout"],
    )
    assert before["selected"]["validation_mae"] > 10 * before["constant_mae"]
    assert not rerun.learned(before["selected"], before["constant_mae"])
    assert rerun.learned(after["selected"], after["constant_mae"])


def flat(value, prefix=""):
    if isinstance(value, dict):
        return {
            path: leaf
            for key, item in value.items()
            for path, leaf in flat(item, f"{prefix}{key}.").items()
        }
    return {prefix[:-1]: value}


def differences(left, right):
    left, right = flat(left), flat(right)
    return {
        key: (left.get(key), right.get(key))
        for key in left.keys() | right.keys()
        if left.get(key) != right.get(key)
    }


def test_every_arm_gets_the_same_training_change_and_nothing_else():
    originals = fit.commands_for(CONFIGS, PATHS, resolve_cli)
    commands = rerun.commands_for("pe", (0, 1, 2), CONFIGS, PATHS, resolve_cli)
    assert list(commands) == list(originals)
    for run_id, argv in commands.items():
        assert differences(resolve_cli(originals[run_id]), resolve_cli(argv)) == {
            "ml.optimizer.lr": (1e-3, 1e-5),
            "metadata.hyperparameters.lr": (1e-3, 1e-5),
            "ml.head.dropout": (0.5, 0.0),
        }
    pilot = rerun.commands_for("pe", rerun.PHASES["pilot"], CONFIGS, PATHS, resolve_cli)
    assert list(pilot) == ["seed-0-pe-zero", "seed-0-pe-point-one"]


def test_shuffle_arms_differ_only_in_the_coordinate_treatment():
    commands = rerun.commands_for("shuffle", (0, 1, 2), CONFIGS, PATHS, resolve_cli)
    assert list(commands) == [
        "seed-0-coords-true",
        "seed-0-coords-shuffled",
        "seed-1-coords-shuffled",
        "seed-1-coords-true",
        "seed-2-coords-true",
        "seed-2-coords-shuffled",
    ]
    for seed in range(3):
        true, shuffled = (
            resolve_cli(commands[f"seed-{seed}-coords-{arm}"])
            for arm in ("true", "shuffled")
        )
        assert true["ml"] == shuffled["ml"]
        assert true["ml"]["aggregator"]["pe_scale"] == 0.1
        assert true["ml"]["optimizer"]["lr"] == 1e-5
        assert true["ml"]["head"]["dropout"] == 0.0
        assert true["seed"] == shuffled["seed"] == seed
        changed = differences(true["datamodule"], shuffled["datamodule"])
        assert changed == {
            f"{split}.shuffle_coordinates": (False, True) for split in ("train", "val")
        }
        for split in ("train", "val"):
            data = true["datamodule"][split]
            assert data["_target_"] == original.TARGET
            assert data["shuffle_fit_seed"] == seed


def test_unintended_config_drift_is_refused():
    def drift(argv):
        config = resolve_cli(argv)
        if any(item.startswith("ml.optimizer.lr=") for item in argv):
            config["ml"]["optimizer"]["weight_decay"] = 0.0
        return config

    with pytest.raises(PilotInputError, match="beyond the intended edits"):
        rerun.commands_for("pe", (0,), CONFIGS, PATHS, drift)


def receipt(mae, spearman):
    runtime = dict.fromkeys(telemetry.RUNTIME_FIELDS)
    runtime["fp32_policy"] = telemetry.FP32_POLICY
    runtime["device_uuid_sha256"] = "a" * 64
    return {
        "runtime": runtime,
        "within_80_percent": True,
        "precision_boundary_checks": sorted(telemetry.PRECISION_BOUNDARIES),
        "selected": {
            "validation_mae": mae,
            "validation_mse": mae**2,
            "validation_spearman": spearman,
        },
    }


@pytest.fixture
def run_job(tmp_path, monkeypatch, capsys):
    """Run the launcher with fake fits and return exit code, fit order and reports."""
    data, work = tmp_path / "data", tmp_path / "work"
    (data / "admitted").mkdir(parents=True)
    (data / "admitted/mapping.csv").write_text(
        "path,split,mammaprint_index\n"
        "a.parquet,train,-0.2\nb.parquet,train,0.4\n"
        "c.parquet,val,-0.3\nd.parquet,val,0.3\n"
    )
    stage = dict.fromkeys(fit.STAGE_FIELDS, 1) | {"input_lock_sha256": "f" * 64}
    monkeypatch.setattr(rerun, "DATA", data)
    monkeypatch.setattr(rerun, "WORK", work)
    monkeypatch.setattr(fit, "read_stage", lambda: stage)
    monkeypatch.setattr(fit, "resolve_cli", resolve_cli)
    monkeypatch.chdir(original.ROOT)

    def run(contrast, scores, code=0):
        started = []

        def run_batch(spec, output, scratch, attempt, execution):
            assert spec["batch_id"] == execution == rerun.job_name(contrast)
            for item in spec["runs"]:
                started.append(item["id"])
                if item["id"] in scores:
                    path = output / item["id"] / "efficacy-fit-receipt.json"
                    path.parent.mkdir(parents=True)
                    path.write_text(json.dumps(receipt(*scores[item["id"]])))
            return code

        monkeypatch.setattr(fit, "run_batch", run_batch)
        exit_code = rerun.launch(contrast)
        lines = capsys.readouterr().out.splitlines()
        reports = dict(line.split("=", 1) for line in lines if "_result=" in line)
        return (
            exit_code,
            started,
            {key: json.loads(value) for key, value in reports.items()},
        )

    return run


def scores_for(contrast, treated, reference):
    first, second = rerun.CONTRASTS[contrast]["arms"]
    return {
        f"seed-{seed}-{arm}": value
        for seed in range(3)
        for arm, value in ((first, reference), (second, treated))
    }


@pytest.mark.parametrize(
    "contrast, key",
    [("pe", "paired_pe_on_minus_off"), ("shuffle", "paired_shuffled_minus_true")],
)
def test_contrast_is_treated_minus_reference_when_every_fit_learned(
    run_job, contrast, key
):
    code, started, reports = run_job(
        contrast, scores_for(contrast, (0.18, 0.5), (0.20, 0.4))
    )
    assert code == 0 and len(started) == 6
    result = reports["l3_spatial_main_result"]
    assert result["experiment"] == rerun.CONTRASTS[contrast]["experiment"]
    # The training mean is 0.1 and the validation errors are 0.4 and 0.2.
    assert result["training_mean_validation_mae"] == pytest.approx(0.3)
    assert result["verdict"] == "learned"
    assert result[key]["validation_mae"]["by_seed"] == pytest.approx([-0.02] * 3)


@pytest.mark.parametrize("failed", [(0.31, 0.5), (0.20, -0.1), (0.20, None)])
def test_failed_pilot_stops_the_job_without_a_contrast(run_job, failed):
    scores = scores_for("pe", (0.18, 0.5), (0.20, 0.4)) | {"seed-0-pe-zero": failed}
    code, started, reports = run_job("pe", scores)
    assert code == 0
    assert started == ["seed-0-pe-zero", "seed-0-pe-point-one"]
    assert list(reports) == ["l3_spatial_pilot_result"]
    result = reports["l3_spatial_pilot_result"]
    assert result["verdict"] == "did not learn"
    assert result["paired_pe_on_minus_off"] is None


def test_one_later_seed_that_did_not_learn_removes_the_contrast(run_job):
    scores = scores_for("pe", (0.18, 0.5), (0.20, 0.4))
    scores["seed-2-pe-point-one"] = (23.1, -0.18)
    code, _, reports = run_job("pe", scores)
    assert code == 0
    assert reports["l3_spatial_pilot_result"]["verdict"] == "pilot learned"
    result = reports["l3_spatial_main_result"]
    assert result["verdict"] == "did not learn"
    assert result["learned"]["seed-2-pe-point-one"] is False
    assert result["paired_pe_on_minus_off"] is None


def test_broken_run_is_incomplete_and_fails_the_job(run_job):
    scores = scores_for("pe", (0.18, 0.5), (0.20, 0.4))
    del scores["seed-0-pe-point-one"]
    code, started, reports = run_job("pe", scores, code=1)
    assert code == 1 and len(started) == 2
    assert reports["l3_spatial_pilot_result"]["verdict"] == "incomplete"


def test_recorded_fits_all_fail_the_gate():
    for name in ("l3-pe-completion-20261209", "l3-shuffle-completion-20261209"):
        recorded = json.loads((original.EVIDENCE / f"{name}.json").read_bytes())
        # The validation index has an SD near 0.3, so 1.0 is a generous limit.
        assert not any(rerun.learned(row, 1.0) for row in recorded["selected"].values())


def check_policy(manifest, contrast):
    spec = manifest["spec"]
    pod = spec["template"]["spec"]
    assert manifest["metadata"]["name"] == rerun.job_name(contrast)
    assert len(manifest["metadata"]["name"]) <= 61
    assert "activeDeadlineSeconds" not in spec
    assert "activeDeadlineSeconds" not in pod
    assert pod["volumes"][1] == {"name": "scratch", "emptyDir": {}}
    (init,), (trainer,) = pod["initContainers"], pod["containers"]
    base = json.loads(renderer.BASE.read_bytes())["spec"]["template"]["spec"]
    for unit, old in (
        (init, base["initContainers"][0]),
        (trainer, base["containers"][0]),
    ):
        assert unit["image"] == old["image"]
        assert unit["volumeMounts"] == old["volumeMounts"]
        for kind, bounds in unit["resources"].items():
            expected = dict(old["resources"][kind])
            expected.pop("ephemeral-storage", None)
            assert bounds == expected
        subprocess.run(["bash", "-n"], input=unit["args"][0], text=True, check=True)
    assert trainer["args"][0].rstrip().endswith(f"{rerun.__name__} {contrast}")
    raw = base64.b64decode(
        next(e["value"] for e in init["env"] if e["name"] == "E530_PAYLOAD_0")
    )
    assert sha256(raw).hexdigest() in init["args"][0]
    return json.loads(gzip.decompress(raw))


def test_pe_manifest_is_current_and_follows_the_job_policy():
    manifest = renderer.render("pe")
    assert json.dumps(manifest, indent=2) + "\n" == MANIFEST.read_text()
    members = check_policy(manifest, "pe")
    assert members[renderer.WORKER] == (original.ROOT / renderer.WORKER).read_text()
    assert members["scripts/ml/l3_a40_efficacy.py"] == Path(fit.__file__).read_text()


def test_shuffle_renderer_waits_for_a_pilot_that_learned(tmp_path):
    path = tmp_path / "pilot.json"
    with pytest.raises(FileNotFoundError, match="pilot"):
        renderer.render("shuffle", path)
    pilot = {
        "experiment": "MP-L3-SPATIAL-TRANSFORMER-MIL-1",
        "training_change": rerun.TRAINING_CHANGE,
        "verdict": "pilot learned",
    }
    for wrong in (
        {"experiment": "MP-L3-SPATIAL-TRANSFORMER-MIL"},
        {"training_change": {"ml.optimizer.lr": 1e-4}},
        {"verdict": "did not learn"},
    ):
        path.write_text(json.dumps(pilot | wrong))
        with pytest.raises(ValueError):
            renderer.render("shuffle", path)
    path.write_text(json.dumps(pilot))
    members = check_policy(renderer.render("shuffle", path), "shuffle")
    assert original.DATASET in members
