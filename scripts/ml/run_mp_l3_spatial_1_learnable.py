"""Rerun both L3 spatial contrasts with smaller steps and a learnability gate.

The recorded fits never beat a constant prediction, so their arm differences say
nothing about spatial encoding. This worker changes the learning rate and the
head dropout in every arm. It runs seed 0 first and stops if either arm fails the
gate. It reports a paired difference only when all six fits pass.
"""

import copy
import csv
import json
import os
import subprocess
import sys
from pathlib import Path

from scripts.ml import l3_a40_efficacy as fit
from scripts.ml import l3_a40_pilot_configs as pilot_config
from scripts.ml.l3_a40_pilot_inputs import PilotInputError, require
from scripts.ml.l3_a40_pilot_run import DATA, WORK


TRAINING_CHANGE = {"ml.optimizer.lr": 1e-5, "ml.head.dropout": 0.0}
SHUFFLE_DATASET = "scripts.ml.l3_a40_coordinate_shuffle.CoordinateControlDataset"
# Each contrast names its reference and treated arm. The first takes the slot of
# the original PE-off arm and the second the slot of the PE-on arm.
CONTRASTS = {
    "pe": {
        "experiment": "MP-L3-SPATIAL-TRANSFORMER-MIL-1",
        "arms": ("pe-zero", "pe-point-one"),
        "difference": "paired_pe_on_minus_off",
    },
    "shuffle": {
        "experiment": "MP-L3-SPATIAL-COORDINATE-SHUFFLE-1",
        "arms": ("coords-true", "coords-shuffled"),
        "difference": "paired_shuffled_minus_true",
    },
}
PHASES = {"pilot": (0,), "main": (1, 2)}


def job_name(contrast):
    return "mammaprint-" + CONTRASTS[contrast]["experiment"].lower()


def relabel(value, contrast):
    """Rename the original arms in every string of a command or resolved config."""
    if isinstance(value, dict):
        return {key: relabel(item, contrast) for key, item in value.items()}
    if isinstance(value, list | tuple):
        return type(value)(relabel(item, contrast) for item in value)
    if isinstance(value, str):
        for old, new in zip(
            pilot_config.ARMS, CONTRASTS[contrast]["arms"], strict=True
        ):
            value = value.replace(old, new)
    return value


def rerun_argv(argv, contrast, seed, slot):
    argv = relabel(argv, contrast)
    if contrast == "shuffle":
        off, on = (f"ml.aggregator.pe_scale={x}" for x in pilot_config.ARMS.values())
        edits = {off: on}
        for split in ("train", "val"):
            target = f"datamodule.{split}._target_="
            edits[target + pilot_config.DATASET] = target + SHUFFLE_DATASET
        argv = [edits.get(item, item) for item in argv]
        shuffled = str(slot == "pe-point-one").lower()
        argv += [
            override
            for split in ("train", "val")
            for override in (
                f"+datamodule.{split}.shuffle_coordinates={shuffled}",
                f"+datamodule.{split}.shuffle_fit_seed={seed}",
            )
        ]
    return (*argv, *(f"{key}={value}" for key, value in TRAINING_CHANGE.items()))


def expected_config(original, contrast, seed, slot):
    """Apply only the intended edits to the resolved original recipe."""
    config = relabel(copy.deepcopy(original), contrast)
    ml, hyperparameters = config["ml"], config["metadata"]["hyperparameters"]
    ml["optimizer"]["lr"] = hyperparameters["lr"] = TRAINING_CHANGE["ml.optimizer.lr"]
    ml["head"]["dropout"] = TRAINING_CHANGE["ml.head.dropout"]
    if contrast == "shuffle":
        scale = pilot_config.ARMS["pe-point-one"]
        ml["aggregator"]["pe_scale"] = hyperparameters["pe_scale"] = scale
        for split in ("train", "val"):
            config["datamodule"][split] |= {
                "_target_": SHUFFLE_DATASET,
                "shuffle_coordinates": slot == "pe-point-one",
                "shuffle_fit_seed": seed,
            }
    return config


def commands_for(contrast, seeds, config_dir, paths, resolve_cli):
    # The first call checks the original recipe against the sealed E530 config.
    originals = fit.commands_for(config_dir, paths, resolve_cli)
    commands = {}
    for seed, slot in fit.FIT_ORDER:
        if seed not in seeds:
            continue
        original = originals[fit.fit_id(seed, slot)]
        argv = rerun_argv(original, contrast, seed, slot)
        require(
            resolve_cli(argv)
            == expected_config(resolve_cli(original), contrast, seed, slot),
            "rerun differs from the original recipe beyond the intended edits",
        )
        commands[relabel(fit.fit_id(seed, slot), contrast)] = argv
    return commands


def training_mean_mae(mapping):
    """Validation MAE of always predicting the mean training index."""
    targets = {"train": [], "val": []}
    with mapping.open(newline="", encoding="utf-8") as stream:
        for row in csv.DictReader(stream):
            targets[row["split"]].append(float(row["mammaprint_index"]))
    mean = sum(targets["train"]) / len(targets["train"])
    return sum(abs(value - mean) for value in targets["val"]) / len(targets["val"])


def learned(selected, constant_mae):
    spearman = selected["validation_spearman"]
    return (
        selected["validation_mae"] < constant_mae
        and spearman is not None
        and spearman > 0
    )


def summarize(contrast, receipts, exit_code, constant_mae):
    """Gate every finished fit, then report the contrast only if all six passed."""
    gates = {
        run_id: learned(receipt["selected"], constant_mae)
        for run_id, receipt in receipts.items()
        if "selected" in receipt
    }
    finished = exit_code == 0 and len(gates) == len(receipts)
    result = {
        "experiment": CONTRASTS[contrast]["experiment"],
        "training_change": TRAINING_CHANGE,
        "training_mean_validation_mae": constant_mae,
        "selected": {key: value.get("selected") for key, value in receipts.items()},
        "learned": gates,
        CONTRASTS[contrast]["difference"]: None,
    }
    if not finished:
        return result | {"verdict": "incomplete"}
    if not all(gates.values()):
        return result | {"verdict": "did not learn"}
    if len(receipts) < len(fit.FIT_ORDER):
        return result | {"verdict": "pilot learned"}
    slots = {
        fit.fit_id(seed, slot): receipts[relabel(fit.fit_id(seed, slot), contrast)]
        for seed, slot in fit.FIT_ORDER
    }
    changes = fit.paired_results(slots, exit_code)
    return result | {
        CONTRASTS[contrast]["difference"]: changes,
        "verdict": "incomplete" if changes is None else "learned",
    }


def report(label, value):
    print(f"{label}=" + json.dumps(value, allow_nan=False, sort_keys=True), flush=True)


def launch(contrast):
    stage = fit.read_stage()
    constant_mae = training_mean_mae(DATA / "admitted/mapping.csv")
    outputs = {phase: WORK / "results" / phase for phase in PHASES}
    commands = {
        phase: commands_for(
            contrast,
            seeds,
            Path("configs"),
            (
                DATA / "embeddings",
                DATA / "admitted",
                stage["input_lock_sha256"],
                outputs[phase],
            ),
            fit.resolve_cli,
        )
        for phase, seeds in PHASES.items()
    }
    receipts, name = {}, job_name(contrast)
    for phase, runs in commands.items():
        spec = fit.batch_spec(runs) | {"batch_id": name}
        code = fit.run_batch(spec, outputs[phase], WORK / "fits" / phase, phase, name)
        for run_id in runs:
            path = outputs[phase] / run_id / "efficacy-fit-receipt.json"
            receipts[run_id] = json.loads(path.read_bytes()) if path.is_file() else {}
            report("l3_spatial_fit", {"id": run_id, **receipts[run_id]})
        result = summarize(contrast, receipts, code, constant_mae)
        result["stage"] = {key: stage[key] for key in fit.STAGE_FIELDS}
        report(f"l3_spatial_{phase}_result", result)
        if result["verdict"] != "pilot learned":
            break
    # A model that did not learn is a valid outcome. Only a broken run fails the Job.
    return int(result["verdict"] == "incomplete")


def main():
    os.umask(0o077)
    try:
        (contrast,) = sys.argv[1:]
        return launch(contrast)
    except PilotInputError as error:
        print(f"L3 spatial rerun stopped: {error}", file=sys.stderr)
    except (
        OSError,
        ValueError,
        RuntimeError,
        TypeError,
        KeyError,
        subprocess.SubprocessError,
    ) as error:
        # The message could hold a slide ID, so report only the type.
        print(f"L3 spatial rerun failed: {type(error).__name__}", file=sys.stderr)
    return 1


if __name__ == "__main__":
    raise SystemExit(main())
