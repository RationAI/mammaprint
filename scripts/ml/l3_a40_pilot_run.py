"""Verify and run the actual ml.train entry point for both pilot arms."""

import json
import os
import runpy
import subprocess
import sys
from pathlib import Path

import yaml

from scripts.ml import l3_a40_pilot_configs as config
from scripts.ml import l3_a40_pilot_telemetry as metrics
from scripts.ml.l3_a40_pilot_inputs import PilotInputError, require
from scripts.ml.run_training_batch import run_batch, validate_spec


ROOT = Path("/training-scratch")
WORK = ROOT / "pilot-work"
DATA = ROOT / "pilot-data"
JOB = "mammaprint-e530-l3-a40-operational-pilot-20261207"


def verify_cli_pair(commands, stage, admitted, digest, output):
    normalized = {}
    for arm, argv in commands.items():
        result = subprocess.run(
            [sys.executable, *argv, "--cfg", "job", "--resolve"],
            check=True,
            capture_output=True,
            text=True,
            timeout=120,
        )
        normalized[arm] = config.comparable(
            yaml.safe_load(result.stdout), arm, stage, admitted, digest, output
        )
    require(
        len(normalized) == 2 and normalized["pe-zero"] == normalized["pe-point-one"],
        "actual ml.train CLI arms differ beyond PE and run identity",
    )


def child(overrides):
    require(overrides[:2] == ["-m", "ml.train"], "unexpected pilot child entry point")
    probe = metrics.FitTelemetry()
    metrics.ACTIVE = probe
    try:
        probe.thread.start()
        sys.argv = ["ml.train", *overrides[2:]]
        runpy.run_module("ml.train", run_name="__main__")
        result = probe.completed()
        run_dir = Path(os.environ["TRAIN_RUN_DIR"])
        receipt = json.loads((run_dir / "epoch-receipt.json").read_bytes()) | result
        with (run_dir / "pilot-receipt.json").open("x", encoding="utf-8") as file:
            json.dump(receipt, file, sort_keys=True, allow_nan=False)
        return int(not result["within_80_percent"])
    finally:
        metrics.ACTIVE = None
        probe.close()


def matched_runtime(receipts):
    if set(receipts) != set(config.ARMS):
        return False
    runtimes = []
    for arm in config.ARMS:
        receipt = receipts[arm]
        runtime = receipt.get("runtime")
        if (
            not isinstance(runtime, dict)
            or runtime.keys() != metrics.RUNTIME_FIELDS
            or runtime["fp32_policy"] != metrics.FP32_POLICY
            or not runtime["device_uuid_sha256"]
            or receipt.get("precision_boundary_checks")
            != sorted(metrics.PRECISION_BOUNDARIES)
        ):
            return False
        runtimes.append(runtime)
    return runtimes[0] == runtimes[1]


def launch():
    stage_receipt = json.loads((DATA / "stage-receipt.json").read_bytes())
    require(
        stage_receipt["status"] == "verified_staged_metadata",
        "missing verified pilot stage",
    )
    digest = stage_receipt["input_lock_sha256"]
    stage, admitted, output = DATA / "embeddings", DATA / "admitted", WORK / "results"
    commands = config.resolved_pair(Path("configs"), stage, admitted, digest, output)
    verify_cli_pair(commands, stage, admitted, digest, output)
    spec = validate_spec(
        {
            "version": 1,
            "batch_id": JOB,
            "max_parallel": 1,
            "runs": [
                {
                    "id": arm,
                    "argv": [
                        "timeout",
                        "--signal=TERM",
                        "--kill-after=30s",
                        "90m",
                        sys.executable,
                        "-m",
                        "scripts.ml.l3_a40_pilot_run",
                        "child",
                        *argv,
                    ],
                }
                for arm, argv in commands.items()
            ],
        }
    )
    # Each child owns its CUDA context and its independent peak counters.
    code = run_batch(spec, output, WORK / "fits", "e530", "pilot")
    result = {}
    for arm in commands:
        path = output / arm / "pilot-receipt.json"
        result[arm] = (
            json.loads(path.read_bytes())
            if path.is_file()
            else {"status": "incomplete"}
        )
    runtime_matches = matched_runtime(result)
    passed = (
        code == 0
        and runtime_matches
        and all(receipt.get("within_80_percent") is True for receipt in result.values())
    )
    print(
        "l3_pilot_result="
        + json.dumps(
            {
                "stage": stage_receipt,
                "arms": result,
                "runtime_matches": runtime_matches,
                "passed_operation": passed,
            },
            sort_keys=True,
            allow_nan=False,
        ),
        flush=True,
    )
    return int(not passed)


def main():
    os.umask(0o077)
    try:
        return (
            child(sys.argv[2:]) if sys.argv[1:] and sys.argv[1] == "child" else launch()
        )
    except PilotInputError as error:
        print(f"L3 pilot operational gate failed: {error}", file=sys.stderr)
    except (
        OSError,
        ValueError,
        RuntimeError,
        TypeError,
        KeyError,
        subprocess.SubprocessError,
    ):
        print(
            "L3 pilot operational gate failed before producing a complete receipt",
            file=sys.stderr,
        )
    return 1


if __name__ == "__main__":
    raise SystemExit(main())
