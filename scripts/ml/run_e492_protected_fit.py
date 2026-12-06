"""Run the sealed E492 fitter and publish verified outputs on the project volume."""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import re
import stat
import subprocess
import sys
from pathlib import Path
from tempfile import TemporaryDirectory


FITTER = "scripts.ml.run_e492_nested_optimus_mitosis"
BINDER = "scripts.ml.assemble_e492_train_inputs"
SHA256 = re.compile(r"[0-9a-f]{64}")
ARTIFACT_NAME = re.compile(r"[a-zA-Z0-9][a-zA-Z0-9_.-]*")
PROBE = b"E492 same-volume probe\n"
ARTIFACTS = {
    "metrics.csv",
    "contrasts.csv",
    "risk-coverage.csv",
    "folds.csv",
    "predictions.private.npz",
}
BINDER_DIAGNOSTIC_LIMIT = 4096
BINDER_FAILURE_STAGES = {
    "source_lock",
    "original_training",
    "l1_identity",
    "l1_train_indices",
    "l1_features",
    "detector_summary",
    "publish",
}


class FitStageError(ValueError):
    """An output-safe diagnostic from the E492 stage."""


def sha256_file(path: Path) -> str:
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def check_input(path: Path, expected_digest: str, label: str) -> None:
    if not stat.S_ISREG(path.lstat().st_mode):
        raise FitStageError(f"{label}_not_regular")
    if not SHA256.fullmatch(expected_digest) or sha256_file(path) != expected_digest:
        raise FitStageError(f"{label}_digest_mismatch")


def verify_private(path: Path, *, directory: bool, mode: int, owner: int) -> None:
    attrs = path.lstat()
    correct_type = (
        stat.S_ISDIR(attrs.st_mode) if directory else stat.S_ISREG(attrs.st_mode)
    )
    if not correct_type:
        raise FitStageError("publication_wrong_path_type")
    # Compare to the owner assigned by the same backing volume before the fit.
    # NFS may present a different numeric identity from the container euid.
    if attrs.st_uid != owner:
        raise FitStageError("publication_owner_differs_from_volume_probe")
    if stat.S_IMODE(attrs.st_mode) & 0o777 != mode:
        raise FitStageError("publication_incorrect_access_bits")


def preflight_publication(stage: Path) -> int:
    owner = stage.lstat().st_uid
    stage.chmod(0o700)
    verify_private(stage, directory=True, mode=0o700, owner=owner)
    first = stage / "probe-first"
    first.mkdir(mode=0o700)
    probe = first / "probe"
    with probe.open("xb") as stream:
        stream.write(PROBE)
    probe.chmod(0o600)
    renamed = stage / "probe-second"
    first.rename(renamed)
    verify_private(renamed, directory=True, mode=0o700, owner=owner)
    renamed_file = renamed / probe.name
    verify_private(renamed_file, directory=False, mode=0o600, owner=owner)
    if renamed_file.read_bytes() != PROBE:
        raise FitStageError("publication_probe_readback_mismatch")
    renamed_file.unlink()
    renamed.rmdir()
    return owner


def verify_fit(result: Path, owner: int, expected_receipt: dict) -> str:
    verify_private(result, directory=True, mode=0o700, owner=owner)
    receipt = result / "manifest.json"
    if not stat.S_ISREG(receipt.lstat().st_mode):
        raise FitStageError("fit_manifest_not_regular")
    content = receipt.read_bytes()
    manifest = json.loads(content)
    if any(manifest.get(key) != value for key, value in expected_receipt.items()):
        raise FitStageError("fit_manifest_scope_or_provenance_mismatch")
    artifacts = manifest.get("artifacts")
    if (
        not isinstance(artifacts, dict)
        or artifacts.keys() != ARTIFACTS
        or not all(
            ARTIFACT_NAME.fullmatch(name)
            and name != receipt.name
            and isinstance(digest, str)
            and SHA256.fullmatch(digest)
            for name, digest in artifacts.items()
        )
    ):
        raise FitStageError("fit_manifest_invalid_artifacts")
    if {child.name for child in result.iterdir()} != {receipt.name, *artifacts}:
        raise FitStageError("publication_unexpected_unlisted_files")
    for name, digest in artifacts.items():
        check_input(result / name, digest, "fit_artifact")
    for name in (receipt.name, *artifacts):
        path = result / name
        path.chmod(0o600)
        verify_private(path, directory=False, mode=0o600, owner=owner)
    return hashlib.sha256(content).hexdigest()


def binder_stage_diagnostic(path: Path) -> str:
    with path.open("rb") as stream:
        start = max(0, path.stat().st_size - BINDER_DIAGNOSTIC_LIMIT)
        stream.seek(start)
        if start:
            stream.readline(BINDER_DIAGNOSTIC_LIMIT)
        lines = stream.read(BINDER_DIAGNOSTIC_LIMIT).splitlines()
    if not lines:
        return ""
    try:
        report = json.loads(lines[-1])
    except (ValueError, UnicodeError):
        return ""
    if (
        not isinstance(report, dict)
        or report.keys() != {"error", "stage"}
        or report["error"] != "e492_binding_failed"
        or not isinstance(report["stage"], str)
        or report["stage"] not in BINDER_FAILURE_STAGES
    ):
        return ""
    return "_" + report["stage"]


def run_worker(
    module: str,
    args: list[str],
    path: Path,
    *,
    env: dict[str, str] | None = None,
) -> None:
    stderr_path = path.with_suffix(".stderr")
    with path.open("xb") as log, stderr_path.open("xb") as stderr:
        process = subprocess.run(
            [sys.executable, "-m", module, *args],
            stdin=subprocess.DEVNULL,
            stdout=log,
            stderr=stderr,
            check=False,
            env=env,
        )
    if process.returncode:
        stage = "binder" if module == BINDER else "fitter"
        diagnosis = (
            binder_stage_diagnostic(stderr_path)
            if module == BINDER and process.returncode == 2
            else ""
        )
        raise FitStageError(f"{stage}_exit_{process.returncode}{diagnosis}")


def build_fit_inputs(config: dict, scratch: Path) -> dict:
    binder = config["binder"]
    lock = binder["lock"]
    check_input(Path(lock["path"]), lock["sha256"], "training_source_lock")
    sources = binder["sources"]
    for path in sources.values():
        if not stat.S_ISREG(Path(path).lstat().st_mode):
            raise FitStageError("mounted_source_not_regular")
    bundle = scratch / "bound-input"
    argv = ["--lock", lock["path"], "--output", str(bundle)]
    for name, path in sources.items():
        argv.extend((f"--{name}", path))
    run_worker(BINDER, argv, scratch / "bind.private.log")
    fitted_config = {}
    for name, filename in (
        ("inputs", "inputs.npz"),
        ("inputs_manifest", "manifest.json"),
    ):
        path = bundle / filename
        if not stat.S_ISREG(path.lstat().st_mode):
            raise FitStageError("bound_input_not_regular")
        fitted_config[name] = {"path": str(path), "sha256": sha256_file(path)}
    return fitted_config


def fit_and_publish(config_path: Path, output: Path, scratch: Path) -> dict:
    config = json.loads(config_path.read_bytes())
    if os.path.lexists(output):
        raise FitStageError("output_already_exists")
    with TemporaryDirectory(prefix=".e492-stage-", dir=output.parent) as temp:
        stage = Path(temp)
        owner = preflight_publication(stage)
        result = stage / "result"
        with TemporaryDirectory(prefix="e492-inputs-", dir=scratch) as temp_work:
            work = Path(temp_work)
            fit_inputs = build_fit_inputs(config, work)
            fit_config = work / "fit-config.json"
            fit_config.write_text(json.dumps(fit_inputs, sort_keys=True))
            fit_env = {
                name: value
                for name, value in os.environ.items()
                if not name.startswith(("MLFLOW_", "HF_", "AWS_"))
            }
            run_worker(
                FITTER,
                [
                    "--config",
                    str(fit_config),
                    "--output",
                    str(result),
                    "--threads",
                    "4",
                ],
                work / "fit.private.log",
                env=fit_env,
            )
            source_receipt = fit_inputs["inputs_manifest"]
            digest = verify_fit(
                result,
                owner,
                {
                    "experiment": "E492",
                    "scope": "train_oof",
                    "train_rows": 1428,
                    "folds": 5,
                    "model_arms": config["model_arms"],
                    "archive_inputs": [],
                    "test_inputs": [],
                    "input_config_sha256": sha256_file(fit_config),
                    "inputs_sha256": fit_inputs["inputs"]["sha256"],
                    "inputs_manifest_sha256": source_receipt["sha256"],
                    "source_lock_sha256": config["binder"]["lock"]["sha256"],
                    "worker_sha256": config["fitter_sha256"],
                },
            )
            provenance = Path(source_receipt["path"]).read_bytes()
            if hashlib.sha256(provenance).hexdigest() != source_receipt["sha256"]:
                raise FitStageError("bound_input_receipt_changed")
            published_input_receipt = result / "training-input-receipt.json"
            with published_input_receipt.open("xb") as stream:
                stream.write(provenance)
            verify_private(
                published_input_receipt, directory=False, mode=0o600, owner=owner
            )
        if os.path.lexists(output):
            raise FitStageError("output_appeared_during_fit")
        result.rename(output)
    return {
        "status": "e492_nested_fit_complete",
        "fit_manifest_sha256": digest,
        "training_input_manifest_sha256": fit_inputs["inputs_manifest"]["sha256"],
        "publication_storage_uid": owner,
        "effective_uid": os.geteuid(),
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--scratch", type=Path, required=True)
    args = parser.parse_args()
    os.umask(0o077)
    try:
        receipt = fit_and_publish(args.config, args.output, args.scratch)
    except FitStageError as exc:
        parser.exit(1, f"E492 stage failed: {exc}\n")
    except OSError as exc:
        parser.exit(1, f"E492 storage access failed with errno {exc.errno}\n")
    except (ValueError, KeyError, TypeError, AttributeError):
        parser.exit(1, "E492 invalid input or fit receipt schema\n")
    print(json.dumps(receipt, sort_keys=True), flush=True)


if __name__ == "__main__":
    main()
