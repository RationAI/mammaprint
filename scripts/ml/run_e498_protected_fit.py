"""Verify and publish the training-only E498 result without exposing private logs."""

from __future__ import annotations

import argparse
import json
import os
import stat
from pathlib import Path
from tempfile import TemporaryDirectory

from scripts.ml.run_e492_protected_fit import (
    FitStageError,
    check_input,
    preflight_publication,
    run_worker,
    sha256_file,
    verify_private,
)


FITTER = "scripts.ml.fit_e498_l1_cm5_feature_fusion"
FIT_ARTIFACTS = {
    "metrics.csv",
    "contrasts.csv",
    "folds.csv",
    "predictions.private.npz",
}


def verify_inputs(config: dict) -> None:
    if set(config) != {"reference_roster", "data_mapping", "cm5_pool"} or set(
        config["cm5_pool"]
    ) != {"pool", "pool_manifest"}:
        raise FitStageError("unexpected_source_scope")
    for label, spec in {
        **config["cm5_pool"],
        "reference_roster": config["reference_roster"],
        "data_mapping": config["data_mapping"],
    }.items():
        check_input(Path(spec["path"]), spec["sha256"], label)


def verify_result(
    result: Path, owner: int, config_digest: str, pool_digest: str
) -> str:
    verify_private(result, directory=True, mode=0o700, owner=owner)
    receipt = result / "manifest.json"
    if not stat.S_ISREG(receipt.lstat().st_mode):
        raise FitStageError("fit_manifest_not_regular")
    manifest = json.loads(receipt.read_bytes())
    expected = {
        "experiment": "E498",
        "scope": "train_oof",
        "train_rows": 1428,
        "normalized_families": 1413,
        "outer_folds": 5,
        "alpha": 1,
        "e90_pool_sha256": pool_digest,
        "primary_contrast": ["nested_feature_mixture", "h_optimus_1"],
        "test_inputs": [],
        "config_sha256": config_digest,
        "worker_sha256": sha256_file(
            Path(__file__).with_name(FITTER.rsplit(".", 1)[1] + ".py")
        ),
    }
    if manifest.get("archived_validation_used") is not False or any(
        manifest.get(key) != value for key, value in expected.items()
    ):
        raise FitStageError("fit_manifest_scope_or_provenance_mismatch")
    artifacts = manifest["artifacts"]
    if not isinstance(artifacts, dict) or artifacts.keys() != FIT_ARTIFACTS:
        raise FitStageError("fit_manifest_invalid_artifacts")
    if {child.name for child in result.iterdir()} != {receipt.name, *artifacts}:
        raise FitStageError("publication_unexpected_unlisted_files")
    for name, digest in artifacts.items():
        check_input(result / name, digest, "fit_artifact")
    for path in (receipt, *(result / name for name in artifacts)):
        path.chmod(0o600)
        verify_private(path, directory=False, mode=0o600, owner=owner)
    return sha256_file(receipt)


def fit_and_publish(config_path: Path, output: Path, scratch: Path) -> dict:
    if os.path.lexists(output):
        raise FitStageError("output_already_exists")
    config = json.loads(config_path.read_bytes())
    verify_inputs(config)
    config_digest = sha256_file(config_path)
    with TemporaryDirectory(prefix=".e498-stage-", dir=output.parent) as temp:
        stage = Path(temp)
        owner = preflight_publication(stage)
        result = stage / "result"
        with TemporaryDirectory(prefix="e498-logs-", dir=scratch) as logs:
            fit_env = {
                name: value
                for name, value in os.environ.items()
                if not name.startswith(("MLFLOW_", "HF_", "AWS_"))
            }
            run_worker(
                FITTER,
                [
                    "--config",
                    str(config_path),
                    "--output",
                    str(result),
                    "--threads",
                    "4",
                ],
                Path(logs) / "fit.private.log",
                env=fit_env,
            )
        digest = verify_result(
            result, owner, config_digest, config["cm5_pool"]["pool"]["sha256"]
        )
        if os.path.lexists(output):
            raise FitStageError("output_appeared_during_fit")
        result.rename(output)
    return {"status": "e498_feature_fusion_complete", "fit_manifest_sha256": digest}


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
        parser.exit(1, f"E498 stage failed: {exc}\n")
    except OSError as exc:
        parser.exit(1, f"E498 storage access failed with errno {exc.errno}\n")
    except (ValueError, KeyError, TypeError, AttributeError):
        parser.exit(1, "E498 invalid input or fit receipt schema\n")
    print(json.dumps(receipt, sort_keys=True), flush=True)


if __name__ == "__main__":
    main()
