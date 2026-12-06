"""Stage only the original E244 validation artifacts, then run the E241 dry check."""

import argparse
import fcntl
import hashlib
import json
import os
import stat
from pathlib import Path
from tempfile import TemporaryDirectory
from urllib.parse import quote

import pyarrow as pa
import torch
import torchvision
from mlflow import get_tracking_uri
from mlflow.store.artifact.mlflow_artifacts_repo import MlflowArtifactsRepository
from mlflow.tracking import MlflowClient
from mlflow.utils.credentials import get_default_host_creds
from mlflow.utils.rest_utils import http_request

from preprocessing.slide_statistics import _list_files
from scripts.ml import assemble_e253_l2_validation_bundle as assembler
from scripts.ml import build_e256_validation_metadata as metadata
from scripts.ml import replay_e241_l2_validation as replay


ROOT_MOUNT = "/e257-root"
SOURCE_MOUNTS = (
    "/e257-roster.csv",
    "/e257-first-ledger.csv",
    "/e257-followup-ledger.csv",
)
PROOF = "outputs/2x2-neighborhood-report-20261205/e243-validation-membership-verification.json"
TRACKING_URI = "http://mlflow-s3.rationai-mlflow"
EXPERIMENT = "3"
CONFIG = "configs/config-resolved.yaml"
CHECKPOINT = "checkpoints/best/checkpoint.ckpt"
ARM_BYTES = {
    "baseline": {CONFIG: 6092, CHECKPOINT: 31_585_893},
    "bare_real": {CONFIG: 6617, CHECKPOINT: 126_234_277},
    "bare_shuffled": {CONFIG: 6605, CHECKPOINT: 126_234_277},
}
BAG_BYTES = 23_973_271_424
MODEL_BYTES = sum(sum(arm.values()) for arm in ARM_BYTES.values())
ARTIFACT_BYTES = BAG_BYTES + MODEL_BYTES
READ_CHUNK_BYTES = 1024**2


def check_cpu_runtime():
    if (
        torch.__version__ != "2.11.0+cpu"
        or torch.version.cuda is not None
        or torchvision.__version__ != "0.26.0+cpu"
    ):
        raise ValueError("The exact CPU PyTorch runtime is required")
    torch.set_num_threads(4)
    pa.set_cpu_count(4)
    pa.set_io_thread_count(4)


def owner_directory(path):
    info = path.lstat()
    if (
        path.resolve() != path
        or not stat.S_ISDIR(info.st_mode)
        or stat.S_IMODE(info.st_mode) != 0o700
        or info.st_uid != os.geteuid()
    ):
        raise ValueError("An owner-only canonical project directory is required")


def exact_body(response, output, size):
    """Keep accepted artifact bytes within the verified listed size."""
    header = response.headers.get("Content-Length")
    if (
        response.status_code != 200
        or response.headers.get("Content-Encoding", "identity").lower() != "identity"
        or (header is not None and header != str(size))
    ):
        raise ValueError("Artifact response disagrees with the verified listing")
    checksum = hashlib.sha256()
    pending = size
    with output.open("xb") as target:
        while pending:
            block = response.raw.read(min(READ_CHUNK_BYTES, pending))
            if not block or len(block) > pending:
                raise OSError("Artifact body length differs from the verified listing")
            target.write(block)
            checksum.update(block)
            pending -= len(block)
        if response.raw.read(1):
            raise OSError("Artifact body is longer than its verified listing")
    return checksum.hexdigest()


def fetch_artifact(uri, relative, destination, size):
    """Follow the repository's proxied MLflow artifact and credential pattern."""
    resolved = MlflowArtifactsRepository.resolve_uri(uri, TRACKING_URI)
    host = get_default_host_creds(resolved)
    with http_request(
        host,
        "/" + quote(relative, safe="/"),
        "GET",
        stream=True,
        allow_redirects=False,
        max_retries=0,
        extra_headers={"Accept-Encoding": "identity"},
    ) as response:
        return exact_body(response, destination, size)


def check_run(client, arm):
    expected_artifact_uri = f"mlflow-artifacts:/{EXPERIMENT}/{arm.run_id}/artifacts"
    info = client.get_run(arm.run_id).info
    if (
        info.run_id != arm.run_id
        or info.experiment_id != EXPERIMENT
        or info.status != "FINISHED"
        or info.artifact_uri != expected_artifact_uri
    ):
        raise ValueError("The pinned original run or artifact root differs")
    return expected_artifact_uri


def save_json(path, value):
    with path.open("x", encoding="utf-8") as handle:
        json.dump(value, handle, indent=2, allow_nan=False, sort_keys=True)
        handle.write("\n")


def stage_input(input_path, work, source_paths, proof, client, *, storage_owner=None):
    # Listing and all subsequent body reads are restricted to the original val URI
    # and the six immutable locators for the three exact historical model artifacts.
    inventory = _list_files(replay.SOURCE_URI, None)
    listing_file = work / "canonical-listing.private.json"
    save_json(listing_file, inventory)
    metadata.build(
        *source_paths, listing_file, proof, input_path, storage_owner=storage_owner
    )
    _, eligible = assembler.load_seed(input_path / assembler.SEED)
    admitted = {slide: inventory[slide] for slide in sorted(eligible)}
    if (
        len(admitted) != replay.EXPECTED_ROWS
        or sum(item["bytes"] for item in admitted.values()) != BAG_BYTES
    ):
        raise ValueError("Admitted original validation artifact size differs")
    source_uris = {name: check_run(client, arm) for name, arm in replay.ARMS.items()}
    if source_uris.keys() != ARM_BYTES.keys():
        raise ValueError("Source run registry and payload-size pins disagree")

    bag_dir = input_path / assembler.BAGS
    bag_dir.mkdir(mode=0o700)
    for item in admitted.values():
        relative = item["name"]
        fetch_artifact(replay.SOURCE_URI, relative, bag_dir / relative, item["bytes"])
    arms_dir = input_path / "arms"
    arms_dir.mkdir(mode=0o700)
    pins = {}
    for name, uri in source_uris.items():
        arm_dir = arms_dir / name
        arm_dir.mkdir(mode=0o700)
        arm = {"run_id": replay.ARMS[name].run_id}
        for field, remote in (("recipe", CONFIG), ("checkpoint", CHECKPOINT)):
            path = arm_dir / Path(remote).name
            checksum = fetch_artifact(uri, remote, path, ARM_BYTES[name][remote])
            arm[field] = {
                "path": str(path.relative_to(input_path)),
                "sha256": checksum,
            }
        pins[name] = arm
    arms_pins = input_path / assembler.ARMS_PINS
    save_json(arms_pins, pins)
    checksum = metadata.sha256(arms_pins.read_bytes())
    bundle_sha = assembler.assemble(input_path, checksum, storage_owner=storage_owner)[
        "bundle_sha256"
    ]
    dry = replay.replay(
        input_path / assembler.BUNDLE,
        bundle_sha,
        input_path / "e241-preflight",
        dry_run=True,
    )
    expected_dry = {
        "cohort": replay.COHORT,
        "local_bundle_sha256": bundle_sha,
        "locked_validation_rows": replay.EXPECTED_ROWS,
        "historical_eligible_rows": replay.EXPECTED_ROWS,
        "historical_matches_locked_roster": True,
        "dry_run_metadata_and_checkpoint_checks_only": True,
        "dataset_split_opened": "val",
        "scored_slide_forwards": 0,
    }
    if set(dry) != {*expected_dry, "checkpoint_pins"} or any(
        type(dry.get(key)) is not type(value) or dry[key] != value
        for key, value in expected_dry.items()
    ):
        raise ValueError("The protected preflight differs from the reviewed scope")
    expected_pins = {
        name: {
            "run_id": arm.run_id,
            "logged_step": arm.step,
            "recipe_sha256": pins[name]["recipe"]["sha256"],
            "checkpoint_sha256": pins[name]["checkpoint"]["sha256"],
        }
        for name, arm in replay.ARMS.items()
    }
    if dry["checkpoint_pins"] != expected_pins:
        raise ValueError("Preflight checkpoint pins differ from the staged sources")
    receipt_bytes = (input_path / "e241-preflight/receipt.json").read_bytes()
    if json.loads(receipt_bytes) != dry:
        raise ValueError("Protected dry-run receipt differs from the checked result")
    save_json(
        input_path / "e257-stage-receipt.json",
        {
            "cohort": replay.COHORT,
            "artifact_bytes": ARTIFACT_BYTES,
            "eligible_bags": len(admitted),
            "checkpoint_and_recipe_files": 2 * len(pins),
            "membership_sha256": metadata.MEMBERSHIP_SHA,
            "seed_sha256": metadata.SEED_SHA,
            "bundle_sha256": bundle_sha,
            "e241_dry_run_sha256": metadata.sha256(receipt_bytes),
            "slide_forwards": 0,
        },
    )


def run(root, source_paths, proof):
    owner_directory(root)
    deposit = root / "input"
    output = root / "output"
    with os.fdopen(
        os.open(
            root / ".e257-stage.lock", os.O_CREAT | os.O_RDWR | os.O_NOFOLLOW, 0o600
        )
    ) as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        if os.path.lexists(deposit):
            raise ValueError("The E244 input already exists")
        if os.path.lexists(output):
            owner_directory(output)
            if any(output.iterdir()):
                raise ValueError("The E244 scoring output is not empty")
        if get_tracking_uri() != TRACKING_URI:
            raise ValueError("Unexpected cluster MLflow tracking endpoint")
        client = MlflowClient(tracking_uri=TRACKING_URI)
        with TemporaryDirectory(prefix=".e257-staging-", dir=root) as temporary:
            work = Path(temporary)
            ready = work / "input"
            ready.mkdir(mode=0o700)
            stage_input(ready, work, source_paths, proof, client)
            if not output.exists():
                output.mkdir(mode=0o700)
            if os.path.lexists(deposit):
                raise ValueError("The E244 input already exists")
            ready.rename(deposit)


def main():
    os.umask(0o077)
    parser = argparse.ArgumentParser(description=__doc__)
    parser.parse_args()
    check_cpu_runtime()
    run(Path(ROOT_MOUNT), tuple(Path(path) for path in SOURCE_MOUNTS), Path(PROOF))


if __name__ == "__main__":
    main()
