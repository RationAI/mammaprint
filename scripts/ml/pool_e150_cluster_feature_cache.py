"""Stage original training CM5 tile bags once and publish an E147 feature cache."""

from __future__ import annotations

import argparse
import fcntl
import json
import os
import re
import shutil
from collections import defaultdict
from contextlib import contextmanager
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np
import pyarrow.parquet as pq
from numpy.lib.format import open_memmap
from threadpoolctl import threadpool_limits

from preprocessing.slide_statistics import _staged_file, digest, file_digest
from scripts.ml.e147_cluster_feature_contract import (
    check_feature_manifest,
    compile_partitions,
    lock_contents,
    read_training,
)
from scripts.ml.pool_e105_l2_conditional_evidence import load_lock, verified_archives
from scripts.ml.pool_e145_cluster_conditional import (
    N_CLUSTERS,
    fit_dictionaries,
    pool_bag,
    read_bag,
    update_family_sample,
)


SOURCE_LOCK_SHA = "bcf0584a74e755b92889b667441c2664e9c99eeae106f1b20fda5bdfbc2be11f"
PARTITION_LOCK_SHA = "dc2926442903a611d3b6a7830bd6dc6276222964a0f2efb95fadafc4990612e3"
PROTECTED_DIGEST = re.compile(r"[0-9a-f]{64}")


def checked_json(path, expected=None):
    if path.is_symlink() or (expected is not None and file_digest(path) != expected):
        raise ValueError(f"Unexpected protected manifest: {path.name}")
    return json.loads(path.read_bytes())


def save_json(path, value):
    with path.open("x", encoding="utf-8") as stream:
        json.dump(value, stream, indent=2, sort_keys=True, allow_nan=False)
        stream.write("\n")


@contextmanager
def publish_lock(output):
    """Serialize writers targeting the same protected directory."""
    if not output.parent.is_dir():
        raise ValueError("Create the authorized output parent before running")
    target = output.parent / f".{output.name}.lock"
    descriptor = os.open(target, os.O_CREAT | os.O_RDWR | os.O_NOFOLLOW, 0o600)
    with os.fdopen(descriptor, "r+") as stream:
        try:
            fcntl.flock(stream, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError as exc:
            raise ValueError(
                "Another process is writing this protected destination"
            ) from exc
        if output.exists() or output.is_symlink():
            raise ValueError("The complete destination already exists")
        yield


def ensure_private_directory(path):
    if path.is_symlink() or not path.is_dir() or path.stat().st_mode & 0o077:
        raise ValueError("Stage directories must be owner-only and may not be symlinks")


def stage_identity(plan, partition_sha, source_receipt, source_lock_sha):
    return {
        "schema_version": 1,
        "scope": "train_only",
        "source_lock_sha256": source_lock_sha,
        "partition_lock_sha256": partition_sha,
        "roster_sha256": plan["roster_sha256"],
        "reference_pool_sha256": plan["reference_pool_sha256"],
        "canonical_slide_order_sha256": plan["canonical_slide_order_sha256"],
        "n_train": plan["n_train"],
        "width": plan["width"],
        "tiles": plan["tiles"],
        "source": source_receipt,
    }


def object_expectation(data, row, size):
    return {
        "ordinal": row,
        "file": f"objects/{row:04d}/bag.parquet",
        "count": int(data.counts[row]),
        "fold": int(data.folds[row]),
        "bytes": size,
    }


def verify_object_metadata(root, expected, actual, *, check_bytes):
    path = root / expected["file"]
    if (
        any(actual.get(k) != v for k, v in expected.items())
        or set(actual) != {*expected, "sha256"}
        or not isinstance(actual.get("sha256"), str)
        or PROTECTED_DIGEST.fullmatch(actual["sha256"]) is None
        or path.is_symlink()
        or not path.is_file()
        or path.stat().st_size != expected["bytes"]
    ):
        raise ValueError(f"Invalid staged training ordinal {expected['ordinal']}")
    if check_bytes and file_digest(path) != actual["sha256"]:
        raise ValueError(
            f"Staged training bytes changed at ordinal {expected['ordinal']}"
        )
    return path


def initialize_stage(partial, identity):
    if partial.is_symlink():
        raise ValueError("A partial stage may not be a symlink")
    if not partial.exists():
        # Create the private partial-stage layout atomically as well.
        with TemporaryDirectory(
            prefix=f".{partial.name}-init-", dir=partial.parent
        ) as temp:
            initial = Path(temp) / "ready"
            initial.mkdir(mode=0o700)
            (initial / "objects").mkdir(mode=0o700)
            save_json(initial / "identity.json", identity)
            initial.rename(partial)
    ensure_private_directory(partial)
    ensure_private_directory(partial / "objects")
    if checked_json(partial / "identity.json") != identity:
        raise ValueError("Partial stage belongs to a different source or partition")
    # A terminated process can leave its owner-private, unpublished temporary
    # object behind. The destination lock is held, so only a new writer runs.
    for folder, name_pattern in (
        (partial, r"[.]manifest-[a-z0-9_]{8}"),
        (partial / "objects", r"[.]object-[0-9]{4}-[a-z0-9_]{8}"),
    ):
        for path in folder.iterdir():
            if re.fullmatch(name_pattern, path.name):
                ensure_private_directory(path)
                shutil.rmtree(path)


def stage_training(archive, data, identity, output):
    if set(archive.files) != set(data.slide_ids):
        raise ValueError(
            "Only the complete canonical training roster may enter staging"
        )
    if (
        archive.uri != identity["source"]["uri"]
        or digest(archive.files) != identity["source"]["admitted_inventory_sha256"]
    ):
        raise ValueError(
            "Admitted original objects differ from the bound source receipt"
        )
    if (
        sum(info["bytes"] for info in archive.files.values())
        != identity["source"]["compressed_admitted_bytes"]
    ):
        raise ValueError("The authorized admitted byte count differs from the stage")
    partial = output.parent / f".{output.name}.partial"
    with publish_lock(output):
        initialize_stage(partial, identity)
        objects = partial / "objects"
        receipts = []
        expected_directories = {f"{i:04d}" for i in range(len(data.slide_ids))}
        if any(p.name not in expected_directories for p in objects.iterdir()):
            raise ValueError("Unexpected object in the protected partial stage")
        for i, slide in enumerate(data.slide_ids):
            item = archive.files[slide]
            expected = object_expectation(data, i, item["bytes"])
            dest = objects / f"{i:04d}"
            if dest.exists() or dest.is_symlink():
                ensure_private_directory(dest)
                receipt = checked_json(dest / "receipt.json")
                verify_object_metadata(partial, expected, receipt, check_bytes=True)
            else:
                try:
                    receipt = stage_object(archive, item, expected, objects, dest)
                except Exception:
                    raise RuntimeError(
                        f"Staging failed at training ordinal {i}"
                    ) from None
            receipts.append(receipt)
        complete = identity | {"status": "complete", "bags": receipts}
        path = partial / "manifest.json"
        if path.exists():
            if checked_json(path) != complete:
                raise ValueError(
                    "Completed partial-stage receipt differs from the checked files"
                )
        else:
            with TemporaryDirectory(prefix=".manifest-", dir=partial) as temp:
                draft = Path(temp) / "manifest.json"
                save_json(draft, complete)
                draft.rename(path)
        partial.rename(output)
    return file_digest(output / "manifest.json")


def stage_object(archive, item, expected, objects, dest):
    with TemporaryDirectory(
        prefix=f".object-{expected['ordinal']:04d}-", dir=objects
    ) as temp:
        scratch = Path(temp)
        ready = scratch / "ready"
        ready.mkdir(mode=0o700)
        path = ready / "bag.parquet"
        with _staged_file(
            archive.uri, archive.directory, item["name"], item["bytes"], scratch
        ) as source:
            if source.is_symlink() or not source.is_file():
                raise ValueError("Expected a regular original embedding object")
            if archive.directory is None:
                # The MLflow download already landed on this filesystem.
                if not source.resolve().is_relative_to(scratch.resolve()):
                    raise ValueError(
                        "Downloaded object left its authorized staging directory"
                    )
                source.rename(path)
            else:
                # Local fixture and separately supplied original directories
                # follow the same byte-pinned layout, with bounded copying.
                with source.open("rb") as incoming, path.open("xb") as staged:
                    while block := incoming.read(4 * 1024 * 1024):
                        staged.write(block)
        path.chmod(0o600)
        if path.stat().st_size != expected["bytes"]:
            raise ValueError(
                "Staged byte count disagrees with the verified training inventory"
            )
        with pq.ParquetFile(path) as source:
            if source.metadata.num_rows != expected["count"]:
                raise ValueError(
                    "Original training tile count differs in Parquet metadata"
                )
        receipt = expected | {"sha256": file_digest(path)}
        save_json(ready / "receipt.json", receipt)
        ready.rename(dest)
        return receipt


def verified_stage(root, supplied_identity, sha256, data):
    ensure_private_directory(root)
    ensure_private_directory(root / "objects")
    manifest = checked_json(root / "manifest.json", sha256)
    if manifest.pop("status", None) != "complete":
        raise ValueError("Only an atomically completed training stage can be pooled")
    bags = manifest.pop("bags")
    if manifest != supplied_identity or len(bags) != len(data.slide_ids):
        raise ValueError("Completion manifest changes the training source or roster")
    if sum(r["bytes"] for r in bags) != manifest["source"]["compressed_admitted_bytes"]:
        raise ValueError("Completed stage bytes do not close to the admitted inventory")
    for row, receipt in enumerate(bags):
        expected = object_expectation(data, row, receipt["bytes"])
        ensure_private_directory((root / expected["file"]).parent)
        verify_object_metadata(root, expected, receipt, check_bytes=False)
    return bags


def get_bag(root, row, receipt, data, batch_rows):
    return read_bag(
        root / receipt["file"],
        receipt["sha256"],
        int(data.counts[row]),
        data.mean[row],
        width=data.mean.shape[1],
        batch_rows=batch_rows,
    )


def feature_manifest_header(plan, partition_sha, stage_sha, identity):
    return {
        **{
            k: plan[k]
            for k in (
                "schema_version",
                "scope",
                "roster_sha256",
                "reference_pool_sha256",
                "dictionary_names",
            )
        },
        "partition_lock_sha256": partition_sha,
        "source_stage_manifest_sha256": stage_sha,
        "source_lock_sha256": identity["source_lock_sha256"],
        "admitted_inventory_sha256": identity["source"]["admitted_inventory_sha256"],
        "dictionaries": {},
    }


def pool_training(
    data, plan, partition_sha, stage, stage_manifest_sha, identity, output, batch_rows
):
    bags = verified_stage(stage, identity, stage_manifest_sha, data)
    with (
        publish_lock(output),
        TemporaryDirectory(prefix=f".{output.name}-work-", dir=output.parent) as temp,
    ):
        work = Path(temp)
        cache = work / "ready"
        cache.mkdir(mode=0o700)
        samples = {}
        folds = defaultdict(set)
        for i, receipt in enumerate(bags):
            bag = get_bag(stage, i, receipt, data, batch_rows)
            family = data.families[i]
            folds[family].add(int(data.folds[i]))
            samples[family] = update_family_sample(
                samples.get(family), data.slide_ids[i], bag
            )
        del bag
        dictionaries = fit_dictionaries(samples, folds)
        del samples
        if list(dictionaries) != plan["dictionary_names"]:
            raise ValueError("Dictionary order differs from the sealed fit consumer")
        for name, dictionary in dictionaries.items():
            lock = plan["dictionaries"][name]
            if (
                list(dictionary.excluded_folds) != lock["excluded_folds"]
                or dictionary.fit_families != lock["fit_families"]
                or dictionary.allowed_families_sha256 != lock["allowed_families_sha256"]
            ):
                raise ValueError(
                    "Fitted dictionary violates the exact family exclusion lock"
                )
        n, width = data.mean.shape
        occupancy = np.empty((len(dictionaries), n, N_CLUSTERS), dtype=np.float64)
        residual = {
            name: open_memmap(
                work / f"{name}.npy",
                mode="w+",
                dtype="float64",
                shape=(n, N_CLUSTERS, width),
            )
            for name in dictionaries
        }
        maxima = dict.fromkeys(dictionaries, 0.0)
        empty = dict.fromkeys(dictionaries, 0)
        distance = dict.fromkeys(dictionaries, 0.0)
        for i, receipt in enumerate(bags):
            bag = get_bag(stage, i, receipt, data, batch_rows)
            features = pool_bag(bag, dictionaries)
            for j, (name, f) in enumerate(features.items()):
                if sum(f.counts) != int(data.counts[i]) or not np.array_equal(
                    f.mean, data.mean[i]
                ):
                    raise ValueError(
                        "Pooling changed the verified original count or mean"
                    )
                occupancy[j, i] = f.occupancy
                residual[name][i] = f.residuals
                maxima[name] = max(maxima[name], f.max_absolute_residual_mass)
                empty[name] += int(np.count_nonzero(f.counts == 0))
                distance[name] += f.mean_squared_distance * data.counts[i]
        manifest = feature_manifest_header(
            plan, partition_sha, stage_manifest_sha, identity
        )
        for j, (name, dictionary) in enumerate(dictionaries.items()):
            arr = residual.pop(name)
            arr.flush()
            dest = cache / f"{name}.npz"
            with dest.open("xb") as handle:
                np.savez(
                    handle,
                    slide_ids=data.slide_ids,
                    counts=data.counts,
                    mean=data.mean,
                    occupancy=occupancy[j],
                    residuals=arr,
                )
            del arr
            (work / f"{name}.npy").unlink()
            manifest["dictionaries"][name] = {
                "file": dest.name,
                "sha256": file_digest(dest),
                "allowed_families_sha256": dictionary.allowed_families_sha256,
                "centers_sha256": dictionary.centers_sha256,
                "fit_sample_sha256": dictionary.sample_sha256,
                "fit_tiles": dictionary.fit_tiles,
                "kmeans_iterations": dictionary.iterations,
                "empty_cluster_blocks": empty[name],
                "maximum_absolute_residual_mass": maxima[name],
                "mean_squared_assignment_distance": distance[name]
                / int(data.counts.sum()),
            }
        result = cache / "manifest.json"
        save_json(result, manifest)
        check_feature_manifest(result, file_digest(result), plan, partition_sha)
        cache.rename(output)
    return file_digest(output / "manifest.json")


def validate_recorded_source(recorded, training_pin, training_rows):
    required_fields = {
        *training_pin,
        "admitted_slides",
        "excluded_metadata_entries",
        "compressed_admitted_bytes",
        "largest_admitted_parquet_bytes",
        "admitted_inventory_sha256",
    }
    if (
        set(recorded) != required_fields
        or any(recorded.get(k) != v for k, v in training_pin.items())
        or recorded["admitted_slides"] != training_rows
        or recorded["excluded_metadata_entries"] != 1
        or not 0
        < recorded["largest_admitted_parquet_bytes"]
        <= recorded["compressed_admitted_bytes"]
        or not PROTECTED_DIGEST.fullmatch(recorded["admitted_inventory_sha256"])
    ):
        raise ValueError(
            "Mounted stage must bind the original pinned training inventory"
        )


def main():
    os.umask(0o077)
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("command", choices=("stage", "pool"))
    for name in ("source-lock", "roster", "reference-pool", "partition-lock", "output"):
        parser.add_argument(f"--{name}", type=Path, required=True)
    parser.add_argument("--stage", type=Path)
    parser.add_argument("--stage-manifest-sha256")
    parser.add_argument("--threads", type=int, default=4)
    parser.add_argument("--batch-rows", type=int, default=1024)
    args = parser.parse_args()
    if args.threads <= 0 or args.batch_rows <= 0:
        parser.error("threads and batch-rows must both be positive")
    data, roster = read_training(args.roster, args.reference_pool)
    plan = lock_contents(data, compile_partitions(data))
    if checked_json(args.partition_lock, PARTITION_LOCK_SHA) != plan:
        raise ValueError(
            "Exact training roster, folds and pooled means differ from the partition lock"
        )
    source = load_lock(args.source_lock, SOURCE_LOCK_SHA)
    training_pin = source["train"]
    if args.command == "stage":
        if args.stage is not None or args.stage_manifest_sha256 is not None:
            parser.error("stage takes a new protected destination in --output")
        # Intentionally do not open, list or stage the archive-validation URI.
        os.environ["MLFLOW_ENABLE_ARTIFACTS_PROGRESS_BAR"] = "false"
        try:
            archives, receipts = verified_archives({"train": training_pin}, roster)
        except Exception:
            raise RuntimeError(
                "Pinned training-only inventory preflight failed"
            ) from None
        identity = stage_identity(
            plan, PARTITION_LOCK_SHA, receipts["train"], SOURCE_LOCK_SHA
        )
        print(stage_training(archives["train"], data, identity, args.output))
    else:
        if args.stage is None or args.stage_manifest_sha256 is None:
            parser.error(
                "pool requires a completed --stage and --stage-manifest-sha256"
            )
        ensure_private_directory(args.stage)
        completed = checked_json(
            args.stage / "manifest.json", args.stage_manifest_sha256
        )
        validate_recorded_source(completed["source"], training_pin, len(data.slide_ids))
        identity = stage_identity(
            plan, PARTITION_LOCK_SHA, completed["source"], SOURCE_LOCK_SHA
        )
        with threadpool_limits(limits=args.threads, user_api="blas"):
            print(
                pool_training(
                    data,
                    plan,
                    PARTITION_LOCK_SHA,
                    args.stage,
                    args.stage_manifest_sha256,
                    identity,
                    args.output,
                    args.batch_rows,
                )
            )


if __name__ == "__main__":
    main()
