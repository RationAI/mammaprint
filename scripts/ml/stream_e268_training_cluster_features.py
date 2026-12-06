"""Reproduce the E151 training feature cache with one staged Parquet at a time."""

import argparse
import json
import os
from collections import defaultdict
from contextlib import contextmanager
from pathlib import Path
from tempfile import TemporaryDirectory
from urllib.parse import quote

import numpy as np
from numpy.lib.format import open_memmap
from threadpoolctl import threadpool_limits

from preprocessing.slide_statistics import digest, file_digest
from scripts.ml import e147_cluster_feature_contract as contract
from scripts.ml import pool_e145_cluster_conditional as kernel
from scripts.ml import pool_e150_cluster_feature_cache as original
from scripts.ml.pool_e105_l2_conditional_evidence import load_lock, verified_archives


TRACKING_URI = "http://mlflow-s3.rationai-mlflow"
ORIGINAL_SOURCE_BYTES = 118_022_736_196
ORIGINAL_MAXIMUM_BAG_BYTES = 404_983_579
COPY_CHUNK_BYTES = 2**20


def exact_copy(source, destination, size):
    remaining = size
    with destination.open("xb") as output:
        while remaining:
            block = source.read(min(remaining, COPY_CHUNK_BYTES))
            if not block or len(block) > remaining:
                raise ValueError("Artifact bytes differ from the pinned listing")
            output.write(block)
            remaining -= len(block)
        if source.read(1):
            raise ValueError("Artifact exceeds the pinned listed length")


def fetch_original(archive, item, destination):
    if archive.directory is not None:
        path = archive.directory / item["name"]
        if (
            path.is_symlink()
            or not path.is_file()
            or path.stat().st_size != item["bytes"]
        ):
            raise ValueError("Local artifact differs from the pinned listing")
        with path.open("rb") as source:
            exact_copy(source, destination, item["bytes"])
        return

    from mlflow import get_tracking_uri
    from mlflow.store.artifact.mlflow_artifacts_repo import MlflowArtifactsRepository
    from mlflow.utils.credentials import get_default_host_creds
    from mlflow.utils.rest_utils import http_request

    if get_tracking_uri() != TRACKING_URI:
        raise ValueError("Unexpected cluster MLflow tracking endpoint")
    uri = MlflowArtifactsRepository.resolve_uri(archive.uri, TRACKING_URI)
    with http_request(
        get_default_host_creds(uri),
        "/" + quote(item["name"], safe=""),
        "GET",
        stream=True,
        allow_redirects=False,
        max_retries=0,
        extra_headers={"Accept-Encoding": "identity"},
    ) as response:
        length = response.headers.get("Content-Length")
        if (
            response.status_code != 200
            or response.headers.get("Content-Encoding", "identity").lower()
            != "identity"
            or (length is not None and length != str(item["bytes"]))
        ):
            raise ValueError("Artifact response differs from the pinned listing")
        exact_copy(response.raw, destination, item["bytes"])


def check_admission(archive, data, identity):
    source = identity["source"]
    if (
        set(archive.files) != set(data.slide_ids)
        or archive.uri != source["uri"]
        or digest(archive.files) != source["admitted_inventory_sha256"]
    ):
        raise ValueError("The training inventory differs from the bound source receipt")
    sizes = [item["bytes"] for item in archive.files.values()]
    if (
        not sizes
        or any(type(size) is not int or size <= 0 for size in sizes)
        or sum(sizes) != source["compressed_admitted_bytes"]
        or max(sizes) != source["largest_admitted_parquet_bytes"]
        or any(
            item["name"] != f"{slide}.parquet"
            or Path(item["name"]).name != item["name"]
            for slide, item in archive.files.items()
        )
    ):
        raise ValueError("Invalid training artifact basename or byte accounting")


@contextmanager
def staged_bag(archive, item, data, row, scratch, batch_rows, expected_sha=None):
    pass_number = 1 if expected_sha is None else 2
    with TemporaryDirectory(prefix="artifact-", dir=scratch) as area:
        path = Path(area) / "bag.parquet"
        try:
            fetch_original(archive, item, path)
            bag = kernel.read_bag(
                path,
                expected_sha,
                int(data.counts[row]),
                data.mean[row],
                width=data.mean.shape[1],
                batch_rows=batch_rows,
            )
        except Exception as exc:
            detail = ""
            if isinstance(exc, ValueError) and str(exc) == "Pinned bag bytes changed":
                detail = " (pinned pass-1 source SHA differs)"
            raise RuntimeError(
                f"Training stream pass {pass_number} failed at ordinal {row}{detail}"
            ) from None
        yield bag


def fit_streamed_dictionaries(archive, data, plan, scratch, batch_rows):
    bag_receipts = []
    samples = {}
    folds = defaultdict(set)
    for row, slide in enumerate(data.slide_ids):
        item = archive.files[slide]
        with staged_bag(archive, item, data, row, scratch, batch_rows) as bag:
            family = data.families[row]
            folds[family].add(int(data.folds[row]))
            samples[family] = kernel.update_family_sample(
                samples.get(family), slide, bag
            )
            bag_receipts.append(
                original.object_expectation(data, row, item["bytes"])
                | {"sha256": bag.source_sha256}
            )
        del bag
    dictionaries = kernel.fit_dictionaries(samples, folds)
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
    return dictionaries, bag_receipts


def stream_feature_files(
    archive,
    data,
    dictionaries,
    bag_receipts,
    scratch,
    work,
    destination,
    manifest,
    batch_rows,
):
    # Keep the existing E150 output order, accumulators and NPZ format. These
    # work arrays live alongside the final protected feature cache.
    n, width = data.mean.shape
    occupancy = np.empty((len(dictionaries), n, kernel.N_CLUSTERS), dtype=np.float64)
    residuals = {
        name: open_memmap(
            work / f"{name}.npy",
            mode="w+",
            dtype="float64",
            shape=(n, kernel.N_CLUSTERS, width),
        )
        for name in dictionaries
    }
    maxima = dict.fromkeys(dictionaries, 0.0)
    empty = dict.fromkeys(dictionaries, 0)
    distance = dict.fromkeys(dictionaries, 0.0)
    for row, (slide, receipt) in enumerate(
        zip(data.slide_ids, bag_receipts, strict=True)
    ):
        with staged_bag(
            archive,
            archive.files[slide],
            data,
            row,
            scratch,
            batch_rows,
            receipt["sha256"],
        ) as bag:
            features = kernel.pool_bag(bag, dictionaries)
        del bag
        for j, (name, f) in enumerate(features.items()):
            if sum(f.counts) != int(data.counts[row]) or not np.array_equal(
                f.mean, data.mean[row]
            ):
                raise ValueError("Pooling changed the verified original count or mean")
            occupancy[j, row] = f.occupancy
            residuals[name][row] = f.residuals
            maxima[name] = max(maxima[name], f.max_absolute_residual_mass)
            empty[name] += int(np.count_nonzero(f.counts == 0))
            distance[name] += f.mean_squared_distance * data.counts[row]

    for j, (name, dictionary) in enumerate(dictionaries.items()):
        array = residuals.pop(name)
        array.flush()
        path = destination / f"{name}.npz"
        with path.open("xb") as handle:
            np.savez(
                handle,
                slide_ids=data.slide_ids,
                counts=data.counts,
                mean=data.mean,
                occupancy=occupancy[j],
                residuals=array,
            )
        del array
        (work / f"{name}.npy").unlink()
        manifest["dictionaries"][name] = {
            "file": path.name,
            "sha256": file_digest(path),
            "allowed_families_sha256": dictionary.allowed_families_sha256,
            "centers_sha256": dictionary.centers_sha256,
            "fit_sample_sha256": dictionary.sample_sha256,
            "fit_tiles": dictionary.fit_tiles,
            "kmeans_iterations": dictionary.iterations,
            "empty_cluster_blocks": empty[name],
            "maximum_absolute_residual_mass": maxima[name],
            "mean_squared_assignment_distance": distance[name] / int(data.counts.sum()),
        }


def build_streamed_cache(archive, data, plan, identity, output, scratch, batch_rows):
    check_admission(archive, data, identity)
    original.ensure_private_directory(scratch)
    partition_sha = identity["partition_lock_sha256"]
    with (
        original.publish_lock(output),
        TemporaryDirectory(prefix=f".{output.name}-work-", dir=output.parent) as temp,
        TemporaryDirectory(prefix="e268-stream-", dir=scratch) as node_temp,
    ):
        work = Path(temp)
        scratch_path = Path(node_temp)
        ready = work / "ready"
        ready.mkdir(mode=0o700)
        features = ready / "features"
        dictionaries, original_bags = fit_streamed_dictionaries(
            archive, data, plan, scratch_path, batch_rows
        )
        stage_file = ready / "training-stage-manifest.json"
        original.save_json(
            stage_file, identity | {"status": "complete", "bags": original_bags}
        )
        stage_sha = file_digest(stage_file)
        manifest = original.feature_manifest_header(
            plan, partition_sha, stage_sha, identity
        )
        with original.publish_lock(features):
            features.mkdir(mode=0o700)
            stream_feature_files(
                archive,
                data,
                dictionaries,
                original_bags,
                scratch_path,
                work,
                features,
                manifest,
                batch_rows,
            )
            feature_file = features / "manifest.json"
            original.save_json(feature_file, manifest)
            feature_sha = file_digest(feature_file)
            contract.check_feature_manifest(
                feature_file, feature_sha, plan, partition_sha
            )
        if any(scratch_path.iterdir()):
            raise ValueError("Temporary raw Parquet storage was not released")
        # Keep the original E151 receipt ABI and content for the E251 consumer.
        original.save_json(
            ready / "manifest.json",
            {
                "experiment": "E151",
                "status": "training_cluster_features_ready",
                "scope": "train_only",
                "training_rows": plan["n_train"],
                "training_tiles": plan["tiles"],
                "feature_dictionaries": len(dictionaries),
                "source_lock_sha256": identity["source_lock_sha256"],
                "partition_lock_sha256": partition_sha,
                "source_stage_manifest": "training-stage-manifest.json",
                "source_stage_manifest_sha256": stage_sha,
                "feature_manifest": "features/manifest.json",
                "feature_manifest_sha256": feature_sha,
                "compressed_source_stage_bytes": identity["source"][
                    "compressed_admitted_bytes"
                ],
                "job_local_parquets_released": True,
                "assay_fit_run": False,
            },
        )
        receipt_hash = file_digest(ready / "manifest.json")
        ready.rename(output)
    return receipt_hash


def run(args):
    from mlflow import get_tracking_uri

    if get_tracking_uri() != TRACKING_URI:
        raise ValueError("Unexpected cluster MLflow tracking endpoint")
    data, roster = contract.read_training(args.roster, args.reference_pool)
    plan = contract.lock_contents(data, contract.compile_partitions(data))
    if original.checked_json(args.partition_lock, original.PARTITION_LOCK_SHA) != plan:
        raise ValueError(
            "Original training folds and pooled means differ from the lock"
        )
    source_lock = load_lock(args.source_lock, original.SOURCE_LOCK_SHA)
    os.environ["MLFLOW_ENABLE_ARTIFACTS_PROGRESS_BAR"] = "false"
    try:
        archives, receipts = verified_archives({"train": source_lock["train"]}, roster)
    except Exception:
        raise RuntimeError("Pinned training-only inventory preflight failed") from None
    source = receipts["train"]
    if (
        source["compressed_admitted_bytes"] != ORIGINAL_SOURCE_BYTES
        or source["largest_admitted_parquet_bytes"] != ORIGINAL_MAXIMUM_BAG_BYTES
    ):
        raise ValueError(
            "Verified original source differs from the reviewed byte budget"
        )
    identity = original.stage_identity(
        plan, original.PARTITION_LOCK_SHA, source, original.SOURCE_LOCK_SHA
    )
    with threadpool_limits(limits=args.threads, user_api="blas"):
        return build_streamed_cache(
            archives["train"],
            data,
            plan,
            identity,
            args.output,
            args.scratch,
            args.batch_rows,
        )


def main():
    os.umask(0o077)
    parser = argparse.ArgumentParser(description=__doc__)
    for name in (
        "source-lock",
        "roster",
        "reference-pool",
        "partition-lock",
        "scratch",
        "output",
    ):
        parser.add_argument(f"--{name}", type=Path, required=True)
    parser.add_argument("--threads", type=int, default=4)
    parser.add_argument("--batch-rows", type=int, default=1024)
    args = parser.parse_args()
    if min(args.threads, args.batch_rows) <= 0:
        parser.error("threads and batch-rows must be positive")
    print(
        json.dumps(
            {"status": "training_cluster_features_ready", "manifest_sha256": run(args)},
            sort_keys=True,
        )
    )


if __name__ == "__main__":
    main()
