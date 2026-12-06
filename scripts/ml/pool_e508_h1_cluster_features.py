"""Build fold-excluded H-optimus-1 L1 CM5 features from the exact E90 bags."""

import argparse
import json
import os
from collections import defaultdict
from pathlib import Path
from tempfile import TemporaryDirectory
from zipfile import ZipFile

import numpy as np
import pyarrow as pa
import pyarrow.parquet as pq
from numpy.lib.format import open_memmap
from threadpoolctl import threadpool_limits

from preprocessing.slide_statistics import _matrix, digest, file_digest
from scripts.ml import e147_cluster_feature_contract as contract
from scripts.ml import pool_e145_cluster_conditional as kernel
from scripts.ml import pool_e150_cluster_feature_cache as staging
from scripts.ml.assemble_e492_train_inputs import array_digest, l1_member
from scripts.ml.magnification_mask_policies import load_reference_roster
from scripts.ml.pool_magnification_masks import Archive, coordinates
from scripts.ml.pool_optimus_matched import BLOCK_ROWS, STRIDE
from scripts.ml.record_families import canonical_family


WIDTH = 1536
TRAIN = 1428
LOCK_SOURCES = {"reference_roster", "pool", "pool_manifest", "archive", "partition"}


def load_training(pins):
    roster = load_reference_roster({"reference_roster": pins["reference_roster"]})
    receipt = staging.checked_json(
        Path(pins["pool_manifest"]["path"]), pins["pool_manifest"]["sha256"]
    )
    if (
        receipt["group"] != "cm5"
        or receipt["pooled_sha256"] != pins["pool"]["sha256"]
        or receipt["roster_sha256"] != pins["reference_roster"]["sha256"]
        or receipt["dimensions"]["h_optimus_1"] != WIDTH
        or receipt["stride_pixels"] != STRIDE
    ):
        raise ValueError("Invalid E90 CM5 producer identity")
    with ZipFile(
        contract.sealed(Path(pins["pool"]["path"]), pins["pool"]["sha256"])
    ) as archive:
        span = ((0, contract.DEVELOPMENT),)
        ids = l1_member(archive, "slide_ids", span)
        splits = l1_member(archive, "splits", span)
        if ids.tolist() != list(roster) or splits.tolist() != [
            row["split"] for row in roster.values()
        ]:
            raise ValueError("E90 metadata differ from the original roster")
        positions = np.flatnonzero(splits == "train")
        if len(positions) != TRAIN:
            raise ValueError("Exact training cohort changed")
        runs = tuple(
            (int(run[0]), int(run[-1]) + 1)
            for run in np.split(positions, np.flatnonzero(np.diff(positions) != 1) + 1)
        )
        ids = ids[positions]
        records = l1_member(archive, "records", runs)
        folds = l1_member(archive, "folds", runs, kind="<i8")
        counts = l1_member(archive, "counts", runs, kind="<i8")
        means = l1_member(archive, "h_optimus_1", runs, (WIDTH,), "<f4")
    if (
        any(
            record != roster[slide]["record_num"] or fold != roster[slide]["fold"]
            for slide, record, fold in zip(ids, records, folds, strict=True)
        )
        or np.any(counts <= 0)
        or counts.sum() != receipt["tiles_by_split"]["train"]
        or not np.isfinite(means).all()
    ):
        raise ValueError("Original training counts, means or assignments changed")
    order = np.argsort(ids, kind="stable")
    return contract.Training(
        ids[order],
        np.asarray([canonical_family(record) for record in records[order]]),
        folds[order],
        means[order],
        counts[order],
    )


def partition_contents(data, pins):
    result = contract.lock_contents(data, contract.compile_partitions(data))
    result["reference_pool_sha256"] = pins["pool"]["sha256"]
    result["h1_mean_array_sha256"] = array_digest(data.mean)
    return result


def verify_archive(data, expected):
    archive = Archive.open(expected["uri"])
    if set(archive.files) != set(data.slide_ids):
        raise ValueError("Published H1 train member set changed")
    files = {
        slide: {"name": item["name"], "bytes": item["bytes"]}
        for slide, item in archive.files.items()
    }
    sizes = [item["bytes"] for item in files.values()]
    if (
        any(item["name"] != f"{slide}.parquet" for slide, item in files.items())
        or any(type(size) is not int or size <= 0 for size in sizes)
        or len(sizes) != expected["exact_roster_matches"]
        or sum(sizes) != expected["compressed_listed_bytes"]
        or max(sizes) != expected["largest_listed_file"]
        or digest(files) != expected["inventory_sha256"]
    ):
        raise ValueError("Published train-only H1 inventory changed")
    return Archive(archive.uri, archive.directory, files)


def read_bag(path, receipt, mean):
    if file_digest(path) != receipt["sha256"]:
        raise ValueError("Staged H1 training bag changed")
    coordinates_chunks = []
    vectors = []
    total = np.zeros(WIDTH, dtype=np.float64)
    with pq.ParquetFile(path) as source:
        if source.metadata.num_rows != receipt["count"] or any(
            source.schema_arrow.names.count(name) != 1
            for name in ("x", "y", "embedding")
        ):
            raise ValueError("Pinned H1 training bag rows or columns changed")
        field = source.schema_arrow.field("embedding").type
        if (
            not (
                pa.types.is_list(field)
                or pa.types.is_large_list(field)
                or pa.types.is_fixed_size_list(field)
            )
            or field.value_type != pa.float32()
        ):
            raise ValueError("Expected the published float32 embedding field")
        for batch in source.iter_batches(
            batch_size=BLOCK_ROWS, columns=["x", "y", "embedding"], use_threads=False
        ):
            raw = _matrix(batch["embedding"], WIDTH)
            vectors.append(raw)
            total += raw.sum(axis=0, dtype=np.float64)
            coordinates_chunks.append(batch.select(["x", "y"]))
    xy = coordinates(
        pa.Table.from_batches(coordinates_chunks), STRIDE, "original H1 L1 CM5"
    )
    if len(xy) != receipt["count"] or not len(xy):
        raise ValueError("Staged H1 training tile count changed")
    mean64 = total / len(xy)
    if not np.array_equal(mean64.astype(np.float32), mean):
        raise ValueError("Original E90 source-order pooled mean does not reproduce")
    return kernel.Bag(
        xy,
        np.concatenate(vectors),
        np.lexsort((xy[:, 1], xy[:, 0])),
        mean,
        mean64,
        receipt["sha256"],
    )


def compute_cache(data, stage, receipts, output, workspace, plan):
    families = defaultdict(set)
    samples = {}
    for row, receipt in enumerate(receipts):
        bag = read_bag(stage / receipt["file"], receipt, data.mean[row])
        family = data.families[row]
        families[family].add(int(data.folds[row]))
        samples[family] = kernel.update_family_sample(
            samples.get(family), data.slide_ids[row], bag
        )
    dictionaries = kernel.fit_dictionaries(samples, families)
    del samples
    if list(dictionaries) != plan["dictionary_names"] or any(
        value.allowed_families_sha256
        != plan["dictionaries"][name]["allowed_families_sha256"]
        for name, value in dictionaries.items()
    ):
        raise ValueError(
            "Fit-only dictionary eligibility differs from the frozen partitions"
        )
    n = len(data.slide_ids)
    occupancy = np.empty((len(dictionaries), n, kernel.N_CLUSTERS))
    scratch = {
        name: open_memmap(
            workspace / f"{name}.npy",
            mode="w+",
            dtype=np.float64,
            shape=(n, kernel.N_CLUSTERS, WIDTH),
        )
        for name in dictionaries
    }
    maximum_residual = dict.fromkeys(dictionaries, 0.0)
    empty = dict.fromkeys(dictionaries, 0)
    for row, receipt in enumerate(receipts):
        bag = read_bag(stage / receipt["file"], receipt, data.mean[row])
        for index, (name, f) in enumerate(kernel.pool_bag(bag, dictionaries).items()):
            occupancy[index, row] = f.occupancy
            scratch[name][row] = f.residuals
            maximum_residual[name] = max(
                maximum_residual[name], f.max_absolute_residual_mass
            )
            empty[name] += int(np.count_nonzero(f.counts == 0))
    result = {}
    for index, (name, dictionary) in enumerate(dictionaries.items()):
        residuals = scratch.pop(name)
        residuals.flush()
        path = output / f"{name}.npz"
        with path.open("xb") as stream:
            np.savez(
                stream,
                slide_ids=data.slide_ids,
                counts=data.counts,
                mean=data.mean,
                occupancy=occupancy[index],
                residuals=residuals,
                centers=dictionary.centers,
            )
        del residuals
        (workspace / f"{name}.npy").unlink()
        result[name] = {
            "file": path.name,
            "sha256": file_digest(path),
            "fit_families": dictionary.fit_families,
            "fit_tiles": dictionary.fit_tiles,
            "allowed_families_sha256": dictionary.allowed_families_sha256,
            "centers_sha256": dictionary.centers_sha256,
            "fit_sample_sha256": dictionary.sample_sha256,
            "empty_cluster_blocks": empty[name],
            "maximum_absolute_residual_mass": maximum_residual[name],
        }
    return result


def run(config, output, scratch):
    pins = staging.checked_json(config)
    if set(pins) != LOCK_SOURCES or not scratch.is_dir() or scratch.is_symlink():
        raise ValueError("A sealed train-only run and private scratch are required")
    data = load_training(pins)
    plan = partition_contents(data, pins)
    if pins["partition"] != plan:
        raise ValueError(
            "H1 training reference and exact dictionary partitions changed"
        )
    archive = verify_archive(data, pins["archive"])
    stage_identity = plan | {
        "source": {
            "uri": archive.uri,
            "admitted_inventory_sha256": pins["archive"]["inventory_sha256"],
            "compressed_admitted_bytes": pins["archive"]["compressed_listed_bytes"],
        }
    }
    with (
        staging.publish_lock(output),
        TemporaryDirectory(prefix=".e508-", dir=output.parent) as temp,
    ):
        root = Path(temp)
        ready = root / "ready"
        ready.mkdir(mode=0o700)
        with TemporaryDirectory(prefix="e508-", dir=scratch) as staged:
            stage = Path(staged) / "train"
            stage_sha = staging.stage_training(archive, data, stage_identity, stage)
            receipts = staging.verified_stage(stage, stage_identity, stage_sha, data)
            with threadpool_limits(limits=4):
                result = compute_cache(data, stage, receipts, ready, root, plan)
            (ready / "training-stage-manifest.json").write_bytes(
                (stage / "manifest.json").read_bytes()
            )
        publication = dict(
            plan,
            experiment="E508",
            dictionaries=result,
            archive=pins["archive"],
            source_stage_manifest="training-stage-manifest.json",
            source_stage_manifest_sha256=stage_sha,
            source_config_sha256=file_digest(config),
            assay_fit_run=False,
        )
        staging.save_json(ready / "manifest.json", publication)
        ready.rename(output)
    return file_digest(output / "manifest.json")


def main():
    os.umask(0o077)
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("config", "output", "scratch"):
        parser.add_argument(f"--{name}", type=Path, required=True)
    args = parser.parse_args()
    try:
        result = run(args.config, args.output, args.scratch)
    except Exception:
        raise SystemExit("E508 train-only feature generation did not publish") from None
    print(
        json.dumps(
            {"status": "e508_training_features_ready", "manifest_sha256": result}
        )
    )


if __name__ == "__main__":
    main()
