#!/usr/bin/env python3
"""Assemble the exact original training-only E492 input bundle in private scratch."""

import argparse
import csv
import hashlib
import http.client
import io
import json
import math
import os
import re
import sys
from contextlib import contextmanager
from pathlib import Path
from tempfile import TemporaryDirectory
from zipfile import ZIP_STORED, BadZipFile, ZipFile

import numpy as np
import pyarrow.parquet as pq

from scripts.ml.e147_cluster_feature_contract import (
    CACHE_SHA,
    DEVELOPMENT,
    ROSTER_SHA,
    TRAIN,
    canonical_sha,
    read_training,
    sealed,
)
from scripts.ml.magnification_mask_policies import load_reference_roster
from scripts.ml.record_families import canonical_family


LOCK_SHA = "d38b1a557b5cf27c5ba555e8456228bb39718efdf4a418abb4d6650c13d2a005"
TRACKING_HOST = "mlflow-s3.rationai-mlflow"
TRACKING_URI = f"http://{TRACKING_HOST}"
DETECTOR_COLUMNS = (
    "slide_id",
    "split",
    "density_per_mm2",
    "sample_mitoses",
    "sample_cancer_mm2",
)
DETECTOR_DTYPE = [("density", "<f8"), ("count", "<i8"), ("sample_area", "<f8")]
FORMAT_ROOTS = {
    ".mrxs": Path("/mnt/data/MOU/breast/mammaprint"),
    ".tiff": Path("/mnt/projects/quality_control/resampled_mammaprint"),
}
PARQUET_TYPES = {
    "application/octet-stream",
    "application/vnd.apache.parquet",
    "application/x-parquet",
}


class BindingError(Exception):
    """Names the failed input stage without exposing a source path or row."""


@contextmanager
def binding_stage(name):
    try:
        yield
    except (
        ValueError,
        KeyError,
        TypeError,
        OSError,
        EOFError,
        BadZipFile,
        http.client.HTTPException,
    ):
        raise BindingError(name) from None


def digest_bytes(body):
    return hashlib.sha256(body).hexdigest()


def array_digest(array):
    return digest_bytes(np.ascontiguousarray(array).tobytes())


def load_lock(path):
    lock = json.loads(sealed(path, LOCK_SHA).read_bytes())
    shards = lock["detector_shards"]
    if (
        lock["experiment"] != "E492"
        or lock["scope"] != "train_only"
        or lock["training_rows"] != TRAIN
        or lock["original_roster_sha256"] != ROSTER_SHA
        or lock["original_l2_pooled_sha256"] != CACHE_SHA
        or len(shards) != 32
        or len({shard["run_id"] for shard in shards}) != 32
        or sum(shard["bytes"] for shard in shards) != lock["detector_expected_bytes"]
        or sum(shard["training_rows"] for shard in shards) != TRAIN
        or any(
            shard["shard"] != i
            or re.fullmatch(r"[a-f0-9]{32}", shard["run_id"]) is None
            or shard["artifact"] != "summary.parquet"
            or not 1 <= shard["bytes"] <= 16_384
            for i, shard in enumerate(shards)
        )
    ):
        raise ValueError("Unexpected E492 source scope")
    return lock


def incumbent(roster_path, l2_path, mapping_path, lock):
    data, roster = read_training(roster_path, l2_path)
    if (
        canonical_sha(data.slide_ids.tolist())
        != lock["canonical_training_order_sha256"]
        or canonical_sha(data.families.tolist())
        != lock["canonical_family_order_sha256"]
        or len(set(data.families)) != lock["normalized_family_count"]
        or array_digest(np.asarray(data.folds, dtype="<i8"))
        != lock["canonical_folds_sha256"]
        or array_digest(data.mean) != lock["l2_mean_array_sha256"]
    ):
        raise ValueError(
            "The exact E130 incumbent row, family, fold or mean inputs changed"
        )
    selected = {slide: roster[slide] for slide in data.slide_ids}
    rows = {}
    with sealed(mapping_path, lock["original_mapping_sha256"]).open(
        newline="", encoding="utf-8-sig"
    ) as stream:
        for row in csv.DictReader(stream):
            if row["split"] != "train":
                continue
            path = Path(row["path"])
            slide = path.stem
            if slide not in selected:
                continue
            suffix = path.suffix.casefold()
            if (
                slide in rows
                or row["record_num"].strip() != selected[slide]["record_num"]
                or path.parent != FORMAT_ROOTS.get(suffix)
            ):
                raise ValueError("Historical training path, format or record changed")
            rows[slide] = (float(row["mammaprint_index"]), suffix[1:])
    if set(rows) != set(selected):
        raise ValueError("A frozen original training mapping row is missing")

    records = np.asarray([selected[slide]["record_num"] for slide in data.slide_ids])
    formats = np.asarray([rows[slide][1] for slide in data.slide_ids], dtype="<U4")
    years = np.asarray(
        [int(family.partition("/")[0]) for family in data.families], dtype="<i8"
    )
    target = np.asarray([rows[slide][0] for slide in data.slide_ids], dtype="<f8")
    serial = io.BytesIO()
    np.lib.format.write_array(serial, target, version=(1, 0), allow_pickle=False)
    if (
        not np.isfinite(target).all()
        or len(set(target >= 0)) != 2
        or set(years) != {2023, 2024, 2025, 2026}
        or canonical_sha(records.tolist()) != lock["canonical_raw_records_sha256"]
        or [canonical_family(record) for record in records] != data.families.tolist()
        or digest_bytes(serial.getvalue()) != lock["e130_training_targets_npy_sha256"]
        or array_digest(formats) != lock["format_array_sha256"]
        or array_digest(years) != lock["accession_year_array_sha256"]
    ):
        raise ValueError(
            "The pinned original training target or acquisition input changed"
        )
    return {
        "ids": data.slide_ids,
        "records": records,
        "folds": np.asarray(data.folds, dtype="<i8"),
        "target": target,
        "format": formats,
        "years": years,
        "l2": data.mean,
    }


def l1_member(archive, key, runs, tail=(), kind=None):
    """Interpret only the specified row runs in an original E90 NPY member."""
    item = archive.getinfo(f"{key}.npy")
    if item.compress_type != ZIP_STORED or item.flag_bits & 1:
        raise ValueError("Expected uncompressed original E90 inputs")
    with archive.open(item) as stream:
        if np.lib.format.read_magic(stream) != (1, 0):
            raise ValueError("Unexpected E90 NPY storage layout")
        shape, fortran, dtype = np.lib.format.read_array_header_1_0(stream)
        if (
            shape != (DEVELOPMENT, *tail)
            or fortran
            or dtype.hasobject
            or (dtype.kind != "U" if kind is None else dtype != np.dtype(kind))
        ):
            raise ValueError("Unexpected E90 member shape, dtype or layout")
        offset = stream.tell()
        row_bytes = math.prod(tail) * dtype.itemsize
        if item.file_size != offset + DEVELOPMENT * row_bytes:
            raise ValueError("Unexpected E90 member payload length")
        parts = []
        for start, stop in runs:
            stream.seek(offset + start * row_bytes)
            length = (stop - start) * row_bytes
            payload = stream.read(length)
            if len(payload) != length:
                raise ValueError("Incomplete selected E90 rows")
            parts.append(payload)
    rows = sum(stop - start for start, stop in runs)
    return np.frombuffer(b"".join(parts), dtype=dtype).reshape((rows, *tail))


def l1_features(path, manifest, roster_path, original, lock):
    with binding_stage("l1_identity"):
        receipt = json.loads(
            sealed(manifest, lock["e90_cm5_manifest_sha256"]).read_bytes()
        )
        if (
            receipt["group"] != "cm5"
            or receipt["coordinate_match"] != "exact_set"
            or receipt["coordinate_set_sha256"] != lock["e90_cm5_coordinate_set_sha256"]
            or receipt["pooled_sha256"] != lock["e90_cm5_pool_sha256"]
            or receipt["roster_sha256"] != ROSTER_SHA
            or receipt["split_counts"] != {"train": TRAIN, "val": DEVELOPMENT - TRAIN}
            or receipt["dimensions"]["virchow2"] != 2560
            or receipt["dimensions"]["h_optimus_1"] != 1536
        ):
            raise ValueError("Unexpected E90 CM5 source receipt")
        roster = load_reference_roster(
            {"reference_roster": {"path": str(roster_path), "sha256": ROSTER_SHA}}
        )
        archive = ZipFile(sealed(path, lock["e90_cm5_pool_sha256"]))

    with archive:
        with binding_stage("l1_train_indices"):
            # E90 wrote the original CSV order, which interleaves train and val.
            # Read the full ID/split metadata to verify row positions before
            # interpreting any folds, counts or embedding values.
            development = ((0, DEVELOPMENT),)
            ids = l1_member(archive, "slide_ids", development)
            splits = l1_member(archive, "splits", development)
            if not np.array_equal(ids, list(roster)) or not np.array_equal(
                splits, [row["split"] for row in roster.values()]
            ):
                raise ValueError("E90 row positions differ from the frozen roster")
            positions = np.flatnonzero(splits == "train")
            if len(positions) != TRAIN:
                raise ValueError("Unexpected E90 training roster size")
            runs = tuple(
                (int(run[0]), int(run[-1]) + 1)
                for run in np.split(
                    positions, np.flatnonzero(np.diff(positions) != 1) + 1
                )
            )
            order = np.argsort(ids[positions], kind="stable")
            records = l1_member(archive, "records", runs)
            folds = l1_member(archive, "folds", runs, kind="<i8")
            counts = l1_member(archive, "counts", runs, kind="<i8")
            if (
                not np.array_equal(ids[positions][order], original["ids"])
                or not np.array_equal(records[order], original["records"])
                or not np.array_equal(folds[order], original["folds"])
                or (counts <= 0).any()
                or counts.sum() != receipt["tiles_by_split"]["train"]
            ):
                raise ValueError("E90 selected rows differ from the incumbent cohort")

        with binding_stage("l1_features"):
            result = {
                "l1_virchow2": l1_member(archive, "virchow2", runs, (2560,), "<f4")[
                    order
                ],
                "l1_optimus_1": l1_member(archive, "h_optimus_1", runs, (1536,), "<f4")[
                    order
                ],
            }
            if not all(np.isfinite(matrix).all() for matrix in result.values()):
                raise ValueError("Invalid E90 training means")
    return result


def detector_values(source, ids):
    parquet = pq.ParquetFile(source)
    if parquet.metadata.num_rows != len(ids):
        raise ValueError("Unexpected detector source row count")
    rows = {}
    allowed = set(ids)
    for row in parquet.read(columns=DETECTOR_COLUMNS, use_threads=False).to_pylist():
        slide = row["slide_id"]
        if row["split"] != "train" or slide not in allowed or slide in rows:
            raise ValueError("Unexpected, duplicate or nontraining detector row")
        density, count, area = (row[key] for key in DETECTOR_COLUMNS[2:])
        if (
            type(count) is not int
            or count < 0
            or not math.isfinite(area)
            or area <= 0
            or not math.isfinite(density)
            or density != count / area
        ):
            raise ValueError("Detector density, count or sampled area is invalid")
        rows[slide] = (density, count, area)
    if set(rows) != allowed:
        raise ValueError("Detector source omitted a frozen training row")
    return np.asarray([rows[slide] for slide in ids], dtype=DETECTOR_DTYPE)


def detector_shard(item):
    size = item["bytes"]
    path = f"/api/2.0/mlflow-artifacts/artifacts/3/{item['run_id']}/artifacts/summary.parquet"
    connection = http.client.HTTPConnection(TRACKING_HOST, timeout=30)
    try:
        connection.request(
            "GET",
            path,
            headers={
                "Accept-Encoding": "identity",
                "Accept": "application/octet-stream",
            },
        )
        with connection.getresponse() as response:
            length = response.headers.get("Content-Length")
            coding = response.headers.get("Transfer-Encoding")
            correct_framing = (length == str(size) and coding is None) or (
                length is None
                and (coding or "").casefold().strip() == "chunked"
                and response.chunked
            )
            if (
                response.status != 200
                or response.headers.get_content_type() not in PARQUET_TYPES
                or response.headers.get("Content-Encoding", "identity") != "identity"
                or not correct_framing
            ):
                raise ValueError(
                    f"Detector shard {item['shard']} failed the exact HTTP framing contract"
                )
            body = response.read(size + 1)
            if (
                not response.isclosed()
                or len(body) != size
                or body[:4] != b"PAR1"
                or body[-4:] != b"PAR1"
            ):
                raise ValueError(
                    f"Detector shard {item['shard']} failed the exact Parquet envelope"
                )
            return body
    finally:
        connection.close()


def detector_measurements(ids, lock, local_summary):
    if local_summary is not None:
        measures = detector_values(
            sealed(local_summary, lock["detector_full_summary_sha256"]), ids
        )
        for shard in lock["detector_shards"]:
            if (
                array_digest(measures[shard["shard"] :: 32])
                != shard["numeric_witness_sha256"]
            ):
                raise ValueError(
                    "Frozen merged detector table differs from its per-shard witnesses"
                )
    else:
        if os.environ.get("MLFLOW_TRACKING_URI") != TRACKING_URI:
            raise ValueError("Unexpected MLflow service for the detector source")
        measures = np.empty(TRAIN, dtype=DETECTOR_DTYPE)
        for shard in lock["detector_shards"]:
            ids_in_shard = ids[shard["shard"] :: 32]
            if len(ids_in_shard) != shard["training_rows"]:
                raise ValueError("Frozen detector shard identifier count changed")
            values = detector_values(io.BytesIO(detector_shard(shard)), ids_in_shard)
            if array_digest(values) != shard["numeric_witness_sha256"]:
                raise ValueError(
                    f"Frozen detector shard {shard['shard']} failed numeric equivalence"
                )
            measures[shard["shard"] :: 32] = values
    if array_digest(measures) != lock["detector_training_numeric_witness_sha256"]:
        raise ValueError("The full original training detector numeric witness changed")
    return measures


def detector(ids, lock, local_summary):
    return detector_measurements(ids, lock, local_summary)["density"].copy()


def publish(root, arrays, lock):
    if root.exists() or root.is_symlink() or not root.parent.is_dir():
        raise ValueError("An unused owner-only E492 scratch child is required")
    with TemporaryDirectory(prefix=".e492-input-", dir=root.parent) as stage:
        draft = Path(stage) / "ready"
        draft.mkdir(mode=0o700)
        cohort = draft / "inputs.npz"
        np.savez(cohort, **arrays)
        metadata = {
            "experiment": "E492",
            "schema_version": 1,
            "scope": "train_only",
            "training_rows": TRAIN,
            "canonical_training_order_sha256": lock["canonical_training_order_sha256"],
            "inputs_npz_sha256": digest_bytes(cohort.read_bytes()),
            "source_lock_sha256": LOCK_SHA,
            "arrays": {
                name: {
                    "shape": list(array.shape),
                    "dtype": array.dtype.str,
                    "sha256": array_digest(array),
                }
                for name, array in arrays.items()
            },
        }
        receipt = json.dumps(metadata, indent=2, sort_keys=True).encode() + b"\n"
        (draft / "manifest.json").write_bytes(receipt)
        draft.rename(root)
    return {
        "status": "training_inputs_bound",
        "scope": "train_only",
        "training_rows": TRAIN,
        "inputs_npz_sha256": metadata["inputs_npz_sha256"],
        "input_manifest_sha256": digest_bytes(receipt),
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for key in ("roster", "mapping", "l2-pool", "lock"):
        parser.add_argument(f"--{key}", type=Path, required=True)
    for key in ("detector-summary", "l1-pool", "l1-manifest", "output"):
        parser.add_argument(f"--{key}", type=Path)
    parser.add_argument("--local-preflight", action="store_true")
    args = parser.parse_args()
    if args.local_preflight and args.detector_summary is None:
        parser.error("local preflight requires the existing merged detector summary")
    if not args.local_preflight and None in (
        args.l1_pool,
        args.l1_manifest,
        args.output,
    ):
        parser.error(
            "bundle assembly requires the exact E90 files and a new output directory"
        )
    os.umask(0o077)
    try:
        with binding_stage("source_lock"):
            lock = load_lock(args.lock)
        with binding_stage("original_training"):
            values = incumbent(args.roster, args.l2_pool, args.mapping, lock)
        if args.local_preflight:
            with binding_stage("detector_summary"):
                detector(values["ids"], lock, args.detector_summary)
            result = {
                "status": "incumbent_and_detector_provenance_verified",
                "scope": "train_only",
                "training_rows": TRAIN,
                "network_requests": 0,
            }
        else:
            values.update(
                l1_features(args.l1_pool, args.l1_manifest, args.roster, values, lock)
            )
            with binding_stage("detector_summary"):
                values["density"] = detector(values["ids"], lock, args.detector_summary)
            with binding_stage("publish"):
                result = publish(args.output, values, lock)
    except BindingError as error:
        print(
            json.dumps({"error": "e492_binding_failed", "stage": str(error)}),
            file=sys.stderr,
        )
        return 2
    print(json.dumps(result, sort_keys=True))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
