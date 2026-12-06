"""Share the original training-prefix roster, fold lock and feature schema."""

import hashlib
import itertools
import json
from dataclasses import dataclass
from zipfile import ZIP_STORED, ZipFile

import numpy as np

from preprocessing.slide_statistics import file_digest
from scripts.ml.magnification_mask_policies import load_reference_roster
from scripts.ml.record_families import canonical_family


CACHE_SHA = "c31671815c2c1367b75be3a7fb581c323504ef7e6d527021f621d9a17884a387"
ROSTER_SHA = "04c81a814fb184efc20cfd995f8b88739e7d4bd14c09e9fb0f17e7bc14258a54"
TRAIN = 1428
DEVELOPMENT = 1732
POLICY_COUNT = 14
WIDTH = 2560
TRAIN_TILES = 11_436_024
FOLDS = (1, 2, 3, 4, 5)


def sealed(path, sha):
    if path.is_symlink() or file_digest(path) != sha:
        raise ValueError(f"Sealed L2 input differs: {path.name}")
    return path


def training_span(archive, key, shape, policy=None, dtype=None):
    """Decode only the contiguous training prefix of an uncompressed NPY member."""
    spec = archive.getinfo(f"{key}.npy")
    if spec.compress_type != ZIP_STORED:
        raise ValueError("The fixed raw NPY storage layout changed")
    with archive.open(spec) as stream:
        if np.lib.format.read_magic(stream) != (1, 0):
            raise ValueError("The locked NPY format version changed")
        dims, fortran, kind = np.lib.format.read_array_header_1_0(stream)
        if (
            dims != shape
            or fortran
            or kind.hasobject
            or (dtype is not None and kind != dtype)
        ):
            raise ValueError(f"Pooled {key} shape, layout or dtype differs")
        if policy is None:
            if dims != (DEVELOPMENT,) or kind.kind != "U":
                raise ValueError("Unexpected sealed roster vector layout")
            output_shape = (TRAIN,)
        else:
            remaining = dims[2:]
            stride = int(np.prod(dims[1:], dtype=np.int64))
            stream.seek(stream.tell() + policy * stride * kind.itemsize)
            output_shape = (TRAIN, *remaining)
        count = int(np.prod(output_shape, dtype=np.int64))
        payload = stream.read(count * kind.itemsize)
        if len(payload) != count * kind.itemsize:
            raise ValueError("Incomplete training-only pooled range")
        return np.frombuffer(payload, dtype=kind).reshape(output_shape)


@dataclass(frozen=True)
class Training:
    slide_ids: np.ndarray
    families: np.ndarray
    folds: np.ndarray
    mean: np.ndarray
    counts: np.ndarray


@dataclass(frozen=True)
class Partition:
    held_folds: tuple[int, ...]
    fit: np.ndarray
    held: np.ndarray


def canonical_sha(values):
    data = json.dumps(values, ensure_ascii=False, separators=(",", ":"))
    return hashlib.sha256(data.encode("utf-8")).hexdigest()


def compile_partitions(data):
    if set(data.folds) != set(FOLDS):
        raise ValueError("Training data must cover the five original folds")
    partitions = {}
    for excluded in itertools.chain(
        ((f,) for f in FOLDS), itertools.combinations(FOLDS, 2)
    ):
        name = f"o{excluded[0]}" + (f"_i{excluded[1]}" if len(excluded) == 2 else "")
        held = np.flatnonzero(np.isin(data.folds, excluded))
        fit = np.flatnonzero(~np.isin(data.families, data.families[held]))
        if not len(fit) or np.intersect1d(fit, held).size:
            raise ValueError("No valid family-disjoint fit rows for the dictionary")
        partitions[name] = Partition(excluded, fit, held)
    return partitions


def lock_contents(data, partitions):
    bank = {}
    for name, part in partitions.items():
        fit_families = sorted(set(data.families[part.fit]))
        bank[name] = {
            "excluded_folds": list(part.held_folds),
            "fit_rows": len(part.fit),
            "fit_families": len(fit_families),
            "allowed_families_sha256": canonical_sha(fit_families),
            "fit_row_ordinals_sha256": canonical_sha(part.fit.tolist()),
        }
    return {
        "schema_version": 1,
        "scope": "train_only",
        "roster_sha256": ROSTER_SHA,
        "reference_pool_sha256": CACHE_SHA,
        "n_train": len(data.slide_ids),
        "width": data.mean.shape[1],
        "tiles": int(data.counts.sum()),
        "canonical_slide_order_sha256": canonical_sha(data.slide_ids.tolist()),
        "dictionary_names": list(bank),
        "dictionaries": bank,
    }


def read_training(roster_path, pool_path):
    rules = {"reference_roster": {"path": str(roster_path), "sha256": ROSTER_SHA}}
    roster = load_reference_roster(rules)
    train = {slide: row for slide, row in roster.items() if row["split"] == "train"}
    if len(train) != TRAIN:
        raise ValueError("The sealed roster does not admit 1,428 training slides")
    with (
        ZipFile(sealed(pool_path, CACHE_SHA)) as archive,
        np.load(pool_path, allow_pickle=False) as meta,
    ):
        ids = training_span(archive, "slide_ids", (DEVELOPMENT,))
        records = training_span(archive, "records", (DEVELOPMENT,))
        splits = training_span(archive, "splits", (DEVELOPMENT,))
        if (
            len(set(ids)) != TRAIN
            or set(ids) != set(train)
            or not np.all(splits == "train")
            or any(
                train[s]["record_num"] != r for s, r in zip(ids, records, strict=True)
            )
        ):
            raise ValueError("Sealed pooled training prefix and exact roster differ")
        names = meta["policy_ids"].tolist()
        if len(names) != POLICY_COUNT or names.count("cm5") != 1:
            raise ValueError("Sealed pool policy inventory changed")
        policy = names.index("cm5")
        mean = training_span(
            archive,
            "features",
            (POLICY_COUNT, DEVELOPMENT, WIDTH),
            policy,
            np.dtype("float32"),
        )
        counts = training_span(
            archive, "counts", (POLICY_COUNT, DEVELOPMENT), policy, np.dtype("int64")
        )
    if (
        (counts <= 0).any()
        or counts.sum() != TRAIN_TILES
        or not np.isfinite(mean).all()
    ):
        raise ValueError("Original CM5 training counts or means are invalid")
    order = np.argsort(ids, kind="stable")
    ids, records = ids[order], records[order]
    return Training(
        ids,
        np.array([canonical_family(s) for s in records]),
        np.array([train[s]["fold"] for s in ids]),
        mean[order],
        counts[order],
    ), train


def check_feature_manifest(path, checksum, expected, lock_sha):
    manifest = json.loads(sealed(path, checksum).read_bytes())
    for field in (
        "schema_version",
        "scope",
        "roster_sha256",
        "reference_pool_sha256",
        "dictionary_names",
    ):
        if manifest.get(field) != expected[field]:
            raise ValueError(f"Cluster cache identity mismatch in {field}")
    if manifest.get("partition_lock_sha256") != lock_sha or set(
        manifest["dictionaries"]
    ) != set(expected["dictionary_names"]):
        raise ValueError("Cluster cache partition lock or dictionary names differ")
    for name in expected["dictionary_names"]:
        info = manifest["dictionaries"][name]
        if (
            info["file"] != f"{name}.npz"
            or info["allowed_families_sha256"]
            != expected["dictionaries"][name]["allowed_families_sha256"]
        ):
            raise ValueError(
                "Cluster dictionary layout or allowed family proof differs"
            )
    return manifest
