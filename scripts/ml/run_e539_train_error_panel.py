"""Select a sealed four-case original-training panel without viewing source tiles."""

import argparse
import json
import os
import stat
from collections import defaultdict
from dataclasses import dataclass
from decimal import Decimal
from fractions import Fraction
from hashlib import sha256
from itertools import product
from pathlib import Path
from tempfile import NamedTemporaryFile
from zipfile import BadZipFile

import numpy as np
import pyarrow as pa
import pyarrow.compute as pc
import pyarrow.dataset as ds

from scripts.ml import h1_l2_tile_budget_e537_inputs as geometry
from scripts.ml import run_e512_protected_density as e512
from scripts.ml import run_e537_coordinate_reference as e537
from scripts.ml.record_families import canonical_family
from scripts.ml.run_e527_h1_mask_corroboration import E503_MANIFEST_SHA


SCOPE = "original_training_raw_l2_cm5_two_error_directions_and_matched_controls"
SEED = "E539-l2-cm5-train-error-panel-20261207"
TRAIN = 1428
FAMILIES = 1413
STRONG = Decimal("0.30")
TARGET_GAP = Decimal("0.08")
COUNT_RATIO = Fraction(5, 4)
LEDGER_NAME = "e539-role-ledger.private.json"
E492_RECEIPT_SHA = "4b6dfbe171eadf86f1527ab4cedbe8d0f283f197a5c6853805264dfb33714eae"
E492_PREDICTIONS_SHA = (
    "28d6474b13b96ff4cdf6abfd18615f6d42443720c944dd7bc1d9eee7b2f8af2f"
)
E508_TRAINING_SHA = "c5fdca2ae2c78365fb96fcc4032069cfc6994dd3c1fb8ca860eecfec8799c73b"
SCORES = {
    "fit": ("e492/manifest.json", 2_015, e512.E492_FIT_SHA),
    "receipt": ("e492/training-input-receipt.json", 2_124, E492_RECEIPT_SHA),
    "prediction": ("e492/predictions.private.npz", 84_484, E492_PREDICTIONS_SHA),
    "witness_lock": ("e508/fit-lock.json", 325, e512.E508_LOCK_SHA),
    "training": ("e508/e503-training.npz", 166_886, E508_TRAINING_SHA),
}
TILERS = {
    name: (filename, e537.LOCAL_SIZES[name], digest)
    for name, (filename, digest) in e537.LOCAL.items()
}


class SelectionError(Exception):
    """Use a fixed aggregate-only diagnostic."""


def require(condition, reason):
    if not condition:
        raise SelectionError(reason)


def private_directory(path):
    details = path.lstat()
    require(
        path.is_absolute()
        and path.resolve() == path
        and stat.S_ISDIR(details.st_mode)
        and details.st_uid == os.geteuid()
        and details.st_mode & 0o077 == 0,
        "private_directory_custody",
    )


def bind_files(root, definitions):
    private_directory(root)
    result = {}
    for role, (name, size, digest) in definitions.items():
        path = root / name
        if path.parent != root:
            private_directory(path.parent)
        details = path.lstat()
        require(
            stat.S_ISREG(details.st_mode)
            and details.st_uid == os.geteuid()
            and stat.S_IMODE(details.st_mode) == 0o600
            and details.st_size == size
            and geometry.original.file_digest(path) == digest,
            "exact_private_input_custody",
        )
        result[role] = path
    return result


def raw_l2_inputs(paths, lock):
    fit = json.loads(paths["fit"].read_bytes())
    receipt = json.loads(paths["receipt"].read_bytes())
    attestation = json.loads(paths["witness_lock"].read_bytes())
    require(
        fit["experiment"] == "E492"
        and fit["scope"] == "train_oof"
        and fit["train_rows"] == TRAIN
        and fit["folds"] == 5
        and fit["raw_l2_alpha"] == 100
        and fit["archive_inputs"] == []
        and fit["test_inputs"] == []
        and fit["inputs_manifest_sha256"] == E492_RECEIPT_SHA
        and fit["artifacts"]["predictions.private.npz"] == E492_PREDICTIONS_SHA
        and receipt["scope"] == "train_only"
        and receipt["source_lock_sha256"] == geometry.original.binder.LOCK_SHA
        and receipt["canonical_training_order_sha256"]
        == lock["canonical_training_order_sha256"]
        and attestation["scope"] == "train_only"
        and attestation["e503_source_manifest_sha256"] == E503_MANIFEST_SHA
        and attestation["training_attestation_sha256"] == E508_TRAINING_SHA,
        "original_training_witnesses",
    )
    with np.load(paths["training"], allow_pickle=False) as archive:
        require(
            sorted(archive.files) == ["families", "folds", "ids", "scores", "target"],
            "training_attestation_members",
        )
        ids, families, folds, target = (
            archive[k] for k in ("ids", "families", "folds", "target")
        )
    require(
        all(x.shape == (TRAIN,) for x in (ids, families, folds, target))
        and ids.dtype.kind == families.dtype.kind == "U"
        and len(set(ids)) == TRAIN
        and len(set(families)) == FAMILIES
        and set(folds) == {1, 2, 3, 4, 5}
        and np.isfinite(target).all()
        and geometry.original.canonical_sha(ids.tolist())
        == lock["canonical_training_order_sha256"]
        and geometry.original.canonical_sha(families.tolist())
        == lock["canonical_family_order_sha256"],
        "exact_training_order_family_fold_target",
    )
    for name, array, dtype in (("folds", folds, "<i8"), ("target", target, "<f8")):
        require(
            geometry.original.binder.array_digest(array.astype(dtype, copy=False))
            == receipt["arrays"][name]["sha256"],
            "exact_training_fold_target_digest",
        )
    require(
        geometry.original.binder.array_digest(folds.astype("<i8", copy=False))
        == lock["canonical_folds_sha256"],
        "exact_original_fold_order",
    )
    with np.load(paths["prediction"], allow_pickle=False) as predictions:
        require(
            sorted(predictions.files) == sorted(("ids", "folds", *e512.E492_ARMS))
            and np.array_equal(predictions["ids"], ids)
            and np.array_equal(predictions["folds"], folds),
            "exact_original_prediction_order",
        )
        score = predictions[e512.INCUMBENT]
    require(
        score.shape == target.shape
        and np.isfinite(score).all()
        and np.count_nonzero((target < 0) != (score < 0)) == 353
        and np.count_nonzero((target <= -0.30) & (score >= 0)) == 23
        and np.count_nonzero((target >= 0.30) & (score < 0)) == 16,
        "original_e512_raw_sign_witness",
    )
    return ids, families, folds, target, score


def metadata(paths, lock, ids, families, folds):
    roster = geometry.original.binder.load_reference_roster(
        {
            "reference_roster": {
                "path": str(paths["roster"]),
                "sha256": lock["original_roster_sha256"],
            }
        }
    )
    selected = sorted(slide for slide, row in roster.items() if row["split"] == "train")
    require(
        selected == ids.tolist()
        and np.array_equal(folds, [roster[s]["fold"] for s in ids])
        and np.array_equal(
            families, [canonical_family(roster[s]["record_num"]) for s in ids]
        ),
        "original_roster_family_fold_join",
    )
    reference = geometry.verify_receipt(lock, ids)
    source_paths = e537.tiler_paths(paths["slides"], ids)
    formats = np.asarray(
        [Path(path).suffix.casefold()[1:] for path in source_paths], dtype="<U4"
    )
    require(
        set(formats) == {"mrxs", "tiff"}
        and geometry.original.binder.array_digest(formats)
        == lock["format_array_sha256"],
        "exact_e492_training_format",
    )
    tiler_ids = geometry.original.train_tiler_keys(paths["slides"], source_paths)
    scan = ds.dataset(paths["tiles"], format="parquet").scanner(
        columns=["slide_id"],
        filter=ds.field("slide_id").isin(tiler_ids),
        use_threads=False,
        batch_size=131_072,
        batch_readahead=1,
        fragment_readahead=1,
    )
    value_set = pa.array(tiler_ids)
    counts = np.zeros(len(tiler_ids), dtype="<i8")
    for batch in scan.to_batches():
        ordinals = pc.index_in(batch["slide_id"], value_set=value_set)
        require(
            not (batch["slide_id"].null_count or ordinals.null_count),
            "unknown_training_tiler_key",
        )
        counts += np.bincount(ordinals.to_numpy(), minlength=len(tiler_ids))
    offsets = np.empty(len(counts) + 1, dtype="<i8")
    offsets[0] = 0
    np.cumsum(counts, dtype="<i8", out=offsets[1:])
    require(
        np.all(counts > 0)
        and offsets[-1] == reference["training_coordinates"]
        and sha256(memoryview(offsets)).hexdigest()
        == reference["canonical_offsets_sha256"],
        "exact_e537_training_tile_counts",
    )
    return source_paths, formats, counts


@dataclass(frozen=True)
class Pair:
    miss: int
    control: int
    families: frozenset
    ratio: Fraction
    gap: Decimal


def candidates(side, families, folds, target, score, formats, counts):
    absolute_index = [Decimal(str(abs(float(v)))) for v in target]
    same_side = [
        i
        for i, v in enumerate(target)
        if (v >= 0) == side and absolute_index[i] >= STRONG
    ]
    controls = defaultdict(list)
    misses = []
    for i in same_side:
        if bool(score[i] >= 0) == side:
            controls[folds[i], formats[i]].append(i)
        else:
            misses.append(i)
    pairs = []
    for miss in misses:
        for control in controls[folds[miss], formats[miss]]:
            if families[miss] == families[control]:
                continue
            gap = abs(absolute_index[miss] - absolute_index[control])
            small, large = sorted((int(counts[miss]), int(counts[control])))
            if (
                gap <= TARGET_GAP
                and COUNT_RATIO.denominator * large <= COUNT_RATIO.numerator * small
            ):
                ratio = Fraction(large, small)
                pairs.append(
                    Pair(
                        miss,
                        control,
                        frozenset((families[miss], families[control])),
                        ratio,
                        gap,
                    )
                )
    return pairs


def choose_panel(negative, positive):
    best = None
    best_key = None
    for left, right in product(negative, positive):
        if left.families & right.families:
            continue
        ordinals = (left.miss, left.control, right.miss, right.control)
        objective = (max(left.ratio, right.ratio), left.gap + right.gap)
        if best_key is not None and objective > best_key[:2]:
            continue
        digest = sha256(
            ":".join((SEED, *(str(i) for i in ordinals))).encode()
        ).hexdigest()
        key = (*objective, digest, ordinals)
        if best_key is None or key < best_key:
            best, best_key = ordinals, key
    return best


def write_ledger(directory, raw):
    temporary = None
    try:
        with NamedTemporaryFile(mode="wb", dir=directory, delete=False) as stream:
            temporary = Path(stream.name)
            stream.write(raw)
            stream.flush()
            os.fsync(stream.fileno())
        os.link(temporary, directory / LEDGER_NAME)
    finally:
        if temporary is not None:
            temporary.unlink(missing_ok=True)


def run(e512_dir, e515_dir, ledger_dir):
    private_directory(ledger_dir)
    require(
        not os.path.lexists(ledger_dir / LEDGER_NAME), "new_private_ledger_required"
    )
    source = bind_files(e512_dir, SCORES)
    tiler = bind_files(e515_dir, TILERS)
    lock = geometry.original.binder.load_lock(geometry.original.LOCK)
    ids, families, folds, target, score = raw_l2_inputs(source, lock)
    source_paths, formats, counts = metadata(tiler, lock, ids, families, folds)
    negative, positive = [
        candidates(side, families, folds, target, score, formats, counts)
        for side in (False, True)
    ]
    common = {
        "training_rows": len(ids),
        "training_families": len(set(families)),
        "eligible_pair_counts": {"negative": len(negative), "positive": len(positive)},
        "source_hashes": {
            key: inputs[key][2] for inputs in (SCORES, TILERS) for key in inputs
        },
    }
    selected = choose_panel(negative, positive)
    if selected is None:
        return common | {
            "status": "blocked",
            "reason": "no_joint_four_family_panel",
            "ledger_written": False,
        }
    rows = []
    for operator_slot, role, i in zip(
        ("A", "B", "C", "D"),
        (
            "recorded_negative_miss",
            "recorded_negative_correct",
            "recorded_nonnegative_miss",
            "recorded_nonnegative_correct",
        ),
        selected,
        strict=True,
    ):
        rows.append(
            {
                "operator_slot": operator_slot,
                "role": role,
                "training_ordinal_zero_based": i,
                "slide_id": str(ids[i]),
                "normalized_family": str(families[i]),
                "original_fold": int(folds[i]),
                "source_format": str(formats[i]),
                "original_cm5_tiles": int(counts[i]),
                "original_tiler_path": source_paths[i],
            }
        )
    raw = (
        json.dumps(
            {"experiment": "E539", "scope": SCOPE, "rows": rows},
            sort_keys=True,
            separators=(",", ":"),
        )
        + "\n"
    ).encode()
    write_ledger(ledger_dir, raw)
    return common | {
        "status": "selected",
        "selected_pairs": 2,
        "selected_families": 4,
        "ledger_sha256": sha256(raw).hexdigest(),
        "ledger_written": True,
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("e512-sources", "e515-sources", "ledger-dir"):
        parser.add_argument(f"--{name}", type=Path, required=True)
    args = parser.parse_args()
    os.umask(0o077)
    scope = {
        "experiment": "E539",
        "scope": SCOPE,
        "model_fit_run": False,
        "other_prediction_values_decoded": False,
        "coordinate_values_decoded": False,
        "image_inputs": False,
        "accession_year_matched": False,
        "historical_panel_disjointness_verified": False,
    }
    try:
        result = run(args.e512_sources, args.e515_sources, args.ledger_dir)
    except (SelectionError, e537.ReferenceError) as error:
        result = {"status": "blocked", "reason": str(error), "ledger_written": False}
    except (
        OSError,
        EOFError,
        TypeError,
        KeyError,
        ValueError,
        BadZipFile,
        pa.ArrowException,
    ):
        result = {
            "status": "blocked",
            "reason": "private_source_or_ledger_failed",
            "ledger_written": False,
        }
    print(json.dumps(scope | result, sort_keys=True, allow_nan=False))
    return int(result["status"] != "selected")


if __name__ == "__main__":
    raise SystemExit(main())
