"""Replay the two sealed E295 controls with their original held L2 CM5 heads."""

from __future__ import annotations

import argparse
import csv
import hashlib
import json
import math
import os
import stat
from pathlib import Path
from zipfile import ZIP_STORED, ZipFile

import numpy as np
import pyarrow as pa
import pyarrow.parquet as pq
from threadpoolctl import threadpool_limits

from scripts.ml.audit_e265_mask_only_localization import apply_direct
from scripts.ml.audit_e269_matched_mask_evidence import phase_groups, spatial_plan
from scripts.ml.audit_e283_matched_high_cancer import (
    PHASES,
    direction,
    match_phase,
    score_phase,
)
from scripts.ml.e180_tissue_membership_contract import coordinate_digest, native_keys
from scripts.ml.magnification_mask_policies import load_reference_roster
from scripts.ml.pool_e145_cluster_conditional import read_bag
from scripts.ml.record_families import canonical_family


ROOT = Path(__file__).resolve().parents[2]
REPORT = ROOT / "outputs/mask-error-driven-loop-20261205"
LOCK = REPORT / "e296-matched-oof-control-replay-lock.json"
LOCK_SHA = "ea43efabe3d29498299df53e03badfa0ee26cc65ce96bcc875c31b326a1b30e8"
TRAIN = 1428
WIDTH = 2560
TOL = 1e-10
FOLDS = (1, 2, 3, 4, 5)
PRIVATE_INPUTS = (
    "selection",
    "requests",
    "geometry",
    "e14",
    "e105_bank",
    "e105_manifest",
    "e105_fold_audit",
    "roster",
)


def sha(path):
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def require(condition, message):
    if not condition:
        raise ValueError(message)


def private_file(path):
    info = path.lstat()
    require(
        stat.S_ISREG(info.st_mode)
        and info.st_uid == os.getuid()
        and not info.st_mode & 0o077,
        "Expected an owner-private regular input file",
    )
    return info


def verify_pin(path, expected, role, private=False):
    if private:
        private_file(path)
    require(
        not path.is_symlink() and sha(path) == expected,
        f"Pinned input changed ({role})",
    )
    return path


def json_read(path):
    return json.loads(path.read_bytes())


def json_write(path, data):
    with path.open("x") as stream:
        json.dump(data, stream, indent=2, sort_keys=True, allow_nan=False)
        stream.write("\n")


def head_prefix(archive, key, rows):
    """Decode only the original training rows or the five original outer heads."""
    member = archive.getinfo(f"{key}.npy")
    require(member.compress_type == ZIP_STORED, "Unexpected E105 array compression")
    with archive.open(member) as src:
        require(np.lib.format.read_magic(src) == (1, 0), "Unexpected E105 array format")
        shape, fortran, dtype = np.lib.format.read_array_header_1_0(src)
        require(
            not fortran and not dtype.hasobject and 0 < rows <= shape[0],
            "Unexpected E105 array geometry",
        )
        shape = (rows, *shape[1:])
        size = math.prod(shape) * dtype.itemsize
        buffer = src.read(size)
        require(len(buffer) == size, "Incomplete E105 array prefix")
        return np.frombuffer(buffer, dtype=dtype).reshape(shape)


def ordinal_digest(ordinals):
    return hashlib.sha256(np.asarray(ordinals, dtype="<i8").tobytes()).hexdigest()


def verified_heads(paths, pins):
    manifest = json_read(paths["e105_manifest"])
    require(
        manifest["artifacts"]["heads.npz"] == pins["e105_bank"]
        and manifest["artifacts"]["head_fold_audit.csv"] == pins["e105_fold_audit"]
        and manifest["roster_sha256"] == pins["roster"]
        and not manifest["test_read"],
        "E105 training lineage mismatch",
    )
    roster = load_reference_roster(
        {"reference_roster": {"path": str(paths["roster"]), "sha256": pins["roster"]}}
    )
    with paths["e105_fold_audit"].open(newline="") as stream:
        audit = list(csv.DictReader(stream))[: len(FOLDS)]
    with ZipFile(paths["e105_bank"]) as archive:
        slides, folds, counts, means, splits, allowed = (
            head_prefix(archive, key, TRAIN)
            for key in (
                "slide_ids",
                "folds",
                "counts",
                "mean_reference",
                "splits",
                "allowed",
            )
        )
        names, weights, intercepts = (
            head_prefix(archive, key, len(FOLDS))
            for key in ("head_names", "assay_w", "assay_b")
        )
    family = np.asarray(
        [canonical_family(roster[slide]["record_num"]) for slide in slides]
    )
    require(
        set(slides) == {s for s, row in roster.items() if row["split"] == "train"}
        and np.all(splits == "train")
        and np.array_equal(folds, [roster[slide]["fold"] for slide in slides])
        and np.array_equal(allowed[:, : len(FOLDS)], folds[:, None] == FOLDS)
        and names.tolist() == [f"o{f}" for f in FOLDS]
        and len(audit) == len(FOLDS)
        and means.shape == (TRAIN, WIDTH)
        and means.dtype == np.float32
        and np.isfinite(means).all()
        and (counts > 0).all()
        and counts.sum() == 11_436_024
        and weights.shape == (5, WIDTH)
        and weights.dtype == intercepts.dtype == np.float64
        and np.isfinite(weights).all()
        and np.isfinite(intercepts).all(),
        "E105 held family, array or shape mismatch",
    )
    with np.load(paths["e14"], allow_pickle=False) as e14:
        require(
            np.array_equal(e14["slides"], slides)
            and np.array_equal(e14["folds"], folds)
            and np.array_equal(e14["families"], family)
            and e14["pred_100"].shape == (1, TRAIN),
            "E14 original grouped OOF order changed",
        )
        original = e14["pred_100"][0]
        target = e14["target"]
    require(
        np.isfinite(original).all() and np.isfinite(target).all(),
        "Invalid E14 reference arrays",
    )
    predicted = np.empty(TRAIN, dtype=np.float64)
    for index, (fold, old) in enumerate(zip(FOLDS, audit, strict=True)):
        held = np.flatnonzero(folds == fold)
        fit = np.flatnonzero((folds != fold) & ~np.isin(family, family[held]))
        require(
            old["head"] == names[index]
            and len(held) == int(old["assay_assessment_slides"])
            and len(fit) == int(old["assay_fitting_slides"])
            and ordinal_digest(held) == old["assay_assessment_index_sha256"]
            and ordinal_digest(fit) == old["assay_fitting_index_sha256"],
            "E105 family-purged held or fitting membership digest changed",
        )
        predicted[held] = (
            means[held].astype(np.float64) @ weights[index] + intercepts[index]
        )
    error = float(np.max(np.abs(predicted - original)))
    require(error <= TOL, "Original E105 heads fail E14 raw OOF parity")
    return {
        "slides": slides,
        "families": family,
        "folds": folds,
        "counts": counts,
        "means": means,
        "weights": weights,
        "intercepts": intercepts,
        "original": original,
        "target": target,
        "full_training_max_abs_e14_parity_error": error,
    }


def original_bag(path, bytes_expected, original_xy, expected_mean):
    before = private_file(path)
    require(
        before.st_size == bytes_expected, "Indexed original Parquet byte count differs"
    )
    parquet = pq.ParquetFile(path)
    try:
        schema = parquet.schema_arrow
        require(
            schema.names == ["x", "y", "embedding"]
            and schema.field("x").type == schema.field("y").type == pa.int32()
            and pa.types.is_list(schema.field("embedding").type)
            and schema.field("embedding").type.value_type == pa.float32()
            and parquet.metadata.num_rows == len(original_xy),
            "Original Parquet footer has a different schema or row count",
        )
    finally:
        parquet.close()
    bag = read_bag(
        path, None, len(original_xy), expected_mean, width=expected_mean.size
    )
    after = private_file(path)
    require(
        (
            before.st_dev,
            before.st_ino,
            before.st_size,
            before.st_mtime_ns,
            before.st_ctime_ns,
        )
        == (
            after.st_dev,
            after.st_ino,
            after.st_size,
            after.st_mtime_ns,
            after.st_ctime_ns,
        ),
        "Original Parquet file changed during verification",
    )
    require(
        np.array_equal(bag.xy[bag.order], original_xy),
        "Embeddings and sealed native coordinates do not match",
    )
    return bag


def float32_projection_bound(raw, weight, intercept):
    """The E221 bound for casting a retained float64 mean once to float32."""
    magnitude = np.maximum(abs(raw.min(axis=0)), abs(raw.max(axis=0))).astype(
        np.float32
    )
    cast_bound = math.fsum(abs(weight) * np.spacing(magnitude).astype(np.float64) / 2)
    dot_bound = math.fsum(abs(weight) * magnitude.astype(np.float64))
    operations = 8 * (len(raw) + 2 * raw.shape[1] + 4)
    roundoff = np.finfo(np.float64).eps / 2
    gamma = operations * roundoff / (1 - operations * roundoff)
    return cast_bound + max(gamma * (dot_bound + abs(intercept) + cast_bound), TOL)


def verified_geometry(geometry, alias, prior):
    xy, mpp, tissue, masks = (
        geometry[f"{alias}_{key}"]
        for key in ("xy", "mpp", "original_tissue_overlap", "production_masks")
    )
    require(
        np.isfinite(tissue).all()
        and np.isfinite(mpp).all()
        and np.isfinite(masks).all(),
        "Sealed mask values or geometry are nonfinite",
    )
    stages = {}
    for phase, spatial in zip(PHASES, spatial_plan(xy, mpp, tissue), strict=True):
        info, groups = phase_groups(*spatial)
        pairs, blocks, metrics = match_phase(tissue, masks, info, groups)
        require(
            np.array_equal(geometry[f"{alias}_{phase}_pairs"], pairs)
            and np.array_equal(geometry[f"{alias}_{phase}_blocks"], blocks)
            and 0 < len(pairs) < len(xy)
            and all(
                metrics[key] == expected
                for key, expected in prior["e283_mask_only_matches"][phase].items()
            ),
            "Rebuilt matches do not reproduce the sealed E295 membership",
        )
        stages[phase] = (pairs, blocks, metrics)
    return xy, tissue, masks, stages


def replay_phase(
    raw,
    weight,
    intercept,
    baseline,
    affine,
    centered,
    pairs,
    blocks,
    tissue,
    cancer,
    bound,
):
    retained = len(raw) - len(pairs)
    values = score_phase(
        {"x": raw, "w": weight, "b": intercept, "sign": 1},
        baseline,
        affine,
        centered,
        pairs,
        blocks,
        tissue,
        cancer,
        bound,
    )
    require(values is not None, "A sealed phase has no matched tiles")
    for key in ("target", "comparator"):
        arm = values["arms"][key]
        # Baseline is checked as correct; every crossing here is a newly wrong sign.
        arm["introduced_wrong_sign"] = arm.pop("sign_changed")
    return {
        "matched_pairs": len(pairs),
        "removed_per_arm": len(pairs),
        "retained_per_arm": retained,
        "effects": values,
        "directions": direction(values),
    }


def read_controls(paths, lock, head_data, e295):
    selected = json_read(paths["selection"])
    requests = json_read(paths["requests"])
    pins = lock["inputs_sha256"]
    require(
        requests["selection_sha256"] == pins["selection"]
        and requests["private_geometry_sha256"] == pins["geometry"]
        and selected["separate_control_families"]
        and selected["no_candidate_masks_or_geometry_read_during_selection"],
        "E295 selection, request and geometry seals disagree",
    )
    selected_rows = selected["requests"]
    requests_rows = requests["requests"]
    cases = e295["coverage"]
    require(
        len(selected_rows) == len(requests_rows) == len(cases) == 2,
        "Expected exactly two originally selected controls",
    )
    output = {
        "controls": {},
        "original_E105_vs_E14_max_abs_error": head_data[
            "full_training_max_abs_e14_parity_error"
        ],
        "verified_original_family_purged_heads": 5,
    }
    local_hashes = {}
    with np.load(paths["geometry"], allow_pickle=False) as geometry:
        # Match plans stay sealed and auditable before the two raw embedding files are opened.
        verified = []
        for contract, chosen, request, prior in zip(
            lock["controls"], selected_rows, requests_rows, cases, strict=True
        ):
            anchor = contract["anchor"]
            row = chosen["control_private"]
            ordinal = row["ordinal"]
            fold = row["fold"]
            require(
                anchor == chosen["anchor"] == request["anchor"] == prior["anchor"]
                and chosen["request_artifact_uri"] == request["listed_artifact_uri"]
                and chosen["expected_original_training_artifact_name"]
                == request["listed_file_name"]
                and chosen["source_inventory_sha256"]
                == request["verified_historical_inventory_sha256"]
                and contract["phase_key"] == request["opaque_geometry_alias"]
                and contract["expected_bytes"] == request["listed_bytes"]
                and contract["expected_rows"]
                == row["count"]
                == request["expected_original_embedding_rows"]
                == int(head_data["counts"][ordinal])
                and row["slide_id"] == head_data["slides"][ordinal]
                and row["family"] == head_data["families"][ordinal]
                and fold == int(head_data["folds"][ordinal])
                and fold in FOLDS
                and row["strong_positive"]
                and row["correct_positive"]
                and float(row["reference"]) == head_data["target"][ordinal] >= 0.30
                and head_data["original"][ordinal] >= 0,
                "Binding between the original held score and sealed E295 control failed",
            )
            xy, tissue, masks, stages = verified_geometry(
                geometry, contract["phase_key"], prior
            )
            require(
                len(xy) == contract["expected_rows"]
                and coordinate_digest(native_keys(xy)) == request["coordinate_digest"],
                "Sealed native coordinate digest changed",
            )
            verified.append(
                (
                    anchor,
                    ordinal,
                    fold,
                    contract["expected_bytes"],
                    xy,
                    tissue,
                    masks,
                    stages,
                )
            )
        require(
            selected_rows[0]["control_private"]["family"]
            != selected_rows[1]["control_private"]["family"],
            "The original control families are not separate",
        )
        for anchor, ordinal, fold, size, xy, tissue, masks, stages in verified:
            expected_mean = head_data["means"][ordinal]
            bag = original_bag(
                paths[f"control_{anchor.lower()}"], size, xy, expected_mean
            )
            raw = bag.raw[bag.order]
            weight = head_data["weights"][fold - 1]
            intercept = head_data["intercepts"][fold - 1]
            baseline, affine = apply_direct(
                np.zeros(len(raw), dtype=bool), raw, weight, intercept
            )
            expected = float(head_data["original"][ordinal])
            parity_error = abs(baseline - expected)
            require(
                parity_error <= TOL and baseline >= 0,
                "Original bag fails held E14 raw score parity",
            )
            evidence = raw @ weight + intercept
            centered = evidence - evidence.mean()
            bound = float32_projection_bound(raw, weight, intercept)
            require(
                abs(evidence.mean() - affine) <= TOL
                and abs(baseline - affine) <= bound,
                "Direct and affine original score decompositions disagree",
            )
            per_phase = {}
            for phase, (pairs, blocks, _) in stages.items():
                per_phase[phase] = replay_phase(
                    raw,
                    weight,
                    intercept,
                    baseline,
                    affine,
                    centered,
                    pairs,
                    blocks,
                    tissue,
                    masks[:, 1],
                    bound,
                )
            output["controls"][anchor] = {
                "original_rows": len(raw),
                "exact_original_float32_pooled_mean": True,
                "baseline_held_e14_abs_error": parity_error,
                "rounding_bound_index_units": bound,
                "phases": per_phase,
            }
            local_hashes[anchor] = {
                "verified_indexed_bytes": size,
                "source_file_sha256": bag.source_sha256,
            }
    return output, local_hashes


def with_prior_context(data, e283):
    arms = ("target", "comparator")
    result = {}
    for phase in PHASES:
        prior_phase = e283["phases"][phase]
        miss = prior_phase["panels"]["selected_grouped_OOF_high"]
        rows = [case["phases"][phase] for case in data["controls"].values()]
        summaries = [row["effects"] for row in rows]
        result[phase] = {
            "independent_correct_controls": {
                "controls": len(rows),
                "matched_pairs": sum(row["matched_pairs"] for row in rows),
                "equal_slide_median_raw_evidence_target_minus_comparator": float(
                    np.median(
                        [s["raw_target_minus_comparator_evidence"] for s in summaries]
                    )
                ),
                "equal_slide_median_signed_removal_target_minus_comparator": float(
                    np.median(
                        [
                            s["assay_signed_target_minus_comparator_removal_shift"]
                            for s in summaries
                        ]
                    )
                ),
                "target_removal_toward_recorded_sign": sum(
                    row["directions"]["target_removal_moved_toward_recorded_sign"]
                    for row in rows
                ),
                "target_removal_toward_and_better": sum(
                    row["directions"]["target_removal_moved_toward_recorded_sign"]
                    and row["directions"]["target_removal_beats_equal_dose_comparator"]
                    for row in rows
                ),
                "arms": {
                    arm: {
                        "median_signed_shift": float(
                            np.median(
                                [
                                    s["arms"][arm]["assay_signed_index_shift"]
                                    for s in summaries
                                ]
                            )
                        ),
                        "introduced_wrong_signs": sum(
                            s["arms"][arm]["introduced_wrong_sign"] for s in summaries
                        ),
                    }
                    for arm in arms
                },
            },
            "previously_assessed_E283_positive_misses": {
                "misses": miss["support"]["original_bags"],
                "matched_pairs": miss["support"]["matched_pairs"],
                "equal_slide_median_raw_evidence_target_minus_comparator": miss[
                    "bag_medians"
                ]["raw_target_minus_comparator_evidence"],
                "equal_slide_median_signed_removal_target_minus_comparator": miss[
                    "bag_medians"
                ]["assay_signed_target_minus_comparator_removal_shift"],
                "target_removal_toward_and_better": miss["direction_counts"][
                    "target_removal_both_toward_and_better_than_comparator"
                ],
                "E280_anchor_directions": prior_phase["high_oof_direction_only"][
                    "E280_anchor"
                ],
                "E285_other_directions": prior_phase["high_oof_direction_only"][
                    "other_high_oof"
                ],
                "arms": {
                    arm: {
                        "median_signed_shift": miss["arm_medians_or_counts"][arm][
                            "median_assay_signed_index_shift"
                        ],
                        "corrected_wrong_signs": miss["arm_medians_or_counts"][arm][
                            "sign_crossings"
                        ],
                    }
                    for arm in arms
                },
            },
        }
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for key in (*PRIVATE_INPUTS, "control_e280", "control_e285"):
        parser.add_argument("--" + key.replace("_", "-"), type=Path, required=True)
    parser.add_argument("--lock", type=Path, default=LOCK)
    parser.add_argument(
        "--e283-results",
        type=Path,
        default=REPORT / "e283-matched-high-cancer-results.json",
    )
    parser.add_argument(
        "--e295-results", type=Path, default=REPORT / "e295-matched-oof-controls.json"
    )
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    require(
        not args.output.exists() and not args.output.is_symlink(),
        "Output directory already exists",
    )
    lock = json_read(verify_pin(args.lock, LOCK_SHA, "E296 protocol"))
    pins = lock["inputs_sha256"]
    paths = {
        key: verify_pin(getattr(args, key), checksum, key, key in PRIVATE_INPUTS)
        for key, checksum in pins.items()
    }
    for key in ("control_e280", "control_e285"):
        paths[key] = getattr(args, key)
    with threadpool_limits(limits=2, user_api="blas"):
        head_data = verified_heads(paths, pins)
        data, local_hashes = read_controls(
            paths, lock, head_data, json_read(paths["e295_results"])
        )
    result = {
        "experiment": lock["experiment"],
        "scope": lock["scope"],
        "protocol_sha256": LOCK_SHA,
        "worker_sha256": sha(Path(__file__)),
        "model_fit": False,
        "held_test_rows": 0,
        "new_network_or_cluster_actions": 0,
        "raw_sign_threshold": 0,
        "cohort_level_inference": False,
        "verification": data,
        "phase_comparisons": with_prior_context(data, json_read(paths["e283_results"])),
    }
    os.umask(0o077)
    args.output.mkdir(mode=0o700)
    json_write(args.output / "results.json", result)
    json_write(args.output / "local-file-integrity.private.json", local_hashes)


if __name__ == "__main__":
    main()
