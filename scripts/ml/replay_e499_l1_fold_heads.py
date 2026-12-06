"""Verify E90 fixed OOF predictions and stage the four provisional E499 inputs."""

from __future__ import annotations

import argparse
import csv
import json
import os
import stat
import sys
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np
from threadpoolctl import threadpool_limits

from scripts.ml import audit_e499_l1_tile_attribution as attribution
from scripts.ml import fit_e498_l1_cm5_feature_fusion as training
from scripts.ml import project_e499_blinded_he_candidates as projection
from scripts.ml import select_e499_blinded_he_pairs as pairing
from scripts.ml.assemble_e492_train_inputs import BindingError, binding_stage


TRANCHE_SHA = "fb0304a9bf0d067f1451544f9d58ab8b1c26e1141052f716c2220d5a80bbfd0c"
SOURCE_FILES = {
    "roster": ("original_roster_sha256", 54_910),
    "mapping": ("original_mapping_sha256", 173_666),
    "pool": ("e90_cm5_pool_sha256", 39_262_980),
    "pool_manifest": ("e90_cm5_manifest_sha256", 3_478),
}
FOLDS = (1, 2, 3, 4, 5)
PRIVATE_NAME = "heads-and-means.private.npz"


def owner_stat(path, mode, test=stat.S_ISREG):
    info = path.lstat()
    if not (
        test(info.st_mode)
        and info.st_uid == os.getuid()
        and stat.S_IMODE(info.st_mode) == mode
    ):
        raise ValueError(
            "An input or output parent is outside the owner-only file contract"
        )
    return info


def inputs(sources):
    lock = json.loads(
        training.sealed(training.SOURCE_LOCK, training.LOCK_SHA).read_bytes()
    )
    specs = {}
    for key, (sha_key, size) in SOURCE_FILES.items():
        path = sources[key]
        if owner_stat(path, 0o600).st_size != size:
            raise ValueError("An E90 staged source differs from its fixed byte length")
        specs[key] = {"path": str(path), "sha256": lock[sha_key]}
    return {
        "reference_roster": specs["roster"],
        "data_mapping": specs["mapping"],
        "cm5_pool": {key: specs[key] for key in ("pool", "pool_manifest")},
    }, {key: spec["sha256"] for key, spec in specs.items()}


def fixed_vectors(raw, roster, ids, target):
    rows = projection.predictions(raw, roster)
    vectors = {}
    for encoder in attribution.ENCODERS:
        by_slide = rows[encoder]
        historic_target = np.array([float(by_slide[slide][1]) for slide in ids])
        if not np.array_equal(historic_target.view(np.uint64), target.view(np.uint64)):
            raise ValueError(
                "An E90 fixed encoder target differs from the original mapping"
            )
        vectors[encoder] = np.array([float(by_slide[slide][3]) for slide in ids])
    return rows, vectors


def select_tranche(path, ids, roster, families, folds, fixed):
    envelope = json.loads(pairing.read_owner(path, TRANCHE_SHA))
    groups = envelope["records"]
    if envelope["experiment"] != "E499" or [p["provisional_pair"] for p in groups] != [
        1,
        2,
    ]:
        raise ValueError("Expected the two exact provisional E499 pairs")
    index = {slide: i for i, slide in enumerate(ids)}
    chosen = []
    for group in groups:
        members = {member["role"]: member for member in group["files"]}
        if len(group["files"]) != 2 or set(members) != set(pairing.ROLES):
            raise ValueError(
                "Expected exactly two original opposing roles per E499 pair"
            )
        for role, winning in zip(pairing.ROLES, attribution.ENCODERS, strict=True):
            member = members[role]
            row = member["owner_candidate"]
            slide = row["slide_id"]
            i = index[slide]
            h1, v2 = (fixed[encoder][slide] for encoder in attribution.ENCODERS)
            if (
                member["status"] != "provisional_probe_only"
                or member["eligible_to_view"] is not None
                or (row["scope"], row["group"], row["method"])
                != ("train_oof", "cm5", "fixed")
                or row["role"] != role
                or row["record_num"] != roster[slide]["record_num"]
                or row["normalized_family"] != families[i]
                or row["fold"] != folds[i]
                or h1[1] > pairing.STRONG_NEGATIVE
                or (row["recorded_index"], row["h_optimus_1"], row["virchow2"])
                != (h1[0], h1[2], v2[2])
                or any(
                    (fixed[encoder][slide][3] < 0) != (encoder == winning)
                    for encoder in attribution.ENCODERS
                )
            ):
                raise ValueError(
                    "An E499 provisional role differs from its frozen fixed scores or roster"
                )
            chosen.append(i)
    if len(set(chosen)) != 4 or len(set(families[chosen])) != 4:
        raise ValueError("Expected four provisional slides from distinct families")
    return chosen


def publish(output, heads, folds, chosen, means, report):
    private = {}
    for fold in sorted(set(folds[chosen])):
        for encoder, head in heads[fold].items():
            private[f"fold_{fold}_{encoder}_weights"] = head.weights
            private[f"fold_{fold}_{encoder}_intercept"] = np.asarray(head.intercept)
    # Row order is pair 1 H1-only/V2-only, then pair 2 H1-only/V2-only.
    private.update(
        {f"selected_{key}_means": data[chosen] for key, data in means.items()}
    )
    with TemporaryDirectory(prefix=".e499-fold-heads-", dir=output.parent) as temp:
        stage = Path(temp) / "result"
        stage.mkdir(mode=0o700)
        flags = os.O_WRONLY | os.O_CREAT | os.O_EXCL
        with os.fdopen(os.open(stage / PRIVATE_NAME, flags, 0o600), "wb") as stream:
            np.savez(stream, **private)
        report["owner_numeric_bundle_sha256"] = training.file_digest(
            stage / PRIVATE_NAME
        )
        pairing.write_owner(stage / "receipt.json", report)
        if output.exists() or output.is_symlink():
            raise FileExistsError("Output appeared during owner-only staging")
        stage.rename(output)
    return report


def run(sources, raw, tranche, output):
    with binding_stage("input_provenance"):
        owner_stat(output.parent, 0o700, stat.S_ISDIR)
        if output.exists() or output.is_symlink():
            raise ValueError("Supply an unused output directory")
        reference = projection.load_reference()
        if (
            len(raw) != projection.PREDICTION_BYTES
            or pairing.sha(raw) != reference["source_sha256"]
        ):
            raise ValueError("Expected the exact E90 prediction stream")
        config, source_hashes = inputs(sources)
    with binding_stage("train_inputs"):
        ids, families, folds, target, features = training.load_training(config)
        full_roster = projection.load_reference_roster(config)
        roster = {
            slide: row for slide, row in full_roster.items() if row["split"] == "train"
        }
        if set(ids) != set(roster) or len(ids) != len(roster):
            raise ValueError(
                "The E90 training roster differs from the selected pool rows"
            )
        means = dict(zip(attribution.ENCODERS, features, strict=True))
    with binding_stage("e90_predictions"):
        fixed, vectors = fixed_vectors(raw, roster, ids, target)
    with binding_stage("provisional_tranche"):
        chosen = select_tranche(tranche, ids, roster, families, folds, fixed)
    with binding_stage("fold_parity"), threadpool_limits(limits=4, user_api="blas"):
        heads = attribution.recover_fold_heads(
            means, target, folds, families, vectors, FOLDS
        )
        head_counts = {
            encoder: sum(heads[f][encoder].held_rows for f in FOLDS)
            for encoder in attribution.ENCODERS
        }
        if any(total != len(ids) for total in head_counts.values()):
            raise ValueError("E90 fold replay omitted held rows")
    with binding_stage("stage_numeric_outputs"):
        return publish(
            output,
            heads,
            folds,
            chosen,
            means,
            {
                "experiment": "E499",
                "status": "provisional_train_oof_fold_head_replay_verified",
                "training_rows": len(ids),
                "held_rows_by_fold": [int(np.count_nonzero(folds == f)) for f in FOLDS],
                "held_rows_by_encoder": head_counts,
                "alpha": 1,
                "maximum_allowed_held_prediction_error": attribution.ATOL,
                "maximum_abs_dual_error_by_encoder": {
                    encoder: max(heads[f][encoder].max_held_dual_error for f in FOLDS)
                    for encoder in attribution.ENCODERS
                },
                "maximum_abs_primal_error_by_encoder": {
                    encoder: max(heads[f][encoder].max_held_primal_error for f in FOLDS)
                    for encoder in attribution.ENCODERS
                },
                "fixed_targets_exact_for_both_encoders": True,
                "fixed_sign_parity_for_both_encoders": True,
                "provisional_slides_with_means_retained": len(chosen),
                "archived_validation_used": False,
                "test_inputs": [],
                "predictions_written": False,
                "source_sha256": {
                    **source_hashes,
                    "e90_predictions": reference["source_sha256"],
                    "provisional_tranche": TRANCHE_SHA,
                },
                "numeric_worker_sha256": training.file_digest(
                    Path(attribution.__file__)
                ),
                "entrypoint_sha256": training.file_digest(Path(__file__)),
            },
        )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for name in (*SOURCE_FILES, "tranche", "output"):
        parser.add_argument(f"--{name.replace('_', '-')}", required=True, type=Path)
    args = parser.parse_args()
    os.umask(0o077)
    try:
        report = run(
            {name: getattr(args, name) for name in SOURCE_FILES},
            sys.stdin.buffer.read(projection.PREDICTION_BYTES + 1),
            args.tranche,
            args.output,
        )
    except BindingError as err:
        parser.exit(2, f"E499 replay stopped at {err.args[0]}.\n")
    except (OSError, ValueError, UnicodeError, csv.Error):
        parser.exit(2, "E499 replay stopped at a stream or validation gate.\n")
    print(pairing.encode(report).decode(), end="")


if __name__ == "__main__":
    main()
