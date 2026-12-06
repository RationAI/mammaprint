"""Compare pooled sending roles with the exact E143 L2 CM5 calibration."""

from __future__ import annotations

import argparse
import csv
import os
from collections import Counter
from pathlib import Path
from zipfile import ZipFile

import numpy as np
from threadpoolctl import threadpool_limits

from scripts.ml import run_e143_sending_institution_calibration as reference


ROLES = ("External", "In-house")
ROLE_ARM = "sending_role_adjusted"
FREEZE_SHA = "8991b2c372b27a66f120c2518ce11346bd56e6cf5a5643f0f34cd534003adcef"


def summarize(y, family, scores, lock):
    result = reference.summarize(
        y, family, scores, lock["bootstrap_replicates"], lock["bootstrap_seed"]
    )
    result["metrics"][ROLE_ARM] = result["metrics"].pop(reference.ARMS[2])
    for pair in result["paired"]:
        if pair["candidate"] == reference.ARMS[2]:
            pair["candidate"] = ROLE_ARM
    return result


def pair_against_raw(y, family, scores, lock):
    raw, _, adjusted = scores.T
    sign = y >= 0
    draws = reference.stratified_record_draws(
        sign, family, lock["bootstrap_replicates"], lock["bootstrap_seed"]
    )
    auc_delta = reference.auc_draws(sign, adjusted, draws) - reference.auc_draws(
        sign, raw, draws
    )
    error_delta = np.abs(adjusted - y) - np.abs(raw - y)
    mae_deltas = np.asarray([error_delta[draw].mean() for draw in draws])
    return {
        "baseline": reference.ARMS[0],
        "candidate": ROLE_ARM,
        "delta_auroc": (
            reference.group_metrics(y, adjusted)["val_auroc"]
            - reference.group_metrics(y, raw)["val_auroc"]
        ),
        "delta_auroc_ci95": np.quantile(auc_delta, (0.025, 0.975)).tolist(),
        "delta_index_mae": float(error_delta.mean()),
        "delta_index_mae_ci95": np.quantile(mae_deltas, (0.025, 0.975)).tolist(),
    }


def execute(args, lock, input_meta, freeze):
    pool, earlier, slides, order, family, fold, domain, _ = input_meta
    with args.crosswalk.open(newline="") as handle:
        by_slide = {row["slide_id"]: row["site_role"] for row in csv.DictReader(handle)}
    roles = np.array([by_slide[s] for s in slides])
    coverage = dict(Counter(roles.tolist()))
    if (
        coverage != {"External": 1190, "In-house": 232, "": 6}
        or not np.array_equal(roles == "", domain == "")
        or any(len(set(roles[domain == group])) != 1 for group in set(domain))
    ):
        raise ValueError("Frozen sending roles or institution purity changed")

    with np.load(earlier, allow_pickle=False) as archive:
        y = archive["labels"]
        sealed_global = archive[reference.CALIBRATED]
    e14 = reference.checked(args.e14, lock["inputs"]["e14_training_oof_sha256"])
    with np.load(e14, allow_pickle=False) as archive:
        np.testing.assert_array_equal(archive["slides"], slides)
        np.testing.assert_array_equal(archive["folds"], fold)
        sealed_raw = archive["pred_100"][0]
    with ZipFile(pool) as archive, np.load(pool, allow_pickle=False) as policy_manifest:
        policies = policy_manifest["policy_ids"].tolist()
        if len(policies) != reference.POLICY_COUNT or policies.count("cm5") != 1:
            raise ValueError("Original CM5 policy position changed")
        position = policies.index("cm5")
        x = reference.training_span(
            archive,
            "features",
            (reference.POLICY_COUNT, reference.DEVELOPMENT, reference.WIDTH),
            position,
            np.dtype("float32"),
        )[order].astype(float)
        count = reference.training_span(
            archive,
            "counts",
            (reference.POLICY_COUNT, reference.DEVELOPMENT),
            position,
            np.dtype("int64"),
        )[order]
    if not np.isfinite(x).all() or not np.isfinite(y).all() or (count <= 0).any():
        raise ValueError("Nonfinite means, references or empty CM5 bags")
    gram = x @ x.T
    calibration = lock["calibration"]

    def compare(fit, held):
        support = {role: len(set(family[fit][roles[fit] == role])) for role in ROLES}
        minimum_fit_support = calibration["minimum_fit_families_for_offset"]
        eligible = ROLES if min(support.values()) >= minimum_fit_support else ()
        scores, offsets, inner, added, _ = reference.compare_partition(
            x, gram, y, family, fold, roles, fit, held, eligible, calibration
        )
        reference.verify_perturbation(
            x,
            gram,
            y,
            family,
            fold,
            roles,
            fit,
            held,
            eligible,
            calibration,
            scores,
            offsets,
        )
        if np.any(added[roles[held] == ""]) or (not eligible and np.any(added)):
            raise ValueError("An unknown or unsupported role received an adjustment")
        return (
            scores,
            added,
            {
                "fit_slides": len(fit),
                "held_slides": len(held),
                "fit_families_by_role": support,
                "offsets_by_role": offsets,
                "inner_folds": inner,
                "outside_fit_target_perturbation_exact": True,
            },
        )

    oof = np.full((len(slides), 3), np.nan)
    additions = np.full(len(slides), np.nan)
    grouped = {}
    for f in sorted(set(fold)):
        held = np.flatnonzero(fold == f)
        candidates = np.flatnonzero(fold != f)
        fit = reference.purged_indices(family, candidates, held)
        oof[held], additions[held], grouped[str(f)] = compare(fit, held)
        grouped[str(f)]["fit_family_purge_rows"] = len(candidates) - len(fit)
    raw_delta = float(np.max(np.abs(oof[:, 0] - sealed_raw)))
    global_delta = float(np.max(np.abs(oof[:, 1] - sealed_global)))
    if max(raw_delta, global_delta) > reference.TOL or not np.isfinite(oof).all():
        raise ValueError("E14 raw or E102 global calibration parity failed")

    within_role = {}
    for role in ROLES:
        in_role = roles == role
        within_role[role] = summarize(y[in_role], family[in_role], oof[in_role], lock)
        within_role[role]["mean_applied_offset"] = float(additions[in_role].mean())
    transfer = {}
    for group, support in freeze["group_support"].items():
        if not support["eligible_for_unseen_fit"]:
            continue
        held = np.flatnonzero(domain == group)
        fit = reference.purged_indices(
            family, np.flatnonzero((domain != "") & (domain != group)), held
        )
        held_role = roles[held[0]]
        if (
            len(held) != support["held_slides"]
            or len(fit) != support["fit_slides"]
            or np.any(domain[fit] == group)
            or np.any(domain[fit] == "")
        ):
            raise ValueError("Original E143 institution holdout membership changed")
        scores, added, audit = compare(fit, held)
        summary = summarize(y[held], family[held], scores, lock)
        if np.any(added != added[0]) or summary["paired"][1]["delta_auroc"] not in (
            0.0,
            None,
        ):
            raise ValueError("A constant role shift changed held-site ranking")
        transfer[group] = {
            "held_sending_role": held_role,
            "applied_role_offset": float(added[0]),
            "audit": audit,
            "results": summary,
        }
    if (
        len(transfer) != 9
        or sum(r["results"]["slides"] for r in transfer.values()) != 578
    ):
        raise ValueError("Original E143 transfer set changed")

    return {
        "experiment": "E289",
        "source_semantics": "Sending pathology institution role; assay laboratory unverified",
        "source_crosswalk_sha256": reference.CROSSWALK_SHA,
        "e143_protocol_sha256": reference.LOCK_SHA,
        "e143_metadata_freeze_sha256": FREEZE_SHA,
        "worker_sha256": reference.file_digest(Path(__file__)),
        "role_coverage": {role or "Unknown": n for role, n in coverage.items()},
        "training_grouped_oof": summarize(y, family, oof, lock),
        "role_versus_raw_training_grouped_oof": pair_against_raw(y, family, oof, lock),
        "within_role_grouped_oof": within_role,
        "original_grouped_fold_audits": grouped,
        "unseen_sending_institution_transfer": transfer,
        "raw_grouped_oof_parity_e14_max_abs": raw_delta,
        "global_grouped_oof_parity_e102_max_abs": global_delta,
        "paired_family_bootstraps": lock["bootstrap_replicates"],
    }


def main():
    os.umask(0o077)
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("lock", "pool", "crosswalk", "e102", "e14", "freeze", "output"):
        parser.add_argument(f"--{name}", type=Path, required=True)
    args = parser.parse_args()
    lock = reference.read_json(args.lock, reference.LOCK_SHA)
    meta = reference.metadata(args, lock)
    _, _, slides, _, family, fold, domain, states = meta
    freeze = reference.read_json(args.freeze, FREEZE_SHA)
    if reference.metadata_freeze(lock, slides, family, fold, domain, states) != freeze:
        raise ValueError("E143 metadata or held-domain roster changed")
    with threadpool_limits(limits=2, user_api="blas"):
        result = execute(args, lock, meta, freeze)
    reference.save_json(args.output, result)


if __name__ == "__main__":
    main()
