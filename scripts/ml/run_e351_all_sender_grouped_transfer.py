"""Fit the fixed L2 CM5 ridge and calibrations with full sending-site exclusion."""

from __future__ import annotations

import argparse
import csv
import hashlib
import json
import os
from pathlib import Path
from zipfile import ZipFile

import numpy as np
from sklearn.metrics import roc_auc_score
from threadpoolctl import threadpool_limits

from scripts.ml import run_e143_sending_institution_calibration as reference
from scripts.ml.run_e289_sending_role_calibration import ROLES


LOCK_SHA = "610ab5aa27831b6c33a2c53c6f32949c52005e585a7560b7d524bbc1bebc7059"
ARMS = (
    "original_family_oof",
    "site_grouped_raw",
    "site_grouped_global",
    "site_grouped_role",
)
RAW, GLOBAL, ROLE = ARMS[1:]
N_FOLDS = 5


def partition(rows, domain, family):
    sites, sizes = np.unique(domain[rows], return_counts=True)
    if "" in sites or len(sites) < N_FOLDS:
        raise ValueError("Site-grouped fit requires at least five confirmed domains")
    loads = np.zeros(N_FOLDS, dtype=int)
    assignment = {}
    for site, size in sorted(
        zip(sites, sizes, strict=True), key=lambda x: (-x[1], x[0])
    ):
        bucket = int(loads.argmin())
        assignment[site] = bucket
        loads[bucket] += size
    folds = np.full(len(domain), -1, dtype=int)
    folds[rows] = [assignment[site] for site in domain[rows]]
    splits = []
    for bucket in range(N_FOLDS):
        held = rows[folds[rows] == bucket]
        candidates = rows[folds[rows] != bucket]
        fit = reference.purged_indices(family, candidates, held)
        if (
            not len(fit)
            or not len(held)
            or np.intersect1d(domain[fit], domain[held]).size
            or np.intersect1d(family[fit], family[held]).size
        ):
            raise ValueError(
                "Empty split or a held site or accession family entered fitting"
            )
        splits.append((fit, held, len(candidates) - len(fit)))
    np.testing.assert_array_equal(np.sort(np.concatenate([v[1] for v in splits])), rows)
    return folds, splits


def site_family_components(domain, family, rows):
    sites = sorted(set(domain[rows]))
    parents = {site: site for site in sites}
    first_site = {}

    def root(site):
        while site != parents[site]:
            parents[site] = parents[parents[site]]
            site = parents[site]
        return site

    for i in rows:
        site = domain[i]
        earlier = first_site.setdefault(family[i], site)
        a, b = sorted((root(earlier), root(site)))
        parents[b] = a
    components = np.full(len(domain), -1, dtype=int)
    connected = {site: root(site) for site in sites}
    labels = sorted(set(connected.values()))
    mapping = {site: labels.index(value) for site, value in connected.items()}
    components[rows] = [mapping[site] for site in domain[rows]]
    for key in (family, domain):
        grouped = {}
        for i in rows:
            if grouped.setdefault(key[i], components[i]) != components[i]:
                raise ValueError("A site or accession family spans bootstrap clusters")
    return components, len(labels)


def freeze_metadata(meta, args, old_lock, lock):
    _, _, slides, _, family, original_fold, domain, states = meta
    confirmed = np.flatnonzero(domain != "")
    with args.crosswalk.open(newline="") as stream:
        by_slide = {row["slide_id"]: row["site_role"] for row in csv.DictReader(stream)}
    roles = np.asarray([by_slide[s] for s in slides])
    expected = lock["inputs"]
    if (
        len(confirmed) != expected["confirmed_rows"]
        or len(slides) - len(confirmed) != expected["unknown_rows"]
        or len(set(domain[confirmed])) != expected["confirmed_sites"]
        or not np.array_equal(roles == "", domain == "")
        or set(roles[confirmed]) != set(ROLES)
        or any(len(set(roles[domain == site])) != 1 for site in set(domain[confirmed]))
    ):
        raise ValueError("Frozen sending-site and role coverage changed")
    _, outer = partition(confirmed, domain, family)
    schedule = []
    for fit, held, purge in outer:
        inner_fold, inner = partition(fit, domain, family)
        schedule.append((fit, held, purge, inner_fold, inner))
    components, n_components = site_family_components(domain, family, confirmed)
    outer_assessments = [
        {
            "fit": fit.tolist(),
            "held": held.tolist(),
            "purged": purge,
            "nested": [
                {"fit": x.tolist(), "held": y.tolist(), "purged": count}
                for x, y, count in inner
            ],
        }
        for fit, held, purge, _, inner in schedule
    ]
    sealed = json.dumps(
        outer_assessments, separators=(",", ":"), sort_keys=True
    ).encode()
    large_sites = reference.metadata_freeze(
        old_lock, slides, family, original_fold, domain, states
    )["group_support"]
    return schedule, roles, confirmed, components, n_components, large_sites, sealed


def summarize(y, predictions, domain, family, components, n_components, rows):
    actual = y[rows]
    pred = predictions[rows]
    labels = actual >= 0
    component = components[rows]
    counts = np.bincount(component, minlength=n_components)
    abs_errors = np.abs(pred - actual[:, None])
    site_counts = np.zeros(n_components, dtype=np.int64)
    site_value = np.zeros((n_components, len(ARMS)))
    mixed_sites = 0
    rows_mixed_sites = 0
    for site in np.unique(domain[rows]):
        mask = domain[rows] == site
        sign = labels[mask]
        pairs = int(sign.sum() * (~sign).sum())
        if pairs:
            cluster = component[mask][0]
            site_auc = np.asarray([roc_auc_score(sign, p[mask]) for p in pred.T])
            site_value[cluster] += pairs * site_auc
            site_counts[cluster] += pairs
            mixed_sites += 1
            rows_mixed_sites += len(sign)
    pairs = int(site_counts.sum())
    paired_errors = np.column_stack(
        [
            np.bincount(component, weights=err, minlength=n_components)
            for err in abs_errors.T
        ]
    )
    rank = site_value.sum(axis=0) / pairs if pairs else [None] * len(ARMS)
    return {
        "slides": len(rows),
        "sign_ge_zero": int(labels.sum()),
        "normalized_families": len(set(family[rows])),
        "confirmed_sites": len(set(domain[rows])),
        "sites_with_both_signs": mixed_sites,
        "rows_at_sites_with_both_signs": rows_mixed_sites,
        "within_site_positive_negative_pairs": pairs,
        "metrics": {
            arm: {
                "within_site_pair_weighted_auroc": rank[i],
                "index_mae": float(abs_errors[:, i].mean()),
                "signed_bias_prediction_minus_reference": float(
                    (pred[:, i] - actual).mean()
                ),
                "wrong_sign_at_zero": int(
                    np.count_nonzero((pred[:, i] >= 0) != labels)
                ),
            }
            for i, arm in enumerate(ARMS)
        },
    }, (counts, site_counts, paired_errors, site_value)


def paired_results(total, cluster_data, lock):
    count, pairs, error, correct = cluster_data
    n_clusters = int(np.count_nonzero(count))
    n_ranking_clusters = int(np.count_nonzero(pairs))
    draws = lock["bootstrap_replicates"]
    rng = np.random.default_rng(lock["bootstrap_seed"])
    weights = rng.multinomial(
        n_clusters, np.full(n_clusters, 1 / n_clusters), size=draws
    )
    row_denominator = weights @ count
    ranking_denominator = weights @ pairs
    audit = {
        "site_family_components": n_clusters,
        "mixed_sign_site_components": n_ranking_clusters,
        "maximum_component_share_of_rows": float(count.max() / count.sum()),
        "maximum_component_share_of_within_site_pairs": float(
            pairs.max() / pairs.sum()
        ),
        "requested_paired_resamples": draws,
        "zero_pair_denominator_resamples": int(
            np.count_nonzero(ranking_denominator == 0)
        ),
    }
    results = {}
    for candidate, baseline in ((GLOBAL, RAW), (ROLE, RAW), (ROLE, GLOBAL)):
        a, b = total["metrics"][candidate], total["metrics"][baseline]
        i, j = ARMS.index(candidate), ARMS.index(baseline)
        compare = {
            "baseline": baseline,
            "delta_index_mae": a["index_mae"] - b["index_mae"],
            "delta_within_site_pair_weighted_auroc": (
                a["within_site_pair_weighted_auroc"]
                - b["within_site_pair_weighted_auroc"]
            ),
        }
        if n_clusters >= 30:
            sampled = (weights @ (error[:, i] - error[:, j])) / row_denominator
            compare["delta_index_mae_ci95"] = np.quantile(
                sampled, (0.025, 0.975)
            ).tolist()
        if n_ranking_clusters >= 20:
            has_pairs = ranking_denominator > 0
            sampled = (
                weights[has_pairs] @ (correct[:, i] - correct[:, j])
            ) / ranking_denominator[has_pairs]
            compare["delta_within_site_pair_weighted_auroc_ci95"] = np.quantile(
                sampled, (0.025, 0.975)
            ).tolist()
        results[f"{candidate}_vs_{baseline}"] = compare
    return results, audit


def load_inputs(args, meta, old_lock):
    pool, earlier, slides, order, _, fold, _, _ = meta
    with np.load(earlier, allow_pickle=False) as archive:
        y = archive["labels"]
    with np.load(
        reference.checked(args.e14, old_lock["inputs"]["e14_training_oof_sha256"]),
        allow_pickle=False,
    ) as archive:
        np.testing.assert_array_equal(archive["slides"], slides)
        np.testing.assert_array_equal(archive["folds"], fold)
        original = archive["pred_100"][0]
    with ZipFile(pool) as archive, np.load(pool, allow_pickle=False) as policy_manifest:
        policies = policy_manifest["policy_ids"].tolist()
        if len(policies) != reference.POLICY_COUNT or policies.count("cm5") != 1:
            raise ValueError("Pinned CM5 policy position changed")
        i = policies.index("cm5")
        x = reference.training_span(
            archive,
            "features",
            (reference.POLICY_COUNT, reference.DEVELOPMENT, reference.WIDTH),
            i,
            np.dtype("float32"),
        )[order].astype(float)
        counts = reference.training_span(
            archive,
            "counts",
            (reference.POLICY_COUNT, reference.DEVELOPMENT),
            i,
            np.dtype("int64"),
        )[order]
    if not np.isfinite(x).all() or not np.isfinite(y).all() or (counts <= 0).any():
        raise ValueError("Nonfinite means or targets or an empty original CM5 bag")
    return x, y, original


def evaluate(args, meta, old_lock, lock, routing):
    _, _, _, _, family, _, domain, _ = meta
    schedule, roles, confirmed, components, n_components, large_sites, sealed = routing
    x, y, original = load_inputs(args, meta, old_lock)
    gram = x @ x.T
    predictions = np.full((len(y), len(ARMS)), np.nan)
    predictions[:, 0] = original
    calibration = old_lock["calibration"]
    fold_audits = []
    for i, (fit, held, purge, inner_fold, inner) in enumerate(schedule, 1):
        fit_support = {
            role: len(set(family[fit][roles[fit] == role])) for role in ROLES
        }
        minimum_fit_support = calibration["minimum_fit_families_for_offset"]
        eligible = ROLES if min(fit_support.values()) >= minimum_fit_support else ()
        verified_inner = reference.make_inner(family, inner_fold, fit)
        for (train, test), (planned_train, planned_test, _) in zip(
            verified_inner, inner, strict=True
        ):
            np.testing.assert_array_equal(train, planned_train)
            np.testing.assert_array_equal(test, planned_test)
        values, offsets, _, additions, global_fit = reference.compare_partition(
            x, gram, y, family, inner_fold, roles, fit, held, eligible, calibration
        )
        reference.verify_perturbation(
            x,
            gram,
            y,
            family,
            inner_fold,
            roles,
            fit,
            held,
            eligible,
            calibration,
            values,
            offsets,
        )
        gap = reference.independent_raw_check(x, y, fit, held, values[:, 0])
        if (
            gap > reference.TOL
            or global_fit[-1] <= 0
            or np.any(additions != reference.offset_values(offsets, roles[held]))
        ):
            raise ValueError(
                "Raw primal parity, positive slope or fixed role offset failed"
            )
        predictions[held, 1:] = values
        fold_audits.append(
            {
                "fold": i,
                "fit_slides": len(fit),
                "fit_sites": len(set(domain[fit])),
                "held_slides": len(held),
                "held_sites": len(set(domain[held])),
                "fitting_rows_purged_for_held_family": purge,
                "inner_fitting_rows_purged_for_held_family": [v[2] for v in inner],
                "fit_confirmed_families_by_role": fit_support,
                "role_offsets": {role: offsets.get(role, 0.0) for role in ROLES},
                "global_calibration_slope_per_standard_deviation": global_fit[-1],
                "raw_independent_primal_max_abs": gap,
                "outside_fit_target_perturbation_exact": True,
            }
        )
    if (
        np.isfinite(predictions[domain == "", 1:]).any()
        or not np.isfinite(predictions[confirmed]).all()
    ):
        raise ValueError("Source inclusion or prediction coverage failed")
    total, clusters = summarize(
        y, predictions, domain, family, components, n_components, confirmed
    )
    paired, interval_audit = paired_results(total, clusters, lock)
    if any(v["delta_within_site_pair_weighted_auroc"] != 0 for v in paired.values()):
        raise ValueError(
            "Positive affine calibration or constant role shift changed ranking"
        )
    large = np.isin(domain, list(large_sites))
    subgroups = {
        key: summarize(y, predictions, domain, family, components, n_components, rows)[
            0
        ]
        for key, rows in (
            ("E143_preeligible_larger_sites", confirmed[large[confirmed]]),
            ("remaining_smaller_sites", confirmed[~large[confirmed]]),
            ("in_house", confirmed[roles[confirmed] == "In-house"]),
            ("external", confirmed[roles[confirmed] == "External"]),
        )
    }
    return {
        "experiment": "E351",
        "protocol_sha256": LOCK_SHA,
        "worker_sha256": reference.file_digest(Path(__file__)),
        "ordered_site_and_family_fit_routing_sha256": hashlib.sha256(
            sealed
        ).hexdigest(),
        "source_crosswalk_sha256": reference.CROSSWALK_SHA,
        "scope": "original training only, confirmed sending pathology source",
        "unknown_source_slides_excluded": lock["inputs"]["unknown_rows"],
        "archived_validation_and_held_test_feature_and_outcome_arrays_unopened": True,
        "overall": total,
        "paired": paired,
        "bootstrap_audit": interval_audit,
        "subgroups": subgroups,
        "fold_audits": fold_audits,
    }


def main():
    os.umask(0o077)
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("stage", choices=("freeze", "run"))
    for name in ("lock", "e143-lock", "pool", "crosswalk", "e102", "e14", "freeze"):
        parser.add_argument(f"--{name}", type=Path, required=True)
    parser.add_argument("--output", type=Path)
    args = parser.parse_args()
    lock = reference.read_json(args.lock, LOCK_SHA)
    old_lock = reference.read_json(args.e143_lock, lock["inputs"]["e143_lock"])
    meta = reference.metadata(args, old_lock)
    routing = freeze_metadata(meta, args, old_lock, lock)
    if args.stage == "freeze":
        with args.freeze.open("xb") as writer:
            writer.write(routing[-1])
        print(hashlib.sha256(routing[-1]).hexdigest())
        return
    if (
        args.freeze.is_symlink()
        or args.freeze.read_bytes() != routing[-1]
        or args.output is None
    ):
        raise ValueError("Provide the original metadata-only freeze and output path")
    with threadpool_limits(limits=2, user_api="blas"):
        result = evaluate(args, meta, old_lock, lock, routing)
    reference.save_json(args.output, result)


if __name__ == "__main__":
    main()
