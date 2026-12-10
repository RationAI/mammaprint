"""Compare Midnight-12k encoders with the frozen E563 L1 CM5 Residual90 ridge.

Every arm uses identical Residual90 tile coordinates, mean pooling, fit-only
centered-feature-energy normalization and ridge alpha 1. Midnight means are
computed from the published development splits. The H-optimus-1 baseline reads
the pinned E563 pool.
"""

from __future__ import annotations

import argparse
import csv
import hashlib
import json
import os
import re
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from tempfile import TemporaryDirectory
from time import perf_counter

import numpy as np
import pyarrow as pa
import pyarrow.parquet as pq
from threadpoolctl import threadpool_limits

from preprocessing.slide_statistics import (
    _matrix,
    _staged_file,
    digest,
    file_digest,
    load_membership,
    write_json,
)
from scripts.ml.fit_magnification_mask_screen import (
    auc_draws,
    stratified_record_draws,
)
from scripts.ml.fit_optimus_l1_benchmark import cross_validation, dual_predictions
from scripts.ml.fit_tiling_values_mask_pools import point_estimates
from scripts.ml.magnification_mask_policies import load_reference_roster
from scripts.ml.pool_magnification_masks import Archive, coordinates
from scripts.ml.record_families import canonical_family
from scripts.ml.run_l1_mask_pool_ridge import check_file
from scripts.ml.run_l2_cm5_soft_sign import purged_indices


EXPERIMENT = "E551"
BASELINE = "h_optimus_1"
ARMS = ("midnight_12k", "midnight_12k_spectra")
COHORTS = (
    "grouped_oof_1428",
    "validation_304",
    "mrxs_fit_tiff_230",
    "accession_2025_581",
)
ALPHA = (1.0,)
DRAWS = 2000
SEED = 20261206
STRIDE = 224
BLOCK_ROWS = 512
POOL_WORKERS = 4
SPLIT_COUNTS = {"train": 1428, "val": 304}
H1_WIDTH = 1536
MIN_AUROC_GAIN = 0.005
STRONG = 0.30
ROSTER_SHA256 = "04c81a814fb184efc20cfd995f8b88739e7d4bd14c09e9fb0f17e7bc14258a54"
POOL_KEYS = {
    "slide_ids",
    "splits",
    "records",
    "folds",
    "counts",
    "virchow2",
    "h_optimus_0",
    "h_optimus_1",
}
E563_POOL_NAME = "pooled-h1_residual90.private.npz"
RESIDUAL_COLUMN = "residual_overlap"
RESIDUAL_CUTOFF = 0.90
ARCHIVE_URI = re.compile(
    r"mlflow-artifacts:/3/[a-f0-9]{32}/artifacts/(?:[a-zA-Z0-9_-]+/)*([a-zA-Z0-9_-]+)"
)
# Recorded E531, E526 and E492 transport partition locks.
FORMAT_SHA = "baa15ae845c9d20b6891d317655100330a974c605a447522e71fee57ac52aea3"
FIT_SHA = "3ee8b39c0ce7e8b9aeec4a48ffb6b1a99d5ed8649f2d3190aaac5d06c0c39fe0"
HELD_SHA = "dee71dd73fa942d76f3c9fa0485e5db401b80ee6d1a6a5109161a8a64b7e20a9"
YEAR_SHA = "0cfdc29f01ff8da97725503b850e146d2b71bd8488d8e48b1b01ff5f08b67949"
YEAR_COUNTS = {2023: 266, 2024: 485, 2025: 581, 2026: 96}
LOCKED_ROWS = {
    "mrxs_fit": 1198,
    "tiff_held": 230,
    "accession_fit": 751,
    "accession_held": 581,
}
REPLAY_COHORTS = COHORTS[:2]
REPLAY_TOLERANCE = 1e-10


# ------------------------------------------------------------------ small helpers


def array_digest(array) -> str:
    return hashlib.sha256(np.ascontiguousarray(array).tobytes()).hexdigest()


def years_from_families(families) -> np.ndarray:
    """Accession year is the numeric prefix of the canonical family, as in E492."""
    return np.asarray([int(f.partition("/")[0]) for f in families], dtype="<i8")


def training_formats(mapping_path: Path, ids) -> np.ndarray:
    known = set(ids)
    observed = {}
    with Path(mapping_path).open(newline="", encoding="utf-8-sig") as stream:
        for row in csv.DictReader(stream):
            if row["split"] != "train":
                continue
            path = Path(row["path"])
            if path.stem not in known:
                continue
            if path.stem in observed:
                raise ValueError("Duplicate training format record")
            observed[path.stem] = path.suffix.casefold()[1:]
    if set(observed) != known:
        raise ValueError("Missing training format record")
    return np.asarray([observed[i] for i in ids], dtype="<U4")


def cohort_partitions(families, formats, years, *, production=True):
    """Return (fit, held) row positions for the two transport cohorts.

    Rows are positions in the sorted training order. Fit rows exclude every family
    that appears in the assessed rows.
    """
    held_tiff = np.flatnonzero(formats == "tiff")
    mrxs = np.flatnonzero(formats == "mrxs")
    fit_mrxs = mrxs[~np.isin(families[mrxs], families[held_tiff])]
    held_2025 = np.flatnonzero(years == 2025)
    earlier = np.flatnonzero(np.isin(years, (2023, 2024)))
    fit_early = earlier[~np.isin(families[earlier], families[held_2025])]
    for fit, held in ((fit_mrxs, held_tiff), (fit_early, held_2025)):
        if (
            not len(fit)
            or not len(held)
            or np.intersect1d(families[fit], families[held]).size
        ):
            raise ValueError("Empty or overlapping transport partitions")
    partitions = {
        "mrxs_fit_tiff_230": (fit_mrxs, held_tiff),
        "accession_2025_581": (fit_early, held_2025),
    }
    if production:
        counts = dict(zip(*np.unique(years, return_counts=True), strict=True))
        locked = {
            "format": array_digest(formats) == FORMAT_SHA,
            "fit": array_digest(fit_mrxs.astype("<i8")) == FIT_SHA,
            "held": array_digest(held_tiff.astype("<i8")) == HELD_SHA,
            "year": array_digest(years) == YEAR_SHA,
            "year_counts": {int(k): int(v) for k, v in counts.items()} == YEAR_COUNTS,
            "rows": (len(fit_mrxs), len(held_tiff), len(fit_early), len(held_2025))
            == tuple(LOCKED_ROWS.values()),
        }
        if not all(locked.values()):
            raise ValueError(f"Locked transport partitions changed: {locked}")
    return partitions


def fold_partitions(families, folds, target):
    """Original five folds with accession-family purge; no family spans a fit and its assessment."""
    rows = np.arange(len(target))
    plan = cross_validation(rows, folds, families, target)
    seen = np.sort(np.concatenate([held for _, _, held in plan]))
    if not np.array_equal(seen, rows):
        raise ValueError("Assessment folds must partition the roster")
    return plan


# ------------------------------------------------------------------ scoring


def ridge_scores(gram, target, fit, held):
    """Normalized alpha-1 dual ridge, the E503 recipe."""
    scores, *_ = dual_predictions(gram, target, fit, held, ALPHA)
    return scores[:, 0]


def grouped_oof(gram, target, families, folds):
    scores = np.full(len(target), np.nan)
    for _, fit, held in fold_partitions(families, folds, target):
        scores[held] = ridge_scores(gram, target, fit, held)
    if not np.isfinite(scores).all():
        raise ValueError("OOF scoring omitted training rows")
    return scores


def score_cohorts(gram, target_all, families_all, folds_all, train, val, partitions):
    """Score all four cohorts for one encoder from its all-slide Gram matrix.

    `gram` and the *_all arrays cover every development slide in sorted order. `train`
    and `val` index them; partitions are positions inside the training rows.
    """
    ty, tf, tfo = target_all[train], families_all[train], folds_all[train]
    tgram = gram[np.ix_(train, train)]
    out = {"grouped_oof_1428": grouped_oof(tgram, ty, tf, tfo)}
    final_fit = purged_indices(families_all, train, val)
    out["validation_304"] = ridge_scores(gram, target_all, final_fit, val)
    for name, (fit, held) in partitions.items():
        out[name] = ridge_scores(tgram, ty, fit, held)
    return out


# ------------------------------------------------------------------ paired statistics


def paired_contrast(target, candidate, baseline, draws):
    """Paired family-bootstrap differences with directional miss counts at the zero cutoff."""
    labels = target >= 0
    n = len(target)
    c_err, b_err = np.abs(candidate - target), np.abs(baseline - target)
    d_auc = auc_draws(labels, candidate, draws) - auc_draws(labels, baseline, draws)
    d_mae = np.array([c_err[d].mean() - b_err[d].mean() for d in draws])
    c, b = point_estimates(target, candidate), point_estimates(target, baseline)
    high = target <= -STRONG
    low = target >= STRONG
    c_miss_h, b_miss_h = high & (candidate >= 0), high & (baseline >= 0)
    c_miss_l, b_miss_l = low & (candidate < 0), low & (baseline < 0)
    return {
        "slides": n,
        "candidate_auroc": c["auroc"],
        "baseline_auroc": b["auroc"],
        "delta_auroc": c["auroc"] - b["auroc"],
        "delta_auroc_ci": [float(q) for q in np.quantile(d_auc, (0.025, 0.975))],
        "candidate_index_mae": c["index_mae"],
        "baseline_index_mae": b["index_mae"],
        "delta_index_mae": c["index_mae"] - b["index_mae"],
        "delta_index_mae_ci": [float(q) for q in np.quantile(d_mae, (0.025, 0.975))],
        "strong_high_risk_eligible": int(high.sum()),
        "strong_high_risk_misses_baseline": int(b_miss_h.sum()),
        "strong_high_risk_misses_candidate": int(c_miss_h.sum()),
        "strong_high_risk_introduced": int((c_miss_h & ~b_miss_h).sum()),
        "strong_high_risk_corrected": int((b_miss_h & ~c_miss_h).sum()),
        "strong_low_risk_eligible": int(low.sum()),
        "strong_low_risk_misses_baseline": int(b_miss_l.sum()),
        "strong_low_risk_misses_candidate": int(c_miss_l.sum()),
        "wrong_signs_baseline": b["wrong_signs"],
        "wrong_signs_candidate": c["wrong_signs"],
    }


def advancement(contrast):
    """Register rule: dAUROC >= +0.005 with paired lower bound > 0, MAE paired upper <= 0."""
    gates = {
        "auroc_gain_and_positive_paired_lower": contrast["delta_auroc"]
        >= MIN_AUROC_GAIN
        and contrast["delta_auroc_ci"][0] > 0,
        "nonworse_mae_paired_upper": contrast["delta_index_mae_ci"][1] <= 0,
    }
    return {
        "gates": gates,
        "passes": all(gates.values()),
        "strong_high_risk_net_increase_flag": contrast[
            "strong_high_risk_misses_candidate"
        ]
        > contrast["strong_high_risk_misses_baseline"],
    }


def report_cohort(cohort, target, families, scores, *, primary_arms):
    """scores: arm -> score vector over the cohort rows; BASELINE must be present."""
    draws = stratified_record_draws(target >= 0, families, DRAWS, SEED)
    digest_ = hashlib.sha256()
    for draw in draws:
        digest_.update(np.asarray((len(draw),), dtype="<i8").tobytes())
        digest_.update(draw.astype("<i8").tobytes())
    result = {
        "cohort": cohort,
        "slides": len(target),
        "families": len(set(families)),
        "bootstrap_draw_sha256": digest_.hexdigest(),
        "arm_metrics": {arm: point_estimates(target, s) for arm, s in scores.items()},
        "contrasts": {},
    }
    for arm, score in scores.items():
        if arm == BASELINE:
            continue
        row = paired_contrast(target, score, scores[BASELINE], draws)
        row["exploratory"] = arm not in primary_arms
        if cohort == "grouped_oof_1428" and not row["exploratory"]:
            row["advancement"] = advancement(row)
        result["contrasts"][f"{arm}_vs_{BASELINE}"] = row
    return result


def verify_replay(cohort, target, score, expected):
    points = point_estimates(target, score)
    delta = max(
        abs(points[metric] - expected[metric]) for metric in ("auroc", "index_mae")
    )
    if delta > REPLAY_TOLERANCE:
        raise ValueError(f"The H1 replay failed the E563 {cohort} witness: {delta}")
    return {"expected": expected, "max_abs_difference": delta}


# ------------------------------------------------------------------ pooled inputs


def load_h1_pool(pool_spec, roster, roster_sha):
    """Read the historical E90 pool used by the E553 parent-mask stacker."""
    path = check_file(pool_spec["pool"])
    receipt = json.loads(check_file(pool_spec["manifest"]).read_bytes())
    if (
        receipt["pooled_sha256"] != pool_spec["pool"]["sha256"]
        or receipt["roster_sha256"] != roster_sha
        or receipt["group"] != "cm5"
        or receipt["coordinate_match"] != "exact_set"
        or receipt["split_counts"] != SPLIT_COUNTS
        or receipt["dimensions"].get("h_optimus_1") != H1_WIDTH
    ):
        raise ValueError("The E90 pool receipt does not bind the exact CM5 inputs")
    with np.load(path, allow_pickle=False) as arrays:
        if set(arrays.files) != POOL_KEYS:
            raise ValueError("Unexpected E90 pool arrays")
        ids, splits = arrays["slide_ids"], arrays["splits"]
        records, folds = arrays["records"], arrays["folds"]
        counts, features = arrays["counts"], arrays["h_optimus_1"]
    if (
        ids.ndim != 1
        or len(ids) != len(roster)
        or set(ids) != set(roster)
        or features.shape != (len(ids), H1_WIDTH)
        or features.dtype != np.float32
        or not np.isfinite(features).all()
        or (counts <= 0).any()
    ):
        raise ValueError("The E90 pool does not cover the exact roster")
    for slide, split, record, fold in zip(ids, splits, records, folds, strict=True):
        row = roster[slide]
        if (split, record, fold) != (row["split"], row["record_num"], row["fold"]):
            raise ValueError("E90 pool split, accession or fold differs from roster")
    return {
        "order": [str(s) for s in ids],
        "features": features,
        "counts": counts,
        "coordinate_set_sha256": receipt["coordinate_set_sha256"],
    }


def load_e563_pool(pool_spec, ids, mapping_sha, roster_sha):
    """Read the exact H1 Residual90 features bound by the E563 manifest."""
    manifest = json.loads(check_file(pool_spec["manifest"]).read_bytes())
    if (
        manifest["experiment"] != "E563"
        or manifest["roster_sha256"] != roster_sha
        or manifest["mapping_sha256"] != mapping_sha
    ):
        raise ValueError("The E563 manifest does not bind this roster and mapping")
    path = check_file(
        {"path": pool_spec["path"], "sha256": manifest["artifacts"][E563_POOL_NAME]}
    )
    with np.load(path, allow_pickle=False) as arrays:
        if set(arrays.files) != {"slide_ids", "counts", "features"}:
            raise ValueError("Unexpected E563 pool arrays")
        observed, counts, features = (
            arrays["slide_ids"],
            arrays["counts"],
            arrays["features"],
        )
    if (
        not np.array_equal(observed, ids)
        or counts.shape != ids.shape
        or counts.dtype.kind not in "iu"
        or ((counts <= 0) | (counts > 3000)).any()
        or features.shape != (len(ids), H1_WIDTH)
        or features.dtype != np.float32
        or not np.isfinite(features).all()
    ):
        raise ValueError("The E563 pool does not cover the exact roster")
    return features, counts


def check_embedding_schema(schema, width):
    """Column contract for a published Midnight tile bag."""
    if any(schema.names.count(name) != 1 for name in ("x", "y", "embedding")):
        raise ValueError("Missing or ambiguous x, y or embedding field")
    embedding = schema.field("embedding").type
    if (
        not (
            pa.types.is_list(embedding)
            or pa.types.is_large_list(embedding)
            or pa.types.is_fixed_size_list(embedding)
        )
        or embedding.value_type != pa.float32()
        or (pa.types.is_fixed_size_list(embedding) and embedding.list_size != width)
    ):
        raise ValueError(f"Expected float32 embeddings with width {width}")


def bag_mean(path, width):
    """Mean embedding and the native coordinates retained by strict Residual90."""
    total = np.zeros(width, dtype=np.float64)
    chunks, keep = [], []
    with pq.ParquetFile(path) as source:
        check_embedding_schema(source.schema_arrow, width)
        if (
            source.schema_arrow.names.count(RESIDUAL_COLUMN) != 1
            or source.schema_arrow.field(RESIDUAL_COLUMN).type != pa.float64()
        ):
            raise ValueError("Expected the saved float64 residual_overlap scores")
        for batch in source.iter_batches(
            batch_size=BLOCK_ROWS,
            columns=["x", "y", "embedding", RESIDUAL_COLUMN],
            use_threads=False,
        ):
            residual = batch[RESIDUAL_COLUMN]
            scores = residual.to_numpy(zero_copy_only=False)
            if (
                residual.null_count
                or not np.isfinite(scores).all()
                or ((scores < 0) | (scores > 1)).any()
            ):
                raise ValueError("Expected finite residual_overlap scores in [0, 1]")
            selected = scores > RESIDUAL_CUTOFF
            total += _matrix(batch["embedding"], width)[selected].sum(
                axis=0, dtype=np.float64
            )
            keep.append(selected)
            chunks.append(batch.select(["x", "y"]))
    if not chunks:
        raise ValueError("Empty embedding bag")
    xy = coordinates(pa.Table.from_batches(chunks), STRIDE, "midnight bag")[
        np.concatenate(keep)
    ]
    if not len(xy):
        raise ValueError("A Midnight bag has no Residual90 tiles")
    return xy, (total / len(xy)).astype(np.float32)


class CoordinateDigest:
    """Sorted clean coordinates in split roster order, as in the H1/PARSE audit."""

    def __init__(self):
        self._hash = hashlib.sha256()

    def update(self, xy):
        ordered = xy[np.lexsort((xy[:, 1], xy[:, 0]))]
        self._hash.update(np.asarray((len(xy),), dtype="<i8").tobytes())
        self._hash.update(ordered.astype("<i8", copy=False).tobytes())

    def hexdigest(self):
        return self._hash.hexdigest()


def valid_archive_uri(uri, scope):
    if not isinstance(uri, str):
        return False
    match = ARCHIVE_URI.fullmatch(uri)
    return (
        match is not None
        and "test" not in (part.lower() for part in uri.split("/"))
        and (match[1] == scope or match[1].endswith((f"_{scope}", f"-{scope}")))
    )


def published_splits(spec):
    uris = spec["uris"]
    return uris.keys() == SPLIT_COUNTS.keys() and all(
        valid_archive_uri(uri, scope) for scope, uri in uris.items()
    )


def open_archives(spec, roster):
    """Require the sealed roster in each of the two published archives."""
    if not published_splits(spec):
        raise ValueError("Unpublished or unexpected Midnight archive URI")
    archives, receipts = {}, {}
    for scope, uri in spec["uris"].items():
        listing = Archive.open(uri)
        expected = {s for s, row in roster.items() if row["split"] == scope}
        if listing.files.keys() != expected:
            raise ValueError(f"{scope} archive does not match the development roster")
        allowed = {name: listing.files[name] for name in sorted(expected)}
        inventory = {
            n: {"name": e["name"], "bytes": e["bytes"]} for n, e in allowed.items()
        }
        if any(
            type(e["bytes"]) is not int or e["bytes"] <= 0 for e in inventory.values()
        ):
            raise ValueError("Invalid archive member size")
        inventory_sha = digest(inventory)
        pinned = spec.get("inventory_sha256", {}).get(scope)
        if pinned is not None and pinned != inventory_sha:
            raise ValueError(f"{scope} inventory differs from its pinned digest")
        archives[scope] = Archive(listing.uri, listing.directory, allowed)
        receipts[scope] = {
            "uri": uri,
            "members": len(inventory),
            "listed_bytes": sum(e["bytes"] for e in inventory.values()),
            "inventory_sha256": inventory_sha,
        }
    return archives, receipts


def pool_arm(spec, order, roster, expected_counts, witnesses, scratch):
    """Mean-pool the exact H1 Residual90 coordinates for one Midnight encoder."""
    width = spec["width"]
    archives, receipts = open_archives(spec, roster)

    def one(slide):
        archive = archives[roster[slide]["split"]]
        info = archive.files[slide]
        with _staged_file(
            archive.uri, archive.directory, info["name"], info["bytes"], scratch
        ) as staged:
            return bag_mean(staged, width)

    means = np.empty((len(order), width), dtype=np.float32)
    counts = np.empty(len(order), dtype=np.int64)
    hashes = {split: CoordinateDigest() for split in SPLIT_COUNTS}
    with ThreadPoolExecutor(max_workers=POOL_WORKERS) as pool:
        for start in range(0, len(order), 4 * POOL_WORKERS):
            batch = order[start : start + 4 * POOL_WORKERS]
            for position, (slide, (xy, mean)) in enumerate(
                zip(batch, pool.map(one, batch), strict=True), start
            ):
                means[position], counts[position] = mean, len(xy)
                hashes[roster[slide]["split"]].update(xy)
                if (position + 1) % 100 == 0 or position + 1 == len(order):
                    print(f"Pooled {position + 1}/{len(order)} slides.", flush=True)
    if not np.isfinite(means).all():
        raise ValueError("Nonfinite pooled Midnight means")
    if not np.array_equal(counts, expected_counts):
        raise ValueError("Midnight clean tile counts differ from E563")
    digests = {split: h.hexdigest() for split, h in hashes.items()}
    if any(
        digests[split] != witnesses[split]["coordinate_sha256"]
        for split in SPLIT_COUNTS
    ):
        raise ValueError(
            "Midnight clean tile coordinates differ from the H1 Residual90 selection"
        )
    return means, receipts, digests


# ------------------------------------------------------------------ run


def run(config, output, scratch, threads):
    if output.exists() or not output.parent.is_dir() or not scratch.is_dir():
        raise ValueError(
            "Use a new output and an existing parent and scratch directory"
        )
    started = perf_counter()
    specs = config["arms"]
    if set(specs) != set(ARMS):
        raise ValueError("Expected exactly the Midnight-12k and SPECTRA arms")
    if not all(published_splits(spec) for spec in specs.values()):
        raise ValueError("Both Midnight encoders need published development splits")
    if len({uri for spec in specs.values() for uri in spec["uris"].values()}) != 4:
        raise ValueError("Expected four distinct Midnight development archives")
    roster = load_reference_roster(config)
    if roster is None or config["reference_roster"]["sha256"] != ROSTER_SHA256:
        raise ValueError("Supply the pinned development roster")
    mapping = load_membership(check_file(config["data_mapping"]), labels="dev")
    # Sorted slide order matches E563 and the historical transport partitions.
    ids = np.array(sorted(roster))
    splits = np.array([roster[s]["split"] for s in ids])
    records = np.array([roster[s]["record_num"] for s in ids])
    folds = np.array([roster[s]["fold"] for s in ids])
    families = np.array([canonical_family(r) for r in records])
    if any(
        mapping[s].split != sp
        or mapping[s].record_num != r
        or mapping[s].target is None
        for s, sp, r in zip(ids, splits, records, strict=True)
    ):
        raise ValueError("Development mapping differs from the frozen roster")
    target = np.array([mapping[s].target for s in ids], dtype=np.float64)
    train, val = (np.flatnonzero(splits == name) for name in SPLIT_COUNTS)
    if (len(train), len(val)) != tuple(SPLIT_COUNTS.values()) or not np.isfinite(
        target
    ).all():
        raise ValueError("Unexpected development coverage")
    train_formats = training_formats(Path(config["data_mapping"]["path"]), ids[train])
    train_years = years_from_families(families[train])
    partitions = cohort_partitions(families[train], train_formats, train_years)

    h1, clean_counts = load_e563_pool(
        config["e563_pool"], ids, config["data_mapping"]["sha256"], ROSTER_SHA256
    )
    witnesses = config["residual90"]
    if any(
        clean_counts[splits == split].sum() != witnesses[split]["tiles"]
        for split in SPLIT_COUNTS
    ):
        raise ValueError(
            "E563 tile totals differ from the H1 Residual90 coordinate witness"
        )
    h1 = h1.astype(np.float64)

    with threadpool_limits(limits=threads, user_api="blas"):
        cohorts = {
            BASELINE: score_cohorts(
                h1 @ h1.T, target, families, folds, train, val, partitions
            )
        }
        replay = {
            name: verify_replay(
                name,
                cohort_context(name, target, families, train, val, partitions)[0],
                cohorts[BASELINE][name],
                config["baseline"][name],
            )
            for name in REPLAY_COHORTS
        }
        print(
            "H1 baseline matched E563 grouped OOF and validation metrics.", flush=True
        )
        pooled, receipts, coordinate_digests = {}, {}, {}
        for arm in ARMS:
            means, receipts[arm], coordinate_digests[arm] = pool_arm(
                specs[arm],
                ids,
                roster,
                clean_counts,
                witnesses,
                scratch,
            )
            pooled[arm] = means.astype(np.float64)
            cohorts[arm] = score_cohorts(
                pooled[arm] @ pooled[arm].T,
                target,
                families,
                folds,
                train,
                val,
                partitions,
            )
    results = {}
    for name in COHORTS:
        y, fam = cohort_context(name, target, families, train, val, partitions)
        scores = {arm: cohorts[arm][name] for arm in (BASELINE, *ARMS)}
        for arm in ARMS:
            scores[f"exploratory_mean_of_h1_and_{arm}"] = (
                scores[BASELINE] + scores[arm]
            ) / 2
        results[name] = report_cohort(name, y, fam, scores, primary_arms=ARMS)
    aggregate = {
        "experiment": EXPERIMENT,
        "baseline": BASELINE,
        "baseline_experiment": "E563",
        "baseline_manifest_sha256": config["e563_pool"]["manifest"]["sha256"],
        "arms": list(ARMS),
        "recipe": "mean pooling, fit-only centered-feature-energy normalization, ridge alpha 1",
        "tile_policy": "native residual_overlap > 0.90 on frozen L1 CM5 tiles",
        "residual90_tiles_by_split": {
            split: witnesses[split]["tiles"] for split in SPLIT_COUNTS
        },
        "residual90_coordinate_sets_sha256": coordinate_digests,
        "paired_family_bootstrap_draws": DRAWS,
        "paired_family_bootstrap_seed": SEED,
        "archive_inputs": receipts,
        "test_inputs": [],
        "h1_replay": replay,
        "primary_cohort": "grouped_oof_1428",
        "cohorts": results,
        "elapsed_seconds": perf_counter() - started,
    }
    ids_train, ids_val = ids[train], ids[val]
    with TemporaryDirectory(prefix=".e551-", dir=output.parent) as temp:
        stage = Path(temp) / "result"
        stage.mkdir(mode=0o700)
        np.savez_compressed(
            stage / "pooled-midnight.private.npz",
            slide_ids=ids,
            **{arm: pooled[arm].astype(np.float32) for arm in ARMS},
        )
        np.savez_compressed(
            stage / "predictions.private.npz",
            train_ids=ids_train,
            val_ids=ids_val,
            **{
                f"{arm}__{name}": scores
                for arm, per in cohorts.items()
                for name, scores in per.items()
            },
        )
        write_json(stage / "aggregate.json", aggregate)
        write_json(
            stage / "manifest.json",
            {
                "experiment": EXPERIMENT,
                "artifacts": {p.name: file_digest(p) for p in sorted(stage.iterdir())},
            },
        )
        stage.rename(output)
    return aggregate


def cohort_context(name, target, families, train, val, partitions):
    """Target and family vectors for the rows each cohort scores."""
    if name == "grouped_oof_1428":
        return target[train], families[train]
    if name == "validation_304":
        return target[val], families[val]
    held = partitions[name][1]
    return target[train][held], families[train][held]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--scratch", type=Path, required=True)
    parser.add_argument("--threads", type=int, default=4, choices=range(1, 5))
    args = parser.parse_args()
    os.umask(0o077)
    aggregate = run(
        json.loads(args.config.read_bytes()), args.output, args.scratch, args.threads
    )
    print(json.dumps(aggregate, allow_nan=False, sort_keys=True), flush=True)


if __name__ == "__main__":
    main()
