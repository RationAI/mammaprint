"""Shared custody, E563 replay and bag streaming for the E575, E576 and E583 workers.

Every worker first verifies the E563 output root (manifest, reference head, stored
slide means and scores), refits E563 from the stored float32 slide means and
requires each stored grouped-OOF and validation score, the recorded metrics and the
bootstrap draw digests to replay to 1e-10. Only then are the H-optimus-1 L1 CM5
residual90 bags streamed. Each streamed bag must reproduce its stored E563 tile
count and float32 slide mean. The test split is never listed or read.
"""

from __future__ import annotations

import json
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np
import pyarrow.parquet as pq

from preprocessing.slide_statistics import (
    _matrix,
    _staged_file,
    file_digest,
    load_membership,
    write_json,
)
from scripts.ml.fit_magnification_mask_screen import stratified_record_draws
from scripts.ml.fit_optimus_l1_benchmark import cross_validation
from scripts.ml.magnification_mask_policies import load_reference_roster
from scripts.ml.record_families import canonical_family
from scripts.ml.run_e563_h1_residual90_ridge import (
    BLOCK_ROWS,
    COHORTS,
    DRAWS,
    POOL_WORKERS,
    ROSTER_SHA256,
    SEED,
    SPLIT_COUNTS,
    STRONG,
    TOL,
    WIDTHS,
    arm_metrics,
    check_embedding_schema,
    draw_digest,
    open_archives,
    paired_contrast,
    refuse_unpublished,
    score_cohorts,
)
from scripts.ml.run_l1_mask_pool_ridge import check_file
from scripts.ml.run_l2_cm5_soft_sign import purged_indices


ARM = "h1_residual90"
WIDTH = WIDTHS["h_optimus_1"]
MAPPING_SHA256 = "90cfde842a21ff21db9e1664295ce21fab1784c4afabb84f60337b07f8d7a286"
E563_FILES = {
    "head": "reference-head.npz",
    "pooled": f"pooled-{ARM}.private.npz",
    "predictions": "predictions.private.npz",
}
METRICS = (
    "auroc",
    "index_mae",
    "wrong_signs",
    "strong_high_risk_misses",
    "strong_low_risk_flags",
)
# Recomputed float32 slide means must match E563's stored means (as in E613).
MEAN_TOL = 1e-6
MIN_DELTA_AUROC = 0.005


@dataclass(frozen=True)
class Development:
    roster: dict
    ids: np.ndarray
    folds: np.ndarray
    families: np.ndarray
    target: np.ndarray
    train: np.ndarray
    val: np.ndarray


@dataclass(frozen=True)
class Partition:
    """One fitted head: fit rows, assessed rows and inner family-grouped folds."""

    name: str
    fit: np.ndarray
    assess: np.ndarray
    inner: tuple


def development(config):
    roster = load_reference_roster(config)
    if (
        roster is None
        or config["reference_roster"]["sha256"] != ROSTER_SHA256
        or config["data_mapping"]["sha256"] != MAPPING_SHA256
    ):
        raise ValueError("Supply the pinned development roster and mapping")
    mapping = load_membership(check_file(config["data_mapping"]), labels="dev")
    ids = np.array(sorted(roster))
    splits = np.array([roster[s]["split"] for s in ids])
    records = np.array([roster[s]["record_num"] for s in ids])
    if any(
        s not in mapping
        or mapping[s].split != sp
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
    folds = np.array([roster[s]["fold"] for s in ids])
    families = np.array([canonical_family(r) for r in records])
    return Development(roster, ids, folds, families, target, train, val)


def partitions(dev):
    """The five original outer folds and the family-purged validation fit."""
    d = dev
    result = []
    for fold, fit, held in cross_validation(d.train, d.folds, d.families, d.target):
        inner = cross_validation(fit, d.folds, d.families, d.target)
        result.append(Partition(f"fold_{fold}", fit, held, tuple(inner)))
    fit = purged_indices(d.families, d.train, d.val)
    inner = cross_validation(fit, d.folds, d.families, d.target)
    result.append(Partition("validation", fit, d.val, tuple(inner)))
    covered = np.sort(np.concatenate([p.assess for p in result[:-1]]))
    if len(result) != 6 or not np.array_equal(covered, d.train):
        raise ValueError("Expected five outer folds covering every training slide")
    return result


def cohort_scores(dev, parts, values):
    """Join per-partition scores (aligned with ``assess``) into the two cohorts."""
    full = np.full(len(dev.ids), np.nan)
    for part in parts:
        full[part.assess] = values[part.name]
    out = {COHORTS[0]: full[dev.train], COHORTS[1]: full[dev.val]}
    if not all(np.isfinite(v).all() for v in out.values()):
        raise ValueError("A cohort score is missing")
    return out


# ------------------------------------------------------------------ E563 custody


def check_paths(output, scratch):
    if output.exists() or not output.parent.is_dir() or not scratch.is_dir():
        raise ValueError(
            "Use a new output and an existing parent and scratch directory"
        )


def load_e563(spec):
    root = Path(spec["root"])
    if file_digest(root / "manifest.json") != spec["manifest_sha256"]:
        raise ValueError("The E563 manifest differs from the recorded aggregate")
    manifest = json.loads((root / "manifest.json").read_bytes())
    if (
        manifest.get("experiment") != "E563"
        or manifest.get("head_sha256") != spec["head_sha256"]
        or manifest.get("roster_sha256") != ROSTER_SHA256
    ):
        raise ValueError("The E563 manifest does not describe the frozen baseline")
    loaded = {}
    for key, name in E563_FILES.items():
        if manifest["artifacts"].get(name) != file_digest(root / name):
            raise ValueError(f"E563 artifact {name} differs from its manifest")
        with np.load(root / name, allow_pickle=False) as archive:
            loaded[key] = {item: archive[item] for item in archive.files}
    if manifest["artifacts"][E563_FILES["head"]] != spec["head_sha256"]:
        raise ValueError("The E563 reference head differs from head_sha256")
    receipt = {
        "manifest_sha256": spec["manifest_sha256"],
        "head_sha256": spec["head_sha256"],
        "artifacts": {n: manifest["artifacts"][n] for n in E563_FILES.values()},
    }
    return loaded, receipt


def replay(dev, loaded, expected):
    """Refit E563 from its stored means; scores, metrics and draws must all replay."""
    pooled, stored = loaded["pooled"], loaded["predictions"]
    if not (
        np.array_equal(pooled["slide_ids"], dev.ids)
        and np.array_equal(stored["train_ids"], dev.ids[dev.train])
        and np.array_equal(stored["val_ids"], dev.ids[dev.val])
    ):
        raise ValueError("The E563 rows differ from the roster order")
    features = np.asarray(pooled["features"], dtype=np.float32)
    counts = np.asarray(pooled["counts"], dtype=np.int64)
    if (
        features.shape != (len(dev.ids), WIDTH)
        or not np.isfinite(features).all()
        or (counts <= 0).any()
    ):
        raise ValueError("Unexpected stored E563 slide means")
    d = dev
    refit = score_cohorts(features, d.target, d.families, d.folds, d.train, d.val)
    report, baseline, draws = {}, {}, {}
    for cohort, rows in zip(COHORTS, (d.train, d.val), strict=True):
        e563 = np.asarray(stored[f"{ARM}__{cohort}"], dtype=np.float64)
        score_delta = float(np.max(np.abs(refit[cohort] - e563)))
        metrics = arm_metrics(d.target[rows], e563)
        metric_delta = max(abs(metrics[k] - expected[cohort][k]) for k in METRICS)
        if score_delta > TOL or metric_delta > TOL:
            raise ValueError(f"The E563 {cohort} replay failed")
        draws[cohort] = stratified_record_draws(
            d.target[rows] >= 0, d.families[rows], DRAWS, SEED
        )
        if draw_digest(draws[cohort]) != expected[cohort]["bootstrap_draw_sha256"]:
            raise ValueError(f"The {cohort} bootstrap draws differ from E563")
        baseline[cohort] = e563
        report[cohort] = {
            "slides": len(rows),
            "score_max_abs_difference": score_delta,
            "metric_max_abs_difference": metric_delta,
            "metrics": {k: metrics[k] for k in METRICS},
        }
    return features, counts, baseline, draws, report


# ------------------------------------------------------------------ bags


def read_bag(path, width):
    """Vectors in stored row order and E563's float64 block-sum slide mean."""
    total = np.zeros(width, dtype=np.float64)
    blocks = []
    with pq.ParquetFile(path) as source:
        check_embedding_schema(source.schema_arrow, width)
        for batch in source.iter_batches(
            batch_size=BLOCK_ROWS, columns=["embedding"], use_threads=False
        ):
            block = _matrix(batch["embedding"], width)
            total += block.sum(axis=0, dtype=np.float64)
            blocks.append(block)
    if not blocks:
        raise ValueError("Empty embedding bag")
    vectors = np.concatenate(blocks)
    return vectors, total / len(vectors)


class Bags:
    """Ordered, chunked streaming of residual90 bags checked against E563."""

    def __init__(self, spec, dev, scratch, features, counts):
        refuse_unpublished({ARM: spec})
        self.archives, self.receipts = open_archives(spec, dev.roster)
        if self.receipts != spec["inventory"]:
            raise ValueError("The H1 residual90 archive inventory changed")
        self.dev, self.scratch = dev, scratch
        self.features, self.counts = features, counts
        self.mean_delta, self.tiles_read = 0.0, 0

    def _read(self, position):
        slide = str(self.dev.ids[position])
        archive = self.archives[self.dev.roster[slide]["split"]]
        info = archive.files[slide]
        with _staged_file(
            archive.uri, archive.directory, info["name"], info["bytes"], self.scratch
        ) as staged:
            vectors, mean64 = read_bag(staged, WIDTH)
        stored = self.features[position].astype(np.float64)
        delta = float(
            np.max(
                np.abs(mean64.astype(np.float32) - stored)
                / np.maximum(1.0, np.abs(stored))
            )
        )
        if len(vectors) != self.counts[position] or delta > MEAN_TOL:
            raise ValueError("A residual90 bag differs from the stored E563 mean")
        return slide, vectors, delta

    def map(self, function, positions, label, workers=POOL_WORKERS):
        """Yield ``(position, function(position, slide, vectors))`` in order."""
        positions = [int(p) for p in positions]

        def one(position):
            slide, vectors, delta = self._read(position)
            return delta, len(vectors), function(position, slide, vectors)

        done = 0
        with ThreadPoolExecutor(max_workers=workers) as pool:
            for start in range(0, len(positions), 4 * workers):
                chunk = positions[start : start + 4 * workers]
                for position, (delta, n, result) in zip(
                    chunk, pool.map(one, chunk), strict=True
                ):
                    self.mean_delta = max(self.mean_delta, delta)
                    self.tiles_read += n
                    done += 1
                    if done % 100 == 0 or done == len(positions):
                        print(f"{label}: {done}/{len(positions)} slides.", flush=True)
                    yield position, result


# ------------------------------------------------------------------ reporting


def contrast(target, candidate, baseline, draws):
    high = target <= -STRONG
    c_miss, b_miss = high & (candidate >= 0), high & (baseline >= 0)
    return paired_contrast(target, candidate, baseline, draws) | {
        "strong_high_risk_misses_corrected": int((b_miss & ~c_miss).sum()),
        "strong_high_risk_misses_introduced": int((c_miss & ~b_miss).sum()),
        "sign_disagreements": int(((candidate >= 0) != (baseline >= 0)).sum()),
    }


def decision(result):
    """Go rule: dAUROC >= +0.005 with CI above 0, MAE CI upper bound <= 0, no new misses."""
    gain = result["delta_auroc"] >= MIN_DELTA_AUROC and result["delta_auroc_ci"][0] > 0
    mae = result["delta_index_mae_ci"][1] <= 0
    flag = result["delta_strong_high_risk_misses"] > 0
    return {
        "min_delta_auroc": MIN_DELTA_AUROC,
        "auroc_gain_with_ci_above_zero": bool(gain),
        "index_mae_upper_bound_not_above_zero": bool(mae),
        "strong_high_risk_net_increase_flag": bool(flag),
        "go": bool(gain and mae and not flag),
    }


def report(dev, scores, pairs, draws, go=()):
    """Metrics and paired contrasts per cohort; ``go`` names contrasts that get the rule."""
    result = {}
    for cohort, rows in zip(COHORTS, (dev.train, dev.val), strict=True):
        y = dev.target[rows]
        arms = {arm: values[cohort] for arm, values in scores.items()}
        contrasts = {}
        for c, b in pairs:
            item = contrast(y, arms[c], arms[b], draws[cohort])
            if cohort == COHORTS[0] and (c, b) in go:
                item["decision"] = decision(item)
            contrasts[f"{c}_minus_{b}"] = item
        result[cohort] = {
            "slides": len(rows),
            "families": len(set(dev.families[rows])),
            "arm_metrics": {a: arm_metrics(y, s) for a, s in arms.items()},
            "contrasts": contrasts,
        }
    return result


def header(experiment, receipt, bags, replayed):
    return {
        "experiment": experiment,
        "baseline": "E563",
        "primary_cohort": COHORTS[0],
        "paired_family_bootstrap_draws": DRAWS,
        "paired_family_bootstrap_seed": SEED,
        "e563_inputs": receipt,
        "e563_replay": replayed,
        "archive_inputs": bags.receipts,
        "test_inputs": [],
        "bag_checks": {
            "tiles_read": bags.tiles_read,
            "max_relative_mean_difference": bags.mean_delta,
            "tolerance": MEAN_TOL,
        },
    }


def write_output(output, experiment, aggregate, arrays, config):
    """Stage private arrays, the aggregate and a digest manifest, then rename."""
    with TemporaryDirectory(
        prefix=f".{experiment.lower()}-", dir=output.parent
    ) as temp:
        stage = Path(temp) / "result"
        stage.mkdir(mode=0o700)
        for name, values in arrays.items():
            np.savez_compressed(stage / name, **values)
        write_json(stage / "aggregate.json", aggregate)
        write_json(
            stage / "manifest.json",
            {
                "experiment": experiment,
                "e563_manifest_sha256": config["e563"]["manifest_sha256"],
                "roster_sha256": ROSTER_SHA256,
                "mapping_sha256": config["data_mapping"]["sha256"],
                "artifacts": {p.name: file_digest(p) for p in sorted(stage.iterdir())},
            },
        )
        aggregate["manifest_sha256"] = file_digest(stage / "manifest.json")
        stage.rename(output)
    return aggregate
