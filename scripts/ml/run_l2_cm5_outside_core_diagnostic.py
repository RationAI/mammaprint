"""Audit the frozen L2 CM5 response to adding observed outside-core tiles."""

from __future__ import annotations

import argparse
import csv
import hashlib
import json
import os
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass
from functools import partial
from pathlib import Path
from tempfile import TemporaryDirectory
from time import perf_counter

import numpy as np
import pandas as pd
import pyarrow.parquet as pq
from scipy.optimize import linear_sum_assignment
from scipy.spatial import cKDTree
from threadpoolctl import threadpool_limits

from preprocessing.slide_statistics import _matrix, _staged_file, digest, file_digest
from scripts.ml.fit_magnification_mask_screen import write_rows
from scripts.ml.magnification_mask_policies import load_reference_roster
from scripts.ml.pool_magnification_masks import (
    SCORE_COLUMNS,
    Archive,
    coordinates,
    load_scores,
)
from scripts.ml.record_families import record_family as record_family
from scripts.ml.run_l1_or_validation import Cohort, archived_baselines
from scripts.ml.run_l2_cm5_epithelial_support import load_frozen_head


ERROR = "persistent_error"
CONTROL = "correct_control"
BASELINE = "l2_cm5"
BUDGETS = (0.01, 0.05, 0.10)
CAP = 200
GATE_CANCER = 0.40
GATE_EPITHELIUM = 0.50
RADIUS = 224
STRIDE = 112
TILE_EXTENT = 224
LEVEL = 2
SCRATCH_BATCH = 2048
SEEDS = (20261205, 20261206, 20261207)
BASELINE_TOL = 1e-10
MAX_FIELDS = 4
SOURCES = {
    "pool": (None, "l2_cm5_locked", ("l1_or_locked", "l2_cm5_plus_pooled_l1_or")),
    "support": (None, "refit_l2_cm5", ("refit_epithelial_support",)),
    "shape": (("split", "val"), "l2_cm5", ("calibrated_mean_and_shape",)),
    "robust": (("scope", "archived_val"), "l2_cm5", ("huber_0.20",)),
}
PERSISTENT_MODELS = 1 + sum(len(arms) for _, _, arms in SOURCES.values())


@dataclass(frozen=True)
class Bag:
    xy: np.ndarray
    scores: np.ndarray
    rounded_mean_score: float
    sha256: str


def load_mapping(path):
    with path.open(newline="", encoding="utf-8-sig") as stream:
        rows = [row for row in csv.DictReader(stream) if row["split"] == "val"]
    mapping = {Path(row["path"]).stem: row for row in rows}
    if len(mapping) != len(rows):
        raise ValueError("Duplicate validation WSI mapping")
    return mapping


def load_protected_predictions(specs, mapping, roster):
    if set(specs) != SOURCES.keys():
        raise ValueError("Expected the four protected E08 prediction sources")
    expected = {slide for slide in roster if roster[slide]["split"] == "val"}
    joined = {}
    for name, (restriction, baseline_key, model_keys) in SOURCES.items():
        spec = specs[name]
        path = Path(spec["path"])
        if file_digest(path) != spec["sha256"]:
            raise ValueError(f"Protected source checksum mismatch for {name}")
        with path.open(newline="", encoding="utf-8-sig") as stream:
            raw = [
                row
                for row in csv.DictReader(stream)
                if not restriction or row[restriction[0]] == restriction[1]
            ]
        if len(raw) != len(expected) or {row["slide_id"] for row in raw} != expected:
            raise ValueError(
                f"Protected source has different validation membership for {name}"
            )
        for row in raw:
            slide = row["slide_id"]
            target, baseline = float(row["target"]), float(row[baseline_key])
            record = row["record_num"]
            entry = mapping[slide]
            scores = [float(row[key]) for key in model_keys]
            if (
                record != roster[slide]["record_num"]
                or record != entry["record_num"]
                or target != float(entry["mammaprint_index"])
                or not np.isfinite([baseline, *scores]).all()
            ):
                raise ValueError(f"Protected source does not reconcile for {name}")
            if name == "pool":
                joined[slide] = {
                    "slide_id": slide,
                    "record_num": record,
                    "target": target,
                    "archived_prediction": baseline,
                    "format": Path(entry["path"]).suffix.lower(),
                    "wrong_model_count": int((baseline >= 0) != (target >= 0)),
                }
            elif abs(joined[slide]["archived_prediction"] - baseline) > BASELINE_TOL:
                raise ValueError(f"Protected source baseline differs for {name}")
            joined[slide]["wrong_model_count"] += sum(
                (score >= 0) != (target >= 0) for score in scores
            )
    return list(joined.values())


def select_cohort(rows):
    cases = sorted(
        (
            row
            for row in rows
            if abs(row["target"]) >= 0.30
            and row["wrong_model_count"] == PERSISTENT_MODELS
        ),
        key=lambda row: row["slide_id"],
    )
    forbidden = {record_family(row["record_num"]) for row in cases}
    if (
        len(cases) != 11
        or len(forbidden) != len(cases)
        or sum(row["target"] > 0 for row in cases) != 8
    ):
        raise ValueError(
            "Expected eight positive and three negative persistent cases in distinct record families"
        )
    controls = {}
    for row in sorted(rows, key=lambda member: member["slide_id"]):
        family = record_family(row["record_num"])
        if (
            row["wrong_model_count"] == 0
            and abs(row["target"]) >= 0.30
            and family not in forbidden
        ):
            controls.setdefault(family, []).append(row)

    def cost(case, other):
        if (case["target"] >= 0) != (other["target"] >= 0):
            return 1e6
        return abs(case["target"] - other["target"]) + 100 * (
            case["format"] != other["format"]
        )

    pool = [
        [min(group, key=partial(cost, case)) for group in controls.values()]
        for case in cases
    ]
    costs = [
        [cost(case, other) for other in group]
        for case, group in zip(cases, pool, strict=True)
    ]
    matched, picked = linear_sum_assignment(costs)
    if len(matched) != len(cases) or any(
        costs[i][j] >= 1e6 for i, j in zip(matched, picked, strict=True)
    ):
        raise ValueError("Cannot select one same-sign independent control per case")
    selection = []
    for pair, (i, j) in enumerate(zip(matched, picked, strict=True), start=1):
        for role, row in ((ERROR, cases[i]), (CONTROL, pool[i][j])):
            selection.append(
                {
                    "pair": pair,
                    "role": role,
                    **{
                        key: value
                        for key, value in row.items()
                        if key != "wrong_model_count"
                    },
                }
            )
    return selection


def freeze_local_selection(source_path, mapping_path, roster_path, selection_path):
    if source_path.stat().st_mode & 0o077:
        raise ValueError("The selection sources lock must be owner-only")
    if selection_path.exists():
        raise FileExistsError(selection_path)
    mapping = load_mapping(mapping_path)
    roster_sha = file_digest(roster_path)
    roster = load_reference_roster(
        {"reference_roster": {"path": str(roster_path), "sha256": roster_sha}}
    )
    specs = json.loads(source_path.read_bytes())
    selection = select_cohort(load_protected_predictions(specs, mapping, roster))
    selection_path.parent.mkdir(mode=0o700, parents=True, exist_ok=True)
    with selection_path.open("x", encoding="utf-8") as stream:
        json.dump(
            {
                "rows": selection,
                "sha256": digest(selection),
                "sources": specs,
                "mapping_sha256": file_digest(mapping_path),
                "roster_sha256": roster_sha,
            },
            stream,
            indent=2,
            sort_keys=True,
        )
        stream.write("\n")
    print(
        f"Selected {len(selection) // 2} case-control pairs from distinct record families",
        flush=True,
    )


def verify_selection(rows, expected_sha, cohort, archived, mapping):
    if len(rows) != 22 or digest(rows) != expected_sha:
        raise ValueError("Selection scope or checksum mismatch")
    if len({record_family(row["record_num"]) for row in rows}) != len(rows):
        raise ValueError("Selection contains a repeated record family")
    by_id = dict(
        zip(
            cohort.slides,
            zip(cohort.target, cohort.records, archived, strict=True),
            strict=True,
        )
    )
    paired = {}
    for row in rows:
        p = paired.setdefault(row["pair"], {})
        if row["role"] in p or row["role"] not in (ERROR, CONTROL):
            raise ValueError("Repeated or unknown case role")
        slide = row["slide_id"]
        target, record, pred = by_id[slide]
        wrong = (pred >= 0) != (target >= 0)
        if (
            target != row["target"]
            or record != row["record_num"]
            or abs(pred - row["archived_prediction"]) > BASELINE_TOL
            or Path(mapping[slide]["path"]).suffix.lower() != row["format"]
            or wrong != (row["role"] == ERROR)
            or (wrong and abs(target) < 0.30)
        ):
            raise ValueError(
                "Selection does not reproduce the archived baseline and mapping"
            )
        p[row["role"]] = target >= 0
    if len(paired) != 11 or any(
        len(p) != 2 or p[ERROR] != p[CONTROL] for p in paired.values()
    ):
        raise ValueError("Cases and controls must share sign and have unique roles")
    return rows


def split_archive(spec):
    archive = Archive.open(spec["uri"])
    if digest(archive.files) != spec["inventory_sha256"]:
        raise ValueError("L2 embedding archive inventory checksum mismatch")
    return archive


def read_bag(archive, slide, scratch, weight, intercept):
    info = archive.files.get(slide)
    if info is None:
        return None
    parts = []
    sums = np.zeros(len(weight))
    with _staged_file(
        archive.uri, archive.directory, info["name"], info["bytes"], scratch
    ) as path:
        checksum = file_digest(path)
        parquet = pq.ParquetFile(path)
        xy = coordinates(
            parquet.read(columns=["x", "y"], use_threads=False), STRIDE, slide
        )
        for batch in parquet.iter_batches(
            batch_size=SCRATCH_BATCH, columns=["embedding"], use_threads=False
        ):
            if len(batch):
                vectors = _matrix(batch.column(0), len(weight)).astype(np.float64)
                sums += vectors.sum(axis=0)
                parts.append(vectors @ weight + intercept)
    if not len(xy):
        return None
    scores = np.concatenate(parts)
    rounded = float(
        (sums / len(xy)).astype(np.float32).astype(float) @ weight + intercept
    )
    if len(scores) != len(xy) or not np.isfinite(scores).all():
        raise ValueError("Embedding and coordinate bags do not align")
    return Bag(xy, scores, rounded, checksum)


def coordinate_index(xy):
    return pd.MultiIndex.from_arrays(xy.T, names=["x", "y"])


def partial_scores(scan, slide, xy):
    indexed = scan.index.get(scan.ids.get(slide))
    if indexed is None:
        return np.full((len(xy), 2), np.nan)
    scored = scan.rows.iloc[indexed].set_index(["x", "y"], verify_integrity=True)
    values = scored.reindex(coordinate_index(xy))[list(SCORE_COLUMNS)].to_numpy(
        dtype=np.float64
    )
    if ((values < 0) | (values > 1)).any():
        raise ValueError("Mask overlap outside [0,1]")
    return values


def choose_fields(xy, scores, eligible, near, core_mean, slide):
    fields = {}
    if not len(scores):
        return fields
    order = np.lexsort((xy[:, 1], xy[:, 0], scores))
    fields[int(order[0])] = "largest_index_decrease"
    if len(order) > 1:
        fields[int(order[-1])] = "largest_index_increase"
    gate = np.flatnonzero(eligible & ~np.isin(np.arange(len(scores)), list(fields)))
    if len(gate):
        i = min(gate, key=lambda j: (-abs(scores[j] - core_mean), *xy[j]))
        fields[int(i)] = "largest_unselected_gate_effect"
        match = [
            int(j)
            for j in gate
            if j not in fields
            and near[j] == near[i]
            and (scores[j] >= core_mean) == (scores[i] >= core_mean)
        ]
        if not match:
            match = [int(j) for j in gate if j not in fields]
        if match:
            material = hashlib.sha256(f"field:{SEEDS[0]}:{slide}".encode()).digest()[
                :16
            ]
            fields[
                int(
                    np.random.default_rng(int.from_bytes(material, "big")).choice(
                        sorted(match)
                    )
                )
            ] = "gate_eligible_control"
    return fields


def evaluate_additions(row, xy, scores, overlaps, distances, core_mean, core_n):
    desired = 1 if row["target"] >= 0 else -1
    epithelial, cancer = overlaps.T
    scored = np.isfinite(overlaps).all(axis=1)
    eligible = scored & (cancer > GATE_CANCER) & (epithelial > GATE_EPITHELIUM)
    near = distances <= RADIUS
    score_effect = scores - core_mean
    oracle = np.lexsort((xy[:, 1], xy[:, 0], -desired * score_effect))
    gate = np.flatnonzero(eligible)
    quality = np.minimum(
        (cancer[gate] - GATE_CANCER) / (1 - GATE_CANCER),
        (epithelial[gate] - GATE_EPITHELIUM) / (1 - GATE_EPITHELIUM),
    )
    priority = gate[np.lexsort((xy[gate, 1], xy[gate, 0], -quality))]
    arms = [
        (
            f"oracle_{round(100 * f):02d}pct",
            min(CAP, int(np.ceil(f * core_n))),
            oracle[: min(CAP, int(np.ceil(f * core_n)))],
        )
        for f in BUDGETS
    ]
    arms.extend(
        (
            ("gate_full", len(gate), gate),
            ("gate_cap", min(len(gate), CAP), priority[:CAP]),
        )
    )
    eligible_replay = np.flatnonzero(scored)
    eligible_replay = eligible_replay[
        np.lexsort((xy[eligible_replay, 1], xy[eligible_replay, 0]))
    ]
    for seed in SEEDS:
        material = hashlib.sha256(f"{seed}:{row['slide_id']}".encode()).digest()[:16]
        replay = np.random.default_rng(int.from_bytes(material, "big")).permutation(
            eligible_replay
        )
        arms.extend(
            (
                (f"random_full_{seed}", len(gate), replay[: len(gate)]),
                (
                    f"random_cap_{seed}",
                    min(len(gate), CAP),
                    replay[: min(len(gate), CAP)],
                ),
            )
        )
    eval_rows = []
    for name, requested, chosen in arms:
        n = len(chosen)
        raw_delta = float(score_effect[chosen].sum() / (core_n + n))
        near_delta = float(score_effect[chosen[near[chosen]]].sum() / (core_n + n))
        new_score = core_mean + raw_delta
        eval_rows.append(
            {
                "pair": row["pair"],
                "role": row["role"],
                "reference_sign": "A" if desired == 1 else "B",
                "reference_magnitude_band": "0.30_to_below_0.50"
                if abs(row["target"]) < 0.50
                else "at_least_0.50",
                "arm": name,
                "requested_tiles": requested,
                "added_tiles": n,
                "near_tiles": int(near[chosen].sum()),
                "detached_tiles": n - int(near[chosen].sum()),
                "raw_index_delta": raw_delta,
                "true_margin_delta": desired * raw_delta,
                "near_true_margin_delta": desired * near_delta,
                "detached_true_margin_delta": desired * (raw_delta - near_delta),
                "exact_start_score": core_mean,
                "exact_added_score": new_score,
                "corrected": int(
                    (core_mean >= 0) != (desired == 1)
                    and (new_score >= 0) == (desired == 1)
                ),
                "introduced": int(
                    (core_mean >= 0) == (desired == 1)
                    and (new_score >= 0) != (desired == 1)
                ),
            }
        )
    field_rows = []
    for i, reason in choose_fields(
        xy, scores, eligible, near, core_mean, row["slide_id"]
    ).items():
        field_rows.append(
            {
                "pair": row["pair"],
                "role": row["role"],
                "slide_id": row["slide_id"],
                "x": int(xy[i, 0]),
                "y": int(xy[i, 1]),
                "level": LEVEL,
                "tile_extent": TILE_EXTENT,
                "selection_reason": reason,
                "index_delta_if_added_alone": float(score_effect[i] / (core_n + 1)),
                "epithelium_overlap": float(epithelial[i]) if scored[i] else None,
                "cancer_overlap": float(cancer[i]) if scored[i] else None,
                "distance_to_cm5_center_px": float(distances[i]),
                "near": bool(near[i]),
                "gate_eligible": bool(eligible[i]),
            }
        )
    counts = {
        "outsider_tiles": len(scores),
        "scored_outsider_tiles": int(scored.sum()),
        "unscored_outsider_tiles": int((~scored).sum()),
        "near_outsider_tiles": int(near.sum()),
        "detached_outsider_tiles": int((~near).sum()),
        "gate_near_tiles": int((eligible & near).sum()),
        "gate_detached_tiles": int((eligible & ~near).sum()),
    }
    return eval_rows, field_rows, counts


def process(
    row, core_archive, tissue_archive, scan, mapping, scratch, weight, intercept
):
    slide = row["slide_id"]
    try:
        core = read_bag(core_archive, slide, scratch, weight, intercept)
        tissue = read_bag(tissue_archive, slide, scratch, weight, intercept)
    except Exception as exc:
        # Storage exceptions can include the protected file name, even in chained traces.
        raise ValueError(
            f"Could not read the L2 bags for pair {row['pair']} role {row['role']} ({type(exc).__name__})"
        ) from None
    coverage = {
        **row,
        "wsi_path": mapping[slide]["path"],
        "core_parquet_sha256": core.sha256 if core else None,
        "tissue_parquet_sha256": tissue.sha256 if tissue else None,
        "core_tiles": len(core.xy) if core else 0,
        "tissue_tiles": len(tissue.xy) if tissue else 0,
        "core_tiles_found_in_tissue": 0,
        "core_tiles_missing_in_tissue": len(core.xy) if core else 0,
        "outsider_tiles": 0,
        "scored_outsider_tiles": 0,
        "unscored_outsider_tiles": 0,
        "near_outsider_tiles": 0,
        "detached_outsider_tiles": 0,
        "gate_near_tiles": 0,
        "gate_detached_tiles": 0,
        "mean_abs_overlap_score_delta": None,
        "max_abs_overlap_score_delta": None,
        "rounded_baseline_error": None,
        "raw_mean_rounding_delta": None,
        "status": "missing_core" if core is None else "missing_tissue",
    }
    if core is None:
        return coverage, [], []
    baseline_error = abs(core.rounded_mean_score - row["archived_prediction"])
    if baseline_error > BASELINE_TOL:
        raise ValueError("Frozen exact L2 CM5 baseline does not replay")
    core_mean = float(core.scores.mean())
    coverage.update(
        rounded_baseline_error=baseline_error,
        raw_mean_rounding_delta=core_mean - core.rounded_mean_score,
    )
    if (core_mean >= 0) != (row["archived_prediction"] >= 0):
        raise ValueError("Linear-score accumulation changed an archived class call")
    if tissue is None:
        return coverage, [], []
    if not np.array_equal(core.xy[0] % STRIDE, tissue.xy[0] % STRIDE):
        coverage["status"] = "different_tile_grid"
        return coverage, [], []
    core_index, tissue_index = coordinate_index(core.xy), coordinate_index(tissue.xy)
    inside = tissue_index.get_indexer(core_index)
    matched = inside >= 0
    if not matched.any():
        coverage["status"] = "no_registered_core_overlap"
        return coverage, [], []
    differences = np.abs(core.scores[matched] - tissue.scores[inside[matched]])
    coverage.update(
        core_tiles_found_in_tissue=int(matched.sum()),
        core_tiles_missing_in_tissue=int((~matched).sum()),
        mean_abs_overlap_score_delta=float(differences.mean()),
        max_abs_overlap_score_delta=float(differences.max()),
    )
    outsiders = core_index.get_indexer(tissue_index) < 0
    xy, scores = tissue.xy[outsiders], tissue.scores[outsiders]
    overlaps = partial_scores(scan, slide, xy)
    distances, _ = cKDTree(core.xy).query(xy)
    eval_rows, fields, counts = evaluate_additions(
        row, xy, scores, overlaps, distances, core_mean, len(core.xy)
    )
    stats = "partial_core_overlap" if (~matched).any() else "aligned"
    if counts["unscored_outsider_tiles"]:
        stats += "+missing_outsider_scores"
    coverage.update(status=stats, **counts)
    return coverage, eval_rows, fields


def summarize(member_rows):
    frame = pd.DataFrame(member_rows)
    result = []
    for role, case_rows in frame.groupby("role", sort=True):
        for label in ("all", "A", "B"):
            inspect = (
                case_rows
                if label == "all"
                else case_rows[case_rows["reference_sign"] == label]
            )
            per_band = [
                ("all", inspect),
                *inspect.groupby("reference_magnitude_band", sort=True),
            ]
            for band, band_rows in per_band:
                result.extend(summarize_arms(role, label, band, band_rows))
    return result


def summarize_arms(role, label, band, band_rows):
    result = []
    for arm, rows in band_rows.groupby("arm", sort=True):
        result.append(
            {
                "role": role,
                "reference_sign": label,
                "reference_magnitude_band": band,
                "arm": arm,
                "slides": len(rows),
                "slides_with_any_additions": int((rows["added_tiles"] > 0).sum()),
                "mean_signed_index_delta": float(rows["true_margin_delta"].mean()),
                "median_signed_index_delta": float(rows["true_margin_delta"].median()),
                "min_signed_index_delta": float(rows["true_margin_delta"].min()),
                "max_signed_index_delta": float(rows["true_margin_delta"].max()),
                "median_added_tiles": float(rows["added_tiles"].median()),
                "median_near_tiles": float(rows["near_tiles"].median()),
                "median_detached_tiles": float(rows["detached_tiles"].median()),
                "mean_near_signed_index_delta": float(
                    rows["near_true_margin_delta"].mean()
                ),
                "mean_detached_signed_index_delta": float(
                    rows["detached_true_margin_delta"].mean()
                ),
                "corrected": int(rows["corrected"].sum()),
                "introduced": int(rows["introduced"].sum()),
            }
        )
    return result


def run(config_path: Path, scratch: Path, workers: int):
    started = perf_counter()
    config = json.loads(config_path.read_bytes())
    output = Path(config["output_root"])
    if output.exists():
        raise FileExistsError(output)
    if workers < 1:
        raise ValueError("At least one CPU worker is required")
    roster = load_reference_roster(config)
    if roster is None:
        raise ValueError("An exact development roster is required")
    mapping_path = Path(config["mapping_path"])
    if file_digest(mapping_path) != config["mapping_sha256"]:
        raise ValueError("Canonical validation mapping checksum mismatch")
    mapping = load_mapping(mapping_path)
    slides = tuple(sorted(slide for slide in roster if roster[slide]["split"] == "val"))
    records = np.array([mapping[slide]["record_num"] for slide in slides])
    target = np.array([float(mapping[slide]["mammaprint_index"]) for slide in slides])
    if (
        not np.array_equal(records, [roster[slide]["record_num"] for slide in slides])
        or not np.isfinite(target).all()
    ):
        raise ValueError("Canonical validation mapping and roster disagree")
    cohort = Cohort(slides, records, target)
    archived = archived_baselines(config["cm5"], cohort)[BASELINE]
    selection = config["selection"]
    paired = select_cohort(
        load_protected_predictions(selection["sources"], mapping, roster)
    )
    members = verify_selection(paired, selection["sha256"], cohort, archived, mapping)
    weight, intercept = load_frozen_head(
        config["frozen_head"], config["embedding_width"]
    )
    scratch.mkdir(mode=0o700, parents=True, exist_ok=True)
    core_archive = split_archive(config["l2_cm5"])
    tissue_archive = split_archive(config["l2_tissue"])
    scan = load_scores(
        config["scores"], {row["slide_id"] for row in members}, LEVEL, STRIDE, scratch
    )
    audit = partial(
        process,
        core_archive=core_archive,
        tissue_archive=tissue_archive,
        scan=scan,
        mapping=mapping,
        scratch=scratch,
        weight=weight,
        intercept=intercept,
    )
    results = []
    with (
        threadpool_limits(limits=1, user_api="blas"),
        ThreadPoolExecutor(max_workers=workers) as executor,
    ):
        for i, result in enumerate(executor.map(audit, members), start=1):
            results.append(result)
            print(f"Audited {i}/{len(members)} selected L2 validation bags", flush=True)
    coverage = [row for row, _, _ in results]
    slide_metrics = [entry for _, rows, _ in results for entry in rows]
    fields = [entry for _, _, rows in results for entry in rows]
    if not slide_metrics:
        raise ValueError("No case or control had the required geometry for replay")
    if len(fields) > MAX_FIELDS * len(members):
        raise ValueError("Unexpected audit field count")
    output.parent.mkdir(mode=0o700, parents=True, exist_ok=True)
    with TemporaryDirectory(prefix=".l2-cm5-outside-core-", dir=output.parent) as stage:
        result = Path(stage) / "result"
        result.mkdir(mode=0o700)
        write_rows(result / "coverage.private.csv", coverage)
        write_rows(result / "slide_additions.private.csv", slide_metrics)
        write_rows(result / "summary.csv", summarize(slide_metrics))
        if fields:
            write_rows(result / "fields.private.csv", fields)
        manifest = {
            "scope": "selected_retrospective_validation_mask_opportunity",
            "config_sha256": file_digest(config_path),
            "selection_sha256": config["selection"]["sha256"],
            "persistence_models": PERSISTENT_MODELS,
            "pairs_requested": 11,
            "slides_processed": sum(bool(rows) for _, rows, _ in results),
            "fields": len(fields),
            "oracle_budgets_core_fraction": BUDGETS,
            "cap": CAP,
            "epithelium_strictly_above": GATE_EPITHELIUM,
            "cancer_strictly_above": GATE_CANCER,
            "capped_gate_order": "minimum_scaled_threshold_clearance_then_coordinates",
            "random_seeds": SEEDS,
            "random_pool": "outside_core_tiles_with_both_mask_scores",
            "near_core_center_distance_max_l2_px": RADIUS,
            "nominal_near_core_center_distance_um": 217.28,
            "oracle_interpretation": "Uses the reference sign. Upper bound on signed score change from adding exactly the available budget of observed outside-core embeddings to the same intact frozen mean. No fit or selection of a deployable arm uses the oracle.",
            "elapsed_seconds": perf_counter() - started,
            "artifacts": {p.name: file_digest(p) for p in sorted(result.iterdir())},
        }
        (result / "manifest.json").write_text(
            json.dumps(manifest, indent=2, sort_keys=True) + "\n"
        )
        result.rename(output)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    modes = parser.add_subparsers(dest="mode", required=True)
    select = modes.add_parser("select")
    for key in ("sources", "mapping", "roster", "selection"):
        select.add_argument(f"--{key}", required=True, type=Path)
    audit = modes.add_parser("run")
    audit.add_argument("--config", required=True, type=Path)
    audit.add_argument("--scratch", required=True, type=Path)
    audit.add_argument("--workers", default=4, type=int)
    args = parser.parse_args()
    os.umask(0o077)
    if args.mode == "select":
        freeze_local_selection(args.sources, args.mapping, args.roster, args.selection)
    else:
        run(args.config, args.scratch, args.workers)


if __name__ == "__main__":
    main()
