"""Replay a fixed stored tissue-overlap cutoff on six exact frozen L2 CM5 bags."""

import argparse
import os
from io import BytesIO
from math import fsum
from pathlib import Path

import numpy as np
import pyarrow.dataset as ds
import yaml

from scripts.ml.audit_e161_tiger_held_regions import digest, write_json
from scripts.ml.audit_l2_spatial_mask_null import checked
from scripts.preprocessing.acquire_e161_tiger_roi_pairs import load_pinned


LOCK_SHA = "5631b7a9ac88f920ae597c4439971c3da4fbe64e463020569a698ce0d0f122c9"
TILE_COLUMNS = ("slide_id", "x", "y", "tissue_overlap")
GEOMETRY_COLUMNS = (
    "path",
    "id",
    "level",
    "extent_x",
    "extent_y",
    "mpp_x",
    "mpp_y",
    "tile_extent_x",
    "tile_extent_y",
    "stride_x",
    "stride_y",
    "downsample",
)
BASE_GATE = 0.25
STRICT_GATE = 0.50
STRIDE = 112
SIDE = 224
TOL = 1e-12


def limited_table(path, wanted, key, columns):
    table = ds.dataset(path, format="parquet").to_table(
        columns=list(columns),
        filter=ds.field(key).isin(wanted),
        use_threads=False,
    )
    if set(table[key].to_pylist()) != set(wanted) or any(
        col.null_count for col in table.columns
    ):
        raise ValueError(
            f"Exact private case selection or non-null column support differs in {path.name}"
        )
    return table


def parity_bag(spec, base, expected, pairs, selected, raw, geom, native):
    tag = spec["alias"]
    path = base / "joined" / f"{tag}-bag.npz"
    if (
        path != Path(spec["bag_path"])
        or path != Path(pairs["bag_path"])
        or path.is_symlink()
    ):
        raise ValueError("Selected archive bag identity differs")
    with np.load(BytesIO(checked(path, spec["bag_sha256"])), allow_pickle=False) as bag:
        if set(bag.files) != {
            "tile_xy",
            "centered_evidence",
            "baseline_score",
            "label_sign",
        }:
            raise ValueError("Archived whole-bag projection schema changed")
        xy, z = bag["tile_xy"], bag["centered_evidence"]
        baseline, label = float(bag["baseline_score"]), int(bag["label_sign"])
    role = spec["role"]
    value = selected["reference_index"]
    if (
        xy.dtype.kind not in "ui"
        or xy.shape != (len(z), 2)
        or z.dtype != np.float64
        or not np.isfinite(z).all()
        or abs(z.mean()) > TOL
        or abs(baseline - selected["expected_scores"]["2"]) > 1e-10
        or baseline != pairs["baseline_score_replay"]
        or label != 1
        or value <= 0
        or not np.isfinite(value)
        or role != pairs["role"]
        or role != selected["role"]
        or pairs["pair"] != selected["pair"]
        or (baseline < 0) != (role == "case")
        or len(z) != expected
    ):
        raise ValueError(
            "Archived exact baseline, frozen reference side or original bag count does not reproduce"
        )
    xy_raw = np.column_stack((raw["x"], raw["y"]))
    order = np.lexsort((xy[:, 1], xy[:, 0]))
    raw_order = np.lexsort((xy_raw[:, 1], xy_raw[:, 0]))
    if len(raw_order) != len(order) or not np.array_equal(xy[order], xy_raw[raw_order]):
        raise ValueError(
            "Stored tissue table does not join the original complete CM5 key set exactly"
        )
    if len(np.unique(xy, axis=0)) != len(z):
        raise ValueError("Duplicate original CM5 tile keys")
    extent = np.asarray([geom[f"extent_{a}"] for a in ("x", "y")])
    mpp = np.asarray([geom[f"mpp_{a}"] for a in ("x", "y")])
    native_level = native["levels"][2]
    native_factor = float(native_level["downsample_factor"])
    native_mpp = (
        np.array([native["pixel_size_nm"][a] for a in ("x", "y")], dtype=float)
        * native_factor
        / 1000
    )
    origin = xy.min(axis=0)
    if (
        geom["level"] != 2
        or (geom["tile_extent_x"], geom["tile_extent_y"]) != (SIDE, SIDE)
        or (geom["stride_x"], geom["stride_y"]) != (STRIDE, STRIDE)
        or geom["path"] != selected["source_wsi_path"]
        or not np.array_equal(extent, [native_level["extent"][a] for a in ("x", "y")])
        or not np.allclose(mpp, native_mpp, atol=0.002, rtol=0)
        or abs(geom["downsample"] - native_factor) > 0.002
        or not np.isfinite(mpp).all()
        or np.any(mpp <= 0)
        or np.any(xy < 0)
        or np.any(xy + SIDE > extent)
        or np.any((xy - origin) % STRIDE != 0)
    ):
        raise ValueError(
            "Original raw L2 spatial scale or fit within native bounds differs"
        )
    scores = raw["tissue_overlap"][raw_order]
    if (
        scores.dtype != np.float64
        or not np.isfinite(scores).all()
        or np.any((scores <= BASE_GATE) | (scores > 1))
    ):
        raise ValueError(
            "Original stored tissue overlap failed the immutable strict >0.25 gate"
        )
    archived = float((z + baseline).mean())
    if abs(archived - baseline) > TOL:
        raise ValueError("Full-bag original affine score does not normalize")
    return {
        "xy": xy[order],
        "z": z[order],
        "overlap": scores,
        "baseline": baseline,
        "reference": value,
        "role": role,
        "alias": tag,
        "pair": pairs["pair"],
        "mpp_xy": mpp.tolist(),
        "original_affine_normalization_error": abs(archived - baseline),
        "archived_E37_prediction_absolute_parity_error": abs(
            baseline - selected["expected_scores"]["2"]
        ),
    }


def get_inputs(args, lock):
    pins = lock["pins"]
    base = args.e81
    for path in (base, args.e37):
        if path.is_symlink() or path.stat().st_mode & 0o077:
            raise ValueError("Use exact owner-only pre-existing frozen cache roots")
    hist = args.raw_l2
    repo = Path(__file__).resolve().parents[2]
    if hist.name != pins["original_tiling_run_id"]:
        raise ValueError("Raw tiling source is not the exact original run directory")
    files = [
        (hist / "tiles.parquet", "original_raw_tiles_parquet_sha256"),
        (hist / "slides.parquet", "original_raw_slides_parquet_sha256"),
        (hist / "config-resolved.yaml", "original_resolved_config_sha256"),
        (repo / "preprocessing/tiling.py", "current_tracked_tiling_source_sha256"),
        (args.e170_receipt, "e170_existing_provenance_receipt_sha256"),
    ]
    for path, key in files:
        if path.is_symlink() or digest(path) != pins[key]:
            raise ValueError(f"Exact historical source changed: {path.name}")
    config = yaml.safe_load((hist / "config-resolved.yaml").read_bytes())
    if (
        (
            config["level"],
            config["mpp"],
            config["tile_extent"],
            config["stride"],
            config["tissue_threshold"],
        )
        != (2, 0.97, SIDE, STRIDE, BASE_GATE)
        or "centered 50% ROI" not in config["metadata"]["description"]
        or lock["source"]["original_tissue_gate"] != BASE_GATE
        or lock["source"]["fixed_alternative_tissue_gate"] != STRICT_GATE
    ):
        raise ValueError(
            "Original resolved central tissue mask threshold or geometry changed"
        )
    plan = load_pinned(
        args.e37 / "pre-attribution.lock.json",
        pins["e37_original_selection_protocol_sha256"],
    )
    refs = load_pinned(
        args.e37 / "case-set.private.json",
        pins["e37_original_selected_support_and_reference_indices_sha256"],
    )
    earlier = load_pinned(
        args.affine_receipt, pins["e81_original_exact_pooled_affine_parity_sha256"]
    )
    cases = load_pinned(
        base / "joined/replay-manifest.private.json", pins["e81_bag_packet_sha256"]
    )["slides"]
    pairs = load_pinned(
        base / "joined/bags-receipt.private.json", pins["e81_pairs_sha256"]
    )
    expected_n = lock["source"]["expected_complete_bags"]
    refs_ordered = {x["local_id"]: x for x in refs}
    aliases = [x["alias"] for x in cases]
    if (
        plan["case_set_sha256"]
        != pins["e37_original_selected_support_and_reference_indices_sha256"]
        or earlier["exact_pooled_float32_vector_parity"] != expected_n
        or earlier["archived_prediction_1e-10_parity"] != expected_n
        or not earlier["archived_validation_only"]
        or earlier["max_archived_prediction_abs_error"] > 1e-10
        or len(aliases) != expected_n
        or set(aliases) != set(refs_ordered)
        or set(aliases) != set(pairs)
        or aliases != sorted(aliases)
    ):
        raise ValueError(
            "Original E37/E81 case selection or established full affine parity changed"
        )
    wsi_paths = [refs_ordered[alias]["source_wsi_path"] for alias in aliases]
    if len(set(wsi_paths)) != expected_n:
        raise ValueError(
            "Selected E37 cohort does not contain six disjoint archive bags"
        )
    source_acquisition = args.e37 / "acquisition.private.json"
    archive_receipt = load_pinned(
        source_acquisition, earlier["source_assets_sha256"][str(source_acquisition)]
    )
    if (
        archive_receipt["case_set_sha256"]
        != pins["e37_original_selected_support_and_reference_indices_sha256"]
    ):
        raise ValueError("Frozen native source receipt changed case selection")
    geom = limited_table(hist / "slides.parquet", wsi_paths, "path", GEOMETRY_COLUMNS)
    geom_by_path = {row["path"]: row for row in geom.to_pylist()}
    wanted = [geom_by_path[path]["id"] for path in wsi_paths]
    if (
        len(geom) != expected_n
        or len(geom_by_path) != expected_n
        or len(set(wanted)) != expected_n
    ):
        raise ValueError("Expected one raw geometry for each frozen archive bag")
    raw = limited_table(hist / "tiles.parquet", wanted, "slide_id", TILE_COLUMNS)
    ids = np.asarray(raw["slide_id"].to_pylist())
    numeric = {name: raw[name].combine_chunks().to_numpy() for name in TILE_COLUMNS[1:]}
    selected = []
    for spec, exact_n in zip(cases, earlier["bag_rows"], strict=True):
        alias = spec["alias"]
        case = refs_ordered[alias]
        geometry = geom_by_path[case["source_wsi_path"]]
        sid = geometry["id"]
        use = ids == sid
        (native,) = load_pinned(
            args.e37 / f"{alias}-wsi.private.json",
            archive_receipt["native_metadata_sha256"][alias],
        )
        selected.append(
            parity_bag(
                spec,
                base,
                exact_n,
                pairs[alias],
                case,
                {k: v[use] for k, v in numeric.items()},
                geometry,
                native,
            )
        )
    if (
        sum(len(a["z"]) for a in selected) != lock["source"]["expected_original_rows"]
        or raw.num_rows != lock["source"]["expected_original_rows"]
        or {(a["role"], a["pair"]) for a in selected}
        != {
            (role, pair)
            for role in lock["source"]["expected_pair_roles"]
            for pair in range(1, lock["source"]["expected_pair_count"] + 1)
        }
    ):
        raise ValueError(
            "Original whole-bag membership, table and paired coverage differ"
        )
    return selected


def direct_delta(z, drop):
    return float(np.mean(z[~drop]) - z.mean())


def global_deletion(z, observed, draws, rng, samples):
    k = int(observed.sum())
    kept = len(z) - k
    values = np.empty(draws)
    error = 0.0
    for i in range(draws):
        deleted = rng.choice(len(z), size=k, replace=False)
        values[i] = -z[deleted].sum() / kept
        if i in samples:
            drop = np.zeros(len(z), dtype=bool)
            drop[deleted] = True
            if drop.sum() != k:
                raise ValueError("Global assignment altered exact slide weight mass")
            error = max(error, abs(direct_delta(z, drop) - values[i]))
    return values, -z.sum() * k / (len(z) * kept), error


def block_deletion(xy, z, observed, draws, rng, samples):
    grid = (xy - xy.min(axis=0)) // STRIDE
    _, groups = np.unique(grid // 16, axis=0, return_inverse=True)
    sum_ = np.zeros(draws)
    direct = {sample: np.zeros(len(z), dtype=bool) for sample in samples}
    means = []
    fixed = {"all_retained": 0, "all_deleted": 0, "mixed": 0}
    counts = {
        "deletions_with_movable_block_membership": 0,
        "retained_with_movable_block_membership": 0,
    }
    for group in np.unique(groups):
        ix = np.flatnonzero(groups == group)
        loss = observed[ix]
        k = int(loss.sum())
        n = len(ix)
        means.append(float(z[ix].sum() * k / n))
        if k == 0:
            fixed["all_retained"] += 1
        elif k == n:
            fixed["all_deleted"] += 1
            sum_ += z[ix].sum()
            for drop in direct.values():
                drop[ix] = True
        else:
            fixed["mixed"] += 1
            counts["deletions_with_movable_block_membership"] += k
            counts["retained_with_movable_block_membership"] += n - k
            shuffled = rng.permuted(np.broadcast_to(loss, (draws, n)), axis=1)
            if not np.all(shuffled.sum(axis=1) == k):
                raise ValueError(
                    "Coarse spatial assignment changed exact block weight mass"
                )
            sum_ += shuffled @ z[ix]
            for i, drop in direct.items():
                drop[ix] = shuffled[i]
    k = int(observed.sum())
    kept = len(z) - k
    values = -sum_ / kept
    error = 0.0
    for i, drop in direct.items():
        if drop.sum() != k:
            raise ValueError("Coarse assignment changed exact slide weight mass")
        error = max(error, abs(direct_delta(z, drop) - values[i]))
    support = {
        "occupied_blocks": len(np.unique(groups)),
        "block_counts_by_assignment": fixed,
        **counts,
    }
    return values, -fsum(means) / kept, error, support


def compare_null(null, expected, actual, baseline):
    q = np.quantile(null, (0.025, 0.50, 0.975))
    tail = int(np.count_nonzero(null >= actual - 1e-14))
    return {
        "draws": len(null),
        "analytical_mean_delta": expected,
        "empirical_mean_delta": float(null.mean()),
        "observed_minus_expected_delta": actual - expected,
        "quantiles_025_50_975_delta": q.tolist(),
        "upward_tail_count": tail,
        "descriptive_plus_one_upward_tail": (tail + 1) / (1 + len(null)),
        "positive_index_draw_count": int(np.count_nonzero(baseline + null >= 0)),
    }


def replay(data, lock, rng_global, rng_spatial):
    z = data["z"] - data["z"].mean()
    overlap = data["overlap"]
    drop = overlap <= STRICT_GATE
    k = int(drop.sum())
    kept = len(z) - k
    if not kept:
        raise ValueError("Fixed rule removed the full original bag")
    baseline = data["baseline"]
    predicted = (z[~drop] + baseline).mean().item()
    delta = predicted - baseline
    check = abs(delta + fsum(z[drop]) / kept)
    draws = lock["replay"]["simulation_draws"]
    samples = (0, 1, 23, 997, draws - 1)
    global_, gmean, ge = global_deletion(z, drop, draws, rng_global, samples)
    spatial, smean, se, supporting = block_deletion(
        data["xy"], z, drop, draws, rng_spatial, samples
    )
    if max(check, ge, se) > TOL:
        raise ValueError(
            "Independent direct whole-bag arithmetic does not match the two replays"
        )
    result = {
        "alias": data["alias"],
        "role": data["role"],
        "pair": data["pair"],
        "original_tiles": len(z),
        "retained_tiles": kept,
        "deleted_tiles": k,
        "strict_equality_0_50_deleted_tiles": int(
            np.count_nonzero(overlap == STRICT_GATE)
        ),
        "retained_fraction": kept / len(z),
        "center_tissue_overlap_original_minimum": float(overlap.min()),
        "mean_centered_evidence_retained": float(z[~drop].mean()),
        "mean_centered_evidence_deleted": float(z[drop].mean()) if k else None,
        "original_L2_spacing_um_xy": data["mpp_xy"],
        "original_index": baseline,
        "strict_tissue_index": predicted,
        "observed_index_delta": delta,
        "corrected_error": bool(baseline < 0 <= predicted),
        "introduced_error": bool(predicted < 0 <= baseline),
        "count_matched_uniform_global_deletion": compare_null(
            global_, gmean, delta, baseline
        ),
        "count_matched_coarse_spatial_deletion": compare_null(
            spatial, smean, delta, baseline
        )
        | supporting,
        "direct_whole_bag_verification_max_absolute_error": max(
            check, ge, se, data["original_affine_normalization_error"]
        ),
        "archived_E37_prediction_absolute_parity_error": data[
            "archived_E37_prediction_absolute_parity_error"
        ],
    }
    return result, global_, spatial


def report_metrics(cases, results):
    grouped = {}
    for role in ("all", "case", "control"):
        selected = [
            (inp, out)
            for inp, out in zip(cases, results, strict=True)
            if role in ("all", inp["role"])
        ]
        truth = np.array([a["reference"] for a, _ in selected])
        baselines = np.array([a["baseline"] for a, _ in selected])
        neutral = np.array([r[0]["strict_tissue_index"] for _, r in selected])
        counts = {
            key: sum(x[0][key] for _, x in selected)
            for key in ("corrected_error", "introduced_error")
        }
        controls = {}
        for i, key in ((1, "uniform_global"), (2, "coarse_spatial")):
            shifts = np.stack([r[i] for _, r in selected], axis=1)
            pred = baselines + shifts
            abs_err = np.abs(pred - truth).mean(axis=1)
            controls[key] = {
                "MAE_quantiles_025_50_975": np.quantile(
                    abs_err, (0.025, 0.5, 0.975)
                ).tolist(),
                "mean_MAE": float(abs_err.mean()),
                "corrected_sign_count_by_simulation": np.bincount(
                    ((baselines < 0) & (pred >= 0)).sum(axis=1)
                ).tolist(),
                "introduced_sign_count_by_simulation": np.bincount(
                    ((baselines >= 0) & (pred < 0)).sum(axis=1)
                ).tolist(),
            }
        a = float(np.abs(baselines - truth).mean())
        b = float(np.abs(neutral - truth).mean())
        grouped[role] = {
            "selected_slides": len(selected),
            "baseline_MAE": a,
            "strict_tissue_MAE": b,
            "strict_minus_baseline_MAE": b - a,
            **counts,
            "matched_deletion": controls,
        }
    return grouped


def run(args):
    lock = load_pinned(args.lock, LOCK_SHA)
    case = get_inputs(args, lock)
    if args.check_only:
        print(
            "Exact raw keys, original gate and frozen baseline matched for all 6 bags and 51,372 rows."
        )
        return
    if args.output is None:
        raise ValueError("Expected a new durable or owner-only output")
    rng_global = np.random.default_rng(lock["replay"]["global_seed"])
    rng_spatial = np.random.default_rng(lock["replay"]["coarse_spatial_seed"])
    results = [replay(data, lock, rng_global, rng_spatial) for data in case]
    rows = [r[0] for r in results]
    by_pair = []
    for i in range(1, lock["source"]["expected_pair_count"] + 1):
        (miss,) = [r for r in rows if r["pair"] == i and r["role"] == "case"]
        (control,) = [r for r in rows if r["pair"] == i and r["role"] == "control"]
        by_pair.append(
            {
                "pair": i,
                "miss_minus_control_observed_index_delta": miss["observed_index_delta"]
                - control["observed_index_delta"],
            }
        )
    record = {
        "experiment": "E173",
        "analysis_lock_sha256": LOCK_SHA,
        "scope": lock["scope"],
        "original_tiles": sum(r["original_tiles"] for r in rows),
        "retained_tiles": sum(r["retained_tiles"] for r in rows),
        "deleted_tiles": sum(r["deleted_tiles"] for r in rows),
        "strict_equality_0_50_deleted_tiles": sum(
            r["strict_equality_0_50_deleted_tiles"] for r in rows
        ),
        "whole_bag_replay": rows,
        "paired_contrasts": by_pair,
        "selected_same_side_archive_metrics": report_metrics(case, results),
        "raw_materialized_columns": {
            "tiles": list(TILE_COLUMNS),
            "geometry": list(GEOMETRY_COLUMNS),
        },
        "raw_coordinates_and_reference_indices_embedded": False,
    }
    write_json(args.output, record)
    print(digest(args.output))


if __name__ == "__main__":
    os.umask(0o077)
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("lock", "e81", "e37", "e170-receipt", "raw-l2", "affine-receipt"):
        parser.add_argument(f"--{name}", type=Path, required=True)
    parser.add_argument("--check-only", action="store_true")
    parser.add_argument("--output", type=Path)
    run(parser.parse_args())
