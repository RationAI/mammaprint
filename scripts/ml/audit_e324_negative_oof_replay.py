"""Seal and replay the four original E322 negative OOF comparison pairs."""

from __future__ import annotations

import argparse
import importlib.util
import os
from pathlib import Path
from zipfile import ZipFile

import numpy as np
from threadpoolctl import threadpool_limits

from scripts.ml import audit_e283_matched_high_cancer as match
from scripts.ml import audit_e296_matched_oof_controls as historical
from scripts.ml.audit_e265_mask_only_localization import apply_direct
from scripts.ml.audit_e269_matched_mask_evidence import phase_groups, spatial_plan
from scripts.ml.e180_tissue_membership_contract import coordinate_digest, native_keys


ROOT = historical.REPORT
LOCK = ROOT / "e324-negative-oof-replay-lock.json"
LOCK_SHA = "734a5040bd944c9d060669249422d1add4020414f50d2538996fb10fd10c727d"
ROLES = ("miss", "control")
PHASES = match.PHASES
TOL = historical.TOL
read = historical.json_read
write = historical.json_write
pin = historical.verify_pin
require = historical.require
sha = historical.sha


def alias(index, role):
    return f"pair-{index:02d}-{role}"


def bind(lock, args):
    pins = lock["inputs"]
    selected = read(pin(args.selection, pins["e322_selection"], "E322 selection", True))
    inventory = read(pin(args.assets, pins["e322_assets"], "E322 assets", True))
    require(
        inventory["selection_sha256"] == pins["e322_selection"]
        and inventory["scope_lock_sha256"]
        == selected["scope_lock_sha256"]
        == pins["e322_lock"],
        "E322 nomination and inventory receipts disagree",
    )
    pairs = selected["private_pairs"]["nominated"]
    require(
        len(pairs) == 4 and len({pair["fold"] for pair in pairs}) == 4,
        "Expected four frozen folds",
    )
    rows = {
        alias(i, role): {**pair["rows"][role], "role": role, "fold": pair["fold"]}
        for i, pair in enumerate(pairs, 1)
        for role in ROLES
    }
    assets = {alias(a["nomination"], a["arm"]): a for a in inventory["assets"]}
    require(
        len(assets) == len(inventory["assets"]) == 8
        and set(rows) == set(assets)
        and len({r["family"] for r in rows.values()}) == 8
        and len({r["slide"] for r in rows.values()}) == 8,
        "Expected eight distinct sealed families and assets",
    )
    for key, row in rows.items():
        a = assets[key]
        require(
            Path(a["artifact_uri"]).name == f"{row['slide']}.parquet"
            and row["count"]
            == a["expected_original_coordinate_rows"]
            == a["original_coordinates_present_in_production_mask_table"]
            and a["historical_listed_bytes"] > 0,
            "The exact asset does not bind to the frozen nomination",
        )
    return rows, assets


def matched(xy, mpp, tissue, masks):
    result = {}
    for phase, spatial in zip(PHASES, spatial_plan(xy, mpp, tissue), strict=True):
        info, groups = phase_groups(*spatial)
        pairs, blocks, metrics = match.match_phase(tissue, masks, info, groups)
        require(len(pairs) == metrics["matched_pairs"], "Match count changed")
        result[phase] = (pairs, blocks, metrics)
    return result


def prepare(lock, args, rows, assets):
    pins = lock["inputs"]
    e322 = read(
        pin(
            ROOT / "e322-negative-oof-joint-matching-lock.json",
            pins["e322_lock"],
            "E322 lock",
        )
    )
    paths = read(pin(args.e322_paths, pins["e322_paths"], "E322 paths", True))
    receipt = read(
        pin(
            Path(paths["e291_receipt"]),
            e322["pins"]["e291_receipt"],
            "E291 cache receipt",
        )
    )
    cache = receipt["source_sha256"]
    helper = pin(
        args.geometry_reader, pins["e265_geometry_reader"], "E265 cache reader"
    )
    spec = importlib.util.spec_from_file_location("e324_e265_cache", helper)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    base = Path(paths["original_tiling"])
    production = Path(paths["production_scan"])
    slide_path = pin(
        base / "slides.parquet", cache["original_tiling_slides"], "original slide table"
    )
    names = {r["slide"] for r in rows.values()}
    table = historical.pq.read_table(slide_path, columns=["path"])
    ids = {Path(p).stem: p for p in table["path"].to_pylist() if Path(p).stem in names}
    require(
        set(ids) == names and len(set(ids.values())) == 8,
        "Missing original slide locators",
    )
    original = module.scored_rows(
        base,
        cache["original_tiling_slides"],
        cache["original_tiling_tiles"],
        list(ids.values()),
        ("tissue_overlap",),
    )
    scored = module.scored_rows(
        production,
        cache["original_production_scan_slides"],
        cache["original_production_scan_tiles"],
        list(ids.values()),
        ("epithelium_overlap", "cancer_overlap", "tissue_overlap"),
    )
    arrays, ready = {}, {}
    for key, row in rows.items():
        path = ids[row["slide"]]
        raw_meta, raw = original[path]
        mask_meta, mask = scored[path]
        xy = np.asarray(sorted(raw), dtype=np.int64)
        tissue = np.asarray([raw[tuple(k)][0] for k in xy])
        vals = np.asarray([mask.get(tuple(k), [np.nan] * 3) for k in xy])
        mpp = np.asarray([raw_meta["mpp_x"], raw_meta["mpp_y"]])
        require(
            len(xy) == row["count"]
            and coordinate_digest(native_keys(xy))
            == assets[key]["expected_original_coordinate_sha256"]
            and np.array_equal(tissue, vals[:, 2])
            and np.all(np.isfinite(vals) & (vals >= 0) & (vals <= 1))
            and np.max(np.abs(mpp - [mask_meta["mpp_x"], mask_meta["mpp_y"]])) <= 0.002,
            "Cached native coordinates, original tissue or mask scores changed",
        )
        for field, value in (
            ("xy", xy),
            ("tissue", tissue),
            ("mpp", mpp),
            ("masks", vals[:, :2]),
        ):
            arrays[f"{key}_{field}"] = value
        support = {}
        for phase, (pairs, blocks, metrics) in matched(
            xy, mpp, tissue, vals[:, :2]
        ).items():
            arrays[f"{key}_{phase}_pairs"] = pairs
            arrays[f"{key}_{phase}_blocks"] = blocks
            support[phase] = {
                k: metrics[k]
                for k in (
                    "matched_pairs",
                    "matched_blocks",
                    "full_bag_target_rows",
                    "full_bag_comparator_rows",
                )
            }
        ready[key] = {
            "original_rows": len(xy),
            "finite_production_score_rows": len(vals),
            "support": support,
        }
    args.output.mkdir(mode=0o700)
    seal_file = args.output / "geometry.private.npz"
    with seal_file.open("xb") as stream:
        np.savez_compressed(stream, **arrays)
    seal_file.chmod(0o400)
    write(
        args.output / "readiness.json",
        {
            "experiment": "E324",
            "stage": "pre_embedding_mask_only",
            "lock_sha256": LOCK_SHA,
            "selection_sha256": pins["e322_selection"],
            "assets_sha256": pins["e322_assets"],
            "geometry_sha256": sha(seal_file),
            "bags": ready,
            "embedding_bodies_opened": 0,
        },
    )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--stage", choices=("prepare", "assess", "synthetic"), required=True
    )
    parser.add_argument("--lock", type=Path, default=LOCK)
    for name in (
        "selection",
        "assets",
        "e322-paths",
        "geometry-reader",
        "output",
        "sealed",
        "transport",
        "head-dir",
        "e14",
        "roster",
        "e130-scores",
    ):
        parser.add_argument(f"--{name}", type=Path)
    parser.add_argument("--readiness-sha256")
    args = parser.parse_args()
    lock = read(pin(args.lock, LOCK_SHA, "E324 protocol"))
    pin(Path(match.__file__), lock["inputs"]["e283_worker"], "E283 matching worker")
    pin(Path(historical.__file__), lock["inputs"]["e296_worker"], "E296 replay worker")
    os.umask(0o077)
    if args.stage == "synthetic":
        synthetic()
        return
    rows, assets = bind(lock, args)
    if args.stage == "prepare":
        prepare(lock, args, rows, assets)
    else:
        assess(lock, args, rows, assets)


def load_heads(lock, args):
    pins = lock["inputs"]
    reference = read(
        pin(
            ROOT / "e296-matched-oof-control-replay-lock.json",
            pins["e296_lock"],
            "E296 lock",
        )
    )["inputs_sha256"]
    paths = {
        "e105_bank": args.head_dir / "heads.npz",
        "e105_manifest": args.head_dir / "manifest.json",
        "e105_fold_audit": args.head_dir / "head_fold_audit.csv",
        "e14": args.e14,
        "roster": args.roster,
    }
    paths = {key: pin(path, reference[key], key, True) for key, path in paths.items()}
    heads = historical.verified_heads(paths, reference)
    with ZipFile(
        pin(args.e130_scores, pins["e130_scores"], "frozen E130", True)
    ) as archive:
        for name, old in (
            ("labels", "target"),
            ("families", "families"),
            ("folds", "folds"),
        ):
            require(
                np.array_equal(
                    historical.head_prefix(archive, name, historical.TRAIN), heads[old]
                ),
                "Frozen E130 training label, family, or fold differs",
            )
        scores = historical.head_prefix(archive, "scores", historical.TRAIN)[:, 0]
    replay = np.empty(historical.TRAIN, dtype=np.float64)
    for fold in historical.FOLDS:
        held = heads["folds"] == fold
        replay[held] = (
            heads["means"][held].astype(np.float64) @ heads["weights"][fold - 1]
            + heads["intercepts"][fold - 1]
        )
    parity = float(np.max(np.abs(scores - replay)))
    require(
        parity <= TOL and np.array_equal(scores >= 0, replay >= 0),
        "Original E105 heads do not reproduce raw E130 held scores",
    )
    return heads, scores, parity


def open_seal(args, rows, assets):
    ready = read(
        pin(
            args.sealed / "readiness.json",
            args.readiness_sha256,
            "E324 readiness",
            True,
        )
    )
    geo = pin(
        args.sealed / "geometry.private.npz",
        ready["geometry_sha256"],
        "E324 geometry",
        True,
    )
    require(
        ready["embedding_bodies_opened"] == 0
        and ready["lock_sha256"] == LOCK_SHA
        and ready["stage"] == "pre_embedding_mask_only"
        and ready["selection_sha256"] == sha(args.selection)
        and ready["assets_sha256"] == sha(args.assets)
        and set(ready["bags"]) == set(rows),
        "Invalid pre-embedding geometry seal",
    )
    verified = {}
    with np.load(geo, allow_pickle=False) as g:
        for key in rows:
            xy, tissue, mpp, masks = (
                g[f"{key}_{field}"] for field in ("xy", "tissue", "mpp", "masks")
            )
            require(
                coordinate_digest(native_keys(xy))
                == assets[key]["expected_original_coordinate_sha256"],
                "Sealed coordinate digest differs",
            )
            phases = matched(xy, mpp, tissue, masks)
            for phase, (pairs, blocks, metrics) in phases.items():
                require(
                    np.array_equal(pairs, g[f"{key}_{phase}_pairs"])
                    and np.array_equal(blocks, g[f"{key}_{phase}_blocks"])
                    and all(
                        metrics[k] == n
                        for k, n in ready["bags"][key]["support"][phase].items()
                    ),
                    "Sealed matched membership fails independent reconstruction",
                )
            verified[key] = (xy, tissue, masks, phases)
    return ready, verified


def transport_files(path, assets, request_sha256):
    historical.private_file(path)
    receipt = read(path)
    require(
        receipt["request_sha256"] == request_sha256,
        "Transport receipt was not issued for the exact E322 asset request",
    )
    results = receipt["results"]
    by_key = {alias(row["nomination"], row["arm"]): row for row in results}
    require(
        len(results) == len(by_key) == 8 and set(by_key) == set(assets),
        "Transport receipt must cover the eight exact E322 rows",
    )
    require(
        receipt["scope_bytes"]
        == sum(a["historical_listed_bytes"] for a in assets.values()),
        "Transport receipt byte scope differs",
    )
    for key, row in by_key.items():
        checksum = row["sha256"]
        require(
            row["basename"] == f"{key}.parquet"
            and row["status"] == "verified_body"
            and row["bytes_read"] == assets[key]["historical_listed_bytes"]
            and len(checksum) == 64
            and all(c in "0123456789abcdef" for c in checksum),
            "Transport row does not match the fixed alias and historical bytes",
        )
    return by_key


def numerics(raw, w, b, pairs, blocks, tissue, cancer):
    baseline, affine = apply_direct(np.zeros(len(raw), dtype=bool), raw, w, b)
    evidence = raw @ w + b
    centered = evidence - evidence.mean()
    bound = historical.float32_projection_bound(raw, w, b)
    require(
        abs(evidence.mean() - affine) <= TOL and abs(baseline - affine) <= bound,
        "Direct original float32 pooling and affine ledger disagree",
    )
    return baseline, match.score_phase(
        {"x": raw, "w": w, "b": b, "sign": -1},
        baseline,
        affine,
        centered,
        pairs,
        blocks,
        tissue,
        cancer,
        bound,
    )


def phase_summary(all_results, phase):
    all_roles = {}
    for role in ROLES:
        rows = [all_results[alias(i, role)][phase] for i in range(1, 5)]
        supported = [row for row in rows if row is not None]
        summary = {
            "bags": len(rows),
            "supported_bags": len(supported),
            "matched_pairs": sum(row["matched_pairs"] for row in supported),
        }
        if supported:
            effects = [row["values"] for row in supported]

            def median(values):
                return float(np.median(values))

            summary |= {
                "median_raw_target_minus_comparator_evidence": median(
                    [x["raw_target_minus_comparator_evidence"] for x in effects]
                ),
                "target_raw_evidence_below_comparator": sum(
                    x["raw_target_minus_comparator_evidence"] < 0 for x in effects
                ),
                "median_assay_signed_target_minus_comparator_removal_shift": median(
                    [
                        x["assay_signed_target_minus_comparator_removal_shift"]
                        for x in effects
                    ]
                ),
                "target_removal_toward_and_better": sum(
                    x["arms"]["target"]["assay_signed_index_shift"] > 0
                    and x["assay_signed_target_minus_comparator_removal_shift"] > 0
                    for x in effects
                ),
                "arms": {
                    arm: {
                        "median_raw_shift": median(
                            [x["arms"][arm]["raw_index_shift"] for x in effects]
                        ),
                        "median_signed_shift": median(
                            [
                                x["arms"][arm]["assay_signed_index_shift"]
                                for x in effects
                            ]
                        ),
                        "toward_recorded_sign": sum(
                            x["arms"][arm]["assay_signed_index_shift"] > 0
                            for x in effects
                        ),
                        "sign_crossings": sum(
                            x["arms"][arm]["sign_changed"] for x in effects
                        ),
                    }
                    for arm in ("target", "comparator")
                },
            }
        all_roles[role] = summary
    paired = []
    for i in range(1, 5):
        a, b = (all_results[alias(i, role)][phase] for role in ROLES)
        if a is None or b is None:
            continue
        a, b = a["values"], b["values"]
        paired.append(
            {
                "miss": match.direction(a),
                "control": match.direction(b),
                "miss_minus_control_raw_evidence_contrast": a[
                    "raw_target_minus_comparator_evidence"
                ]
                - b["raw_target_minus_comparator_evidence"],
                "miss_minus_control_signed_removal_advantage": a[
                    "assay_signed_target_minus_comparator_removal_shift"
                ]
                - b["assay_signed_target_minus_comparator_removal_shift"],
                "miss_crossings": {
                    arm: x["sign_changed"] for arm, x in a["arms"].items()
                },
                "control_crossings": {
                    arm: x["sign_changed"] for arm, x in b["arms"].items()
                },
            }
        )
    return all_roles | {
        "fully_supported_matched_slide_pairs": len(paired),
        "paired_direction_rows": paired,
    }


def assess(lock, args, rows, assets):
    ready, geometry = open_seal(args, rows, assets)
    received = transport_files(args.transport, assets, lock["inputs"]["e322_assets"])
    results, max_error = {}, 0.0
    with threadpool_limits(2, user_api="blas"):
        heads, raw_e130, reference_error = load_heads(lock, args)
        for key, row in rows.items():
            i, fold = row["ordinal"], row["fold"]
            wrong = row["role"] == "miss"
            require(
                row["slide"] == heads["slides"][i]
                and row["family"] == heads["families"][i]
                and fold == int(heads["folds"][i])
                and row["count"] == int(heads["counts"][i])
                and heads["target"][i] <= -0.30
                and bool(raw_e130[i] >= 0) == wrong,
                "The E322 role fails original raw E130 held-score lineage",
            )
            xy, tissue, masks, phases = geometry[key]
            receipt = received[key]
            bag = historical.original_bag(
                args.transport.parent / receipt["basename"],
                receipt["bytes_read"],
                xy,
                heads["means"][i],
            )
            require(
                bag.source_sha256 == receipt["sha256"],
                "Embedding digest differs from transport",
            )
            raw = bag.raw[bag.order]
            results[key] = {}
            for phase, (pairs, blocks, _) in phases.items():
                intact, values = numerics(
                    raw,
                    heads["weights"][fold - 1],
                    heads["intercepts"][fold - 1],
                    pairs,
                    blocks,
                    tissue,
                    masks[:, 1],
                )
                error = abs(intact - raw_e130[i])
                require(
                    error <= TOL and bool(intact >= 0) == wrong,
                    "Exact bag does not reproduce original raw E130 held score",
                )
                max_error = max(max_error, error)
                results[key][phase] = (
                    None
                    if values is None
                    else {"matched_pairs": len(pairs), "values": values}
                )
    args.output.mkdir(mode=0o700)
    write(
        args.output / "results.json",
        {
            "experiment": "E324",
            "scope": lock["scope"],
            "lock_sha256": LOCK_SHA,
            "worker_sha256": sha(Path(__file__)),
            "pre_embedding_geometry_sha256": ready["geometry_sha256"],
            "verified_original_embedding_bodies": len(results),
            "verified_original_embedding_bytes": sum(
                x["bytes_read"] for x in received.values()
            ),
            "training_raw_head_vs_E130_max_abs_error": reference_error,
            "eight_intact_bag_E130_max_abs_error": max_error,
            "phases": {phase: phase_summary(results, phase) for phase in PHASES},
        },
    )
    write(
        args.output / "comparisons.private.json",
        {
            "experiment": "E324",
            "scope": "Owner-private numerical comparisons only",
            "bags": {
                key: {
                    "original_fold": rows[key]["fold"],
                    "role": rows[key]["role"],
                    "phases": phases,
                }
                for key, phases in results.items()
            },
        },
    )


def synthetic():
    w, b = np.ones(1), 0.0
    pairs, blocks = np.array([[0, 1]]), np.array([0])
    tissue, cancer = np.ones(4), np.full(4, 0.95)
    positive = np.array([[0.8], [-0.4], [-0.1], [-0.1]], dtype=np.float32)
    a, ea = numerics(positive, w, b, pairs, blocks, tissue, cancer)
    b, eb = numerics(-positive, w, b, pairs, blocks, tissue, cancer)
    require(
        a > 0 > b
        and ea["arms"]["target"]["sign_changed"]
        and eb["arms"]["target"]["sign_changed"]
        and not ea["arms"]["comparator"]["sign_changed"]
        and not eb["arms"]["comparator"]["sign_changed"]
        and ea["arms"]["target"]["assay_signed_index_shift"] > 0
        and eb["arms"]["target"]["assay_signed_index_shift"] < 0,
        "Synthetic miss correction, control error, or signed orientation changed",
    )
    print(
        "Synthetic negative miss correction and correct-control introduction both verified."
    )


if __name__ == "__main__":
    main()
