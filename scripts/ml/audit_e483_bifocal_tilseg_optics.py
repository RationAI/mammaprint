"""Verify neutral exact optical model replays, then reveal scanner and plane roles."""

import argparse
import os
from pathlib import Path

import numpy as np

from scripts.ml import audit_e442_project_beetle_tilseg_shared_area as area
from scripts.ml import audit_e457_negative_support_sensitivity as prior
from scripts.ml import audit_e466_e461_class_transition_decomposition as transitions
from scripts.ml import prepare_e483_bifocal_tilseg_optics as prep
from scripts.ml import score_e483_bifocal_tilseg_optics as scoring


sha, pinned, require = prep.sha, prep.pinned, prep.require
CELLS = scoring.CELLS
CHANNELS = area.TILSEG_CHANNELS
GRIDS = {"E129_anchors": (0, 16), "central_grid": (16, CELLS)}


def raw(path, alias, digest):
    fp = path / (alias + ".til.npz")
    scoring.e420.read_private(fp, digest["sha256"], digest_only=True, limit=30_000)
    with np.load(fp, allow_pickle=False) as data:
        status, p = data["status"], data["probability"]
    require(
        status.shape == (CELLS,)
        and status.dtype == np.uint8
        and p.shape == (CELLS, 3)
        and p.dtype == np.float32
        and np.all((status == scoring.t416.SCORED) | (status == scoring.t416.BLANK))
        and np.all(np.isnan(p[status == scoring.t416.BLANK]))
        and scoring.old.tensor_sha(status) == digest["status_bytes_sha256"]
        and scoring.old.tensor_sha(p) == digest["raw_prob_bytes_sha256"],
        "Exact frozen optical score arrays changed",
    )
    scoring.original.valid_tile_prob(
        p[status == scoring.t416.SCORED],
        int(np.count_nonzero(status == scoring.t416.SCORED)),
    )
    return status, p


def verify_inputs(args):
    _, _, _ = prep.evidence()
    stage_roots = [args.root / f"{tag}-stage" for tag in ("first", "repeat")]
    model_roots = [args.root / f"{tag}-model" for tag in ("first", "repeat")]
    files = ("manifest.private.json", "staging-proof.private.json")
    stage_shas = {filename: sha(stage_roots[0] / filename) for filename in files}
    for folder in stage_roots:
        scoring.e420.private_directory(folder)
        for filename, digest in stage_shas.items():
            scoring.e420.read_private(folder / filename, digest, digest_only=True)
    stage = pinned(stage_roots[0] / files[1], stage_shas[files[1]], private=True)
    manifest = pinned(stage_roots[0] / files[0], stage_shas[files[0]], private=True)
    keys = manifest["staged_RGB_sha256"]
    require(
        stage["experiment"] == manifest["experiment"] == "E483"
        and stage["protocol_sha256"] == manifest["protocol_sha256"] == prep.PROTOCOL_SHA
        and stage["worker_sha256"] == sha(Path(prep.__file__))
        and stage["pre_scoring_optical_and_original_z0_gate"].keys()
        == prep.optics.SCANNERS.keys()
        and stage["neutral_manifest_sha256"] == stage_shas[files[0]]
        and stage["geometry_plan_sha256"] == manifest["source_plan_sha256"]
        and stage["network_or_model_calls"] == 0
        and stage["literal_native_polygon_validation_color_vectors"] == 1600
        and manifest["scanner_z_or_source_labels_present"] is False
        and len(keys) == 10,
        "The original independent optical stage was not sealed",
    )
    scorefile = "score-receipt.private.json"
    score_sha = sha(model_roots[0] / scorefile)
    for root in model_roots:
        scoring.e420.private_directory(root)
        scoring.e420.read_private(root / scorefile, score_sha, digest_only=True)
        require(
            {p.name for p in root.iterdir()}
            == {scorefile, *(a + ".til.npz" for a in keys)},
            "The exact TILseg optical score inventory changed",
        )
    rule = pinned(model_roots[0] / scorefile, score_sha, private=True)
    receipts = rule["score_files_by_opaque_alias"]
    require(
        rule["experiment"] == "E483"
        and rule["worker_sha256"] == sha(Path(scoring.__file__))
        and rule["protocol_sha256"] == prep.PROTOCOL_SHA
        and rule["causal_optical_labels_or_roles_opened"] is False
        and rule["neutral_manifest_sha256"] == stage_shas[files[0]]
        and rule["optical_and_native_support_stage_proof_sha256"]
        == stage_shas[files[1]]
        and rule["E470_worker_sha256"] == scoring.E470_WORKER_SHA
        and set(receipts) == set(keys)
        and rule["total_tiles"] == 10 * CELLS,
        "Frozen original E415 scoring or role isolation differs",
    )
    for stage_folder, model_folder in zip(stage_roots, model_roots, strict=True):
        require(
            {p.name for p in (stage_folder / "rgb").iterdir()}
            == {a + ".npy" for a in keys},
            "Original exact staged array count differs",
        )
        for alias, item in receipts.items():
            require(
                item["input_RGB_sha256"] == keys[alias],
                "Original RGB manifest mismatch",
            )
            scoring.e420.read_private(
                stage_folder / "rgb" / (alias + ".npy"),
                keys[alias],
                digest_only=True,
                limit=10_000_000,
            )
            raw(model_folder, alias, item)
    return stage, stage_shas, score_sha, rule


def counts(status_by_alias):
    masks = [array == scoring.t416.SCORED for array in status_by_alias.values()]
    fixed = np.logical_and.reduce(masks)
    return fixed, {
        key: {
            "nominal_cells": hi - lo,
            "global_common_nonblank_cells": int(np.count_nonzero(fixed[lo:hi])),
            "nonblank_per_opaque_plane": {
                alias: int(np.count_nonzero(status[lo:hi] == scoring.t416.SCORED))
                for alias, status in status_by_alias.items()
            },
        }
        for key, (lo, hi) in GRIDS.items()
    }


def close(args):
    stage, stages, score_sha, scores = verify_inputs(args)
    acquisitions = []
    for tag in ("first", "repeat"):
        snapshot = {
            alias: raw(args.root / f"{tag}-model", alias, receipt)[0]
            for alias, receipt in scores["score_files_by_opaque_alias"].items()
        }
        support, by_grid = counts(snapshot)
        acquisitions.append(
            {
                "global_common_cell_bitmap_sha256": scoring.old.tensor_sha(support),
                "grids": by_grid,
            }
        )
    require(
        acquisitions[0] == acquisitions[1],
        "Two neutral exact common-area calculations differ",
    )
    print(
        prep.write(
            args.out,
            {
                "experiment": "E483",
                "protocol_sha256": prep.PROTOCOL_SHA,
                "worker_sha256": sha(Path(__file__)),
                "geometry_plan_sha256": stage["geometry_plan_sha256"],
                "independent_exact_optical_TILseg_replay_receipt_sha256": score_sha,
                "exact_stage_private_document_sha256": stages,
                "paired_replays_RGB_array_pairs": 10,
                "paired_replays_model_raw_score_archive_pairs": 10,
                "scanner_and_optical_outcome_roles_unopened": True,
                **acquisitions[0],
            },
        )
    )


def fraction_stats(raw_scores, fixed):
    weights = fixed.astype(object)
    n = int(fixed.sum())
    stats, epi = area.weighted(raw_scores, weights, n, CHANNELS, (0,))
    return stats, {"soft": epi[0], "hard": epi[1]}


def by_grid(planes, shared):
    rows = {}
    within = np.logical_and.reduce(
        [pair[0] == scoring.t416.SCORED for pair in planes.values()]
    )
    for g, (lo, hi) in GRIDS.items():
        scope, fixed = slice(lo, hi), shared[lo:hi]
        n = int(fixed.sum())
        prepared = {z: p[scope] for z, (_, p) in planes.items()}
        outputs = {str(z): fraction_stats(p, fixed) for z, p in prepared.items()}
        endpoints = {z: {"tilseg": v[1]} for z, v in outputs.items()}
        base = outputs["0"][0]
        weights = {(int(pos), 0): 1 for pos in np.flatnonzero(fixed)}
        by_offset = {}
        for z, raw_scores in prepared.items():
            delta = None
            if z and n:
                delta = transitions.decomposition(
                    prepared[0][:, None, :],
                    raw_scores[:, None, :],
                    weights,
                    dict(reversed(list(weights.items()))),
                    CHANNELS,
                    (0,),
                    {"baseline": endpoints["0"], **endpoints},
                    "tilseg",
                    str(z),
                )
                delta["common_equal_area_cells"] = int(
                    delta.pop("fixed_area_tick_squared")
                )
                delta["hard_baseline_row_to_offset_column_cells"] = {
                    source: {target: int(count) for target, count in row.items()}
                    for source, row in delta.pop(
                        "hard_baseline_row_to_dose_column_tick_squared"
                    ).items()
                }
            absolute, epi = outputs[str(z)]
            change = {
                label: {
                    name: (
                        None
                        if not n or base[key][name] <= 0
                        else (absolute[key][name] - base[key][name]) / base[key][name]
                    )
                    for name in CHANNELS
                }
                for label, key in (
                    ("soft_relative_to_z0", "raw_channel_means"),
                    ("hard_relative_to_z0", "raw_leading_class_fraction"),
                )
            }
            by_offset[str(z)] = {
                "nonblank_before_intersection": int(
                    np.count_nonzero(planes[z][0][scope] == scoring.t416.SCORED)
                ),
                "absolute_fraction_by_class_on_global_common_area": absolute,
                "exact_epithelial_on_global_common_area": {
                    k: prior.serial(v) for k, v in epi.items()
                },
                "changes_and_transitions_from_same_scanner_z0": delta,
                "relative_fraction_changes_from_same_scanner_z0": change,
            }
        rows[g] = {
            "declared_common_physical_cells": hi - lo,
            "all_scanner_plane_common_nonblank_cells": n,
            "within_scanner_intersection_nonblank_cells": int(within[scope].sum()),
            "reference_cell_area_um2": (prep.PITCH * prep.SIDE) ** 2,
            "exposures_by_measured_z_relative_um": by_offset,
        }
    return rows


def release(args):
    proof = pinned(args.seal, args.seal_sha, private=True)
    stage, stages, score_sha, raw_receipt = verify_inputs(args)
    require(
        proof["experiment"] == "E483"
        and proof["protocol_sha256"] == prep.PROTOCOL_SHA
        and proof["worker_sha256"] == sha(Path(__file__))
        and proof["scanner_and_optical_outcome_roles_unopened"] is True
        and proof["exact_stage_private_document_sha256"] == stages
        and proof["independent_exact_optical_TILseg_replay_receipt_sha256"] == score_sha
        and proof["geometry_plan_sha256"] == stage["geometry_plan_sha256"],
        "Original two-role-neutral sealed validations changed before role release",
    )
    scores = {
        alias: raw(args.root / "first-model", alias, receipt)
        for alias, receipt in raw_receipt["score_files_by_opaque_alias"].items()
    }
    fixed, inventory = counts({k: v[0] for k, v in scores.items()})
    require(
        scoring.old.tensor_sha(fixed) == proof["global_common_cell_bitmap_sha256"]
        and proof["grids"] == inventory,
        "Frozen common-measured support differs",
    )
    plan = pinned(args.plan, proof["geometry_plan_sha256"], private=True)
    names = {(m["scanner"], m["z_um"]): m["alias"] for m in plan["role_map_private"]}
    require(
        plan["experiment"] == "E483"
        and plan["protocol_sha256"] == prep.PROTOCOL_SHA
        and plan["geometry_locked_without_plane_decode_or_model_fit"]
        and set(names.values()) == set(scores)
        and {k[0] for k in names} == set(prep.optics.SCANNERS)
        and len(names) == 10,
        "The original optical dose crosswalk is not intact",
    )
    e126, _, _ = prep.evidence()
    result = {}
    for scanner in prep.optics.SCANNERS:
        planes = {z: scores[names[scanner, z]] for z in prep.Z}
        result[scanner] = {
            "grids": by_grid(planes, fixed),
            "verified_E126_native_phase_peak_context": stage[
                "pre_scoring_optical_and_original_z0_gate"
            ][scanner]["original_E126_drift"],
            "original_E126_central_native_Sobel_ratio": {
                str(int(row["z_relative_um"])): row["sobel_relative_to_z0"]
                for row in e126["profiles"][scanner]["optical_planes"]
                if row["z_relative_um"] in prep.Z
            },
        }
    print(
        prep.write(
            args.out,
            {
                "experiment": "E483",
                "protocol_sha256": prep.PROTOCOL_SHA,
                "reproduced_role_neutral_seal_sha256": args.seal_sha,
                "verified_original_z0_and_phase_context": True,
                "defined_axial_z_offsets_relative_to_scanner_nominal_zero_um": list(
                    prep.Z
                ),
                "independent_E129_literal_native_color_checks_per_pass": 1600,
                "no_optical_plane_adjustment_applied": True,
                "optical_TILseg": result,
            },
        )
    )


def main():
    os.umask(0o077)
    parser = argparse.ArgumentParser(description=__doc__)
    subs = parser.add_subparsers(dest="phase", required=True)
    neutral = subs.add_parser("close")
    paired = subs.add_parser("release")
    for command in (neutral, paired):
        for name in ("root", "out"):
            command.add_argument(f"--{name}", type=Path, required=True)
    for name in ("plan", "seal"):
        paired.add_argument(f"--{name}", type=Path, required=True)
    paired.add_argument("--seal-sha", required=True)
    args = parser.parse_args()
    (close if args.phase == "close" else release)(args)


if __name__ == "__main__":
    main()
