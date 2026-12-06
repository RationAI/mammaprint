"""Evaluate frozen Bari scores on presealed nearby authored nucleus pairs."""

from __future__ import annotations

import argparse
from collections import defaultdict
from pathlib import Path

import numpy as np
import scipy
from scipy.optimize import linear_sum_assignment
from scipy.sparse import csr_matrix
from scipy.sparse.csgraph import maximum_bipartite_matching
from scipy.spatial.distance import cdist

from scripts.ml import audit_e310_bari_nucleus_centers as bari


LOCK_SHA = "0886adac3c10961fe7870f0df0a323855d31c3df18d1b611dfcd202a39c234de"


def retained_boxes(raw, field):
    groups = defaultdict(set)
    for row in raw:
        groups[tuple(row["native_l0_xyxy"])].add(row["class"])
    half_width = bari.CORE_UM / (2 * field["l0_pitch_xy"])
    x0, y0 = field["center_l0_xy"] - half_width
    x1, y1 = field["center_l0_xy"] + half_width
    boxes = defaultdict(list)
    for (a, b, c, d), labels in groups.items():
        if len(labels) == 1 and a >= x0 and b >= y0 and c <= x1 and d <= y1:
            key = (((a + c) / 2, (b + d) / 2), next(iter(labels)))
            boxes[key].append((a, b, c, d))
    selected = defaultdict(list)
    for index, (xy, label) in enumerate(
        zip(field["centers_l0"], field["labels"], strict=True)
    ):
        selected[tuple(xy), label].append(index)
    bari.check(
        {k: len(v) for k, v in selected.items()}
        == {k: len(v) for k, v in boxes.items()},
        "Original selected centers and retained rectangles differ",
    )
    return selected, boxes


def intersect(a, b):
    return max(a[0], b[0]) < min(a[2], b[2]) and max(a[1], b[1]) < min(a[3], b[3])


def minimum_distance_matching(distances, allowed, radius):
    n_tumor, n_comparator = distances.shape
    if not n_tumor or not n_comparator:
        return []
    # One extra unmatched tumor costs more than every possible valid edge combined.
    unmatched_cost = radius * (n_tumor + 1) + 1
    real_cost = np.where(allowed, distances, 2 * unmatched_cost)
    dummy_cost = np.full((n_tumor, n_tumor), unmatched_cost)
    rows, cols = linear_sum_assignment(np.hstack((real_cost, dummy_cost)))
    pairs = [
        (int(i), int(j)) for i, j in zip(rows, cols, strict=True) if j < n_comparator
    ]
    cardinality = maximum_bipartite_matching(csr_matrix(allowed), perm_type="column")
    bari.check(
        all(allowed[i, j] for i, j in pairs)
        and len(pairs) == np.count_nonzero(cardinality >= 0),
        "Minimum-distance matching disagrees with independent maximum support",
    )
    return pairs


def field_geometry(raw, field, radii):
    selected, boxes = retained_boxes(raw, field)
    tumor, comparator = bari.CLASSES
    both = {
        xy for xy, label in selected if label == tumor and (xy, comparator) in selected
    }
    keys = [
        sorted(key for key in selected if key[1] == label and key[0] not in both)
        for label in bari.CLASSES
    ]
    left, right = keys
    x, y = [np.asarray([xy for xy, _ in arm]).reshape(-1, 2) for arm in keys]
    distances = cdist(x * field["l0_pitch_xy"], y * field["l0_pitch_xy"])
    overlaps = np.asarray(
        [
            [any(intersect(a, b) for a in boxes[i] for b in boxes[j]) for j in right]
            for i in left
        ],
        dtype=bool,
    ).reshape(distances.shape)
    result = {
        "original_support": field["support"],
        "cross_label_centers_excluded": len(both),
        "cross_label_boxes_excluded": sum(
            len(v) for k, v in selected.items() if k[0] in both
        ),
        "same_label_repeated_boxes_collapsed": {
            label: sum(len(selected[k]) - 1 for k in arm)
            for label, arm in zip(bari.CLASSES, keys, strict=True)
        },
        "eligible_unambiguous_centers": dict(
            zip(bari.CLASSES, map(len, keys), strict=True)
        ),
        "radii_um": {},
    }
    for radius in radii:
        in_radius = distances <= radius
        pairs = minimum_distance_matching(distances, in_radius & ~overlaps, radius)
        spans = np.asarray([distances[i, j] for i, j in pairs])
        result["radii_um"][str(radius)] = {
            "pair_count": len(pairs),
            "candidate_edges_before_overlap_check": int(in_radius.sum()),
            "positive_area_overlap_edges_blocked": int((in_radius & overlaps).sum()),
            "distance_um": {
                "minimum": float(spans.min()),
                "median": float(np.median(spans)),
                "maximum": float(spans.max()),
                "total": float(spans.sum()),
            }
            if len(spans)
            else None,
            "pairs": [[selected[left[i]][0], selected[right[j]][0]] for i, j in pairs],
        }
    return result


def geometry(args, protocol, pins):
    fields = bari.e304_fields(args, pins)
    raw = bari.index_rows(
        bari.read(args.boxes, pins["e304_parsed_boxes_sha256"])["entries"],
        "public_qupath_entry",
    )
    seal = {
        "status": "geometry_only",
        "protocol_sha256": LOCK_SHA,
        "scipy_version": scipy.__version__,
        "fields": {
            str(entry): field_geometry(raw[entry]["boxes"], field, protocol["radii_um"])
            for entry, field in sorted(fields.items())
        },
    }
    return fields, seal


def discordance(tumor, comparator):
    return {
        "tumor_retained": int(tumor.sum()),
        "comparator_retained": int(comparator.sum()),
        "tumor_only": int((tumor & ~comparator).sum()),
        "comparator_only": int((comparator & ~tumor).sum()),
        "both": int((tumor & comparator).sum()),
        "neither": int((~tumor & ~comparator).sum()),
    }


def matched_metrics(values, pairs, cutoff, transfers):
    pairs = np.asarray(pairs, dtype=int).reshape(-1, 2)
    tumor, comparator = (values[pairs[:, index]].astype(float) for index in range(2))
    paired = tumor - comparator
    wins, ties, losses = (
        int(test.sum()) for test in (paired > 0, paired == 0, paired < 0)
    )
    all_pairs = tumor[:, None] - comparator[None, :]
    gate = discordance(tumor >= cutoff, comparator >= cutoff)
    gate["cutoff"] = cutoff
    transfer_gates = {}
    for target, point in transfers.items():
        threshold = point["cutoff"]
        strict = discordance(tumor > threshold, comparator > threshold)
        equality = [int((arm == threshold).sum()) for arm in (tumor, comparator)]
        transfer_gates[target] = {
            "cutoff": threshold,
            "strict": strict,
            "equality_counts": dict(zip(bari.CLASSES, equality, strict=True)),
            "fractional_tie_expected_retained_count": {
                label: strict[count] + equal * point["tie_fraction"]
                for label, count, equal in zip(
                    bari.CLASSES,
                    ("tumor_retained", "comparator_retained"),
                    equality,
                    strict=True,
                )
            },
        }
    return {
        "tumor_wins": wins,
        "ties": ties,
        "comparator_wins": losses,
        "matched_win_fraction_half_ties": (wins + ties / 2) / len(pairs)
        if len(pairs)
        else None,
        "all_pairs_auroc_on_matched_endpoints": (
            float(((all_pairs > 0).sum() + (all_pairs == 0).sum() / 2) / all_pairs.size)
            if all_pairs.size
            else None
        ),
        "e62_inclusive": gate,
        "e106_transfers": transfer_gates,
    }


def score(args, protocol, pins, fields, geometry_seal):
    inputs = protocol["inputs"]
    bari.check(
        bari.read(args.geometry_seal, args.geometry_seal_sha256) == geometry_seal,
        "Previously sealed geometry differs from current matched rows",
    )
    baseline = bari.read(args.e310_result, inputs["e310_public_result_sha256"])
    args.crop_manifest_sha256 = inputs["e310_crop_manifest_sha256"]
    args.blind_quality_sha256 = inputs["e310_blind_quality_sha256"]
    e62 = bari.read(args.e62, pins["e62_original_fixed_cutoff_lock_sha256"])
    e106 = bari.read(args.e106, pins["e106_source_transfer_lock_sha256"])
    bari.check(
        (args.crop_manifest_sha256, args.blind_quality_sha256)
        == (baseline["crop_manifest_sha256"], baseline["blind_quality_sha256"]),
        "Crop or quality-decision lineage differs from E310",
    )
    bari.check_handoff(args, pins, fields)
    scores, model_pins = bari.predictions(args, fields, pins)
    bari.check(model_pins == baseline["model_pins"], "Model identity changed from E310")
    result = {
        "experiment": "E319",
        "status": "completed",
        "protocol_sha256": LOCK_SHA,
        "geometry_seal_sha256": args.geometry_seal_sha256,
        "worker_sha256": bari.digest(Path(__file__).read_bytes()),
        "geometry_scipy_version": scipy.__version__,
        "original_e310_metrics_reproduced_exactly": True,
        "model_pins": model_pins,
        "fields": {},
    }
    for entry, channels in sorted(scores.items()):
        original = baseline["fields"][str(entry)]
        plans = geometry_seal["fields"][str(entry)]
        field_result = {k: v for k, v in plans.items() if k != "radii_um"}
        field_result["radii_um"] = {
            radius: {k: v for k, v in plan.items() if k != "pairs"} | {"channels": {}}
            for radius, plan in plans["radii_um"].items()
        }
        field_result["original_e310_all_core_auroc"] = {}
        for channel, values in channels.items():
            cutoff = e62["thresholds"][channel]
            transfers = e106["model_cutoffs"].get(channel, {}).get("targets", {})
            all_core = bari.layer_metrics(
                values, fields[entry]["labels"], cutoff, transfers
            )
            bari.check(
                all_core == original["channel_results"][channel],
                "E310 score replay changed",
            )
            field_result["original_e310_all_core_auroc"][channel] = all_core[
                "authored_class_center_auroc"
            ]
            for radius, plan in plans["radii_um"].items():
                field_result["radii_um"][radius]["channels"][channel] = matched_metrics(
                    values, plan["pairs"], cutoff, transfers
                )
        result["fields"][str(entry)] = field_result
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--stage", choices=("geometry", "score"), required=True)
    for name in (
        "lock",
        "e310-lock",
        "reference",
        "boxes",
        "output",
        "geometry-seal",
        "e310-result",
        "e307",
        "e308-structure",
        "crop-manifest",
        "e308-receipt",
        "blind-quality",
        "e62",
        "e106",
        "beetle-assets",
        "skrede-assets",
        "skrede-checkpoint",
    ):
        parser.add_argument(f"--{name}", type=Path)
    parser.add_argument("--geometry-seal-sha256")
    parser.add_argument("--threads", type=int, choices=(1, 2, 3, 4), default=4)
    args = parser.parse_args()
    protocol = bari.read(args.lock, LOCK_SHA)
    inputs = protocol["inputs"]
    bari.check(
        bari.digest(Path(bari.__file__).read_bytes()) == inputs["e310_worker_sha256"],
        "E310 worker changed",
    )
    pins = bari.read(args.e310_lock, inputs["e310_protocol_sha256"])["inputs"]
    fields, seal = geometry(args, protocol, pins)
    bari.write(
        args.output,
        seal if args.stage == "geometry" else score(args, protocol, pins, fields, seal),
    )


if __name__ == "__main__":
    main()
