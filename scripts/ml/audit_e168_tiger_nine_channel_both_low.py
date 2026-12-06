"""Split both-low TMEseg pixels into another named gate or no class at the gate."""

import argparse
import os
from math import fsum, log
from pathlib import Path
from statistics import fmean

import numpy as np

from scripts.ml.audit_e158_tiger_regional_compartments import (
    CLASSES,
    load_frozen_probabilities,
)
from scripts.ml.audit_e161_tiger_held_regions import context_stable, digest, write_json
from scripts.ml.audit_e162_tiger_blinded_regions import read_verified, rectangle
from scripts.ml.audit_e163_tiger_l2_footprints import load_support
from scripts.ml.run_e168_tiger_all_channels import LOCK_SHA, original_npz
from scripts.preprocessing.acquire_e161_tiger_roi_pairs import load_pinned


THRESHOLD = 0.50


def mean_metrics(probability, maximum, margin, entropy, selected, labels):
    if not np.any(selected):
        return None
    data = probability[:, selected]
    means = data.mean(axis=1, dtype=np.float64)
    independent = [fsum(row.tolist()) / len(row) for row in data]
    if not np.allclose(independent, means, rtol=0, atol=1e-13):
        raise ValueError("Independent conditional class means differ")
    return {
        "mean_per_class": dict(zip(labels, means.tolist(), strict=True)),
        "mean_max_probability": float(maximum[selected].mean(dtype=np.float64)),
        "median_max_probability": float(np.median(maximum[selected])),
        "mean_winner_runner_up_margin": float(margin[selected].mean(dtype=np.float64)),
        "mean_normalized_Shannon_entropy": float(
            entropy[selected].mean(dtype=np.float64)
        ),
    }


def split_scores(data, labels):
    if data.shape[0] != 9 or not np.isfinite(data).all():
        raise ValueError(
            "Common support must contain only available native nine-class scores"
        )
    n = data.shape[1]
    joint = (data[1] < THRESHOLD) & (data[2] < THRESHOLD)
    prob = data[:, joint].astype(np.float64)
    maxima = prob.max(axis=0)
    winner = prob.argmax(axis=0)
    gated = maxima >= THRESHOLD
    none_at_gate = ~gated
    if int(np.count_nonzero(joint)) != n - int(
        np.count_nonzero((data[1] >= THRESHOLD) | (data[2] >= THRESHOLD))
    ):
        raise ValueError("Independent both-low denominator differs")
    if np.any(np.isin(winner[gated], (1, 2))):
        raise ValueError("Tumor or stroma claimed an alternate gate under both-low")
    tied = (prob == maxima).sum(axis=0) > 1
    per_class = np.bincount(winner[gated], minlength=9)
    no_gate_winners = np.bincount(winner[none_at_gate], minlength=9)
    seen = np.zeros(len(maxima), dtype=bool)
    for i, row in enumerate(prob):
        selected = (row == maxima) & ~seen
        if (
            int(np.count_nonzero(selected & gated)) != per_class[i]
            or int(np.count_nonzero(selected & none_at_gate)) != no_gate_winners[i]
        ):
            raise ValueError("Direct indexed winner arithmetic differs")
        seen |= row == maxima
    if int(per_class.sum() + no_gate_winners.sum()) != prob.shape[1] or not seen.all():
        raise ValueError("Class and no-gate counts do not close")
    second = np.partition(prob, -2, axis=0)[-2]
    margin = maxima - second
    entropy = -(prob * np.log(prob, out=np.zeros_like(prob), where=prob > 0)).sum(
        axis=0
    ) / log(9)
    for i in np.unique(
        np.linspace(0, len(maxima) - 1, num=min(31, len(maxima))).astype(int)
    ):
        ordered = sorted(prob[:, i], reverse=True)
        verify_entropy = -fsum(v * log(v) for v in ordered if v > 0) / log(9)
        if (
            abs(ordered[0] - ordered[1] - margin[i]) > 1e-13
            or abs(verify_entropy - entropy[i]) > 1e-13
        ):
            raise ValueError("Independent posterior margin or entropy differs")
    return {
        "scored_pixels": n,
        "scored_nominal_area_mm2": n * 0.25 / 1e6,
        "both_low_pixels": prob.shape[1],
        "both_low_fraction_of_scored": prob.shape[1] / n if n else None,
        "alternate_at_gate_pixels": int(per_class.sum()),
        "alternate_at_gate_fraction_of_both_low": int(per_class.sum()) / prob.shape[1]
        if prob.shape[1]
        else None,
        "no_class_at_gate_pixels": int(no_gate_winners.sum()),
        "no_class_at_gate_fraction_of_both_low": int(no_gate_winners.sum())
        / prob.shape[1]
        if prob.shape[1]
        else None,
        "multiple_candidates_at_gate_pixels": int(
            np.count_nonzero((prob >= THRESHOLD).sum(axis=0) > 1)
        ),
        "alternate_winner_exact_ties": int(np.count_nonzero(tied & gated)),
        "no_gate_winner_exact_ties": int(np.count_nonzero(tied & none_at_gate)),
        "alternate_at_gate_by_class": {
            name: int(per_class[i]) for i, name in enumerate(labels) if i not in (1, 2)
        },
        "no_gate_argmax_by_class": dict(
            zip(labels, no_gate_winners.tolist(), strict=True)
        ),
        "posterior_summary_within_both_low": mean_metrics(
            prob, maxima, margin, entropy, np.ones_like(gated), labels
        ),
        "posterior_summary_within_alternate_at_gate": mean_metrics(
            prob, maxima, margin, entropy, gated, labels
        ),
        "posterior_summary_within_no_class_at_gate": mean_metrics(
            prob, maxima, margin, entropy, none_at_gate, labels
        ),
    }


def sensitivity(mapped, xs, ys, lock):
    steps = lock["supports"]["offsets_px_by_axis"]
    labels = lock["replay"]["channel_labels_in_checkpoint_index_order"]
    rates = {}
    nominal = split_scores(mapped[:, ys, xs], labels)
    if not len(xs):
        return nominal | {"fixed_offset_sensitivity": None}
    for dy in steps:
        for dx in steps:
            keys = (
                "both_low_fraction_of_scored",
                "alternate_at_gate_fraction_of_both_low",
                "no_class_at_gate_fraction_of_both_low",
            )
            if dx == dy == 0:
                rates["0,0"] = {
                    key: nominal[key]
                    for key in (
                        *keys,
                        "scored_pixels",
                        "both_low_pixels",
                        "alternate_at_gate_pixels",
                        "no_class_at_gate_pixels",
                    )
                }
                continue
            data = mapped[:, ys + dy, xs + dx]
            if not np.isfinite(data).all():
                raise ValueError("Common support lost an original fixed offset")
            low = (data[1] < THRESHOLD) & (data[2] < THRESHOLD)
            n_low = int(np.count_nonzero(low))
            any_other = int(np.count_nonzero(np.any(data[:, low] >= THRESHOLD, axis=0)))
            rates[f"{dx},{dy}"] = {
                keys[0]: n_low / len(xs),
                keys[1]: any_other / n_low if n_low else None,
                keys[2]: (n_low - any_other) / n_low if n_low else None,
                "scored_pixels": len(xs),
                "both_low_pixels": n_low,
                "alternate_at_gate_pixels": any_other,
                "no_class_at_gate_pixels": n_low - any_other,
            }
    return nominal | {
        "fixed_offset_sensitivity": {
            "by_xy_offset": rates,
            "both_low_fraction_range": finite_range(
                v["both_low_fraction_of_scored"] for v in rates.values()
            ),
            "alternate_fraction_of_both_low_range": finite_range(
                v["alternate_at_gate_fraction_of_both_low"] for v in rates.values()
            ),
        }
    }


def finite_range(values):
    rows = [v for v in values if v is not None]
    return [min(rows), max(rows)] if rows else None


def check_baseline(s, n, low):
    if s["scored_pixels"] != n or (low is not None and s["both_low_pixels"] != low):
        raise ValueError("Original E161 or E162 fixed support or neither count changed")


def fixed_boxes(prep_record, reference, context, mapped, selections, old_regions, lock):
    out = {}
    width, height = prep_record["size_xy"]
    for name in lock["supports"]["D02_frozen_E162_box_names"]:
        box = selections[name]
        old = old_regions[name]
        left, top, right, bottom = rectangle(box, width, height)
        if old["covering_native_xyxy"] != [left, top, right, bottom]:
            raise ValueError("Original E162 locked D02 rectangle changed")
        window = np.s_[top:bottom, left:right]
        available = context[window]
        prior = {}
        for code, role in enumerate(CLASSES, start=1):
            yy, xx = np.where(reference[window] == code)
            evaluated = sensitivity(mapped, xx + left, yy + top, lock)
            expected = old["class_agreement"][role]["whole_rectangle"]
            original_low = (
                expected["agreement"]["neither_pixels"]
                if expected["agreement"]
                else None
            )
            check_baseline(evaluated, expected["eligible_pixels"], original_low)
            prior[role] = evaluated
        yy, xx = np.where(available)
        contextual = sensitivity(mapped, xx + left, yy + top, lock)
        same = sum(row["scored_pixels"] for row in prior.values())
        if (
            same != old["eligible_pixels"]
            or available.size != old["rectangle_pixels"]
            or contextual["scored_pixels"] != np.count_nonzero(available)
            or same > contextual["scored_pixels"]
        ):
            raise ValueError(
                "Exact rectangle, context and pure support denominators changed"
            )
        out[name] = {
            "original_E162_rectangle_pixels": available.size,
            "original_E161_pure_reference_pixels": same,
            "without_common_posterior_context_pixels": available.size
            - contextual["scored_pixels"],
            "context_without_primary_reference_pixels": contextual["scored_pixels"]
            - same,
            "pure_reference_classes": prior,
            "all_common_posterior_context": contextual,
        }
    return out


def equal_patient(case_results):
    groups = {}
    fields = (
        "both_low_fraction_of_scored",
        "alternate_at_gate_fraction_of_both_low",
        "no_class_at_gate_fraction_of_both_low",
    )
    for role in CLASSES:
        grouped = {}
        for key in fields:
            all_values = [q[role][key] for q in case_results.values()]
            values = [v for v in all_values if v is not None]
            grouped[key] = {
                "contributing_fields": len(values),
                "equal_field_mean": fmean(values) if values else None,
                "range": finite_range(values),
            }
        groups[role] = grouped
    return groups


def run(args):
    lock = load_pinned(args.lock, LOCK_SHA)
    pins = lock["pins"]
    e161 = load_pinned(args.e161_result, pins["e161_aggregate_sha256"])
    e162 = load_pinned(args.e162_result, pins["e162_aggregate_sha256"])
    prepared = load_pinned(
        args.e161 / "prepared/manifest.json", pins["e161_prepared_sha256"]
    )
    prior = load_pinned(
        args.e161 / "forward/manifest.json", pins["e161_original_forward_sha256"]
    )
    nine = load_pinned(args.forward / "manifest.json", args.forward_sha256)
    aliases = lock["replay"]["field_aliases"]
    labels = lock["replay"]["channel_labels_in_checkpoint_index_order"]
    if (
        digest(Path(rectangle.__code__.co_filename))
        != pins["e162_exact_box_worker_sha256"]
        or nine["analysis_lock_sha256"] != LOCK_SHA
        or nine["e161_prepared_sha256"] != pins["e161_prepared_sha256"]
        or nine["e161_original_forward_sha256"] != pins["e161_original_forward_sha256"]
        or nine["channels"] != labels
        or list(nine["fields"]) != aliases
        or e162["forward_manifest_sha256"] != pins["e161_original_forward_sha256"]
        or e162["prepared_manifest_sha256"] != pins["e161_prepared_sha256"]
        or e162["region_lock_sha256"] != pins["e162_box_selection_sha256"]
        or lock["endpoint"]["inclusive_gate"] != THRESHOLD
    ):
        raise ValueError("Working context or E162 box lineage changed")
    (reader,) = [
        r
        for r in read_verified(
            args.e162_lock, pins["e162_box_selection_sha256"], decimals=True
        )["readers"]
        if r["alias"] == "D02"
    ]
    selected = {row["label"]: row for row in reader["regions"] if "box" in row}
    old_boxes = {row["observation"]: row for row in e162["cases"]["D02"]["regions"]}
    fields = {}
    boxes = None
    prior_cells = 0
    posterior_cells = 0
    for alias in aliases:
        geometry, origin, receipt = (
            prepared["fields"][alias],
            prior["fields"][alias],
            nine["fields"][alias],
        )
        owner, ref = load_support(args.e161 / "prepared" / alias, geometry)
        original = original_npz(
            args.e161 / "forward", alias, origin["posterior_sha256"]
        )
        q, channels = load_frozen_probabilities(
            args.forward / alias / "posteriors.npz", receipt["new_nine_channel_sha256"]
        )
        valid = owner >= 0
        if (
            channels != labels
            or q.shape != (9, *owner.shape)
            or q.dtype != np.float32
            or receipt["original_three_channel_sha256"] != origin["posterior_sha256"]
            or receipt["owner_sha256"] != geometry["owner_sha256"]
            or receipt["image_sha256"] != geometry["image_sha256"]
            or not np.array_equal(q[1:4].view(np.uint32), original.view(np.uint32))
            or not np.array_equal(valid, np.isfinite(q).all(axis=0))
            or not np.isnan(q[:, ~valid]).all()
            or int(valid.sum()) != receipt["valid_native_pixels"]
            or np.any((q[:, valid] < 0) | (q[:, valid] > 1))
            or np.max(np.abs(q[:, valid].sum(axis=0, dtype=np.float64) - 1.0)) > 1e-6
        ):
            raise ValueError(
                "Parity or posterior native support failed before metric reduction"
            )
        prior_cells += 3 * int(owner.size)
        posterior_cells += int(np.count_nonzero(valid))
        fields[alias] = {}
        for code, role in enumerate(CLASSES, start=1):
            yy, xx = np.where(ref == code)
            result = sensitivity(q, xx, yy, lock)
            baseline = e161["cases"][alias]["regional_descriptive_scores"]["nominal"][
                role
            ]
            check_baseline(
                result, baseline["pixels"], baseline["fixed_gate_pixels"]["neither"]
            )
            fields[alias][role] = result
        if alias == "D02":
            boxes = fixed_boxes(
                geometry, ref, context_stable(valid), q, selected, old_boxes, lock
            )
    result = {
        "experiment": "E168",
        "schema_version": 1,
        "analysis_lock_sha256": LOCK_SHA,
        "forward_manifest_sha256": args.forward_sha256,
        "reference_pixel_size_nominal_um": 0.50,
        "pure_E161_reference_by_held_patient": fields,
        "equal_patient_descriptive_summary": equal_patient(fields),
        "frozen_E162_D02_same_patient_boxes": boxes,
        "verification": {
            "original_three_float32_values_compared_bitwise_including_missing_border": prior_cells,
            "finite_nine_class_posterior_pixels": posterior_cells,
            "original_six_native_reference_gate_counts_reproduced": True,
            "original_D02_E162_exact_box_and_reference_gate_counts_reproduced": True,
            "independent_winner_counts_and_confidence_arithmetic": True,
        },
        "raw_images_probabilities_or_coordinates_embedded": False,
    }
    write_json(args.output, result)
    print(digest(args.output))


if __name__ == "__main__":
    os.umask(0o077)
    parser = argparse.ArgumentParser(description=__doc__)
    for name in (
        "lock",
        "e161",
        "e161-result",
        "e162-lock",
        "e162-result",
        "forward",
        "output",
    ):
        parser.add_argument(f"--{name}", type=Path, required=True)
    parser.add_argument("--forward-sha256", required=True)
    run(parser.parse_args())
