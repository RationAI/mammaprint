"""Prepare and replay the frozen E438 BACH regional subtype experiment."""

import argparse
import math
import os
import re
from dataclasses import dataclass
from fractions import Fraction
from pathlib import Path
from statistics import median
from types import SimpleNamespace

import numpy as np
import shapely

from scripts.ml import audit_e281_bach_hoibo as bach
from scripts.ml import audit_e435_distilled_beetle_native_readout as beetle
from scripts.ml.audit_e435_distilled_beetle_native_readout import (
    exact,
    owner,
    read,
    require,
    sha,
    tensor_sha,
    write,
)


LOCK_SHA = "b58f377ecf2204e3a6d69948d9427c85320d76785951cd2e8e7c249725cdd618"
PATCH = 448
ASSESSMENT = 512
CONTEXT = 1024
OWN = 224
PRIMARY = "area_avg_2x2_half_up"
SHIFTS = (-224, 0, 224)
CHANNELS = beetle.CHANNELS
HEX64 = re.compile(r"[0-9a-f]{64}")


@dataclass(frozen=True)
class Axis:
    context_start: int
    patch: slice
    assessment: slice


def axis_geometry():
    axes = []
    for offset in SHIFTS:
        patch_lo = CONTEXT // 2 + offset - PATCH // 2
        own_lo = CONTEXT // 2 + offset - OWN // 2
        core_lo = (CONTEXT - ASSESSMENT) // 2
        clipped = max(core_lo, own_lo), min(core_lo + ASSESSMENT, own_lo + OWN)
        axes.append(Axis(patch_lo, slice(clipped[0] - patch_lo, clipped[1] - patch_lo),
                         slice(clipped[0] - core_lo, clipped[1] - core_lo)))
    return tuple(axes)


def physical_slots(case, row, dimensions):
    expected_axes = ((64, (192, 336), (0, 144)), (288, (112, 336), (144, 368)),
                     (512, (112, 256), (368, 512)))
    axes = axis_geometry()
    require(tuple((a.context_start, (a.patch.start, a.patch.stop), (a.assessment.start, a.assessment.stop))
                  for a in axes) == expected_axes, "Fixed E437 owned intervals changed")
    ctx = row["context_level0_xyxy"]
    core = row["assessment_level0_xyxy"]
    require(all(v % 2 == 0 for v in ctx + core) and [c - x for c, x in zip(core, ctx, strict=True)]
            == [512, 512, -512, -512] and all(ctx[d + 2] - ctx[d] == 2048 for d in (0, 1))
            and all(0 <= ctx[d] < ctx[d + 2] <= dimensions[d] for d in (0, 1))
            and [Fraction(core[j] + core[j + 2], 4) for j in (0, 1)] == row["center_um_xy"],
            "Native source extent or old assessment phase changed")
    take = np.zeros((ASSESSMENT, ASSESSMENT), dtype=np.uint8)
    slots, minimum = {}, 2048
    for iy, y in enumerate(axes):
        for ix, x in enumerate(axes):
            native = [ctx[0] + 2 * x.context_start, ctx[1] + 2 * y.context_start]
            native += [native[0] + 2 * PATCH, native[1] + 2 * PATCH]
            require(all(ctx[i] <= native[i] < native[i + 2] <= ctx[i + 2] for i in (0, 1)),
                    "Locked 448 µm patch leaves original native context")
            for axis, lower, i in [(x, native[0], 0), (y, native[1], 1)]:
                require(lower + 2 * axis.patch.start == core[i] + 2 * axis.assessment.start
                        and lower + 2 * axis.patch.stop == core[i] + 2 * axis.assessment.stop
                        and min(axis.patch.start, PATCH - axis.patch.stop) >= 112,
                        "Owned raw cell edges differ from old assessment native cell edges")
            take[y.assessment, x.assessment] += 1
            minimum = min(minimum, *(native[i] - ctx[i] for i in (0, 1)),
                          *(ctx[i + 2] - native[i + 2] for i in (0, 1)))
            slots[f"{case}-r{iy}c{ix}"] = (x, y, native)
    require(np.all(take == 1) and minimum == 128, "Absolute ownership cells or native support margin changed")
    return slots


def overlap(a, b):
    return all(max(a[i], b[i]) < min(a[i + 2], b[i + 2]) for i in (0, 1))


def metadata_path(path, pin, *, private=False):
    require(path.suffix == ".json", "Offline metadata is limited to pinned JSON inputs")
    return read(path, pin, private=private)


def metadata(args, lock):
    pins = lock["pins"]
    public = args.public
    exact(public / "e437-distilled-beetle-bach-routing-feasibility.md", pins["e437_protocol"])
    exact(Path(bach.__file__), pins["e281_worker"])
    exact(Path(beetle.__file__), pins["e435_loader_worker"])
    bach_lock = metadata_path(public / "e281-bach-hoibo-lock.json", pins["e281_lock"])
    e435 = metadata_path(public / "e435-distilled-beetle-native-readout-lock.json", pins["e435_protocol"])
    e432 = metadata_path(public / "e432-distilled-beetle-learned-compatibility-lock.json", pins["e432_runtime_protocol"])
    compat = metadata_path(public / "e432-distilled-beetle-learned-compatibility.json", pins["e432_public_compatibility"])
    exact(Path(beetle.__file__).with_name("audit_e432_distilled_beetle_learned.py"), e435["pins"]["e432_loader_worker"])
    require(compat["independent_exact_repeated_loaded_tensor_and_probability_digests"] is True
            and [x["private_receipt_sha256"] for x in compat["independent_learned_processes"]]
            == [e435["pins"]["e432_owner_first"], e435["pins"]["e432_owner_repeat"]],
            "E432 verified strict learned compatibility changed")
    pinned = bach_lock["source_sha256"]
    require(bach_lock["roster"] == lock["roster_order"], "Fixed E281 case roster changed")
    owner(args.e279_first.parent, directory=True)
    owner(args.e279_repeat.parent, directory=True)
    e279 = metadata_path(args.e279_first, pinned["e279_geometry"])
    require(metadata_path(args.e279_repeat, pinned["e279_geometry"]) == e279,
            "Original E279 geometry did not reproduce")
    e69 = metadata_path(args.e69_dir / "geometry-lock.json", pinned["e69_geometry"], private=True)
    e70 = metadata_path(args.e70_dir / "alternate-geometry-lock.json", pinned["e70_geometry"], private=True)
    src = metadata_path(args.acquisition / "acquisition-manifest.json", pinned["e69_acquisition"], private=True)
    pre_score = metadata_path(args.e281_first, pins["e281_before_scores_each"], private=True)
    require(metadata_path(args.e281_repeat, pins["e281_before_scores_each"], private=True) == pre_score
            and pre_score["lock_sha256"] == pins["e281_lock"] and pre_score["worker_sha256"] == pins["e281_worker"]
            and pre_score["model_sha256"] == pinned["model"], "Historic pre-score/reference bindings differ")
    exact(args.e69_dir / "run_bach_geometry.py", pinned["e69_parser"], private=True)
    exact(args.e239_adapter, pinned["e239_resampling_worker"], private=True)
    require(e69["source_acquisition"]["sha256"] == e70["source_acquisition_sha256"] == pinned["e69_acquisition"]
            and e70["primary_geometry_sha256"] == pinned["e69_geometry"]
            and [r["public_slide"] for r in e279] == [r["alias"] for r in e69["cases"]]
            == [r["alias"] for r in src["original_pairs"]] == lock["roster_order"]
            and set(pre_score["cases"]) == set(lock["roster_order"]), "Old geometry/source joins differ")
    plans, count, source_bytes = {}, 0, 0
    for selected, old, source in zip(e279, e69["cases"], src["original_pairs"], strict=True):
        alias = old["alias"]
        ref = pre_score["cases"][alias]
        geom = old["native_geometry"]
        require(geom["mpp"] == [.5, .5] and geom["level"] == 0 and geom["downsample"] == 1,
                "Frozen native BACH source pitch differs")
        slots = physical_slots(alias, selected["best"], geom["dimensions"])
        previous = old["fields"] + [p for p in e70["fields"]
                                  if p["alias"] == alias and p["eligible"] and p["context_rgb_sha256"]]
        require(len(previous) == 6 and all(not overlap(p["core_level0_xyxy"], selected["best"]["assessment_level0_xyxy"])
                                          for p in previous), "Old six E69/E70 cores are no longer disjoint")
        for ext in ("svs", "xml"):
            item = source[ext]
            require(item["path"] == f"original/{alias}.{ext}" and item["sha256"] == ref[f"{ext}_sha256"]
                    and HEX64.fullmatch(item["sha256"]), "Frozen source member differs from pre-score lineage")
            path = args.acquisition / item["path"]
            owner(path)
            require(path.stat().st_size == item["uncompressed_bytes"], "Cached source file size changed")
            source_bytes += item["uncompressed_bytes"]
        require(ref["context_quadrants_equal_and_fully_opaque"] is True and HEX64.fullmatch(ref["rgb_sha256"])
                and HEX64.fullmatch(ref["model_input_sha256"][PRIMARY]) and set(ref["weights_sha256"]) == set(bach.STRATA)
                and all(set(w) == set(bach.LESIONS) and all(HEX64.fullmatch(d) for d in w.values())
                        for w in ref["weights_sha256"].values()), "Old six native label-weight pins are incomplete")
        require(all(math.isclose(ref["assessment_area_um2"][label] / ASSESSMENT**2,
                                 selected["best"][f"{label}_fraction"], rel_tol=0, abs_tol=1e-12)
                    for label in bach.LESIONS), "Frozen source-positive area metadata differs")
        count += len(slots)
        plans[alias] = (selected, old, source, previous, slots)
    require(count == 36 and source_bytes == 901_271_593, "Fixed E437 patch or cached member byte count changed")
    return {"bach_lock": bach_lock, "e435": e435, "e432": e432, "prescore": pre_score,
            "plans": plans, "cached_source_bytes": source_bytes}


def load_resampler(args, scope):
    pinned = scope["bach_lock"]["source_sha256"]
    resampler = bach.import_worker(args.e239_adapter, pinned["e239_resampling_worker"], "e438_e239_resampler")
    require(resampler.METHODS == bach.METHODS, "Original E239 resampling contract changed")
    return resampler


def put(mosaic, raw, x, y):
    mosaic[y.assessment, x.assessment] = raw[y.patch, x.patch]


def patch_rgb(context, x, y):
    require(context.shape == (CONTEXT, CONTEXT, 3) and context.dtype == np.uint8,
            "Exact original area-averaged RGB context required")
    return np.ascontiguousarray(context[y.context_start:y.context_start + PATCH, x.context_start:x.context_start + PATCH])


def synthetic(args, scope):
    module = load_resampler(args, scope)
    native = np.random.default_rng(438).integers(0, 256, (2048, 2048, 3), dtype=np.uint8)
    xy = {"context_level0_xyxy": [200, 400, 2248, 2448], "assessment_level0_xyxy": [712, 912, 1736, 1936],
          "center_um_xy": [612, 712]}
    slots = physical_slots("fixture", xy, (2500, 2500))
    context = module.transform(native, PRIMARY)
    mosaic = np.zeros((ASSESSMENT, ASSESSMENT, 3), dtype=np.uint8)
    for x, y, _ in slots.values():
        patch = patch_rgb(context, x, y)
        direct = beetle.exact_rgb(native, Fraction(1, 2), (Fraction(x.context_start), Fraction(y.context_start)))
        require(np.array_equal(patch, direct), "Slice of E281 area average differs from independent native area projection")
        put(mosaic, patch, x, y)
    require(np.array_equal(mosaic, context[bach.ASSESSMENT]), "Original 512-square mosaic has gaps or double ownership")
    bad = {**xy, "assessment_level0_xyxy": [713, 912, 1737, 1936]}
    try:
        physical_slots("off_phase", bad, (2500, 2500))
    except ValueError:
        pass
    else:
        raise ValueError("An off-phase native assessment was accepted")
    # Two synthetic annotations lie partly outside the assessment. Their actual boundaries are fixed.
    field = shapely.box(0, 0, 64, 64)
    contours = [SimpleNamespace(label="in_situ", polygon=shapely.box(-38, -40, 31.25, 115)),
                SimpleNamespace(label="invasive", polygon=shapely.box(32.75, -45, 114, 110)),
                SimpleNamespace(label="benign", polygon=shapely.box(30.75, 58, 33, 63))]
    shapes, source = bach.annotation_support(contours, field)
    weights = bach.grid_weights(shapes, field)
    require(np.allclose([weights["full"][k].sum() for k in bach.LESIONS], [1997.5, 1998.75])
            and math.isclose(source["ambiguous"], 3.75, abs_tol=1e-12)
            and weights["interior"]["in_situ"][10, 0] == 1
            and weights["boundary"]["in_situ"][10, 31] == .25
            and weights["interior"]["invasive"][10, 63] == 1,
            "Synthetic fractional overlap or erosion before assessment clipping changed")
    areas = [float(weights["full"][k].sum()) for k in bach.LESIONS]
    require(all(math.isclose(float((weights["full"][k] * (min(areas) / a)).sum()), min(areas), abs_tol=1e-10)
                for k, a in zip(bach.LESIONS, areas, strict=True)), "Independent fixed-area equalization differs")
    return {"nine_exact_raw_input_crops_equal_independent_native_projection": 9,
            "old_mosaic_rgb_reconstructed_by_exactly_one_owner": True,
            "off_phase_source_geometry_rejected": True,
            "fractional_label_area_overlap_and_preclip_20um_erosion": True,
            "uniform_area_equalization": True}


def strict_inputs(args, scope):
    import openslide

    pinned = scope["bach_lock"]["source_sha256"]
    reader = bach.import_worker(args.e69_dir / "run_bach_geometry.py", pinned["e69_parser"], "e438_e69_reader")
    resampler = load_resampler(args, scope)
    checked, captures = {}, {}
    for alias, (new, old, source, prior, _) in scope["plans"].items():
        regions = [shapely.box(*(np.asarray(x["core_level0_xyxy"]) * .5)) for x in prior]
        images, weights, receipt = bach.prepare_case(openslide, reader, resampler, {**source, "root": args.acquisition},
                                                      new, old, regions)
        require(receipt == scope["prescore"]["cases"][alias],
                "Exact original member, context, resampler or six fractional area hashes changed before model access")
        checked[alias] = receipt
        captures[alias] = (images[PRIMARY], weights)
    require(checked == scope["prescore"]["cases"], "Original all-case pre-score reference parity failed")
    return captures, checked


def score_patch(model, torch, rgb):
    inputs = torch.from_numpy(model.preproc(rgb)[None])
    raw = model.infer_batch(model, inputs, device="cpu")
    if not isinstance(raw, np.ndarray) or raw.shape != (1, PATCH, PATCH, len(CHANNELS)):
        return None
    return raw[0] if beetle.valid_probability(raw[0]) else None


def separated_region(weights, raw, valid, common):
    eligible = float(weights.sum())
    supported_weights = weights[valid]
    supported = float(supported_weights.sum())
    missing = float(weights[~valid].sum())
    require(math.isclose(eligible, supported + missing, rel_tol=0, abs_tol=1e-8),
            "Scored and unavailable support do not close on the original eligible region")
    scored = raw[valid]
    result = {"eligible_area_um2": eligible, "scored_area_um2": supported, "unavailable_area_um2": missing,
              "equalized_scored_area_um2": common}
    means = None
    fractions = None
    if supported:
        normalize_to = common or supported
        normalized = supported_weights * (normalize_to / supported)
        require(math.isclose(float(normalized.sum()), normalize_to, rel_tol=0, abs_tol=1e-8),
                "Scored physical group area did not equalize")
        means = np.einsum("pc,p->c", scored, normalized, dtype=np.float64) / normalize_to
        fractions = np.bincount(scored.argmax(axis=-1), weights=normalized, minlength=len(CHANNELS)) / normalize_to
        require(math.isclose(float(means.sum()), 1, abs_tol=1e-6)
                and math.isclose(float(fractions.sum()), 1, abs_tol=1e-9), "Probability or raw leading area does not close")
    return {**result, "mean_probabilities": dict(zip(CHANNELS, means.tolist(), strict=True)) if means is not None else None,
            "argmax_area_fractions": dict(zip(CHANNELS, fractions.tolist(), strict=True)) if fractions is not None else None,
            "mean_total_epithelial_probability": float(means[2:4].sum()) if means is not None else None,
            "leading_epithelial_retention": float(fractions[2:4].sum()) if fractions is not None else None,
            "mean_ie_minus_nie": float(means[3] - means[2]) if means is not None else None}


def field_reduction(weights, raw, valid):
    result = {}
    for stratum, masks in weights.items():
        common = min(float(w[valid].sum()) for w in masks.values())
        ref_area = min(float(w.sum()) for w in masks.values())
        scores = {label: separated_region(w, raw, valid, common) for label, w in masks.items()}
        contrast = scores["invasive"]["mean_ie_minus_nie"] - scores["in_situ"]["mean_ie_minus_nie"] if common else None
        full = all(r["unavailable_area_um2"] == 0 for r in scores.values()) and ref_area > 0
        result[stratum] = {"original_common_area_um2": ref_area, "scored_common_area_um2": common,
                           "scores_by_author_label": scores, "contrast_on_available_equalized_area": contrast,
                           "frozen_area_contrast": contrast if full else None}
    return result


def historical(args, lock, donors):
    pins = lock["pins"]
    legacy = metadata_path(args.public / "e281-bach-hoibo-results.json", pins["e281_historical_aggregate"])
    require(legacy["lock_sha256"] == pins["e281_lock"] and legacy["worker_sha256"] == pins["e281_worker"]
            and legacy["pre_score_receipt_sha256"] == pins["e281_before_scores_each"]
            and set(legacy["donors"]) == set(donors), "Pinned historical aggregate is not the fixed E281 same-geometry result")
    legacy_rows = {}
    for alias, result in donors.items():
        old = legacy["donors"][alias]
        require(old["assessment_area_um2"] == result["assessment_area_um2"], "Historic donor area total changed")
        legacy_rows[alias] = {}
        for stratum, row in result["distilled_detected_regions"].items():
            original = old["models"][PRIMARY][stratum]
            for label, src in original["eligible_area_um2"].items():
                require(math.isclose(row["scores_by_author_label"][label]["eligible_area_um2"], src, abs_tol=1e-8)
                        and math.isclose(row["original_common_area_um2"], original["equal_support_area_per_class_um2"],
                                         abs_tol=1e-8), "Historic equalized native mask support differs")
            out = {}
            for label, past in original["scores_by_author_label"].items():
                out[label] = ({**past, "leading_epithelial_retention": sum(past["argmax_area_fractions"][c]
                                                                          for c in ("invasive", "in_situ", "benign"))}
                              if past is not None else None)
            legacy_rows[alias][stratum] = {
                "historic_frozen_area_contrast": original["invasive_minus_in_situ_paired_contrast"],
                "exact_scored_area_match_with_distilled": row["frozen_area_contrast"] is not None
                and original["invasive_minus_in_situ_paired_contrast"] is not None,
                "scores_by_author_label": out,
            }
    return legacy_rows


def summary(donors, old):
    result = {}
    for stratum in bach.STRATA:
        current = [d["distilled_detected_regions"][stratum]["frozen_area_contrast"] for d in donors.values()]
        all_hoibo = [r[stratum]["historic_frozen_area_contrast"] for r in old.values()]
        matched = {key: (donors[key]["distilled_detected_regions"][stratum]["frozen_area_contrast"],
                         r[stratum]["historic_frozen_area_contrast"]) for key, r in old.items()
                   if r[stratum]["exact_scored_area_match_with_distilled"]}
        result[stratum] = {"distilled_all_supported_donors": tally(current),
                           "historical_all_original_donors": tally(all_hoibo), "exact_matched_donors": len(matched),
                           "matched_distilled_directions": tally([v[0] for v in matched.values()]),
                           "matched_historical_directions": tally([v[1] for v in matched.values()]),
                           "matched_pair_directions_by_donor": {k: [int(np.sign(a)), int(np.sign(b))] for k, (a, b) in matched.items()}}
    return result


def tally(sequence):
    present = [v for v in sequence if v is not None]
    return {"positive": sum(v > 0 for v in present), "negative": sum(v < 0 for v in present),
            "zero": sum(v == 0 for v in present), "unavailable": len(sequence) - len(present),
            "equal_donor_median": median(present) if present else None}


def run(args, lock):
    root = args.out
    owner(root.parent, directory=True)
    require(not root.exists() and not root.is_symlink(), "Use a fresh owner-only run directory")
    scope = metadata(args, lock)
    captures, checked = strict_inputs(args, scope)
    root.mkdir(mode=0o700)
    (root / "raw").mkdir(mode=0o700)
    source_digest = write(root / "before-scores.private.json", {
        "experiment": "E438", "protocol_sha256": LOCK_SHA,
        "e281_bound_prescore_both_sha256": lock["pins"]["e281_before_scores_each"], "cases": checked})
    model, torch = beetle.load_model(args, scope["e435"]["pins"], scope["e432"])
    result, receipts = {}, {}
    for alias, (rgb, weights) in captures.items():
        grid = np.zeros((ASSESSMENT, ASSESSMENT, len(CHANNELS)), dtype=np.float32)
        seen = np.zeros((ASSESSMENT, ASSESSMENT), dtype=bool)
        for slot, (x, y, native) in scope["plans"][alias][-1].items():
            pixels = patch_rgb(rgb, x, y)
            record = {"input_rgb_sha256": tensor_sha(pixels), "input_native_level0_xyxy": native,
                      "owned_patch_xyxy_half_open": [x.patch.start, y.patch.start, x.patch.stop, y.patch.stop],
                      "owned_core_xyxy_half_open": [x.assessment.start, y.assessment.start, x.assessment.stop, y.assessment.stop]}
            raw = score_patch(model, torch, pixels)
            if raw is None:
                receipts[slot] = {**record, "state": "missing", "reason": "invalid_author_probability_contract"}
                continue
            name = f"raw/{slot}.npy"
            out = root / name
            with out.open("xb") as stream:
                np.save(stream, raw, allow_pickle=False)
            receipts[slot] = {**record, "state": "scored", "raw_file": name, "raw_file_sha256": sha(out),
                              "raw_probability_sha256": tensor_sha(raw)}
            put(grid, raw, x, y)
            seen[y.assessment, x.assessment] = True
        result[alias] = {"assessment_area_um2": checked[alias]["assessment_area_um2"],
                         "scored_assessment_cells": int(seen.sum()), "expected_assessment_cells": ASSESSMENT**2,
                         "distilled_detected_regions": field_reduction(weights, grid, seen)}
    require(len(receipts) == 36, "Exact 36-slot scoring inventory changed")
    old = historical(args, lock, result)
    reduced = {"experiment": "E438", "protocol_sha256": LOCK_SHA, "distilled_donors": result,
               "historical_hoibo_area_average": old, "summary": summary(result, old),
               "historical_geometry_and_output_scope": {
                   "distilled": "36 448 µm inputs and explicit NIE/IE raw classes, with the old 512 µm assessment mosaic",
                   "historical": "one 1024 µm input per donor and distinct invasive, in_situ and benign raw classes",
                   "reference": "mutually exclusive BACH lesion-region labels and physical 1 µm cell overlap areas"}}
    result_digest = write(root / "reduction.private.json", reduced)
    write(root / "score-receipt.private.json", {
        "experiment": "E438", "protocol_sha256": LOCK_SHA, "worker_sha256": sha(Path(__file__)),
        "native_prescore_sha256": source_digest, "reduction_sha256": result_digest,
        "e432_strict_assigned_digest": scope["e435"]["pins"]["e432_strict_assigned_tensor_digest"],
        "read_sha256": {key: scope["bach_lock"]["source_sha256"][key] for key in (
            "e279_geometry", "e69_acquisition", "e69_geometry", "e70_geometry", "e69_parser", "e239_resampling_worker")},
        "e281_historical_aggregate_sha256": lock["pins"]["e281_historical_aggregate"],
        "e432_strict_compatibility_sha256": lock["pins"]["e432_public_compatibility"],
        "raw_probability_contract": {"shape_y_x_channel": [PATCH, PATCH, len(CHANNELS)], "dtype": "float32",
                                     "channels": list(CHANNELS), "leading_tie": "lowest_channel_index"},
        "slots": receipts})


def validate_run(root, lock):
    owner(root, directory=True)
    owner(root / "raw", directory=True)
    path = root / "score-receipt.private.json"
    digest = sha(path)
    receipt = metadata_path(path, digest, private=True)
    expected = {f"{case}-r{y}c{x}" for case in lock["roster_order"] for y in range(3) for x in range(3)}
    require(receipt["protocol_sha256"] == LOCK_SHA and receipt["worker_sha256"] == sha(Path(__file__))
            and set(receipt["slots"]) == expected, "Replay uses different worker, protocol or 36-slot inventory")
    source = metadata_path(root / "before-scores.private.json", receipt["native_prescore_sha256"], private=True)
    require(source["protocol_sha256"] == LOCK_SHA and set(source["cases"]) == set(lock["roster_order"])
            and source["e281_bound_prescore_both_sha256"] == lock["pins"]["e281_before_scores_each"],
            "Owner-only pre-score lineage was unreadable or differed from E281")
    result = metadata_path(root / "reduction.private.json", receipt["reduction_sha256"], private=True)
    files = set()
    counts = {case: {"scored": 0, "missing": 0} for case in lock["roster_order"]}
    for slot, row in receipt["slots"].items():
        state = row["state"]
        if state == "scored":
            name = f"raw/{slot}.npy"
            require(row["raw_file"] == name, "Unexpected alternate raw score path")
            raw_path = exact(root / name, row["raw_file_sha256"], private=True)
            stored = np.load(raw_path, allow_pickle=False)
            require(beetle.valid_probability(stored) and tensor_sha(stored) == row["raw_probability_sha256"],
                    "Stored probability contract or digest changed")
            files.add(raw_path.name)
        else:
            require(state == "missing" and row["reason"] == "invalid_author_probability_contract"
                    and not any(k.startswith("raw_") for k in row), "Missing slot was replaced")
        counts[slot.split("-")[0]][state] += 1
    require({p.name for p in (root / "raw").iterdir()} == files, "Unexpected raw archive inventory")
    return digest, counts, result


def compare(args, lock):
    require(args.first.resolve() != args.repeat.resolve(), "Use two separately run stages")
    first, repeat = (validate_run(path, lock) for path in (args.first, args.repeat))
    require(first == repeat, "Two E438 first/repeat digest receipts or outputs disagree")
    digest, counts, reduced = first
    write(args.out, {**reduced, "status": "exact_independent_replay_with_all_slots" if all(
        c["missing"] == 0 for c in counts.values()) else "exact_independent_replay_with_unavailable_slots",
        "slot_counts": counts, "raw_owner_receipt_sha256_both_passes": digest,
        "exact_owner_raw_file_and_reduction_byte_parity": True})


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--lock", type=Path, required=True)
    modes = parser.add_subparsers(dest="mode", required=True)
    preflight = modes.add_parser("prepare", help="Pinned cached metadata and synthetic geometry only")
    live = modes.add_parser("authorized-local", help="One fixed BACH pass after separate explicit approval")
    parity = modes.add_parser("compare", help="Compare two completed separately authorized BACH passes")
    for p in (preflight, live, parity):
        p.add_argument("--out", type=Path, required=True)
    for p in (preflight, live):
        for label in ("public", "e279_first", "e279_repeat", "e69_dir", "e70_dir", "acquisition",
                      "e281_first", "e281_repeat", "e239_adapter"):
            p.add_argument("--" + label.replace("_", "-"), type=Path, required=True)
    for label in ("e432_stage", "e431_runtime"):
        live.add_argument("--" + label.replace("_", "-"), type=Path, required=True)
    live.add_argument("--authorization", required=True, choices=["exact-E438-fixed-four-BACH-36-patches"])
    parity.add_argument("--first", type=Path, required=True)
    parity.add_argument("--repeat", type=Path, required=True)
    args = parser.parse_args()
    lock = metadata_path(args.lock, LOCK_SHA)
    if args.mode == "compare":
        compare(args, lock)
        return
    os.umask(0o077)
    if args.mode == "authorized-local":
        run(args, lock)
        return
    scope = metadata(args, lock)
    write(args.out, {"experiment": "E438", "status": "metadata_and_synthetic_ready_awaiting_actual_release",
                     "protocol_sha256": LOCK_SHA, "worker_sha256": sha(Path(__file__)),
                     "e437_protocol_sha256": lock["pins"]["e437_protocol"],
                     "e281_prescore_sha256_both": lock["pins"]["e281_before_scores_each"],
                     "e432_public_compatibility_sha256": lock["pins"]["e432_public_compatibility"],
                     "frozen_cases": len(scope["plans"]), "patches_per_case": 9,
                     "all_frozen_geometry_and_exactly_once_old_grid_checks": True,
                     "verified_metadata_bindings": {"original_release_members": 8, "original_context_rgb_hashes": 4,
                                                    "primary_rgb_hashes": 4, "physical_area_weight_hashes": 24},
                     "frozen_cached_source_bytes": scope["cached_source_bytes"],
                     "new_score_bytes_if_all_valid_both_runs": 2 * 36 * PATCH**2 * len(CHANNELS) * 4,
                     "body_reads": {"source_rgb": 0, "source_contours": 0, "checkpoint": 0, "learned_scores": 0},
                     "tests": synthetic(args, scope)})


if __name__ == "__main__":
    main()
