"""Join sealed E426 appearance fields to archived original CM5 geometry and evidence."""

import argparse
import hashlib
import io
import json
import math
import os
import stat
from collections import Counter
from itertools import pairwise
from pathlib import Path

import numpy as np


LOCK_SHA = "31143072aae85604f4894d72276d0025bb30b8d80772ddcdc6fcb6290ecbab85"
SIDE = 896
AREA = SIDE**2
MISS_CODES = ("E280", "E285")
GATE_NAMES = ("all", "high_cancer", "target", "high_cancer_high_epithelial")
ARTIFACT = "focus_or_technical_artifact"


def require(condition, reason):
    if not condition:
        raise ValueError(reason)


def private(path, directory=False):
    properties = path.stat(follow_symlinks=False)
    type_check = stat.S_ISDIR if directory else stat.S_ISREG
    require(type_check(properties.st_mode) and properties.st_uid == os.getuid()
            and properties.st_mode & 0o077 == 0, "Owner-only custody required")


def digest(blob):
    return hashlib.sha256(blob).hexdigest()


def load_bytes(path, expected, *, protected=False):
    if protected:
        private(path)
    require(not path.is_symlink(), "Pinned source cannot be a symbolic link")
    blob = path.read_bytes()
    require(digest(blob) == expected, f"Pinned source differs: {path.name}")
    return blob


def load(path, expected, *, protected=False):
    return json.loads(load_bytes(path, expected, protected=protected))


def write(path, value):
    blob = (json.dumps(value, sort_keys=True, indent=2, allow_nan=False) + "\n").encode()
    with path.open("xb") as stream:
        stream.write(blob)
    return digest(blob)


def key(row):
    return row["case"], row["field"]


def verify_blind(args, pins):
    owner = args.e426_closure
    private(owner, directory=True)
    receipt = load(owner / "blinded-closure-receipt.private.json", pins["e426_closure_receipt"], protected=True)
    release = load(args.public / "e426-blinded-native-he-reader-closure.json", pins["e426_closure_public"])
    require(release["owner_only_closure_receipt_sha256"] == pins["e426_closure_receipt"],
            "Published E426 receipt digest does not bind owner closure")
    require(
        receipt["experiment"] == "E426" and receipt["stage"] == "frozen_blinded_review_and_grouping"
        and receipt["alias_packet_seal_sha256"] == pins["e426_alias_packet_seal"]
        and receipt["all_pair_distances_and_all_merges_independently_reproduced"]
        and set(receipt["sealed_artifacts_sha256"]) == {
            "forms-index.private.json", "feature-matrix.private.json", "dissimilarities.private.json",
            "merge-tree.private.json", "quarter-cut.private.json",
        },
        "Frozen blinded E426 receipt is incomplete",
    )
    docs = {name: load(owner / name, sha, protected=True)
            for name, sha in receipt["sealed_artifacts_sha256"].items()}
    forms = docs["forms-index.private.json"]
    require(len(forms) == 4, "Expected exactly four original blinded forms")
    fields = {}
    for alias, item in sorted(forms.items()):
        raw = load(owner / item["file"], item["sha256"], protected=True)
        require(raw["packet_alias"] == alias, "Original neutral reader alias differs")
        for row in raw["fields"]:
            ident = f"{alias}/{row['field_alias']}"
            require(ident not in fields, "Duplicate sealed reader field alias")
            fields[ident] = row
    matrix = docs["feature-matrix.private.json"]["fields"]
    matrix_index = {f"{row['packet_alias']}/{row['field_alias']}": row for row in matrix}
    cut = docs["quarter-cut.private.json"]
    pairs = docs["dissimilarities.private.json"]
    require(
        len(fields) == len(matrix_index) == 12 and set(fields) == set(matrix_index)
        and len(pairs) == 66 and all(row["distance"] is not None for row in pairs)
        and cut["cut_distance"] == "1/4" and not cut["descriptive_only_fields"]
        and len(cut["eligible_groups"]) == 1 and set(cut["eligible_groups"][0]) == set(fields)
        and {f for row in pairs for f in row["mismatch_features"]} == {ARTIFACT}
        and release["cut_group_sizes"] == [12],
        "Frozen blind group membership or feature variation differs",
    )
    for alias, row in fields.items():
        require(
            row["field_gradability"] == matrix_index[alias]["field_gradability"]
            and {n: item["state"] for n, item in row["features"].items()} == matrix_index[alias]["states"],
            "Sealed original form differs from frozen feature matrix",
        )
    return fields, matrix_index, forms, release


def verified_sources(args, pins):
    release = load(args.public / "e420-project-native-he-complete.json", pins["e420_complete"])
    require(release["status"] == "verified_12_fields", "Need the complete E420 native metadata")
    archive = load(args.public / "e421-tilseg-project-fields-preflight.json", pins["e421_preflight"])
    stage_digest = pins["e421_pre_score_scope_and_repeat"]
    require(
        archive["scope_sha256"] == stage_digest and archive["native_RGB_or_model_opened"] is False
        and archive["status"] == "frozen_offline_geometry_and_controls",
        "Only archived pre-score E421 geometry and original masks are eligible",
    )
    docs = {
        name: load(args.e420 / subpath, release["hashes"][name], protected=True)
        for name, subpath in (
            ("plan", "request-plan.private.json"), ("handoff", "handoff.private.json"),
            ("first", "first/receipt.private.json"), ("remaining", "remaining/receipt.private.json"),
        )
    }
    handoff = docs["handoff"]["fields"]
    known_plan = docs["plan"]["fields"]
    stages = ("first", "remaining")
    require(
        len(known_plan) == len(handoff) == 12 and docs["first"]["fields"] + docs["remaining"]["fields"] == handoff
        and all(docs[name]["status"] == "verified" and docs[name]["stage"] == name for name in stages)
        and all(docs[name]["e420_request_plan_sha256"] == release["hashes"]["plan"]
                for name in (*stages, "handoff")),
        "Official E420 handoff did not reproduce both exact stage receipts",
    )
    by_id = {}
    for plan, row in zip(known_plan, handoff, strict=True):
        require(
            plan["field_id"] == row["field_id"] and key(plan) == key(row)
            and plan["required_grid_aligned_l0_xyxy"] == row["canonical_l0_xyxy"]
            and plan["source_metadata_sha256"] == row["source_metadata_sha256"]
            and plan["source_locator"] == row["source_locator"]
            and row["registration"]["correlation"] >= 0.90
            and row["registration"]["local_anchor_correlation"] >= 0.90
            and row["registration"]["max_abs_shift_l2_pixels"] <= 2
            and row["registration"]["local_anchor_max_abs_shift_l2_pixels"] <= 2,
            "Frozen E420 field role or registration metadata differs",
        )
        by_id[row["field_id"]] = (plan, row)
    original = load(args.pre_score / "scope.private.json", stage_digest, protected=True)
    repeated = load(args.pre_score_repeat / "scope.private.json", stage_digest, protected=True)
    require(
        original == repeated and original["experiment"] == "E421"
        and original["approved_e420_request_plan_sha256"] == release["hashes"]["plan"]
        and original["verified_e420_first_receipt_sha256"] == release["hashes"]["first"]
        and original["worker_sha256"] == archive["worker_sha256"],
        "The independent archived pre-score geometry sources differ or lost E420 lineage",
    )
    pre_score = {key(row): row for row in original["fields"]}
    require(len(by_id) == len(pre_score) == 12, "Duplicate fixed E420/E421 field")
    return by_id, pre_score, release


def joined_views(args, pins, blind, source):
    forms, matrix, form_index, _ = blind
    by_id, pre_score, release = source
    packet_seal = load(args.custody / "packet-seal.private.json", pins["e426_alias_packet_seal"], protected=True)
    routes = load(args.custody / "routes-and-geometry.private.json", pins["e426_private_route_plan"], protected=True)
    require(
        packet_seal["route_plan_sha256"] == pins["e426_private_route_plan"]
        and routes["source_receipts_sha256"] == release["hashes"]
        and set(packet_seal["packets"]) == set(form_index),
        "Original owner alias/geometry custody does not bind official E420",
    )
    geometry = {}
    for alias, item in form_index.items():
        hashes = item["alias_packet_supporting_hashes"]
        require(hashes == packet_seal["packets"][alias]["supporting_files_sha256"],
                "Reader geometry differs from closed blinded packets")
        packet = load(args.readers / alias / "view_geometry.json", hashes["view_geometry.json"], protected=True)
        require(packet["packet_alias"] == alias, "Returned reader packet geometry alias changed")
        for row in packet["fields"]:
            geometry[f"{alias}/{row['field_alias']}"] = row["views"]
    out = {}
    for route in routes["records"]:
        alias = f"{route['packet_alias']}/{route['field_alias']}"
        plan, delivered = by_id[route["original_field_id_private"]]
        role = key(delivered)
        staged = pre_score[role]
        require(
            role not in out and alias in matrix and alias in forms
            and route["case_private"] == role[0] and route["original_field_private"] == role[1]
            and route["source_rgb_sha256_private"] == delivered["canonical_rgb_sha256"]
            and route["source_rgb_npy_private"] == delivered["canonical_rgb_npy_path"]
            and route["source_rgb_shape_private"] == delivered["canonical_rgb_shape_yx3"]
            and route["canonical_native_xyxy_private"] == delivered["canonical_l0_xyxy"] == staged["l0_xyxy"]
            and route["historical_anchor_native_xyxy_private"] == plan["historical_l0_anchor_xyxy"]
            and staged["e418_source_metadata_sha256"] == delivered["source_metadata_sha256"]
            and staged["e418_original_mask_geometry_sha256"] == delivered["original_mask_geometry_sha256"]
            and route["views"] == geometry[alias],
            "Reader alias, official source and frozen original scores do not join exactly",
        )
        origin = np.array(staged["l0_xyxy"][:2] * 2)
        views = {}
        for view in geometry[alias]:
            require(view["availability"] == "available", "A locked view unexpectedly became unavailable")
            loc = np.array(view["native_field_local_xyxy_half_open"])
            box = loc + origin
            expected = staged["l0_xyxy"] if view["view"] == "overview" else None
            if expected is not None:
                require(box.tolist() == expected and np.array_equal(loc[2:], 5 * np.array(view["display_wh_px"])),
                        "Full overview must use the exact half-open canonical field")
            else:
                anchored = np.array(plan["historical_l0_anchor_xyxy"])
                center = (anchored[:2] + anchored[2:]) // 2
                require(
                    np.all(box[2:] - box[:2] == 1024) and view["display_wh_px"] == [1024, 1024]
                    and np.array_equal(box, np.r_[center - 512, center + 512])
                    and np.all(box[:2] >= staged["l0_xyxy"][:2]) and np.all(box[2:] <= staged["l0_xyxy"][2:]),
                    "Native detail no longer matches the original frozen anchor and field geometry",
                )
            scale = 5 if view["view"] == "overview" else 1
            require(abs(view["display_pitch_um_per_px"] - scale * plan["native_pitch_um_xy"][0]) <= 1e-12,
                    "Original native display pitch changed")
            views[view["view"]] = box
        require(set(views) == {"overview", "detail"}, "Expected both frozen reader views")
        require(
            {review["view_alias"].rsplit("-", 1)[1]: review["gradability"]
             for review in forms[alias]["view_dispositions"]} == matrix[alias]["view_gradability"],
            "The original returned view gradability differs from the frozen matrix",
        )
        out[role] = {"alias": alias, "matrix": matrix[alias], "staged": staged, "views": views}
    require(set(out) == set(pre_score) and len({row["alias"] for row in out.values()}) == 12,
            "Need a bijection for all twelve fixed fields and reader aliases")
    return out


def union_area(rect):
    covered = 0
    for left, right in pairwise(sorted(set(rect[:, [0, 2]].ravel()))):
        spans = sorted((y0, y1) for x0, y0, x1, y1 in rect if x0 < right and x1 > left)
        end = -1
        length = 0
        for y0, y1 in spans:
            length += max(0, y1 - max(y0, end))
            end = max(end, y1)
        covered += (right - left) * length
    return int(covered)


def union_independent(rect):
    x = sorted(set(rect[:, [0, 2]].ravel()))
    y = sorted(set(rect[:, [1, 3]].ravel()))
    if not x:
        return 0
    xmap, ymap = ({value: i for i, value in enumerate(seq)} for seq in (x, y))
    diff = np.zeros((len(x), len(y)), dtype=np.int16)
    for x0, y0, x1, y1 in rect:
        a, b, c, d = xmap[x0], ymap[y0], xmap[x1], ymap[y1]
        diff[a, b] += 1
        diff[a, d] -= 1
        diff[c, b] -= 1
        diff[c, d] += 1
    return int(np.sum(np.outer(np.diff(x), np.diff(y)) * (diff.cumsum(0).cumsum(1)[:-1, :-1] > 0)))


def intersections(xy, box):
    lo = np.maximum(xy, box[:2])
    hi = np.minimum(xy + SIDE, box[2:])
    lengths = np.maximum(hi - lo, 0)
    denominator = lengths.prod(axis=1)
    # Independent discrete source-pixel membership by axis for every original footprint.
    literal = np.arange(SIDE) + xy[:, :, None]
    verified = ((literal >= box[:2, None]) & (literal < box[2:, None])).sum(axis=2)
    require(np.array_equal(lengths, verified), "Independent literal native intersections disagree")
    return denominator, np.column_stack((lo, hi))


def view_summary(areas, rect, masks, signed, gate, view_area):
    chosen = gate & (areas > 0)
    support = areas[chosen]
    total = int(support.sum())
    bounds = rect[chosen]
    union = union_area(bounds)
    require(0 <= union <= min(view_area, total) and union == union_independent(bounds),
            "Independent exact physical union area differs")
    values = np.column_stack((masks[chosen], signed[chosen]))
    weighted = (values * support[:, None]).sum(axis=0)
    exact = [math.fsum(float(n) * int(w) for n, w in zip(vals, support, strict=True)) for vals in values.T]
    require(np.allclose(weighted, exact, rtol=1e-14, atol=1e-7), "Independent weighted-value arithmetic differs")
    return {
        "overlapping_footprints": int(chosen.sum()), "nominal_view_l0_px2": view_area,
        "covered_physical_l0_px2": union, "uncovered_physical_l0_px2": view_area - union,
        "footprint_area_instances_l0_px2": total,
        "weighted_numerators": weighted.tolist(),
        "epithelial_cancer_centered_evidence_means": (weighted / total).tolist() if total else None,
        "fractional_tile_equivalent_centered_signed_mass": float(weighted[2] / AREA),
    }


def field_data(args, joined):
    out = {}
    case_footprints = {}
    for role, row in sorted(joined.items()):
        staged = row["staged"]
        name, sha = (staged[k] for k in ("e421_field_file", "e421_field_sha256"))
        raw = load_bytes(args.pre_score / name, sha, protected=True)
        require(raw == load_bytes(args.pre_score_repeat / name, sha, protected=True),
                "Independently staged original field artifacts differ")
        # Open only the original signed/mask geometry arrays. Archived draw settings and all model outputs are excluded.
        with np.load(io.BytesIO(raw), allow_pickle=False) as data:
            xy, masks, signed, original = [data[k] for k in (
                "xy_l0", "original_mask_scores_epithelial_cancer", "signed", "gates",
            )]
        require(
            np.issubdtype(xy.dtype, np.integer) and xy.shape == (staged["original_complete_footprints"], 2)
            and np.all(np.isfinite(signed)) and np.all(np.isfinite(masks)) and np.all((0 <= masks) & (masks <= 1))
            and signed.shape == (len(xy),) and masks.shape == (len(xy), 2)
            and len(xy) == len(set(map(tuple, xy)))
            and np.all(xy % 4 == 0),
            "Original registered 224 px L2 footprint rows or masks differ",
        )
        prior = case_footprints.setdefault(role[0], set())
        coords = set(map(tuple, xy))
        require(not prior & coords, "An original footprint appears in two fixed regions of the same case")
        prior.update(coords)
        cancer, epi = masks[:, 1] > 0.90, masks[:, 0] > 0.50
        gate = np.column_stack((
            np.ones(len(xy), bool), cancer, cancer & ~epi, cancer & epi,
            ~(cancer & epi), ~(cancer | epi), ~cancer,
        ))
        require(np.array_equal(gate, original)
                and all(int(gate[:, i].sum()) == staged["frozen_gate_counts"][n] for i, n in enumerate(GATE_NAMES)),
                "Exact original footprint or strict historical gate counts differ")
        views = {}
        for kind, box in row["views"].items():
            areas, rect = intersections(xy, box)
            if kind == "overview":
                require(np.all(areas == AREA), "Original full footprint leaves its verified native overview")
            view_area = int(np.prod(box[2:] - box[:2]))
            views[kind] = {
                name: view_summary(areas, rect, masks, signed, gate[:, i], view_area)
                for i, name in enumerate(GATE_NAMES)
            }
        out[role] = {
            "image_alias": row["alias"], "appearance": row["matrix"], "views": views,
            "raw_signed_by_gate": {name: signed[gate[:, i]].tolist() for i, name in enumerate(GATE_NAMES)},
            "original_bag_rows": staged["original_complete_bag_count"],
        }
    return out


def effect(rows, arm, frozen, *, miss):
    (total,) = {row["original_bag_rows"] for row in rows}
    evidence = [value for row in rows for value in row["raw_signed_by_gate"][arm]]
    n = len(evidence)
    mass = math.fsum(evidence)
    require(n == (frozen["removed_tiles"] if miss else frozen["removed"])
            and total - n == (frozen["retained_tiles"] if miss else frozen["retained"])
            and abs(-mass / (total - n) - frozen["affine_index_shift"]) <= 1e-10
            and (not miss or abs(mass - frozen["affine_removed_centered_mass"]) <= 1e-9),
            "Frozen original signed-shift parity failed")
    return {
        "removed": n, "retained": total - n, "centered_signed_mass": mass,
        "original_affine_index_shift": frozen["affine_index_shift"],
        "original_sign_crossing": frozen["corrects_original_wrong_sign" if miss else "introduces_wrong_sign"],
    }


def support_pack(views):
    first = ("overlapping_footprints", "nominal_view_l0_px2", "covered_physical_l0_px2",
             "uncovered_physical_l0_px2", "footprint_area_instances_l0_px2")
    out = {name: sum(row[name] for row in views) for name in first}
    total = out["footprint_area_instances_l0_px2"]
    val = [math.fsum(row["weighted_numerators"][i] for row in views) for i in range(3)]
    out["epithelial_cancer_centered_evidence_means"] = [v / total for v in val] if total else None
    out["fractional_tile_equivalent_centered_signed_mass"] = val[2] / AREA
    return out


def comparison(left, right):
    views = {}
    for view in ("overview", "detail"):
        arms = {}
        for gate in GATE_NAMES:
            first, second = [support_pack([r["views"][view][gate] for r in rows]) for rows in (left, right)]
            a, b = [item["epithelial_cancer_centered_evidence_means"] for item in (first, second)]
            arms[gate] = {
                "left": first, "right": second,
                "epi_cancer_evidence_mean_difference_left_minus_right":
                    [x - y for x, y in zip(a, b, strict=True)] if a is not None and b is not None else None,
            }
        views[view] = arms
    return views


def role_group(fields):
    appearance = [r["appearance"] for r in fields]
    return {
        "fields": len(fields), "artifact_calls": dict(Counter(r["states"][ARTIFACT] for r in appearance)),
        "field_gradability": dict(Counter(r["field_gradability"] for r in appearance)),
        "detail_gradability": dict(Counter(r["view_gradability"]["detail"] for r in appearance)),
        "overview_gradability": dict(Counter(r["view_gradability"]["overview"] for r in appearance)),
    }


def reduction(fields, old_miss, old_correct, blind_result):
    reports = []
    artifact_pairs = {"miss_original_vs_geometry": Counter(), "correct_low_vs_high": Counter()}
    roles = {k: [] for k in ("miss_original", "miss_geometry", "correct_low_epi", "correct_high_epi")}
    correct = {row["review_pair"]: row for row in old_correct["controls"]}
    for number, case in enumerate(MISS_CODES, 1):
        miss = {r: fields[case, r] for r in ("original-A", "original-B", "control-A", "control-B")}
        past = old_miss["results"][case]["results"]
        comparisons, history = {}, {}
        for label in ("A", "B", "two_field_union"):
            choices = [(miss[f"{role}-{label}"],) if label != "two_field_union"
                       else (miss[f"{role}-A"], miss[f"{role}-B"]) for role in ("original", "control")]
            comparisons[label] = comparison(*choices)
            historic_keys = [role if label == "two_field_union" else f"{role}-{label}" for role in ("original", "control")]
            history[label] = {
                side: effect(row, "target", past[historical]["direct_fixed_state_removal"], miss=True)
                for side, row, historical in zip(("left", "right"), choices, historic_keys, strict=True)
            }
            if label != "two_field_union":
                x, y = [rows[0]["appearance"]["states"][ARTIFACT] for rows in choices]
                artifact_pairs["miss_original_vs_geometry"][f"{x}/{y}"] += 1
                for name, rows in zip(("miss_original", "miss_geometry"), choices, strict=True):
                    roles[name].extend(rows)
        reports.append({
            "anonymous_case": f"miss_{number}", "comparison_direction": "original minus within-miss geometry",
            "paired_region_projections": comparisons, "historical_e378_target_removals": history,
        })
        pair_labels = ("low_epithelial_target", "high_epithelial_comparator")
        low, high = [fields[f"E305-control-for-{case}", label] for label in pair_labels]
        ccase = correct[case]
        ccomparisons = comparison([low], [high])
        effects = {}
        for gate in ("all", "high_cancer"):
            previous = ccase["matched_field_removals"][gate]["fields"]
            effects[gate] = {"left": effect([low], gate, previous[pair_labels[0]], miss=False),
                             "right": effect([high], gate, previous[pair_labels[1]], miss=False)}
            require(effects[gate]["left"]["removed"] == effects[gate]["right"]["removed"],
                    "Original correctly scored matched-dose control changed")
        target = effect([low], "target", ccase["within_low_epithelial_field"], miss=False)
        a, b = [row["appearance"]["states"][ARTIFACT] for row in (low, high)]
        artifact_pairs["correct_low_vs_high"][f"{a}/{b}"] += 1
        roles["correct_low_epi"].append(low)
        roles["correct_high_epi"].append(high)
        reports.append({
            "anonymous_case": f"correct_{number}", "comparison_direction": "fixed low-epi minus fixed high-epi region",
            "paired_region_projections": {"fixed_pair": ccomparisons},
            "historical_e305_matched_removals": effects, "historical_e305_low_epi_target_removal": target,
        })
    return {
        "experiment": "E428", "fixed_frozen_blind_cluster_sizes": blind_result["cut_group_sizes"],
        "original_blind_all_feature_counts": blind_result["fields"]["features"],
        "original_blind_only_pair_disagreement_feature": ARTIFACT,
        "role_groups": {name: role_group(rows) for name, rows in roles.items()},
        "paired_artifact_calls_in_left_right_order": {k: dict(v) for k, v in artifact_pairs.items()},
        "within_case_projections_and_original_historical_effects": reports,
        "raw_he_or_live_tilseg_scores_opened": False, "threshold_tuned": False,
        "independent_literal_overlap_compressed_union_fsum_and_historical_effect_checks_passed": True,
    }


def main():
    os.umask(0o077)
    parser = argparse.ArgumentParser(description=__doc__)
    for arg in ("lock", "public", "e426_closure", "custody", "readers", "e420",
                "pre_score", "pre_score_repeat", "destination", "output"):
        parser.add_argument("--" + arg.replace("_", "-"), type=Path, required=True)
    args = parser.parse_args()
    lock = load(args.lock, LOCK_SHA)
    private(args.destination.parent, directory=True)
    pins = lock["input_sha256"]
    blind = verify_blind(args, pins)
    source = verified_sources(args, pins)
    fields = field_data(args, joined_views(args, pins, blind, source))
    miss = load(args.public / "e378-positive-spatial-disagreement.json", pins["e378_original_signed_effects"])
    correct = load(args.public / "e305-registered-control-field-effects-results.json", pins["e305_original_signed_effects"])
    result = reduction(fields, miss, correct, blind[-1])
    args.destination.mkdir(mode=0o700)
    owner_sha = write(args.destination / "joined-field-receipts.private.json", [
        {"case_private": case, "field_private": role, "image_alias": row["image_alias"],
         "appearance": row["appearance"], "views": row["views"]}
        for (case, role), row in sorted(fields.items())
    ])
    result["owner_joined_receipt_sha256"] = owner_sha
    result["protocol_sha256"] = LOCK_SHA
    result["worker_sha256"] = digest(Path(__file__).read_bytes())
    write(args.output, result)


if __name__ == "__main__":
    main()
