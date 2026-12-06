"""Prepare two separately staged reader views from exact sealed public ST43 geometry."""

import argparse
import hashlib
import json
import os
from pathlib import Path

import numpy as np
from PIL import Image

from preprocessing.slide_statistics import file_digest
from scripts.ml.audit_e103_ilc_mask_calibration import independent_weights
from scripts.ml.audit_e134_ilc_hoibo_transfer import axis_area, physical_mass
from scripts.ml.evaluate_e99_ilc_masks import (
    annotation_scope,
    integrated_classes,
    read_candidate,
)


FIELD = "ST43"
BEETLE = "beetle_total_epithelium"
HOIBO = "invasive_epithelium"
FOOTPRINT = 256
PLAN_SHA = "4288e14d2ba6f763ad56719a7eda3bc23cf6b9bf3796e8ea81a45e2ea6687467"
GEOMETRY_SHA = "4b99a0a67ca95e91a8b6816fce0aa4e005bc962aee7978dc70e420a473eb662d"
H_RESULTS_SHA = "5930945699aef578263862765d2b57ac7605ed101034ff95c531ff7bdeb527b2"
H_INPUT_SHA = "a38db0a7f2a9a365144e6e3ffeb49a955a23667ea3228efd6537865be9392e65"
H_CUTOFF_SHA = "9d1874123336b52f2aef3879e6f51a26a23cec5a1f9e50ec400efbf6fcbce08c"
B_CUTOFF_SHA = "0ee42b42c554978ae4dc1c120c26a71bf927de6fefc92a7be9a67cfc30762fb4"
SELECTION_SHA = "601cadc2f2e148d373711de1c1b444e224c7eff4a01c51b3aa5ef0571dd1f313"
PAIRED_SHA = "453708f47803c83769ef23200ed51a3a1628a3c7d5cc88eb8030ce079b0a2a73"
GROUP_CLASSES = {"mixed": "tumor", "map_stroma_only": "acellular_stroma"}


def sealed(path, sha):
    if path.is_symlink() or file_digest(path) != sha:
        raise ValueError(f"Sealed input differs: {path.name}")
    return path


def locked_json(path, sha):
    return json.loads(sealed(path, sha).read_text())


def assignment(scores, rule):
    cutoff, tie = float(rule["cutoff"]), float(rule["tie_fraction"])
    if (
        scores.dtype != np.float32
        or not np.isfinite(scores).all()
        or scores.min() < 0
        or scores.max() > 1
        or not 0 <= tie <= 1
        or float(np.float32(cutoff)) != cutoff
    ):
        raise ValueError("Invalid source rule or posterior precision")
    return (scores > cutoff) + (scores == cutoff) * tie


def edges(geometry, spacing, size, score):
    origin, step = (
        np.array(geometry[key], dtype=float)
        for key in (
            "hoibo_posterior_native_cell_edge_origin_xy",
            "hoibo_posterior_native_cell_step_xy",
        )
    )
    center = np.array(geometry["exact_center_native_xy"])
    expected = np.array(
        [center - FOOTPRINT / (2 * spacing), center + FOOTPRINT / (2 * spacing)]
    )
    if not np.allclose(score, expected, rtol=0, atol=1e-8) or np.any(step != 4):
        raise ValueError("Frozen native score footprint or Høibø spacing changed")
    result = []
    for axis, n in enumerate(size[::-1]):
        base = origin[axis] + step[axis] * np.arange(n + 1)
        lo, hi = score[:, axis]
        if not (base[0] <= lo < base[1] and base[-2] < hi <= base[-1]):
            raise ValueError(
                "The Høibø raster does not cover the exact scoring footprint"
            )
        result.append(np.clip(base, lo, hi))
    return result


def align_field(
    row, selected, stored, ann_path, annotations, map_geometry, b_rule, h_rule
):
    alias, group = row["alias"], row["group"]
    physical = np.asarray(row["score_bounds_um_xyxy"], dtype=float).reshape(2, 2)
    mpp, _, _, _, map_step = map_geometry
    foot = np.asarray(row["score_bounds_native_xyxy"], dtype=float).reshape(2, 2)
    np.testing.assert_allclose(foot * mpp, physical, rtol=0, atol=1e-8)
    expected, (labels, low, high) = read_candidate(
        ann_path, annotations[alias], *map_geometry
    )
    if (
        selected != expected
        or row["exact_center_native_xy"] != selected["center_native_xy"]
        or row["he_context_bounds_native_xyxy"]
        != selected["native_context_bounds_xyxy"]
        or row["prior_paired_sha256"] != stored["posterior_sha256"]
        or Path(row["prior_paired_path"]).name != stored["posterior_file"]
        or row["group"] != selected["group"]
    ):
        raise ValueError("Physical annotation, posterior or H&E binding differs")
    from_rule = GROUP_CLASSES[group]
    with np.load(
        sealed(Path(row["prior_paired_path"]), row["prior_paired_sha256"]),
        allow_pickle=False,
    ) as data:
        b_score = data[BEETLE]
    with np.load(
        sealed(Path(row["hoibo_path"]), row["hoibo_sha256"]), allow_pickle=False
    ) as data:
        h_score = data[HOIBO]
        h_mass = data[f"primary_{from_rule}"]
    pitch = row["prior_paired_axis_pitch_um"][BEETLE]
    side = round(FOOTPRINT / pitch)
    if (
        b_score.shape != (side, side)
        or list(h_score.shape) != row["hoibo_posterior_shape_yx"]
    ):
        raise ValueError("Saved posterior dimensions and physical calibration differ")
    b_edges = [np.linspace(*foot[:, axis], side + 1) for axis in range(2)]
    h_edges = edges(row, mpp, h_score.shape, foot)
    h_map = [(h_edges[i] - foot[0, i]) / map_step[i] + low[i] for i in range(2)]
    reconstructed_h, _ = physical_mass(labels, *h_map, float(np.prod(mpp * map_step)))
    np.testing.assert_allclose(h_mass, reconstructed_h[from_rule], rtol=0, atol=1e-8)
    b_weights = integrated_classes(labels, low, high, side)[from_rule]
    b_alternate = independent_weights(labels, low, high, side)[from_rule]
    np.testing.assert_allclose(b_weights, b_alternate, rtol=0, atol=1e-8)
    b_mass = b_weights * pitch**2
    area = float(b_mass.sum()), float(h_mass.sum())
    if abs(area[0] - area[1]) > 1e-6:
        raise ValueError("The two model scores do not use matched mapped-class areas")
    b_assignment, h_assignment = (
        assignment(b_score, b_rule),
        assignment(h_score, h_rule),
    )
    eligible = min(area) >= 0.05 * FOOTPRINT**2
    fractions = (
        (
            float(np.sum(b_mass * b_assignment) / area[0]),
            float(np.sum(h_mass * h_assignment) / area[1]),
        )
        if eligible
        else (None, None)
    )
    delta = (
        (fractions[0] - fractions[1]) * (1 if group == "mixed" else -1)
        if eligible
        else None
    )
    return {
        "group": group,
        "matched_class_area_um2": area,
        "retained_fractions": fractions,
        "target_direction_difference": delta,
        "geometry": row,
        "footprint": foot,
        "assignments": [(b_edges, b_assignment), (h_edges, h_assignment)],
    }


def display_alpha(src_edges, values, start, stop, mpp):
    axes = [axis_area(src_edges[i] - start[i], stop[i] - start[i]) for i in range(2)]
    density = (axes[1].T @ values) @ axes[0]
    exact_area = float(
        np.diff(src_edges[1]) @ values @ np.diff(src_edges[0]) * np.prod(mpp)
    )
    error = abs(float(np.sum(density) * np.prod(mpp)) - exact_area)
    if density.min() < -1e-9 or density.max() > 1 + 1e-9 or error > 1e-7:
        raise ValueError(
            "Rendered mask area does not align with the sealed native posterior cells"
        )
    return density.clip(0, 1), error


def render(item, alias, stage1, stage2, mpp, order):
    row = item["geometry"]
    native = Path(row["he_context_path"]).resolve(strict=True)
    low, high = np.asarray(row["he_context_bounds_native_xyxy"], dtype=int).reshape(
        2, 2
    )
    top, bottom = item["footprint"]
    start, stop = np.floor(top).astype(int), np.ceil(bottom).astype(int)
    with Image.open(sealed(native, row["he_context_sha256"])) as image:
        if (
            image.mode != "RGB"
            or image.size != tuple(high - low)
            or (start < low).any()
            or (stop > high).any()
        ):
            raise ValueError(
                "RGB source does not cover the verified rectangular window"
            )
        rgb = np.asarray(image.crop(tuple(np.r_[start - low, stop - low])))
    if rgb.shape != (stop[1] - start[1], stop[0] - start[0], 3):
        raise ValueError("Reader H&E crop changed native geometry")
    raw_name = f"{alias}-he.png"
    for stage in (stage1, stage2):
        destination = stage / raw_name
        Image.fromarray(rgb).save(destination)
        with Image.open(destination) as shown:
            if (
                shown.info
                or shown.mode != "RGB"
                or not np.array_equal(np.asarray(shown), rgb)
            ):
                raise ValueError("Reader H&E changed RGB or contains source metadata")
    errors = []
    for letter, index in zip("AB", order, strict=True):
        grid, mask = item["assignments"][index]
        alpha, error = display_alpha(grid, mask, start, stop, mpp)
        errors.append(error)
        opacity = 0.36 * alpha[..., None]
        composed = np.rint(rgb * (1 - opacity) + [20, 200, 220] * opacity).astype(
            np.uint8
        )
        Image.fromarray(composed).save(stage2 / f"{alias}-mask-{letter}.png")
    return {
        "native_crop_bbox_xyxy": [int(v) for v in np.r_[start, stop]],
        "overlay_area_error_um2": errors,
    }


def viewer(directory, aliases, overlays=False):
    purpose = (
        "Compare the two anonymous overlays on the same H&amp;E fields. "
        "Color shows assigned area. A cutoff tie or a display pixel crossed by a cell boundary can be partially tinted. "
        "The tint does not identify a location for the partially assigned area within a cell. "
        "Describe each overlay against the tissue you identified in your sealed H&amp;E notes. "
        "Mark uncertainty about structures, tissue edges or optical quality."
        if overlays
        else "Describe what is visible in each H&amp;E field before seeing any other material. "
        "Note cohesive or isolated cells, collagen and cellular surroundings, and areas you cannot interpret confidently. "
        "Use field aliases and approximate locations in your notes."
    )
    groups = []
    for alias in aliases:
        suffixes = [("H&E", "he")]
        if overlays:
            suffixes.extend((f"Overlay {arm}", f"mask-{arm}") for arm in "AB")
        images = "".join(
            f'<figure><figcaption>{title.replace("&", "&amp;")}</figcaption><a href="{alias}-{suffix}.png">'
            f'<img src="{alias}-{suffix}.png" alt="{alias} {title.replace("&", "&amp;")}"></a></figure>'
            for title, suffix in suffixes
        )
        groups.append(
            f"<section><h2>{alias}</h2><div class='row'>{images}</div></section>"
        )
    page = (
        "<!doctype html><meta charset='utf-8'><meta name='viewport' content='width=device-width'>"
        "<title>Two H&amp;E fields</title><style>body{font:16px system-ui;margin:1.5rem;color:#171b20}"
        "p{max-width:70ch}.row{display:flex;flex-wrap:wrap;gap:12px}figure{margin:0;flex:1 1 270px;max-width:740px}"
        "img{width:100%;height:auto;display:block}figcaption{margin-bottom:6px}section{margin-bottom:28px}</style>"
        f"<h1>Two H&amp;E fields</h1><p>{purpose}</p><p>Select an image to open its native pixels.</p>"
        + "".join(groups)
    )
    (directory / "index.html").write_text(page)
    packet = {file.name: file_digest(file) for file in sorted(directory.iterdir())}
    (directory / "packet.json").write_text(
        json.dumps(packet, indent=2, sort_keys=True) + "\n"
    )


def run(args):
    sealed(args.protocol, PLAN_SHA)
    geom = locked_json(args.geometry, GEOMETRY_SHA)
    held = locked_json(args.held, H_RESULTS_SHA)
    h_inputs = locked_json(args.held_inputs, H_INPUT_SHA)
    h_source = locked_json(args.h_cutoff, H_CUTOFF_SHA)
    b_source = locked_json(args.b_cutoff, B_CUTOFF_SHA)
    source_selection = locked_json(args.selection, SELECTION_SHA)
    paired = locked_json(args.paired, PAIRED_SHA)
    if (
        geom["held_donor"] != FIELD
        or held["held_donor"] != FIELD
        or geom["held_result_sha256"] != H_RESULTS_SHA
        or geom["selection_sha256"] != SELECTION_SHA
        or geom["e106_paired_manifest_sha256"] != PAIRED_SHA
        or paired["geometry_lock_sha256"] != SELECTION_SHA
        or held["input_scope_sha256"] != H_INPUT_SHA
        or held["cutoff_lock_sha256"] != H_CUTOFF_SHA
        or source_selection["prospective_cutoff_lock_sha256"] != B_CUTOFF_SHA
        or h_source["source_donors"] != b_source["cutoff_source_donors_in_order"]
    ):
        raise ValueError("The exact source-calibrated E106/E134 scope does not match")
    b_rule = b_source["model_cutoffs"][BEETLE]["targets"]["0.99"]
    h_rule = h_source["cutoffs"][HOIBO]["targets"]["0.99"]
    raw_ann = h_inputs["donors"][FIELD]["annotation"]
    ann_path = Path(raw_ann["path"])
    annotations, calibration, registration_sha = annotation_scope(
        ann_path, raw_ann["sha256"], FIELD
    )
    if (
        registration_sha != source_selection["registration_receipt_sha256"]
        or raw_ann["sha256"] != source_selection["annotation_manifest_sha256"]
    ):
        raise ValueError("Annotation manifest or receipt differs")
    selection = {row["alias"]: row for row in source_selection["selected"]}
    paired_by_alias = {row["alias"]: row for row in paired["fields"]}
    groups = {
        record[group]: (record["pair"], group)
        for record in source_selection["pairs"]
        for group in GROUP_CLASSES
    }
    if (
        set(groups) != set(selection)
        or set(groups) != set(paired_by_alias)
        or len(geom["fields"]) != 10
        or {row["alias"] for row in geom["fields"]} != set(groups)
    ):
        raise ValueError(
            "The E136 eligible field roster must match all ten registered source fields"
        )
    scored = []
    for field in geom["fields"]:
        alias = field["alias"]
        if groups[alias] != (field["pair"], field["group"]):
            raise ValueError("The source-prespecified field membership changed")
        scored.append(
            align_field(
                field,
                selection[alias],
                paired_by_alias[alias],
                ann_path,
                annotations,
                calibration,
                b_rule,
                h_rule,
            )
        )
    chosen = []
    for group in GROUP_CLASSES:
        eligible = [
            item
            for item in scored
            if item["group"] == group
            and item["target_direction_difference"] is not None
            and item["target_direction_difference"] > 0
        ]
        if not eligible:
            raise ValueError(
                "No direction-matching field with sufficient mapped-class area"
            )
        chosen.append(
            max(
                eligible,
                key=lambda a: (
                    a["target_direction_difference"],
                    -a["geometry"]["pair"],
                ),
            )
        )
    aliases = ("R01", "R02")
    chosen.sort(
        key=lambda result: hashlib.sha256(
            f"{PLAN_SHA}:{result['geometry']['alias']}".encode()
        ).hexdigest()
    )
    order = sorted(
        range(2),
        key=lambda index: hashlib.sha256(
            f"{PLAN_SHA}:overlay:{index}".encode()
        ).hexdigest(),
    )
    args.output.mkdir(mode=0o700)
    stage1, stage2 = (args.output / name for name in ("he-only", "anonymous-overlays"))
    stage1.mkdir(mode=0o700)
    stage2.mkdir(mode=0o700)
    receipt = {}
    for alias, item in zip(aliases, chosen, strict=True):
        rendered = render(
            item, alias, stage1, stage2, np.asarray(geom["native_mpp_xy"]), order
        )
        receipt[alias] = {
            k: v for k, v in item.items() if k not in ("assignments", "footprint")
        } | rendered
    viewer(stage1, aliases)
    viewer(stage2, aliases, overlays=True)
    private = {
        "protocol_sha256": PLAN_SHA,
        "worker_sha256": file_digest(Path(__file__)),
        "geometry_sha256": GEOMETRY_SHA,
        "reader_stage_manifests_sha256": [
            file_digest(path / "packet.json") for path in (stage1, stage2)
        ],
        "overlay_order": dict(
            zip("AB", [(BEETLE, HOIBO)[i] for i in order], strict=True)
        ),
        "renders": receipt,
        "posthoc_numeric_candidates": [
            {
                **{
                    k: v
                    for k, v in row.items()
                    if k not in ("assignments", "footprint", "geometry")
                },
                "pair": row["geometry"]["pair"],
            }
            for row in scored
        ],
    }
    key = args.output / "owner-private.json"
    key.write_text(json.dumps(private, indent=2, sort_keys=True) + "\n")
    key.chmod(0o400)
    for folder in (stage1, stage2):
        for file in folder.iterdir():
            file.chmod(0o400)
        folder.chmod(0o500)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for name in (
        "protocol",
        "geometry",
        "held",
        "held-inputs",
        "h-cutoff",
        "b-cutoff",
        "selection",
        "paired",
        "output",
    ):
        parser.add_argument(f"--{name}", type=Path, required=True)
    args = parser.parse_args()
    os.umask(0o077)
    run(args)


if __name__ == "__main__":
    main()
