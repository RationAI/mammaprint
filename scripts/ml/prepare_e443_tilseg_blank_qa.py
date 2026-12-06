"""Freeze and package only the two E434 miss-case blank-support comparisons."""

import argparse
import ast
import hashlib
import json
import os
import secrets
from collections import Counter, deque
from pathlib import Path
from random import SystemRandom

import numpy as np
from PIL import Image, ImageDraw
from PIL import __version__ as pillow_version

from scripts.ml import acquire_e420_project_native_he as e420
from scripts.ml import audit_e416_tilseg_native_components as e416
from scripts.ml import restore_e440_project_beetle_context as array_custody


REPORT = Path("outputs/mask-error-driven-loop-20261205")
CELL = 50
CONTEXT = 256
SCALE = 6
FRAME = 8
CASES = ("miss_1", "miss_2")
require = e420.require
PROMPT = """# H&E tile review

For each neutral sample, describe what is visibly present inside the enlarged small tile.
Use its accompanying context only to interpret the small tile. The four short outer
margin marks point to the center of the unmodified context. Use the neutral sample
alias in the review form.

Record whether tissue is visible in the small tile, whether its appearance is
gradable, what features you can see, and your confidence. If the sample is ambiguous,
record uncertainty and describe why. Use only these two H&E views for each sample.
"""


def file_sha(path):
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def read(path, digest, *, private=False):
    if private:
        return json.loads(e420.read_private(path, digest))
    require(
        not path.is_symlink() and file_sha(path) == digest,
        "Pinned public proof changed",
    )
    return json.loads(path.read_bytes())


def write(path, data):
    raw = e420.encoded(data)
    e420.write_private(path, raw)
    return e420.digest(raw)


def field_key(row):
    return row["case"], row["field"]


def original_key(row):
    return row["source_case_private"], row["source_field_private"]


def inside(box, bounds):
    return all(bounds[i] <= box[i] < box[i + 2] <= bounds[i + 2] for i in range(2))


def context_box(tile):
    x, y = tile[0] + CELL // 2, tile[1] + CELL // 2
    return (x - CONTEXT // 2, y - CONTEXT // 2, x + CONTEXT // 2, y + CONTEXT // 2)


def disjoint(a, b):
    return any(max(a[i], b[i]) >= min(a[i + 2], b[i + 2]) for i in range(2))


def tile_box(origin, x, y):
    x0, y0 = origin[0] + x * CELL, origin[1] + y * CELL
    return (x0, y0, x0 + CELL, y0 + CELL)


def neighbors(point):
    x, y = point
    return ((x - 1, y), (x + 1, y), (x, y - 1), (x, y + 1))


def blank_cell_rankings(blank):
    remaining = set(map(tuple, np.argwhere(blank).tolist()))
    ranks = []
    while remaining:
        seed = min(remaining)
        remaining.remove(seed)
        component = {seed}
        pending = deque([seed])
        while pending:
            for point in neighbors(pending.popleft()):
                if point in remaining:
                    remaining.remove(point)
                    component.add(point)
                    pending.append(point)
        edge = {
            point
            for point in component
            if any(n not in component for n in neighbors(point))
        }
        depth = dict.fromkeys(edge, 1)
        pending = deque(edge)
        while pending:
            point = pending.popleft()
            for adjacent in neighbors(point):
                if adjacent in component and adjacent not in depth:
                    depth[adjacent] = depth[point] + 1
                    pending.append(adjacent)
        ranks.extend((-len(component), -depth[x, y], x, y) for x, y in component)
    return ranks


def select_cells(status, native_bounds, footprint):
    width, height = status.shape
    xlo, ylo = (-(-(footprint[i] - native_bounds[i]) // CELL) for i in range(2))
    xhi, yhi = ((footprint[i + 2] - native_bounds[i]) // CELL for i in range(2))
    require(
        inside(footprint, native_bounds)
        and 0 <= xlo < xhi <= width
        and 0 <= ylo < yhi <= height,
        "Original target lacks a valid exact complete-cell lattice",
    )
    section = status[xlo:xhi, ylo:yhi]
    blank = section == e416.BLANK
    scored = np.argwhere(section == e416.SCORED)
    ranks = blank_cell_rankings(blank)
    if not ranks:
        return {"abstained": "no_complete_blank_cell"}
    neg_size, neg_depth, x_blank, y_blank = min(ranks)
    bx, by = x_blank + xlo, y_blank + ylo
    b_tile = tile_box(native_bounds, bx, by)
    b_context = context_box(b_tile)
    if not inside(b_context, native_bounds):
        return {"abstained": "fixed_blank_context_exceeds_verified_source"}
    controls = []
    for lx, ly in scored:
        x, y = int(lx) + xlo, int(ly) + ylo
        tile = tile_box(native_bounds, x, y)
        context = context_box(tile)
        if inside(context, native_bounds) and disjoint(context, b_context):
            controls.append(((x - bx) ** 2 + (y - by) ** 2, x, y, tile, context))
    if not controls:
        return {"abstained": "no_complete_context_disjoint_scored_control"}
    distance, sx, sy, s_tile, s_context = min(controls)
    require(
        inside(b_tile, footprint)
        and inside(s_tile, footprint)
        and status[bx, by] == e416.BLANK
        and status[sx, sy] == e416.SCORED,
        "The measured full tile status or original target footprint changed",
    )
    return {
        "blank_component_cells": -neg_size,
        "blank_cell_depth_in_4_neighbor_steps": -neg_depth,
        "complete_blank_candidates": int(blank.sum()),
        "complete_scored_candidates": len(scored),
        "eligible_disjoint_scored_controls": len(controls),
        "squared_control_center_distance_native_px": distance * CELL**2,
        "tiles": {
            "blank": {"tile": b_tile, "context": b_context, "indices": [bx, by]},
            "scored": {"tile": s_tile, "context": s_context, "indices": [sx, sy]},
        },
    }


def synthetic_fixture():
    status = np.zeros((28, 27), dtype=np.uint8)
    status[12:15, 11:14] = e416.BLANK
    status[6:8, 6:8] = e416.BLANK
    bounds = (200, 300, 1600, 1650)
    footprint = (403, 504, 1299, 1400)
    result = select_cells(status, bounds, footprint)
    blank = result["tiles"]["blank"]
    control = result["tiles"]["scored"]
    require(
        result["blank_component_cells"] == 9
        and result["blank_cell_depth_in_4_neighbor_steps"] == 2
        and blank["indices"] == [13, 12]
        and control["indices"] == [7, 12]
        and result["squared_control_center_distance_native_px"] == 300**2
        and disjoint(blank["context"], control["context"]),
        "Synthetic largest component, interior or deterministic comparator changed",
    )
    require(
        select_cells(np.zeros_like(status), bounds, footprint)["abstained"]
        == "no_complete_blank_cell"
        and select_cells(np.ones_like(status), bounds, footprint)["abstained"]
        == "no_complete_context_disjoint_scored_control",
        "Synthetic unsupported cases must abstain",
    )
    return True


def config(args):
    doc = read(args.lock, args.lock_sha256)
    require(
        doc["experiment"] == "E443"
        and doc["worker_sha256"] == file_sha(Path(__file__))
        and file_sha(Path(e416.__file__)) == doc["pins"]["e416_worker"],
        "Frozen E443 selection or E416 predicate binding changed",
    )
    p = doc["pins"]
    reported = read(
        REPORT / "e434-e430-tilseg-exact-footprint-result.json", p["e434_result"]
    )
    support = read(
        REPORT / "e434-e430-tilseg-exact-footprint-verification.json",
        p["e434_verification"],
    )
    learned = read(
        REPORT / "e421-tilseg-project-fields-run-verification.json",
        p["e421_verification"],
    )
    protocol = read(REPORT / "e421-tilseg-project-fields-lock.json", p["e421_lock"])
    setup = read(REPORT / "e416-tilseg-native-components-lock.json", p["e416_lock"])
    probe = read(REPORT / "e415-tilseg-default-weights-probe.json", p["e415_probe"])
    transport = read(
        REPORT / "e415-tilseg-default-weights-transport.json", p["e415_transport"]
    )
    require(
        support["aggregate_deidentified_result_sha256"] == p["e434_result"]
        and support["source_e421_exact_two_pass_raw_receipt_sha256"]
        == p["e421_raw_receipt"]
        and support["source_e421_independent_quantitative_result_sha256"]
        == learned["quantitative_aggregate_sha256"]
        == p["e421_quantitative"]
        and reported["frozen_pre_score_plan_sha256"] == p["e434_plan"]
        and learned["first_and_repeat_raw_receipt_sha256"] == p["e421_raw_receipt"]
        and learned["verified_e420_handoff_sha256"] == p["e420_handoff"]
        and protocol["pins"]["e416_protocol"] == p["e416_lock"]
        and protocol["pins"]["e416_worker"] == p["e416_worker"]
        and setup["author_release"]["e415_learned_probe_sha256"] == p["e415_probe"]
        and setup["author_release"]["e415_checkpoint_sha256"] == p["checkpoint_sha256"]
        and setup["author_release"]["implement_py_git_blob_sha1"]
        == p["author_implement_git_blob_sha1"]
        and probe["weight_sha256"] == p["checkpoint_sha256"]
        and probe["topology_only_complete_tensor_parity"]
        and transport["sha256"] == p["checkpoint_sha256"],
        "E434, E421 or exact learned-checkpoint lineage differs",
    )
    sources = read(args.handoff, p["e420_handoff"], private=True)
    plan = read(args.prescore, p["e434_plan"], private=True)
    r1 = read(
        args.score_first / "raw-receipt.private.json",
        p["e421_raw_receipt"],
        private=True,
    )
    r2 = read(
        args.score_repeat / "raw-receipt.private.json",
        p["e421_raw_receipt"],
        private=True,
    )
    require(
        r1 == r2
        and args.score_first.resolve() != args.score_repeat.resolve()
        and r1["actual_release_has_no_cleanup"]
        and r1["e420_handoff_sha256"] == p["e420_handoff"]
        and r1["runtime"]["pillow"] == pillow_version == "13.0.0"
        and r1["lock_sha256"] == p["e421_lock"],
        "Exact E421 status or author resize runtime differs",
    )
    return doc, reported, sources, plan, r1


def statuses(args, row, shape):
    for root in (args.score_first, args.score_repeat):
        e420.private_directory(root)
        e420.read_private(root / row["file"], row["sha256"], digest_only=True)
    with np.load(args.score_first / row["file"], allow_pickle=False) as archive:
        status = archive["status"]
    require(
        status.dtype == np.uint8
        and status.shape == shape
        and np.all((status == e416.BLANK) | (status == e416.SCORED))
        and int((status == e416.BLANK).sum()) == row["blank_native_cells"],
        "Pinned native complete-cell statuses changed",
    )
    return status


def select(args, checked):
    doc, result, handoff, plan, scores = checked
    source_rows = {field_key(row): row for row in handoff["fields"]}
    score_rows = {field_key(row): row for row in scores["fields"]}
    private = {
        row["future_e421_score_file"].split(".")[0]: row for row in plan["pairs"]
    }
    require(
        len(source_rows) == len(score_rows) == len(private) == 12,
        "Original exact field inventory differs",
    )
    rows = []
    for case in CASES:
        choices = [
            row for row in result["fixed_pair_members"] if row["anonymous_case"] == case
        ]
        require(
            len(choices) == 4,
            "Expected four frozen target footprints for this missed case",
        )
        winner = min(
            choices,
            key=lambda row: (
                -int(row["members"]["target"]["blank_native_area_px2"]),
                row["registered_pair_index"],
            ),
        )
        target = winner["members"]["target"]
        require(
            all(
                r["members"]["target"]["nominal_native_area_px2"] == 896**2
                for r in choices
            ),
            "Exact blank area fractions cannot be compared",
        )
        original = private[winner["registered_pair_index"]]
        key = original_key(original)
        source = source_rows[key]
        score = score_rows[key]
        native_bounds = source["canonical_l0_xyxy"]
        footprint = original["members"]["target"]["native_xyxy_private"]
        require(
            original["anonymous_case"] == case
            and score["file"] == original["future_e421_score_file"]
            and source["registration"]["max_abs_shift_l2_pixels"] == 0
            and e420.MAX_NATIVE_AXIS >= CONTEXT,
            "The original fixed E434 field does not match verified E420/E421 provenance",
        )
        shape = (
            (native_bounds[2] - native_bounds[0]) // CELL,
            (native_bounds[3] - native_bounds[1]) // CELL,
        )
        require(
            tuple(original["score_grid_wh"]) == shape, "Archived lattice shape differs"
        )
        status = statuses(args, score, shape)
        old = original["members"]["target"]
        cells = np.asarray(old["native_50px_flat_indices"], dtype=np.int64)
        areas = np.asarray(old["native_overlap_px2"], dtype=np.int64)
        require(
            int(areas[status.ravel()[cells] == e416.BLANK].sum())
            == target["blank_native_area_px2"]
            and int(areas.sum()) == 896**2,
            "The public E434 target blank denominator does not reproduce",
        )
        picked = select_cells(status, native_bounds, footprint)
        rows.append(
            {
                "case_group_private": case,
                "e434_ordinal_field_private": winner["registered_pair_index"],
                "exact_original_target_footprint_native_xyxy": footprint,
                "exact_target_blank_native_px2": target["blank_native_area_px2"],
                "original_canonical_source": {
                    key: source[key]
                    for key in (
                        "canonical_l0_xyxy",
                        "canonical_rgb_npy_path",
                        "canonical_rgb_sha256",
                        "canonical_rgb_shape_yx3",
                        "source_metadata_sha256",
                    )
                },
                "selected": picked,
            }
        )
    return {
        "experiment": "E443",
        "scope_lock_sha256": args.lock_sha256,
        "worker_sha256": doc["worker_sha256"],
        "source_e421_raw_receipt_sha256": doc["pins"]["e421_raw_receipt"],
        "source_e434_result_sha256": doc["pins"]["e434_result"],
        "pre_rgb_selection": True,
        "cases": rows,
    }


def author_predicate(args, pins):
    implementation = e420.read_private(
        args.implementation, pins["author_implement_sha256"]
    )
    require(
        e416.git_blob(implementation) == pins["author_implement_git_blob_sha1"],
        "Author release predicate source blob changed",
    )
    tree = ast.parse(implementation)
    (function,) = [
        node
        for node in tree.body
        if isinstance(node, ast.FunctionDef) and node.name == "goodTile"
    ]
    namespace = {"np": np, "__builtins__": {"float": float}}
    exec(
        compile(
            ast.Module(body=[function], type_ignores=[]), "<pinned-goodTile>", "exec"
        ),
        namespace,
    )
    require(
        args.checkpoint.stat().st_size == 86_516_200, "Exact E415 HDF5 size differs"
    )
    e420.read_private(args.checkpoint, pins["checkpoint_sha256"], digest_only=True)
    return namespace["goodTile"]


def crop(array, source_bounds, region):
    require(
        inside(region, source_bounds), "Reader view leaves the verified native source"
    )
    return np.asarray(
        array[
            region[1] - source_bounds[1] : region[3] - source_bounds[1],
            region[0] - source_bounds[0] : region[2] - source_bounds[0],
        ]
    )


def image_bytes(image):
    import io

    stream = io.BytesIO()
    image.save(stream, format="PNG")
    return stream.getvalue()


def save_image(path, image):
    expected = image_bytes(image)
    e420.write_private(path, expected)
    with Image.open(path, formats=("PNG",)) as reopened:
        require(
            reopened.mode == "RGB"
            and np.array_equal(np.asarray(reopened), np.asarray(image))
            and not reopened.info,
            "Reader PNG changed source display pixels or leaked metadata",
        )
    return {
        "sha256": e420.digest(expected),
        "bytes": len(expected),
        "shape_xy": list(image.size),
    }


def framed_context(context):
    size = CONTEXT + 2 * FRAME
    center = size // 2
    framed = Image.new("RGB", (size, size), (24, 24, 24))
    framed.paste(Image.fromarray(context), (FRAME, FRAME))
    marks = ImageDraw.Draw(framed)
    color = (251, 219, 108)
    marks.line((center, 1, center, FRAME - 2), fill=color, width=1)
    marks.line((center, size - FRAME + 1, center, size - 2), fill=color, width=1)
    marks.line((1, center, FRAME - 2, center), fill=color, width=1)
    marks.line((size - FRAME + 1, center, size - 2, center), fill=color, width=1)
    require(
        np.array_equal(np.asarray(framed)[FRAME:-FRAME, FRAME:-FRAME], context),
        "Context center marks modified native tissue RGB",
    )
    return framed


def render(args, checked, route, route_sha):
    doc = checked[0]
    good_tile = author_predicate(args, doc["pins"])
    e420.private_directory(args.out.parent)
    args.out.mkdir(mode=0o700)
    readers = args.out / "readers"
    custody = args.out / "custody"
    readers.mkdir(mode=0o700)
    custody.mkdir(mode=0o700)
    blind_path = custody / "blind-routing.private.json"
    rng = SystemRandom()
    cases = [row for row in route["cases"] if "tiles" in row["selected"]]
    rng.shuffle(cases)
    hidden = {}
    seen = set()
    for row in cases:
        packet = "Q" + secrets.token_hex(5).upper()
        require(packet not in hidden, "Neutral packet collision")
        roles = list(row["selected"]["tiles"])
        rng.shuffle(roles)
        visits = []
        for role in roles:
            alias = "V" + secrets.token_hex(5).upper()
            require(alias not in seen, "Neutral view collision")
            seen.add(alias)
            visits.append(
                {
                    "view_alias": alias,
                    "role_private": role,
                    **row["selected"]["tiles"][role],
                }
            )
        hidden[packet] = {**row, "views": visits}
    blind_sha = write(
        blind_path,
        {
            "experiment": "E443",
            "pre_rgb_route_sha256": route_sha,
            "routing_private": hidden,
        },
    )
    packets = {}
    total_bytes = 0
    predicate_checks = 0
    for packet, row in hidden.items():
        folder = readers / packet
        folder.mkdir(mode=0o700)
        source = row["original_canonical_source"]
        archived = {
            "cached_rgb_owner_only_path": source["canonical_rgb_npy_path"],
            "cached_rgb_sha256": source["canonical_rgb_sha256"],
            "cached_field_l0_xyxy": source["canonical_l0_xyxy"],
        }
        array, identity = array_custody.read_source(archived)
        bounds = source["canonical_l0_xyxy"]
        require(
            list(array.shape) == source["canonical_rgb_shape_yx3"],
            "Exact E420 native shape changed",
        )
        issued = []
        file_receipts = {}
        for visit in row["views"]:
            tile = crop(array, bounds, visit["tile"])
            context = crop(array, bounds, visit["context"])
            require(
                tile.shape == (CELL, CELL, 3)
                and context.shape == (CONTEXT, CONTEXT, 3)
                and np.array_equal(context[103:153, 103:153], tile),
                "Exact selected tile is displaced within its native context",
            )
            resized = Image.fromarray(tile).resize((48, 48))
            numerics = np.asarray(resized)
            expected_blank = visit["role_private"] == "blank"
            white = int(np.all(numerics > 230, axis=-1).sum())
            require(
                (not good_tile(resized)) == e416.blank(numerics) == expected_blank
                and (10 * white > 9 * 48**2) == expected_blank,
                "The archived E421 status does not reproduce the pinned raw RGB predicate",
            )
            predicate_checks += 1
            alias = visit["view_alias"]
            tile_name, context_name = alias + "-tile.png", alias + "-context.png"
            enlarged = np.repeat(np.repeat(tile, SCALE, axis=0), SCALE, axis=1)
            file_receipts[tile_name] = save_image(
                folder / tile_name, Image.fromarray(enlarged)
            )
            file_receipts[context_name] = save_image(
                folder / context_name, framed_context(context)
            )
            issued.append(
                {
                    "sample": alias,
                    "tile": tile_name,
                    "context": context_name,
                    "tissue_visible": None,
                    "gradability": None,
                    "description": None,
                    "confidence": None,
                }
            )
        require(
            array_custody.source_identity(Path(archived["cached_rgb_owner_only_path"]))
            == identity,
            "E420 array changed during preparation",
        )
        form = "review-form.json"
        prompt = "review-prompt.md"
        write(folder / form, {"packet": packet, "samples": issued})
        e420.write_private(folder / prompt, PROMPT.encode())
        require(
            {p.name for p in folder.iterdir()} == {*file_receipts, form, prompt},
            "Unexpected or unblinded supporting files in reader packet",
        )
        packets[packet] = {
            "files": file_receipts,
            "form_sha256": file_sha(folder / form),
            "prompt_sha256": file_sha(folder / prompt),
        }
        total_bytes += sum(row["bytes"] for row in file_receipts.values())
    require(
        file_sha(blind_path) == blind_sha and predicate_checks == 2 * len(cases),
        "Blinding routes or predicate inventory changed",
    )
    seal_sha = write(
        custody / "blinded-packet-lock.private.json",
        {"experiment": "E443", "packets": packets},
    )
    return {
        "experiment": "E443",
        "scope_lock_sha256": args.lock_sha256,
        "worker_sha256": doc["worker_sha256"],
        "owner_pre_rgb_route_sha256": route_sha,
        "owner_only_neutral_route_sha256": blind_sha,
        "owner_only_blinded_packet_lock_sha256": seal_sha,
        "selected_case_count": len(route["cases"]),
        "sealed_owner_only_packets": len(packets),
        "abstentions": dict(
            Counter(
                row["selected"]["abstained"]
                for row in route["cases"]
                if "abstained" in row["selected"]
            )
        ),
        "native_tile_views": predicate_checks,
        "native_context_views": predicate_checks,
        "exact_release_blank_predicates_reproduced": predicate_checks,
        "author_resize_pillow_version": pillow_version,
        "display_png_bytes": total_bytes,
        "lossless_50x50_integer_enlargement_and_unmodified_native_context_verified": True,
        "source_or_selection_roles_visible_to_readers": False,
        "visual_interpretations_completed": 0,
        "new_network_or_inference": False,
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("phase", choices=("freeze", "prepare"))
    for name in ("lock", "handoff", "prescore", "score-first", "score-repeat", "route"):
        parser.add_argument(f"--{name}", type=Path, required=True)
    parser.add_argument("--lock-sha256", required=True)
    parser.add_argument("--route-sha256")
    for name in ("out", "implementation", "checkpoint"):
        parser.add_argument(f"--{name}", type=Path)
    args = parser.parse_args()
    os.umask(0o077)
    synthetic_fixture()
    checked = config(args)
    route = select(args, checked)
    if args.phase == "freeze":
        e420.private_directory(args.route.parent)
        print(write(args.route, route))
        return
    require(
        all((args.route_sha256, args.out, args.implementation, args.checkpoint)),
        "Exact frozen route and source identities are required",
    )
    frozen = read(args.route, args.route_sha256, private=True)
    require(
        e420.encoded(route) == e420.encoded(frozen),
        "Deterministic geometry replay differs from the pre-RGB selection",
    )
    result = render(args, checked, route, args.route_sha256)
    receipt = write(args.out / "custody/preparation-receipt.private.json", result)
    print(
        e420.encoded(
            {**result, "owner_only_preparation_receipt_sha256": receipt}
        ).decode(),
        end="",
    )


if __name__ == "__main__":
    main()
