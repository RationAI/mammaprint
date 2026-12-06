"""Score exactly ten E448 contexts as neutral identities, then compare common area."""

import argparse
import hashlib
import json
import math
import os
import secrets
import shutil
from collections import defaultdict
from fractions import Fraction
from pathlib import Path
from random import SystemRandom
from types import SimpleNamespace

import numpy as np
from PIL import Image

from scripts.ml import acquire_e420_project_native_he as e420
from scripts.ml import audit_e416_tilseg_native_components as t416
from scripts.ml import restore_e440_project_beetle_context as e440


REPORT = Path("outputs/mask-error-driven-loop-20261205")
AUTH = "exact-E452-ten-neutral-negative-native-contexts"
E448_PLAN = "75341a496e1a53f5deea00dc3496cefa08ece6241b86e98b76aaae956214cb80"
E448_RECEIPT = "c944c31205c5e6985d2306a776313a7dfbaefa82d48e3535ea4b0a4293d7bfc0"
E416_LOCK = "70b5a388bc460863e169669a951b9bd27901e9cc8f0822d2af600e9f8e7a02a4"
E435_LOCK = "5b76623508b762381f263b9273ab28b1a039c867374050889a8fe9a78024c922"
E432_LOCK = "51840ba1aaeedfbe5b02cf2bbb3c02a3353fee3080c868c38a496415e7e6a87f"
PITCH = Fraction("0.242797397769517")
EDGE = 50
require = e440.require
NEUTRAL_LOCK = "637f2df3f5f13eb7d71a1e8f79212191b9d41c91f55879562825fbf94d29552f"
NEUTRAL_SHA = "a8c6cd2223d64c33efa153bd9fec917138a62b68db6f5ac52e429c76b952f471"


def private(path, digest, *, limit=500_000):
    return json.loads(e420.read_private(path, digest, limit=limit))


def tensor_sha(value):
    return hashlib.sha256(np.ascontiguousarray(value).view(np.uint8)).hexdigest()


def private_write(path, data):
    raw = e420.encoded(data)
    e420.write_private(path, raw)
    return e420.digest(raw)


def native_grid(footprint):
    return tuple(
        EDGE * math.floor(Fraction(v, EDGE))
        if i < 2
        else EDGE * math.ceil(Fraction(v, EDGE))
        for i, v in enumerate(footprint)
    )


def inside(box, bounds):
    return all(bounds[i] <= box[i] < box[i + 2] <= bounds[i + 2] for i in range(2))


def axes_shape(box):
    return tuple((box[i + 2] - box[i]) // EDGE for i in range(2))


def exact_geometry(member):
    frame = member["native_xyxy"]
    footprint = member["central_native_xyxy"]
    lower = tuple(map(Fraction, member["author_lattice_lower_um_fraction"]))
    grid = native_grid(footprint)
    require(
        e440.image_shape(frame) == (1846, 1846)
        and e440.image_shape(footprint) == (896, 896)
        and inside(grid, frame)
        and inside(footprint, grid)
        and all(
            lower[i] == Fraction(footprint[i] + 448) * PITCH - 224 for i in range(2)
        )
        and tuple(frame)
        == (
            *(math.floor(value / PITCH) for value in lower),
            *(math.ceil((value + 448) / PITCH) for value in lower),
        ),
        "A native context, selected footprint, author frame, or global lattice moved",
    )
    return grid, lower


def independent_cutlines(member):
    box, grid = member["footprint"], member["til_grid"]
    lower = tuple(map(Fraction, member["lower"]))
    x, y = [area.axes(box[axis], grid[axis], lower[axis]) for axis in range(2)]
    independent = [
        area.literal_axis(box[axis], grid[axis], lower[axis]) for axis in range(2)
    ]
    for exact, literal in zip((x, y), independent, strict=True):
        check = defaultdict(int)
        for t, b, mass in exact:
            check[t, b] += mass
        require(
            dict(check) == literal, "Literal per-native-pixel score cutlines differ"
        )
    shape = axes_shape(grid)
    csr = area.projected_csr(x, y, shape[1])
    mx, my = [
        np.bincount(
            (np.arange(box[i], box[i + 2]) - grid[i]) // EDGE, minlength=shape[i]
        )
        for i in range(2)
    ]
    direct = np.multiply.outer(mx, my).ravel()
    require(
        dict(enumerate(map(int, direct))) == csr,
        "Original nominal 896² native support differs",
    )
    return {"cutlines": (x, y), "e421_csr": list(csr.items())}, independent


def geometry_fixture():
    test = area.synthetic()
    frame = [124, 213, 1970, 2059]
    footprint = [599, 688, 1495, 1584]
    lower = [str((v + 448) * PITCH - 224) for v in footprint[:2]]
    grid, found = exact_geometry(
        {
            "native_xyxy": frame,
            "central_native_xyxy": footprint,
            "author_lattice_lower_um_fraction": lower,
        }
    )
    require(
        grid == (550, 650, 1500, 1600) and found == tuple(map(Fraction, lower)),
        "Non-aligned native origin fixture disagrees",
    )
    independent_cutlines({"footprint": footprint, "til_grid": grid, "lower": lower})
    test["production_shape_896_native_448_um_and_global_50px_fixture_verified"] = True
    return test


def aliases(count, prefix):
    items = [prefix + secrets.token_hex(7).upper() for _ in range(count)]
    require(len(set(items)) == count, "Neutral alias collision")
    return items


def make_neutral(args, lock):
    """Custodian only; later scoring commands receive no inputs with original role names."""
    require(
        args.authorization == AUTH, "Required exact local E452 authorization missing"
    )
    plan = private(args.e448_plan, E448_PLAN)
    closure = private(args.e448_root / "restoration.private.json", E448_RECEIPT)
    counts = closure["counts"]
    require(
        closure["experiment"] == "E448"
        and closure["plan_sha256"] == E448_PLAN
        and counts["attempted_requests"] == counts["verified_responses"] == 31
        and counts["compared_exact_chunk_seam_pixels"] == 2151616
        and counts["compared_exact_member_anchor_pixels"] == 224985
        and counts["reserved_compressed_bytes"] == 86626396
        and counts["compressed_bytes"] == 45696069
        and counts["restored_complete_members"] == 10
        and sum(p["primary"] for p in plan["pairs_owner_only"]) == 4
        and len(closure["pairs_owner_only"]) == len(plan["pairs_owner_only"]) == 5,
        "Archived exact ten-context E448 transport receipt differs",
    )
    e420.private_directory(args.e448_root)
    e420.private_directory(args.out.parent)
    require(
        not args.out.exists() and not args.out.is_symlink(),
        "Expected a fresh private E452 staging root",
    )
    args.out.mkdir(mode=0o700)
    neutral = args.out / "neutral"
    custody = args.out / "custody"
    arrays = neutral / "rgb"
    arrays.mkdir(mode=0o700, parents=True)
    custody.mkdir(mode=0o700)
    members = []
    groups = []
    route = []
    names = set()
    pairs = list(
        zip(plan["pairs_owner_only"], closure["pairs_owner_only"], strict=True)
    )
    rng = SystemRandom()
    rng.shuffle(pairs)
    member_aliases = iter(aliases(10, "N"))
    for source_pair, restored in pairs:
        require(
            source_pair["pair_id"] == restored["pair_id"]
            and source_pair["primary"] == restored["primary"]
            and source_pair["source"] == restored["source_evidence"],
            "Verified original context pair source lineage differs",
        )
        exact = {r["id"]: r for r in restored["members"]}
        role_rows = list(source_pair["members"].items())
        rng.shuffle(role_rows)
        group = {}
        for role, original in role_rows:
            rec = exact[original["id"]]
            require(
                all(rec[name] == value for name, value in original.items())
                and rec["archived_l2_correlation"] >= 0.90
                and rec["unique_phase_gap"] >= 1e-6
                and rec["native_phase_xy"]
                == restored["anchor_calibration"]["native_phase_xy"]
                and rec["exact_historical_l0_overlap_pixels"]
                == original["historical_l0_anchor_overlap_px"]
                and rec["rgb_filename"] == original["id"] + ".rgb.npy",
                "A complete registered saved native frame differs from E448",
            )
            grid, lower = exact_geometry(rec)
            alias = next(member_aliases)
            filename = alias + ".npy"
            path = args.e448_root / rec["rgb_filename"]
            names.add(path.name)
            e420.read_private(
                path, rec["rgb_sha256"], digest_only=True, limit=11_000_000
            )
            with (arrays / filename).open("xb") as out, path.open("rb") as source:
                shutil.copyfileobj(source, out)
            raw = b435.exact(arrays / filename, rec["rgb_sha256"], private=True)
            data = np.load(raw, allow_pickle=False, mmap_mode="r")
            require(
                data.shape == (1846, 1846, 3)
                and data.dtype == np.uint8
                and data.flags.c_contiguous
                and not data.flags.writeable,
                "Exact owner staged complete native source array changed",
            )
            indexed = {
                "alias": alias,
                "filename": filename,
                "rgb_sha256": rec["rgb_sha256"],
                "frame": rec["native_xyxy"],
                "footprint": rec["central_native_xyxy"],
                "lower": list(map(str, lower)),
                "til_grid": list(grid),
            }
            independent_cutlines(indexed)
            members.append(indexed)
            for x in range(grid[0], grid[2], EDGE):
                for y in range(grid[1], grid[3], EDGE):
                    group.setdefault((x, y), []).append(alias)
            route.append(
                {
                    "neutral_alias": alias,
                    "pair_id_private": source_pair["pair_id"],
                    "member_role_private": role,
                    "panel_private": source_pair["case_pair"],
                    "case_outcome_private": source_pair["outcome_role"],
                    "original_field_role_private": source_pair["field_role"],
                    "primary_private": source_pair["primary"],
                    "original_member_id_private": original["id"],
                }
            )
        groups.append(
            [{"xy": k, "contributors": sorted(group[k])} for k in sorted(group)]
        )
    require(
        {p.name for p in args.e448_root.iterdir()}
        == {"restoration.private.json", *names}
        and len(members) == 10
        and sum(map(len, groups)) == 3514
        and sum(len(item["contributors"]) == 2 for g in groups for item in g) == 77,
        "Neutral restored RGB or de-duplicated native TILseg tile inventory differs",
    )
    payload = {
        "experiment": "E452",
        "scope_lock_sha256": lock,
        "source_E448_restoration_receipt_sha256": E448_RECEIPT,
        "members": sorted(members, key=lambda r: r["alias"]),
        "global_native_scoring_groups": groups,
    }
    neutral_sha = b435.write(neutral / "manifest.private.json", payload)
    route_sha = b435.write(
        custody / "role-route.private.json",
        {
            "experiment": "E452",
            "neutral_manifest_sha256": neutral_sha,
            "role_release_pending_independent_reader_seal": True,
            "original_E448_receipt_sha256": E448_RECEIPT,
            "roles": sorted(route, key=lambda r: r["neutral_alias"]),
        },
    )
    return {
        "experiment": "E452",
        "scope_lock_sha256": lock,
        "neutral_manifest_sha256": neutral_sha,
        "owner_only_held_role_route_sha256": route_sha,
        "neutral_members": 10,
        "native_tile_instances": 3591,
        "unique_whole_TILseg_native_tiles": 3514,
        "exact_shared_native_tiles_to_deduplicate": 77,
        "synthetic": geometry_fixture(),
    }


def load_neutral(args):
    e420.private_directory(args.neutral)
    e420.private_directory(args.neutral / "rgb")
    manifest_path = args.neutral / "manifest.private.json"
    require(
        manifest_path.stat().st_size == 505_686,
        "Exact sealed neutral manifest size changed",
    )
    manifest = private(manifest_path, args.neutral_sha256, limit=505_686)
    require(
        manifest["experiment"] == "E452"
        and args.neutral_sha256 == NEUTRAL_SHA
        and manifest["scope_lock_sha256"] == NEUTRAL_LOCK
        and manifest["source_E448_restoration_receipt_sha256"] == E448_RECEIPT
        and len(manifest["members"]) == 10
        and len(manifest["global_native_scoring_groups"]) == 5,
        "Exact neutral scoring roster differs",
    )
    expected = {
        "alias",
        "filename",
        "rgb_sha256",
        "frame",
        "footprint",
        "lower",
        "til_grid",
    }
    require(
        all(set(r) == expected for r in manifest["members"]),
        "Neutral scoring metadata contains role or outcome assignments",
    )
    return manifest


def original_rgb(root, member):
    name = member["alias"] + ".npy"
    require(member["filename"] == name, "Unexpected neutral RGB path")
    path = root / "rgb" / name
    e420.read_private(path, member["rgb_sha256"], digest_only=True, limit=11_000_000)
    a = np.load(path, allow_pickle=False, mmap_mode="r")
    require(
        a.shape == (1846, 1846, 3) and a.dtype == np.uint8 and not a.flags.writeable,
        "Exact restored neutral source frame changed",
    )
    return a


def clipped(rgb, frame, box):
    require(inside(box, frame), "Native score support leaves the exact mapped context")
    return rgb[
        box[1] - frame[1] : box[3] - frame[1], box[0] - frame[0] : box[2] - frame[0]
    ]


def tilseg_scores(args, manifest, mode):
    protocol = REPORT / "e416-tilseg-native-components-lock.json"
    require(e440.sha_file(protocol) == E416_LOCK, "Original E416 protocol changed")
    expected = json.loads(protocol.read_bytes())
    base = SimpleNamespace(
        e415_lock=REPORT / "e415-tilseg-default-weights-lock.json",
        e415_probe=REPORT / "e415-tilseg-default-weights-probe.json",
        e415_transport=REPORT / "e415-tilseg-default-weights-transport.json",
        e412_receipt=REPORT / "e412-tilseg-3cc-cpu.json",
        checkpoint=args.checkpoint,
    )
    model, runtime = t416.load_model(base, expected)
    idx = {m["alias"]: m for m in manifest["members"]}
    images = {k: original_rgb(args.neutral, r) for k, r in idx.items()}
    statuses = {
        k: np.full(axes_shape(r["til_grid"]), 255, dtype=np.uint8)
        for k, r in idx.items()
    }
    both = {
        k: np.full((*status.shape, 3), np.nan, dtype=np.float32)
        for k, status in statuses.items()
    }
    score_count = blank_count = duplicate_count = 0
    pending = []
    targets = []

    def flush():
        if not pending:
            return
        stack = np.stack(pending).astype(np.float32) / np.float32(255)
        result = np.asarray(model.predict(stack, verbose=0))
        require(
            result.dtype == np.float32
            and result.shape == (len(pending), 3)
            and np.all(np.isfinite(result) & (result >= 0) & (result <= 1))
            and np.max(np.abs(result.sum(axis=1) - 1)) <= 2e-6,
            "Exact TILseg raw pre-cleanup output contract changed",
        )
        for locations, score in zip(targets, result, strict=True):
            for alias, ix, iy in locations:
                both[alias][ix, iy] = score
        pending.clear()
        targets.clear()

    for group in manifest["global_native_scoring_groups"]:
        for row in group:
            x, y = row["xy"]
            box = (x, y, x + EDGE, y + EDGE)
            subs = []
            places = []
            for alias in row["contributors"]:
                member = idx[alias]
                grid = member["til_grid"]
                require(
                    inside(box, grid),
                    "TILseg genuine extent leaves the neutral frozen selection",
                )
                ix, iy = (x - grid[0]) // EDGE, (y - grid[1]) // EDGE
                require(
                    statuses[alias][ix, iy] == 255, "A native cell was scored twice"
                )
                subs.append(clipped(images[alias], member["frame"], box))
                places.append((alias, ix, iy))
            require(
                len(subs) in (1, 2)
                and all(np.array_equal(subs[0], a) for a in subs[1:]),
                "One shared restored global native tile is not pixel-identical",
            )
            duplicate_count += len(subs) - 1
            resized = np.asarray(Image.fromarray(subs[0]).resize((48, 48)))
            if t416.blank(resized):
                blank_count += 1
                for alias, ix, iy in places:
                    statuses[alias][ix, iy] = t416.BLANK
            else:
                score_count += 1
                for alias, ix, iy in places:
                    statuses[alias][ix, iy] = t416.SCORED
                pending.append(resized)
                targets.append(places)
                if len(pending) == t416.AUTHOR_BATCH:
                    flush()
        flush()
    require(
        score_count + blank_count == 3514 and duplicate_count == 77,
        "Original native scores did not close",
    )
    slots = {}
    for alias in sorted(idx):
        status, prob = statuses[alias], both[alias]
        require(
            np.all((status == t416.SCORED) | (status == t416.BLANK))
            and np.all(np.isnan(prob[status == t416.BLANK]))
            and np.all(np.isfinite(prob[status == t416.SCORED])),
            "Exact native shared availability is inconsistent",
        )
        dest = mode / (alias + ".til.npz")
        with dest.open("xb") as stream:
            np.savez_compressed(stream, status=status, probability=prob)
        slots[alias] = {
            "file": dest.name,
            "sha256": e440.sha_file(dest),
            "status_x_y_sha256": tensor_sha(status),
            "raw_x_y_channel_sha256": tensor_sha(prob),
        }
    return {
        "runtime": runtime,
        "unique_scored_tiles": score_count,
        "unique_blank_tiles": blank_count,
        "unique_native_tiles": 3514,
        "duplicates_reconciled": duplicate_count,
        "slots": slots,
    }


def beetle_scores(args, manifest, mode):
    pin = b435.read(
        REPORT / "e435-distilled-beetle-native-readout-lock.json", E435_LOCK
    )["pins"]
    lock = b435.read(
        REPORT / "e432-distilled-beetle-learned-compatibility-lock.json", E432_LOCK
    )
    model, torch = b435.load_model(args, pin, lock)
    slots = {}
    runner = {"out": mode, "torch": torch, "model": model, "slots": slots}
    for member in manifest["members"]:
        a = original_rgb(args.neutral, member)
        out = b435.score(
            runner,
            member["alias"],
            a,
            PITCH,
            tuple(map(Fraction, member["lower"])),
            tuple(member["frame"][:2]),
            {"source_rgb_sha256": member["rgb_sha256"]},
        )
        require(
            out is not None, "A genuine full fixed BEETLE patch had invalid raw scores"
        )
    require(len(slots) == 10, "Original ten exact BEETLE scores incomplete")
    return {
        "strict_E432_tensor_digest_sha256": pin["e432_strict_assigned_tensor_digest"],
        "threads": [4, 1],
        "slots": slots,
    }


def independent_common(independent, status, tilt, beetle, result):
    x, y = independent
    wt = defaultdict(int)
    wb = defaultdict(int)
    for (tx, bx), wi in x.items():
        for (ty, by), hj in y.items():
            if status[tx, ty] == t416.SCORED:
                weight = wi * hj
                wt[tx, ty] += weight
                wb[by, bx] += weight
    n = sum(wt.values())
    require(
        n
        == sum(wb.values())
        == result["scored_shared_native_area_px2"] * area.NATIVE**2,
        "Independent literal native intersections reproduce different common support",
    )
    for name, p, keys, ws in (
        ("tilseg", tilt, area.TILSEG_CHANNELS, wt),
        ("beetle", beetle, area.BEETLE_CHANNELS, wb),
    ):
        detail = result[name]
        if n == 0:
            require(
                detail["raw_channel_means"] is None,
                "An all-blank common geometry received scores",
            )
            continue
        hard = [0] * len(keys)
        for key, w in ws.items():
            hard[int(p[key].argmax())] += w
        for ix, k in enumerate(keys):
            soft = math.fsum(float(p[key][ix]) * (w / n) for key, w in ws.items())
            require(
                math.isclose(
                    soft, detail["raw_channel_means"][k], rel_tol=0, abs_tol=1e-14
                )
                and float(Fraction(hard[ix], n))
                == detail["raw_leading_class_fraction"][k],
                "Independent common raw soft or hard area statistic differs",
            )


def join(args, manifest, lock):
    rows = {}
    t_receipt = private(args.tilseg / "score-receipt.private.json", args.tilseg_sha256)
    b_receipt = private(args.beetle / "score-receipt.private.json", args.beetle_sha256)
    expect = {m["alias"] for m in manifest["members"]}
    model_pins = b435.read(
        REPORT / "e435-distilled-beetle-native-readout-lock.json", E435_LOCK
    )["pins"]
    for label, receipt in (("tilseg", t_receipt), ("beetle", b_receipt)):
        require(
            receipt["experiment"] == "E452"
            and receipt["mode"] == label
            and receipt["worker_sha256"] == b435.sha(Path(__file__))
            and receipt["scope_lock_sha256"] == lock
            and receipt["neutral_manifest_sha256"] == args.neutral_sha256
            and set(receipt["slots"]) == expect,
            "Wrong exact neutral pass range or alias roles",
        )
    require(
        t_receipt["unique_native_tiles"] == 3514
        and t_receipt["duplicates_reconciled"] == 77
        and t_receipt["unique_scored_tiles"] + t_receipt["unique_blank_tiles"] == 3514
        and b_receipt["strict_E432_tensor_digest_sha256"]
        == model_pins["e432_strict_assigned_tensor_digest"]
        and b_receipt["threads"] == [4, 1],
        "The original learned replay or deduplicated native tile inventory differs",
    )
    for member in manifest["members"]:
        alias = member["alias"]
        row = t_receipt["slots"][alias]
        tile_path = b435.exact(args.tilseg / row["file"], row["sha256"], private=True)
        require(
            row["file"] == alias + ".til.npz", "Unexpected native score archive name"
        )
        with np.load(tile_path, allow_pickle=False) as t:
            status, probs = t["status"], t["probability"]
        row = b_receipt["slots"][alias]
        require(
            row["state"] == "scored" and row["raw_file"] == f"raw/{alias}.npy",
            "Frozen neutral BEETLE output missing",
        )
        b = np.load(
            b435.exact(
                args.beetle / row["raw_file"], row["raw_file_sha256"], private=True
            ),
            allow_pickle=False,
        )
        require(
            status.shape == axes_shape(member["til_grid"])
            and status.dtype == np.uint8
            and probs.dtype == np.float32
            and probs.shape == (*status.shape, 3)
            and np.all((status == t416.SCORED) | (status == t416.BLANK))
            and np.all(np.isnan(probs[status == t416.BLANK]))
            and np.all(np.isfinite(probs[status == t416.SCORED]))
            and np.all(
                (probs[status == t416.SCORED] >= 0)
                & (probs[status == t416.SCORED] <= 1)
            )
            and np.max(np.abs(probs[status == t416.SCORED].sum(axis=1) - 1), initial=0)
            <= 2e-6
            and b435.tensor_sha(status)
            == t_receipt["slots"][alias]["status_x_y_sha256"]
            and b435.tensor_sha(probs)
            == t_receipt["slots"][alias]["raw_x_y_channel_sha256"]
            and b435.valid_probability(b)
            and b435.tensor_sha(b) == row["raw_probability_sha256"],
            "Exact original shared-scoring raw support or bytes disagree",
        )
        geometry, alternative = independent_cutlines(member)
        scores, exact = area.shared(geometry, status, probs, b)
        independent_common(alternative, status, probs, b, scores)
        rows[alias] = {
            **scores,
            "exact_shared_grouped_epithelial_probability_or_null": {
                k: str(x[0]) if x[0] is not None else None for k, x in exact.items()
            },
            "exact_shared_leading_epithelial_area_fraction_or_null": {
                k: str(x[1]) if x[1] is not None else None for k, x in exact.items()
            },
            "independent_native_lattice_and_raw_area_crosscheck": True,
        }
    return {
        "experiment": "E452",
        "scope_lock_sha256": lock,
        "neutral_manifest_sha256": args.neutral_sha256,
        "tilseg_raw_receipt_sha256": args.tilseg_sha256,
        "beetle_raw_receipt_sha256": args.beetle_sha256,
        "role_release_held": True,
        "neutral_scores_owner_only": rows,
    }


def new_output(path):
    e420.private_directory(path.parent)
    require(
        not path.exists() and not path.is_symlink(),
        "Use a fresh private output directory",
    )
    path.mkdir(mode=0o700)


def locked(args):
    require(
        not args.lock.is_symlink() and e440.sha_file(args.lock) == args.lock_sha256,
        "Exact frozen E452 runtime lock differs",
    )
    control = json.loads(args.lock.read_bytes())
    require(
        control["experiment"] == "E452"
        and control["worker_sha256"] == e440.sha_file(Path(__file__))
        and control["preserved_original_neutral_lock_sha256"] == NEUTRAL_LOCK
        and control["preserved_original_neutral_manifest_sha256"] == NEUTRAL_SHA,
        "E452 frozen scorer or lock changed",
    )
    for module, k in (
        ("audit_e442_project_beetle_tilseg_shared_area.py", "e442_worker_sha256"),
        ("audit_e416_tilseg_native_components.py", "e416_worker_sha256"),
        ("audit_e435_distilled_beetle_native_readout.py", "e435_worker_sha256"),
    ):
        require(
            control[k] == e440.sha_file(Path(__file__).with_name(module)),
            "An exact reused scorer or native lattice primitive changed",
        )
    return args.lock_sha256


def main():
    global area, b435
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--lock", type=Path, required=True)
    parser.add_argument("--lock-sha256", required=True)
    sub = parser.add_subparsers(dest="mode", required=True)
    sub.add_parser("prepare")
    stage = sub.add_parser("neutralize-local")
    t = sub.add_parser("tilseg-local")
    b = sub.add_parser("beetle-local")
    j = sub.add_parser("join-local")
    for m in (stage, t, b, j):
        m.add_argument("--authorization", choices=[AUTH], required=True)
        m.add_argument("--out", type=Path, required=True)
    for k in ("e448-plan", "e448-root"):
        stage.add_argument(f"--{k}", type=Path, required=True)
    for m in (t, b, j):
        m.add_argument("--neutral", type=Path, required=True)
        m.add_argument("--neutral-sha256", required=True)
    t.add_argument("--checkpoint", type=Path, required=True)
    for k in ("e431-runtime", "e432-stage"):
        b.add_argument(f"--{k}", type=Path, required=True)
    for k in ("tilseg", "beetle"):
        j.add_argument(f"--{k}", type=Path, required=True)
        j.add_argument(f"--{k}-sha256", required=True)
    args = parser.parse_args()
    os.umask(0o077)
    lock = locked(args)
    if args.mode != "tilseg-local":
        from scripts.ml import audit_e435_distilled_beetle_native_readout as b435
        from scripts.ml import audit_e442_project_beetle_tilseg_shared_area as area

        require(
            area.PITCH == PITCH, "Original exact native joint scoring scale changed"
        )
    if args.mode == "prepare":
        print(
            json.dumps(
                {
                    "experiment": "E452",
                    "scope_lock_sha256": lock,
                    "synthetic": geometry_fixture(),
                    "real_rgb_or_learned_bodies_opened": False,
                },
                sort_keys=True,
                indent=2,
            )
        )
    elif args.mode == "neutralize-local":
        proof = make_neutral(args, lock)
        b435.write(args.out / "custody/preparation.private.json", proof)
        print(json.dumps(proof, sort_keys=True, indent=2))
    else:
        manifest = load_neutral(args)
        new_output(args.out)
        if args.mode == "join-local":
            proof = join(args, manifest, lock)
            sha = b435.write(args.out / "neutral-joined.private.json", proof)
        else:
            is_tilseg = args.mode == "tilseg-local"
            run_dir = args.out
            if not is_tilseg:
                (run_dir / "raw").mkdir(mode=0o700)
            score = (
                tilseg_scores(args, manifest, run_dir)
                if is_tilseg
                else beetle_scores(args, manifest, run_dir)
            )
            sha = private_write(
                args.out / "score-receipt.private.json",
                {
                    **score,
                    "experiment": "E452",
                    "mode": "tilseg" if is_tilseg else "beetle",
                    "worker_sha256": e440.sha_file(Path(__file__)),
                    "scope_lock_sha256": lock,
                    "neutral_manifest_sha256": args.neutral_sha256,
                },
            )
        print(sha)


if __name__ == "__main__":
    main()
