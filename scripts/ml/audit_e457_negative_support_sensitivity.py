"""Reproduce E455, then test only the consequences of E452's unavailable area."""

import argparse
import json
import os
from collections import defaultdict
from fractions import Fraction
from pathlib import Path

import numpy as np

from scripts.ml import acquire_e420_project_native_he as custody
from scripts.ml import audit_e435_distilled_beetle_native_readout as beetle
from scripts.ml import audit_e442_project_beetle_tilseg_shared_area as area


REPORT = Path("outputs/mask-error-driven-loop-20261205")
AUTH = "exact-E457-existing-negative-support-only"
PLAN_SHA = "5fe9e1e4f810100a09e1eb5836337c6c1ded7e66a18b989913f4891a63c527df"
PARITY_SHA = "5f3cc33ef0b646334e95defa648cedad62bc2472a8b26ea578e030c0651ba281"
OUTCOME_SHA = "87aee80f29df30073ae3742bbdc5d315a963f63434ed37c51088d469d13f9ab5"
OWNER_JOIN_SHA = "489e3b127acb6d4210709438e2e182ced444ad37ef01795993c13a95ad347303"
E442_SHA = "e96f2484f5202ed33906847fd805e9286fe5a0a7da1ef60734419ec77f781062"
BEETLE_SHA = "e2ee0a3dc7d9f3b02315c095c0bfd35ea6ab22d8f48a63068374be3a15e921fb"
E452_WORKER = "8fc2fb448ac9c5a230a2d3ca685219bc38cea78e19293a771d9ec9d91c9bac4a"
MODELS = ("tilseg", "beetle")
METRICS = ("soft", "hard")
ROLES = ("target", "comparator")
NOMINAL = area.WIDTH**2
require = custody.require


def private(path, digest, limit=510_000):
    return json.loads(custody.read_private(path, digest, limit=limit))


def serial(value):
    return (
        None
        if value is None
        else {"exact_fraction": str(value), "proportion": float(value)}
    )


def bounds(s, scored, total=NOMINAL):
    require(
        0 <= scored <= total and ((s is None) == (scored == 0)),
        "Observed mass or exact availability mismatch",
    )
    mass = Fraction(scored, total) * s if scored else Fraction()
    return mass, mass + Fraction(total - scored, total)


def paired_interval(a, b):
    return a[0] - b[1], a[1] - b[0]


def feasible_directions(interval):
    a, b = interval
    return [
        label
        for label, check in (("lower", a < 0), ("tie", a <= 0 <= b), ("higher", b > 0))
        if check
    ]


def preserved(interval):
    possibilities = feasible_directions(interval)
    return possibilities[0] if len(possibilities) == 1 else "unknown"


def geometry(item):
    footprint = item["footprint"]
    grid = item["til_grid"]
    lower = tuple(map(Fraction, item["lower"]))
    x, y = [area.axes(footprint[i], grid[i], lower[i]) for i in range(2)]
    literal = [area.literal_axis(footprint[i], grid[i], lower[i]) for i in range(2)]
    for cut, oracle in zip((x, y), literal, strict=True):
        compared = defaultdict(int)
        for t, b, ticks in cut:
            compared[t, b] += ticks
        require(
            dict(compared) == oracle,
            "Independent actual native lattice cutline mismatch",
        )
    ny = (grid[3] - grid[1]) // 50
    csr = area.projected_csr(x, y, ny)
    direct = {}
    for axis in (0, 1):
        widths = np.bincount(
            (np.arange(footprint[axis], footprint[axis + 2]) - grid[axis]) // 50
        )
        direct[axis] = widths
    independent = np.multiply.outer(direct[0], direct[1]).ravel()
    require(
        dict(enumerate(map(int, independent))) == csr,
        "Literal complete nominal footprint support mismatch",
    )
    return {"cutlines": (x, y), "e421_csr": list(csr.items())}, literal


def read_run(args, tag, parity):
    stage = args.stage
    roots = {name: stage / f"{tag}-{name}" for name in (*MODELS, "join")}
    pins = parity["matched_two_replay_receipt_sha256"]
    joined = private(roots["join"] / "neutral-joined.private.json", pins["join"])
    require(
        joined["role_release_held"]
        and joined["neutral_manifest_sha256"] == parity["owner_neutral_manifest_sha256"]
        and all(joined[f"{m}_raw_receipt_sha256"] == pins[m] for m in MODELS),
        "Original two neutral replays cannot be bound",
    )
    receipts = {
        name: private(roots[name] / "score-receipt.private.json", pins[name])
        for name in MODELS
    }
    for model, r in receipts.items():
        require(
            r["experiment"] == "E452"
            and r["mode"] == model
            and r["worker_sha256"] == E452_WORKER
            and r["neutral_manifest_sha256"] == parity["owner_neutral_manifest_sha256"],
            "E452 raw archive role or worker changed",
        )
    return roots, receipts, joined["neutral_scores_owner_only"]


def load_raw(alias, roots, receipts):
    t = receipts["tilseg"]["slots"][alias]
    b = receipts["beetle"]["slots"][alias]
    require(
        t["file"] == f"{alias}.til.npz"
        and b["raw_file"] == f"raw/{alias}.npy"
        and b["state"] == "scored",
        "Original exact raw member paths changed",
    )
    tfile = beetle.exact(roots["tilseg"] / t["file"], t["sha256"], private=True)
    bfile = beetle.exact(
        roots["beetle"] / b["raw_file"], b["raw_file_sha256"], private=True
    )
    with np.load(tfile, allow_pickle=False) as data:
        status, probs = (data[k] for k in ("status", "probability"))
    new = np.load(bfile, allow_pickle=False)
    require(
        status.dtype == np.uint8
        and np.all((status == 0) | (status == 1))
        and probs.shape == (*status.shape, 3)
        and probs.dtype == np.float32
        and np.all(np.isnan(probs[status == 1]))
        and np.all(np.isfinite(probs[status == 0]))
        and beetle.tensor_sha(status) == t["status_x_y_sha256"]
        and beetle.tensor_sha(probs) == t["raw_x_y_channel_sha256"]
        and beetle.valid_probability(new)
        and beetle.tensor_sha(new) == b["raw_probability_sha256"],
        "TILseg availability or either original raw architecture tensor changed",
    )
    return status, probs, new


def full_beetle(shared_geo, literal, member, status, new):
    x, y = shared_geo["cutlines"]
    bx, by = [area.projected(axis, 1) for axis in (x, y)]
    wb = np.zeros(448**2, dtype=object)
    for i, wi in bx.items():
        for j, wj in by.items():
            wb[j * 448 + i] = wi * wj
    ticks = (area.WIDTH * area.NATIVE) ** 2
    require(wb.sum() == ticks, "Direct whole nominal BEETLE score areas did not close")
    _, exact = area.weighted(
        new.reshape(-1, 5), wb, ticks, area.BEETLE_CHANNELS, (2, 3)
    )
    # Independent full integration: intersect each whole 1um output edge interval
    # directly with the unchanged rectangle, without TILseg cutlines.
    dims = []
    for i in range(2):
        p0 = member["footprint"][i] * area.NATIVE
        p1 = member["footprint"][i + 2] * area.NATIVE
        origin = Fraction(member["lower"][i]) * area.UM
        require(origin.denominator == 1, "Exact authored output phase changed")
        v = {}
        for j in range(448):
            left = int(origin) + j * area.UM
            right = left + area.UM
            mass = max(0, min(right, p1) - max(left, p0))
            if mass:
                v[j] = mass
        dims.append(v)
    literal_full = {
        (j, i): wx * wy for i, wx in dims[0].items() for j, wy in dims[1].items()
    }
    require(
        sum(literal_full.values()) == ticks
        and all(wb[j * 448 + i] == n for (j, i), n in literal_full.items()),
        "Independent directly intersected BEETLE nominal lattice mismatch",
    )
    independent_soft = 0
    independent_hard = 0
    for (j, i), w in literal_full.items():
        p = new[j, i]
        independent_soft += w * (area.binary32_units(p[2]) + area.binary32_units(p[3]))
        independent_hard += w * int(int(p.argmax()) in (2, 3))
    require(
        exact
        == (
            Fraction(independent_soft, ticks * area.FLOAT32_UNIT),
            Fraction(independent_hard, ticks),
        ),
        "Direct full-footprint epithelial soft/hard arithmetic changed",
    )
    # Attribution of true BEETLE scores on the exact area excluded by TILseg.
    blank = np.zeros(448**2, dtype=object)
    xr, yr = literal
    for (tx, px), wi in xr.items():
        for (ty, py), wj in yr.items():
            if status[tx, ty] == 1:
                blank[py * 448 + px] += wi * wj
    missing = int(blank.sum())
    _, excluded = area.weighted(
        new.reshape(-1, 5), blank, missing, area.BEETLE_CHANNELS, (2, 3)
    )
    return exact, excluded, missing


def check_shared_pass(args, archive, tag, neutral, pairs, role_routes):
    roots, receipts, stored = read_run(args, tag, archive)
    results = {}
    require(
        set(stored) == set(neutral) == set(role_routes.values()),
        "Original ten neutral member scope differs",
    )
    for p in pairs:
        for role in ROLES:
            alias = role_routes[p["original_pair_ordinal"] + "-" + role]
            item = neutral[alias]
            g, independent = geometry(item)
            status, t, b = load_raw(alias, roots, receipts)
            obtained, exact = area.shared(g, status, t, b)
            frozen = stored[alias]
            require(
                all(obtained[key] == frozen[key] for key in obtained)
                and obtained["scored_shared_native_area_px2"]
                == p["member_common_area"][role]["scored_shared_native_area_px2"]
                and all(
                    (None if exact[m][i] is None else str(exact[m][i]))
                    == frozen[key][m]
                    for i, key in enumerate(
                        (
                            "exact_shared_grouped_epithelial_probability_or_null",
                            "exact_shared_leading_epithelial_area_fraction_or_null",
                        )
                    )
                    for m in MODELS
                ),
                "Prior immutable E452/E455 exact common area did not reproduce",
            )
            results[(p["original_pair_ordinal"], role)] = (
                item,
                g,
                independent,
                status,
                b,
                obtained,
                exact,
            )
        for model in MODELS:
            for i, metric in enumerate(METRICS):
                a, b = (
                    results[p["original_pair_ordinal"], role][-1][model][i]
                    for role in ROLES
                )
                difference = a - b if a is not None and b is not None else None
                reference = p["model_contrasts"][f"{model}_{metric}"][
                    "target_minus_comparator_exact_fraction"
                ]
                require(
                    (None if difference is None else str(difference)) == reference,
                    "Prior E455 target-minus-comparator contrast cannot be reproduced",
                )
    return results


def assess_pair(pair, reproduced):
    p = pair["original_pair_ordinal"]
    evaluated = {}
    for role in ROLES:
        member, g, literal, status, b, shared, exact = reproduced[p, role]
        full, excluded, missing = full_beetle(g, literal, member, status, b)
        scored = shared["scored_shared_native_area_px2"]
        f = Fraction(scored, NOMINAL)
        require(
            missing == (NOMINAL - scored) * area.NATIVE**2,
            "Blank area and complete-area BEETLE attribution do not reconcile",
        )
        changes = []
        for i in range(2):
            c = exact["beetle"][i]
            x = excluded[i]
            recon = f * c if c is not None else Fraction()
            recon += (1 - f) * x if x is not None else Fraction()
            require(
                recon == full[i],
                "True BEETLE full=shared+excluded weighted masses did not close",
            )
            v = full[i] - c if c is not None else None
            if c is not None and x is not None:
                require(
                    v == (1 - f) * (x - c), "Exact omitted-area attribution changed"
                )
            changes.append(v)
        evaluated[role] = {
            "shared": exact,
            "scored": scored,
            "f": f,
            "BEETLE_full": full,
            "BEETLE_excluded": excluded,
            "BEETLE_area_change": changes,
            "TILseg_bounds": tuple(bounds(s, scored) for s in exact["tilseg"]),
        }
    t, c = (evaluated[k] for k in ROLES)
    contrasts = {}
    for i, label in enumerate(METRICS):
        shared = {}
        for model in MODELS:
            a, b = (item["shared"][model][i] for item in (t, c))
            shared[model] = a - b if a is not None and b is not None else None
        full = t["BEETLE_full"][i] - c["BEETLE_full"][i]
        old = shared["beetle"]
        observed_change = full - old if old is not None else None
        t_adjust, c_adjust = (item["BEETLE_area_change"][i] for item in (t, c))
        if observed_change is not None:
            require(
                observed_change == t_adjust - c_adjust,
                "Paired missing-support contribution does not close",
            )
        lo, hi = paired_interval(t["TILseg_bounds"][i], c["TILseg_bounds"][i])
        require(lo <= hi, "Paired bounded native area direction reversed")
        observed_disagreement = (
            old - shared["tilseg"]
            if old is not None and shared["tilseg"] is not None
            else None
        )
        mixed_area_gap = (
            full - shared["tilseg"] if shared["tilseg"] is not None else None
        )
        if observed_disagreement is not None:
            require(
                mixed_area_gap == observed_disagreement + observed_change,
                "Same-support versus genuine omitted-area contribution does not close",
            )
        contrasts[label] = {
            "BEETLE_common_difference": serial(old),
            "BEETLE_common_direction": area.sign(old),
            "BEETLE_full_difference": serial(full),
            "BEETLE_full_direction": area.sign(full),
            "BEETLE_full_minus_common_nominal_area_contribution": serial(
                observed_change
            ),
            "TILseg_common_difference": serial(shared["tilseg"]),
            "TILseg_common_direction": area.sign(shared["tilseg"]),
            "TILseg_full_difference_interval": list(map(serial, (lo, hi))),
            "TILseg_full_possible_directions": feasible_directions((lo, hi)),
            "TILseg_full_direction": preserved((lo, hi)),
            "BEETLE_minus_TILseg_difference_on_identical_common_support": serial(
                observed_disagreement
            ),
            "BEETLE_full_minus_TILseg_common_difference_for_decomposition_only": serial(
                mixed_area_gap
            ),
            "full_nominal_model_direction_agreement": (
                "unknown"
                if preserved((lo, hi)) == "unknown"
                else "agree"
                if preserved((lo, hi)) == area.sign(full)
                else "different"
            ),
        }
    compact = {}
    for role, m in evaluated.items():
        compact[role] = {
            "nominal_native_area_px2": NOMINAL,
            "shared_scored_area_native_px2": m["scored"],
            "TILseg_blank_native_area_px2": NOMINAL - m["scored"],
            "exact_share_f": serial(m["f"]),
            "TILseg_full_bounds_by_metric": dict(
                zip(
                    METRICS,
                    [list(map(serial, p)) for p in m["TILseg_bounds"]],
                    strict=True,
                )
            ),
            "original_shared_scores_by_model": {
                model: dict(zip(METRICS, map(serial, m["shared"][model]), strict=True))
                for model in MODELS
            },
        }
        for label in ("BEETLE_full", "BEETLE_excluded", "BEETLE_area_change"):
            compact[role][label] = dict(
                zip(METRICS, map(serial, m[label]), strict=True)
            )
    return {
        **{
            v: pair[v]
            for v in (
                "original_pair_ordinal",
                "original_panel",
                "original_outcome_stratum",
                "original_field_role",
                "primary",
            )
        },
        "members": compact,
        "contrasts": contrasts,
    }


def data(args):
    verify = beetle.read(
        REPORT / "e452-negative-native-model-scoring-verification.json", PARITY_SHA
    )
    original = beetle.read(
        REPORT / "e455-negative-morphology-model-join-result.json", OUTCOME_SHA
    )
    joined = private(args.e455_owner, OWNER_JOIN_SHA)
    require(
        verify["status"]
        == "two_exact_neutral_raw_model_and_shared_area_replays_verified"
        and verify["verified_raw_archives"] == 40
        and original["owner_only_role_join_sha256"] == OWNER_JOIN_SHA
        and original["verified_pre_role_e452_two_pass_receipt_sha256"] == PARITY_SHA
        and joined["verified_pre_role_E452_two_pass_receipt_sha256"] == PARITY_SHA,
        "Original role and two-pass score chain not verified",
    )
    a = original["four_primary_original_slide_pairs"]
    b = original["one_auxiliary_reserve_miss_pair"]
    pairs = a + b
    owner_pairs = (
        joined["exact_four_primary_original_slide_pairs"]
        + joined["one_auxiliary_reserve_miss_pair"]
    )
    require(
        len(a) == 4 and len(b) == 1 and len(pairs) == len(owner_pairs),
        "Original comparison scope differs",
    )
    for here, owner in zip(pairs, owner_pairs, strict=True):
        for k in (
            "original_pair_ordinal",
            "original_panel",
            "original_outcome_stratum",
            "original_field_role",
            "primary",
            "model_contrasts",
            "member_common_area",
        ):
            require(here[k] == owner[k], "Original role and support receipt differs")
    route = private(args.role_route, verify["owner_held_role_route_sha256"])
    manifest = private(args.manifest, verify["owner_neutral_manifest_sha256"])
    require(
        manifest["source_E448_restoration_receipt_sha256"]
        == route["original_E448_receipt_sha256"]
        and route["neutral_manifest_sha256"] == verify["owner_neutral_manifest_sha256"],
        "Original paired native RGB source route changed",
    )
    routes = {
        r["original_member_id_private"]: r["neutral_alias"] for r in route["roles"]
    }
    neutral = {r["alias"]: r for r in manifest["members"]}
    return verify, pairs, routes, neutral


def synthetic():
    a = bounds(Fraction(3, 5), 75, 100)
    b = bounds(Fraction(1, 2), 100, 100)
    interval = paired_interval(a, b)
    require(
        a == (Fraction(9, 20), Fraction(7, 10))
        and interval == (Fraction(-1, 20), Fraction(1, 5))
        and preserved(interval) == "unknown"
        and bounds(None, 0) == (0, 1)
        and preserved((0, 0)) == "tie"
        and preserved((Fraction(-1, 5), Fraction(-1, 10))) == "lower",
        "Exact missing mass, true tie or original paired bounds altered",
    )
    item = {
        "footprint": [100, 100, 996, 996],
        "til_grid": [100, 100, 1000, 1000],
        "lower": [str(548 * area.PITCH - 224)] * 2,
    }
    geo, literal = geometry(item)
    status = np.zeros((18, 18), np.uint8)
    status[0] = 1
    probs = np.zeros((448, 448, 5), np.float32)
    probs[..., 0] = 1
    probs[115, 115] = [0, 0, 0, 1, 0]
    whole, excluded, missing = full_beetle(geo, literal, item, status, probs)
    edge = Fraction(12081784386619, 15625000000000)
    expected = edge**2 / (896 * area.PITCH) ** 2
    require(
        whole == (expected, expected)
        and missing == 50 * 896 * area.NATIVE**2
        and excluded == (expected * Fraction(896, 50),) * 2,
        "Exact true BEETLE omitted area or partial output-cell fixture altered",
    )
    return {
        "exact_blank_interval_and_direction_cases": True,
        "exact_partial_BEETLE_edge_and_true_excluded_area_fixture": True,
        **area.synthetic(),
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("phase", choices=("prepare", "first", "repeat"))
    for name in ("stage", "e455-owner", "role-route", "manifest", "out"):
        parser.add_argument(f"--{name}", type=Path)
    parser.add_argument("--authorization", choices=[AUTH])
    args = parser.parse_args()
    require(
        beetle.sha(REPORT / "e457-negative-epithelial-support-sensitivity.md")
        == PLAN_SHA
        and beetle.sha(Path(area.__file__)) == E442_SHA
        and beetle.sha(Path(beetle.__file__)) == BEETLE_SHA,
        "Frozen plan or exact original core geometry/model source changed",
    )
    qa = synthetic()
    if args.phase == "prepare":
        print(
            json.dumps(
                {"experiment": "E457", "synthetic": qa, "real_scores_opened": False},
                sort_keys=True,
                indent=2,
            )
        )
        return
    require(
        args.authorization == AUTH
        and all(
            (args.stage, args.e455_owner, args.role_route, args.manifest, args.out)
        ),
        "Exact scoped authorization plus frozen score roots required",
    )
    os.umask(0o077)
    custody.private_directory(args.out.parent)
    verify, pairs, routes, neutral = data(args)
    reproduced = check_shared_pass(args, verify, args.phase, neutral, pairs, routes)
    require(
        len(reproduced) == 10, "Original ten shared measures were not fully reproduced"
    )
    # No whole-area or missing-support readout is computed before every E455 shared result closes.
    result = [assess_pair(pair, reproduced) for pair in pairs]
    emit = {
        "experiment": "E457",
        "prespecified_protocol_sha256": PLAN_SHA,
        "worker_sha256": beetle.sha(Path(__file__)),
        "original_E455_result_sha256": OUTCOME_SHA,
        "original_E452_two_pass_receipt_sha256": PARITY_SHA,
        "all_ten_exact_original_shared_members_and_four_contrasts_per_pair_reproduced_first": True,
        "independent_direct_full_lattice_and_exact_interval_crosscheck": True,
        "four_primary": [p for p in result if p["primary"]],
        "one_auxiliary": [p for p in result if not p["primary"]],
        "new_scores_rgbs_training_or_threshold_change": False,
        "synthetic": qa,
    }
    print(beetle.write(args.out, emit))


if __name__ == "__main__":
    main()
