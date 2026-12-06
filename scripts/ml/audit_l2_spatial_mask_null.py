"""Replay fixed L2 compartment weights under two spatial field controls."""

from __future__ import annotations

import argparse
import csv
import io
import json
from hashlib import sha256
from itertools import product
from pathlib import Path
from time import perf_counter

import numpy as np


ROI = 1344
STRIDE = 112
PHASES = np.arange(0, ROI, ROI // 16)
TAIL_TOL = 1e-14
CHECK_TOL = 2e-13
REGISTERED = "422859dca997950b866c2a62a46c5fcca082f3d7c61ced6dc934c2d1ff7a06bc"
LOCKS = {
    "e81": {
        "packet": "9010e30db39313ab5ef0c12c3922cea4e0812bd67294b9e11fc14c176e053681",
        "posteriors": "12483fb88d493adcd6edfb01f353c5cfa46559e4d04e6f257d5229a511dce644",
        "slides": "87fcd6ec250a0c2661a2fc95bfcd3c3a332bdae8760a63af64243dd818514d81",
    },
    "e82": {
        "packet": "ac8833db3ee0240a95b5e9013c244ceb5a30a5165dc32fe7ae5c1a03b32c72c8",
        "slides": "ffdf641ff199d2cd5f306420c8878255d76dcd5b41e3496dc135dc8eec00cf0b",
    },
    "e89": {
        "packet": "a9329272d4d055b8f7c259caa9d2c718fb57eecfd29e0ab67d4c3772a65ab405",
        "posteriors": "2b6254ee9ab7fbdec1500be41dff6d980cba185c83108cbb201df8c23cdf7d3e",
        "slides": "ada17e7fb7baebb50afef3f7a255b2b38d6aeabb1351fa10031174490c6c4344",
    },
}
ARMS = {"e81": ("q7", "q8"), "e89": ("stroma", "tumor"), "e82": ("q7", "q8")}
NAMES = {"q7": "vessel", "q8": "blood", "stroma": "stroma", "tumor": "tumor"}


def checked(path, expected):
    data = path.read_bytes()
    if sha256(data).hexdigest() != expected:
        raise ValueError(f"Frozen checksum mismatch for {path.name}")
    return data


def csv_rows(data):
    return list(csv.DictReader(io.StringIO(data.decode())))


def load_experiment(root, name):
    lock = LOCKS[name]
    packet = json.loads(
        checked(root / "joined/replay-manifest.private.json", lock["packet"])
    )
    slides = csv_rows(checked(root / "replay/slide_effects.csv", lock["slides"]))
    reported = {(row["alias"], row["arm"]): row for row in slides}
    return packet["slides"], reported


def load_case(spec):
    with np.load(
        io.BytesIO(checked(Path(spec["bag_path"]), spec["bag_sha256"])),
        allow_pickle=False,
    ) as bag:
        xy, z = bag["tile_xy"], bag["centered_evidence"]
        baseline, label = bag["baseline_score"].item(), bag["label_sign"].item()
    rows = csv_rows(checked(Path(spec["fields_path"]), spec["fields_sha256"]))
    return xy, z, baseline, label, rows


def integrator(probabilities):
    """Return the cumulative area integral, extended by exact periodic repetition."""
    scan = (
        np.pad(probabilities, ((0, 0), (1, 0), (1, 0)))
        .cumsum(1, dtype=np.float64)
        .cumsum(2)
    )

    def bounded(x, y):
        xi = np.floor(x).astype(np.int64).clip(0, ROI - 1)
        yi = np.floor(y).astype(np.int64).clip(0, ROI - 1)
        fx, fy = x - xi, y - yi
        values = sum(
            scan[:, yi + dy, xi + dx] * (fx if dx else 1 - fx) * (fy if dy else 1 - fy)
            for dx, dy in product((0, 1), repeat=2)
        )
        return np.moveaxis(values, 0, -1)

    def integral(x, y):
        qx, x = np.divmod(x, ROI)
        qy, y = np.divmod(y, ROI)
        return (
            bounded(x, y)
            + qx[..., None] * bounded(np.full_like(x, ROI), y)
            + qy[..., None] * bounded(x, np.full_like(y, ROI))
            + (qx * qy)[..., None] * scan[:, ROI, ROI]
        )

    def means(low, high):
        x, y = np.moveaxis(low, -1, 0)
        x1, y1 = np.moveaxis(high, -1, 0)
        mass = integral(x1, y1) - integral(x, y1) - integral(x1, y) + integral(x, y)
        return mass / ((x1 - x) * (y1 - y))[..., None]

    return means


def spatial_assignments(q, low, high, original):
    means = integrator(q)
    shifts = np.array(list(product(PHASES, repeat=2)))[:, None, :]
    periodic = means(low + shifts, high + shifts)
    transforms = []
    for swap, flip_x, flip_y in product((False, True), repeat=3):
        start = low[:, ::-1] if swap else low
        stop = high[:, ::-1] if swap else high
        flipped = np.array([flip_x, flip_y])
        transforms.append(
            (np.where(flipped, ROI - stop, start), np.where(flipped, ROI - start, stop))
        )
    reflected = means(*map(np.stack, zip(*transforms, strict=True)))
    # Validate both reconstructions from the native image, then give identity the
    # locked exact values to resolve any floating-point ties in its rank order.
    gap = max(
        float(np.max(np.abs(periodic[0] - original))),
        float(np.max(np.abs(reflected[0] - original))),
    )
    if gap > CHECK_TOL:
        raise ValueError(
            "The spatial identity does not reproduce the archived posterior"
        )
    weights = 0.5 * original
    assigned = {}
    for name, candidates in (("translations", periodic), ("reflections", reflected)):
        candidates[0] = original
        positions = np.argsort(candidates, axis=1, kind="stable")
        shuffled = np.empty_like(candidates)
        np.put_along_axis(
            shuffled,
            positions,
            np.broadcast_to(np.sort(weights, axis=0), candidates.shape),
            axis=1,
        )
        np.testing.assert_array_equal(shuffled[0], weights)
        np.testing.assert_array_equal(
            np.sort(shuffled, axis=1),
            np.broadcast_to(np.sort(weights, axis=0), candidates.shape),
        )
        assigned[name] = shuffled
    return assigned, gap


def adjacency_ratios(weights, xy):
    index = {tuple(p): i for i, p in enumerate(xy)}
    edges = [
        (i, index[q])
        for i, (x, y) in enumerate(xy)
        for q in ((x + STRIDE, y), (x, y + STRIDE))
        if q in index
    ]
    if not edges:
        raise ValueError(
            "Expected adjacent overlapping footprint pairs in the frozen field"
        )
    left, right = np.array(edges).T
    random = 2 * np.var(weights[0], axis=0, ddof=1)
    squared = np.square(weights[:, left] - weights[:, right]).mean(axis=1)
    return np.divide(squared, random, out=np.ones_like(squared), where=random > 0)


def field_assignments(spec, xy, evidence, rows, registered, lookup, arms):
    field = registered[spec]
    origin, mpp = map(np.array, (field["core_origin_um"], field["l2_mpp"]))
    low, high = (xy * mpp - origin) / 0.5, ((xy + 224) * mpp - origin) / 0.5
    indices = np.flatnonzero(((low >= 0) & (high <= ROI)).all(axis=1))
    order = np.lexsort((xy[indices, 1], xy[indices, 0]))
    indices = indices[order]
    observed = sorted(
        (r for r in rows if r["field_id"] == spec),
        key=lambda r: (int(r["x"]), int(r["y"])),
    )
    archive_xy = np.array([(int(r["x"]), int(r["y"])) for r in observed])
    np.testing.assert_array_equal(xy[indices], archive_xy)
    probabilities = np.array([[float(r[a]) for a in arms] for r in observed])
    rec = lookup[spec]
    with np.load(
        io.BytesIO(checked(Path(rec["posterior_path"]), rec["posterior_sha256"])),
        allow_pickle=False,
    ) as data:
        q = data["probabilities"]
    if q.shape != (len(arms), ROI, ROI) or not np.isfinite(q).all():
        raise ValueError("Malformed frozen posterior")
    shapes, error = spatial_assignments(q, low[indices], high[indices], probabilities)
    return (
        indices,
        probabilities.sum(axis=0) * 0.5,
        {
            name: {
                "numerators": -np.einsum("t,stc->sc", evidence[indices], assignment),
                "adjacency": adjacency_ratios(assignment, xy[indices]),
            }
            for name, assignment in shapes.items()
        },
        error,
    )


def spatial_replay(root, name, registered):
    packet, reported = load_experiment(root, name)
    posterior = json.loads(
        checked(root / "posteriors/manifest.json", LOCKS[name]["posteriors"])
    )
    assert posterior["fields_sha256"] == REGISTERED
    lookup = {item["field"]: item for item in posterior["fields"]}
    assert len(lookup) == len(registered) == 12 and set(lookup) == set(registered)
    arms = ARMS[name]
    results, adjacency, shapes = [], [], []
    max_gap = 0.0
    for spec in packet:
        xy, evidence, baseline, label, rows = load_case(spec)
        alias = spec["alias"]
        assert label == 1 and len(spec["field_ids"]) == 2
        first, second = [
            field_assignments(f, xy, evidence, rows, registered, lookup, arms)
            for f in spec["field_ids"]
        ]
        indices = np.r_[first[0], second[0]]
        assert len(indices) == len(np.unique(indices)) == len(rows)
        shapes.append(len(indices))
        max_gap = max(max_gap, first[3], second[3])
        denom = len(xy) - first[1] - second[1]
        optimum = max(
            0.0,
            float(
                np.max(
                    -np.cumsum(np.sort(evidence[indices]))
                    / (len(xy) - np.arange(1, len(indices) + 1))
                )
            ),
        )
        for i, arm in enumerate(arms):
            old = reported[alias, arm]
            row = {
                "alias": alias,
                "role": spec["role"],
                "arm": NAMES[arm],
                "covered_tiles": len(indices),
                "baseline": baseline,
                "delta": float(old["delta"]),
                "uniform_delta": float(old["uniform_null_delta"]),
                "iid_upper_tail": float(old["permutation_upper_tail_plus_one"]),
                "hard_deletion_upper_bound": optimum,
                "hard_deletion_can_cross": bool(baseline < 0 <= baseline + optimum),
            }
            assert len(indices) == int(old["covered_tiles"])
            assert np.isclose(
                first[1][i] + second[1][i],
                float(old["downweight_mass"]),
                rtol=0,
                atol=CHECK_TOL,
            )
            for null in first[2]:
                a, b = first[2][null], second[2][null]
                dist = (
                    a["numerators"][:, i, None] + b["numerators"][None, :, i]
                ) / denom[i]
                observed = dist[0, 0]
                assert np.isclose(observed, row["delta"], rtol=0, atol=CHECK_TOL)
                row[null] = {
                    "assignments": dist.size,
                    "upper_tail": float(np.mean(dist >= observed - TAIL_TOL)),
                    "q025_q50_q975": np.quantile(dist, [0.025, 0.5, 0.975]).tolist(),
                    "maximum": float(dist.max()),
                }
                assert dist.max() <= optimum + CHECK_TOL
                for field in (a, b):
                    adjacency.append(
                        {
                            "arm": NAMES[arm],
                            "null": null,
                            "observed": float(field["adjacency"][0, i]),
                            "spatial_median": float(
                                np.median(field["adjacency"][:, i])
                            ),
                        }
                    )
            results.append(row)
    assert sum(shapes) == 293 and len(results) == 12
    return {
        "covered_tiles": sum(shapes),
        "identity_max_error": max_gap,
        "slide_results": results,
        "adjacency_relative_to_iid": adjacency,
    }


def e82_feasibility(root):
    packet, reported = load_experiment(root, "e82")
    max_optimum = 0.0
    crossings, exposure, both_directions = 0, 0, []
    for spec in packet:
        xy, evidence, baseline, label, rows = load_case(spec)
        keys = {(int(r["x"]), int(r["y"])) for r in rows}
        selected = np.array([tuple(row) in keys for row in xy])
        assert len(rows) == len(keys) == selected.sum() == 2
        assert len({r["field_id"] for r in rows}) == 2
        ns = len(xy)
        exposure += ns
        z = evidence[selected]
        directed = np.r_[0.0, -label * z / (ns - 1), -label * z.sum() / (ns - 2)]
        possible = float(directed.max())
        max_optimum = max(max_optimum, possible)
        crossings += label * baseline + possible >= 0
        for arm in ARMS["e82"]:
            old = reported[spec["alias"], arm]
            assert int(old["single_tile_fields"]) == 2
            assert float(old["permutation_upper_tail_plus_one"]) == 1
            both_directions.append((NAMES[arm], float(old["delta"]), label))
    return {
        "case_bags": len(packet),
        "full_bag_tiles": exposure,
        "covered_tiles": len(packet) * 2,
        "within_field_spatial_assignments_per_slide": 1,
        "exact_maximum_toward_label_hard_deletion": max_optimum,
        "hard_deletion_crossings": int(crossings),
        "positive_index_moved_up": {
            arm: sum(
                delta > 0 and label == 1
                for key, delta, label in both_directions
                if key == arm
            )
            for arm in ("vessel", "blood")
        },
    }


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for flag in ("e81-dir", "e82-dir", "e89-dir", "output"):
        parser.add_argument(f"--{flag}", type=Path, required=True)
    args = parser.parse_args()
    case_dir = args.e81_dir / "registered/ready-manifest.json"
    registered = {
        row["field"]: row for row in json.loads(checked(case_dir, REGISTERED))["fields"]
    }
    start = perf_counter()
    result = {
        "input_sha256": LOCKS,
        "geometry_sha256": REGISTERED,
        "script_sha256": sha256(Path(__file__).read_bytes()).hexdigest(),
        "translation_step_um": 42,
        "translations_per_field": 256,
        "symmetries_per_field": 8,
        "e81": spatial_replay(args.e81_dir, "e81", registered),
        "e82": e82_feasibility(args.e82_dir),
        "e89": spatial_replay(args.e89_dir, "e89", registered),
    }
    result["elapsed_seconds"] = perf_counter() - start
    with args.output.open("x") as output:
        json.dump(result, output, indent=2)
        output.write("\n")
