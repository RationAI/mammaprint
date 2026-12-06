"""Prepare and reproduce the exact, separately authorized E433 native readout."""

import argparse
import hashlib
import json
import math
import os
import stat
from collections import defaultdict
from fractions import Fraction
from itertools import pairwise
from pathlib import Path

import numpy as np
from PIL import Image
from scipy import ndimage
from scipy.integrate import quad

from scripts.ml import audit_e348_lyon_m2_spot_scores as disks
from scripts.ml import audit_e407_ternopil_components as native_area
from scripts.ml import audit_e433_distilled_beetle_native_readiness as readiness


LOCK_SHA = "5b76623508b762381f263b9273ab28b1a039c867374050889a8fe9a78024c922"
PATCH = 448
CORE = slice(96, 352)
CHANNELS = ("Unknown", "Other", "NIE", "IE", "Necrosis")
TER_PITCH = Fraction(254, 1000)
AUTHOR_NATIVE_DIAMETER = Fraction("200.46125358721372")
SIZE_BINS = ("lt_100_um2", "100_to_lt_400_um2", "ge_400_um2")


def require(condition, reason):
    if not condition:
        raise ValueError(reason)


def sha(path):
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def tensor_sha(array):
    return hashlib.sha256(np.ascontiguousarray(array).view(np.uint8)).hexdigest()


def owner(path, *, directory=False):
    meta = path.stat(follow_symlinks=False)
    test = stat.S_ISDIR if directory else stat.S_ISREG
    require(test(meta.st_mode) and meta.st_uid == os.getuid() and meta.st_mode & 0o077 == 0,
            "Expected an owner-only file or directory")


def exact(path, expected, *, private=False):
    if private:
        owner(path)
    require(not path.is_symlink() and sha(path) == expected, "Exact pinned file changed")
    return path


def read(path, expected, *, private=False):
    return json.loads(exact(path, expected, private=private).read_bytes())


def write(path, obj):
    with path.open("x") as stream:
        json.dump(obj, stream, sort_keys=True, indent=2, allow_nan=False)
        stream.write("\n")
    return sha(path)


def axis_support(length, native_start, lower_um, mpp, count, quanta):
    """Return exact origin-relative indices and integer native edge overlaps."""
    pitch = int(mpp * quanta)
    left = int(lower_um * quanta)
    require(Fraction(pitch, quanta) == mpp and Fraction(left, quanta) == lower_um and pitch > 0,
            "Common exact coordinate quanta are inconsistent")
    rows = []
    for i in range(count):
        a = left + i * quanta
        b = a + quanta
        intervals = []
        for pixel in range(a // pitch, (b + pitch - 1) // pitch):
            overlap = min(b, (pixel + 1) * pitch) - max(a, pixel * pitch)
            index = pixel - native_start
            require(0 <= index < length and overlap > 0, "Intact nominal crop requires native context outside the cache")
            intervals.append((index, overlap))
        require(sum(weight for _, weight in intervals) == quanta, "Exact 1 µm source support does not close")
        rows.append(intervals)
    width = max(map(len, rows))
    indices = np.zeros((count, width), dtype=np.int64)
    dtype = np.int64 if 2 * 255 * quanta**2 + quanta**2 <= np.iinfo(np.int64).max else object
    weights = np.zeros((count, width), dtype=dtype)
    for i, row in enumerate(rows):
        indices[i, :len(row)], weights[i, :len(row)] = zip(*row, strict=True)
    return indices, weights


def integrate_axis(data, indices, weights, axis):
    moved = np.moveaxis(data, axis, 0)
    out = np.zeros((indices.shape[0], *moved.shape[1:]), dtype=weights.dtype)
    factors = (len(out),) + (1,) * (out.ndim - 1)
    for i in range(indices.shape[1]):
        out += moved[indices[:, i]] * weights[:, i].reshape(factors)
    return np.moveaxis(out, 0, axis)


def integrate(source, mpp, lower_xy_um, wh, *, source_native_xy=(0, 0)):
    """Exact separable integer-area integral with arbitrary-length ticks when required."""
    resolution = math.lcm(mpp.denominator, *(v.denominator for v in lower_xy_um))
    xp = axis_support(source.shape[1], source_native_xy[0], lower_xy_um[0], mpp, wh[0], resolution)
    yp = axis_support(source.shape[0], source_native_xy[1], lower_xy_um[1], mpp, wh[1], resolution)
    return integrate_axis(integrate_axis(source, *xp, 1), *yp, 0), resolution**2


def exact_rgb(source, mpp, lower_xy_um, *, source_native_xy=(0, 0), side=PATCH):
    require(source.dtype == np.uint8 and source.ndim == 3 and source.shape[2] == 3, "Original uint8 RGB is required")
    mass, denom = integrate(source, mpp, lower_xy_um, (side, side), source_native_xy=source_native_xy)
    return np.asarray((2 * mass + denom) // (2 * denom), dtype=np.uint8)


def source_area_quanta(mask, rect, *, native_offset_xy=(0, 0)):
    lo_x, lo_y, hi_x, hi_y = rect
    target = (hi_x - lo_x) // 1000, (hi_y - lo_y) // 1000
    require((hi_x - lo_x) % 1000 == (hi_y - lo_y) % 1000 == 0,
            "Original 1 µm exact area output changed")
    mass, denom = integrate(mask, TER_PITCH, (Fraction(lo_x, 1000), Fraction(lo_y, 1000)),
                            target, source_native_xy=native_offset_xy)
    require(1_000_000 % denom == 0, "Exact native area cannot use E407 area quanta")
    weights = np.asarray(mass * (1_000_000 // denom), dtype=np.uint32)
    require(np.max(weights) <= 1_000_000, "Positive area exceeds a calibrated output cell")
    return weights


def relative_core(box):
    return tuple(Fraction(int(box[i]) + int(box[i + 2]), 2000) - PATCH // 2 for i in range(2))


def disk_on_one_um_grid(radius):
    # E348's exact CDF is at 0.5µm. Scale x/y and radius by 0.5, restore area by 4.
    region, scaled = disks.disk_weights(np.array([PATCH / 4] * 2), radius / 2)
    weights = scaled * 4
    require(np.isclose(weights.sum(), math.pi * radius**2, rtol=0, atol=1e-8),
            "Inherited analytic disk overlap does not close on the 1µm grid")
    for row, col in zip(*np.nonzero((weights > 1e-10) & (weights < 1 - 1e-10)), strict=True):
        x = col + region[1].start - PATCH / 2
        y = row + region[0].start - PATCH / 2

        def line(xx, edge=y):
            edge_circle = math.sqrt(max(0.0, radius**2 - xx**2))
            return max(0.0, min(edge + 1, edge_circle) - max(edge, -edge_circle))

        a, b = max(x, -radius), min(x + 1, radius)
        breakpoints = []
        for edge in (y, y + 1):
            if abs(edge) < radius:
                root = math.sqrt(radius**2 - edge**2)
                breakpoints += [j for j in (-root, root) if a < j < b]
        brute = quad(line, a, b, points=sorted(set(breakpoints)), epsabs=1e-11, epsrel=1e-11)[0]
        require(abs(brute - weights[row, col]) < 3e-9, "Independent direct circle integration differs")
    return region, weights


def literal_rgb(source, mpp, lo, side, origin):
    out = np.empty((side, side, 3), dtype=np.uint8)
    for y in range(side):
        for x in range(side):
            value = [Fraction(0)] * 3
            for sy, row in enumerate(source):
                by = (sy + origin[1]) * mpp
                wy = max(Fraction(0), min(by + mpp, lo[1] + y + 1) - max(by, lo[1] + y))
                for sx, rgb in enumerate(row):
                    bx = (sx + origin[0]) * mpp
                    wx = max(Fraction(0), min(bx + mpp, lo[0] + x + 1) - max(bx, lo[0] + x))
                    value = [v + int(c) * wx * wy for v, c in zip(value, rgb, strict=True)]
            out[y, x] = [math.floor(v + Fraction(1, 2)) for v in value]
    return out


def synthetic():
    sample = np.random.default_rng(435).integers(0, 256, (13, 14, 3), dtype=np.uint8)
    probes = [
        (TER_PITCH, (Fraction(399, 1000), Fraction(777, 1000)), 2, (0, 0)),
        (Fraction("0.3231359342340578"),
         (Fraction("0.923012345678900987654321"), Fraction("1.137654321009876543210987")), 2, (1, 2)),
    ]
    for mpp, lo, side, offset in probes:
        got = exact_rgb(sample, mpp, lo, source_native_xy=offset, side=side)
        require(np.array_equal(got, literal_rgb(sample, mpp, lo, side, offset)),
                "Exact separable RGB differs from independent rational native cell calculation")
    tie = np.asarray([[[1, 1, 1], [0, 1, 2]], [[0, 1, 2], [1, 1, 1]]], dtype=np.uint8)
    require(exact_rgb(tie, Fraction(1, 2), (Fraction(0), Fraction(0)), side=1).tolist() == [[[1, 1, 2]]],
            "Exact half-up RGB tie rule changed")
    mask = sample[..., 0] > 123
    bounds = (432, 519, 2432, 2519)
    weights = source_area_quanta(mask, bounds)
    require(np.array_equal(weights, native_area.area_raster(mask, bounds, 1000, 254))
            and int(weights.sum()) == native_area.direct_area(mask, bounds, 254),
            "E407 archived area and independent exact projection contract differ")
    two = [(432, 519, 1432, 1519), (932, 1019, 1932, 2019)]
    overlap = (932, 1019, 1432, 1519)
    require(direct_union(mask, two) == sum(native_area.direct_area(mask, b, 254) for b in two)
            - native_area.direct_area(mask, overlap, 254), "Fixed geometric union double-counted overlap")
    native_component = np.zeros((14, 14), dtype=np.int32)
    native_component[4:6, 4:6] = 1
    native_component[8, 8] = 2
    sparse, region = component_weights(native_component, np.bincount(native_component.ravel()),
                                       {"core_cells_xyxy_half_open": [0, 0, 2, 2],
                                        "native_component_label": 1, "native_component_positive_cells": 4},
                                       bounds)
    require(region == (slice(0, 2), slice(0, 2)) and int(sparse.sum()) == 4 * 254**2
            and np.array_equal(sparse, native_area.area_raster(native_component == 1, bounds, 1000, 254)),
            "Current sparse complete-component implementation differs from independent fixture")
    _, a = disk_on_one_um_grid(27.5)
    _, b = disk_on_one_um_grid(float(AUTHOR_NATIVE_DIAMETER * Fraction("0.3231359342340578") / 2))
    return {
        "exact_uint8_area_resampling_parity": True,
        "subpixel_source_edge_and_high_precision_decimal_large_integer_verified": True,
        "half_up_tie_rule_verified": True,
        "independent_exact_e407_binary_native_area_overlap_parity": True,
        "partially_overlapping_union_and_complete_component_mask_fixtures": True,
        "independent_primary_and_author_diameter_disk_overlap": True,
        "synthetic_primary_disk_area": float(a.sum()),
        "synthetic_author_nominal_disk_area": float(b.sum()),
    }


def metadata(args, lock):
    pins = lock["pins"]
    readme = read(args.public / "e433-distilled-beetle-native-readiness-lock.json", pins["e433_lock"])
    proof = read(args.public / "e433-distilled-beetle-native-readiness.json", pins["e433_proof"])
    docs = {key: readiness.load_metadata(args.public / name, digest)
            for key, (name, digest) in readme["public_receipts"].items()}
    hints = readme["owner_metadata_sha256"]
    require(readiness.ternopil(args, hints, docs) == proof["positive_ternopil"]
            and readiness.lyon(args, hints, docs) == proof["separate_lyon_m2_nominal_control"],
            "Cached metadata differs from the E433 frozen proof")
    for module, name in [(native_area, "e407_component_and_area_worker"), (disks, "e348_disk_and_quality_worker")]:
        exact(Path(module.__file__), pins[name])
    exact(Path(__file__).with_name("audit_e432_distilled_beetle_learned.py"), pins["e432_loader_worker"])
    compatibility = read(args.public / "e432-distilled-beetle-learned-compatibility.json",
                         pins["e432_public_compatibility"])
    runs = compatibility["independent_learned_processes"]
    require(compatibility["independent_exact_repeated_loaded_tensor_and_probability_digests"] is True
            and len(runs) == 2 and all(r["exact_loaded_tensor_bytes_sha256"] == pins["e432_strict_assigned_tensor_digest"]
                                     and r["worker_sha256"] == pins["e432_loader_worker"] for r in runs)
            and [r["private_receipt_sha256"] for r in runs] == [pins["e432_owner_first"], pins["e432_owner_repeat"]],
            "E432 parity is missing or its exact learned receipts changed")
    sealed_rgb = read(args.e347_quality_seal, docs["e347_quality"]["operator_seal_sha256"], private=True)
    failures = disks.quality_gate(sealed_rgb, {"geometry_sha256": hints["e347_geometry_same_primary_and_repeat"],
                                             "crop_manifest_sha256": hints["e347_crop_manifest"]})
    require(not any(failures.values()), "Frozen Lyon source quality or registration gate has failed")
    layout_probe(args, hints, proof["separate_lyon_m2_nominal_control"])
    return readme, proof, docs


def layout_probe(args, hints, lyon_proof):
    def support(shape, lower, pitch, origin):
        dx = math.lcm(pitch.denominator, *(v.denominator for v in lower))
        for dim, offset, lo in zip(shape, origin, lower, strict=True):
            axis_support(dim, offset, lo, pitch, PATCH, dx)

    e407 = hints["e407_per_field_same_primary_and_repeat"]
    for case, digest in sorted(e407.items()):
        ref = read(args.e407_first / f"{case}.json", digest, private=True)
        for box in ref["center_core_bounds_xyxy_quanta_row_major"]:
            low = relative_core(box)
            require(tuple(low[i] + CORE.start for i in range(2)) == tuple(Fraction(box[i], 1000) for i in range(2)),
                    "Ternopil central cells do not begin on the exact E407 fixed core")
            support(readiness.TER_CELLS, low, TER_PITCH, (0, 0))
    geom = read(args.e347_geometry, hints["e347_geometry_same_primary_and_repeat"], private=True)
    crops = read(args.e347_crop_manifest, hints["e347_crop_manifest"], private=True)
    for role in readiness.LYON_ROLES:
        crop = crops["contexts"][role]
        for variant in lyon_proof["nominal_native_pitch_hypotheses_um_per_px"]:
            pitch = Fraction(str(variant["mpp_nominal"]))
            low = tuple(Fraction(str(v)) * pitch - PATCH // 2 for v in geom["contexts"][role]["center_tiff_edge_xy"])
            support(crop["rgb_dimensions_xy"], low, pitch, crop["maximum_bounds_xyxy"][:2])


def load_model(args, pins, contracts):
    # Restricted E432 entry point. This function is called only by authorized-local.
    from scripts.ml import audit_e432_distilled_beetle_learned as learned

    learned.private_stage(args.e432_stage)
    static = read(args.e432_stage / "checkpoint-static.json", pins["e432_checkpoint_static"], private=True)
    require(learned.static_record(args.e432_stage) == static, "E432 checkpoint static audit changed")
    for name in ("first", "repeat"):
        prior = read(args.e432_stage / f"learned-{name}.json", pins[f"e432_owner_{name}"], private=True)
        require(prior["exact_loaded_tensor_bytes_sha256"] == pins["e432_strict_assigned_tensor_digest"],
                "Exact verified learned state changed")
    model, detector, remap = learned.setup_author(args.e432_stage, args.e431_runtime, contracts)
    import torch

    path = args.e432_stage / learned.NAME
    before = learned.identity(path, learned.WEIGHT_BYTES, learned.WEIGHT_SHA)
    require(static["checkpoint_sha256"] == learned.WEIGHT_SHA and torch.get_num_threads() == 4
            and torch.get_num_interop_threads() == 1, "Original checkpoint or CPU thread contract changed")
    torch.serialization.clear_safe_globals()
    loaded = torch.load(path, weights_only=True, map_location="cpu", mmap=True)
    state, nested, _ = learned.model_state(loaded)
    mapped = learned.author_mapped_state(state, detector, remap)
    learned.exact_schema(mapped, model.state_dict())
    digest = pins["e432_strict_assigned_tensor_digest"]
    require(detector(state) and len(state) == 1068 and len(mapped) == 1172
            and learned.tensor_digest(mapped) == digest, "Frozen E432 learned mapping differs")
    outcome = model.load_state_dict({"model": state} if nested else state, strict=True)
    require(not outcome.missing_keys and not outcome.unexpected_keys
            and learned.tensor_digest(model.state_dict()) == digest,
            "Author strict learned tensor load differs from verified byte assignments")
    after = path.stat(follow_symlinks=False)
    require(before == (after.st_dev, after.st_ino, after.st_size, after.st_mtime_ns),
            "Checkpoint changed during restricted author load")
    model.eval()
    return model, torch


def native_image(path, digest, dims, mode):
    exact(path, digest, private=True)
    with Image.open(path) as image:
        require(image.mode == mode and image.size == tuple(dims) and image.getexif().get(274, 1) == 1,
                "Original native cached raster has unexpected dimensions, mode or orientation")
        return np.asarray(image)


def clip_source(source, pitch, lower, origin):
    x0, y0 = (math.floor(v / pitch) - o for v, o in zip(lower, origin, strict=True))
    x1, y1 = (math.ceil((v + PATCH) / pitch) - o for v, o in zip(lower, origin, strict=True))
    require(0 <= x0 < x1 <= source.shape[1] and 0 <= y0 < y1 <= source.shape[0],
            "Frozen crop is unsupported by the exact cached native source")
    return source[y0:y1, x0:x1], (origin[0] + x0, origin[1] + y0)


def valid_probability(result):
    return (result.shape == (PATCH, PATCH, len(CHANNELS)) and result.dtype == np.float32
            and np.isfinite(result).all() and np.min(result) >= 0 and np.max(result) <= 1
            and np.max(np.abs(result.sum(axis=-1, dtype=np.float64) - 1)) < 1e-6)


def score(run, slot, source, pitch, lower, origin, metadata_row):
    rgb, origin_xy = clip_source(source, pitch, lower, origin)
    rgb = exact_rgb(rgb, pitch, lower, source_native_xy=origin_xy)
    input_sha = tensor_sha(rgb)
    data = run["torch"].from_numpy(run["model"].preproc(rgb)[None])
    forward = run["model"].infer_batch(run["model"], data, device="cpu")
    output = np.asarray(forward)[0] if np.asarray(forward).shape == (1, PATCH, PATCH, len(CHANNELS)) else np.empty(0)
    row = {**metadata_row, "patch_lower_xy_um_fraction": [str(v) for v in lower],
           "source_native_pitch_um_fraction": str(pitch), "input_rgb_sha256": input_sha}
    if not valid_probability(output):
        run["slots"][slot] = {**row, "state": "missing", "reason": "invalid_author_probability_contract"}
        return None
    name = f"raw/{slot}.npy"
    path = run["out"] / name
    with path.open("xb") as stream:
        np.save(stream, output, allow_pickle=False)
    run["slots"][slot] = {**row, "state": "scored", "raw_file": name, "raw_file_sha256": sha(path),
                         "raw_probability_sha256": tensor_sha(output)}
    return output


def observation(probability, weights, area_units):
    exact_integer_area = np.issubdtype(weights.dtype, np.integer)
    weight_sum = int(weights.sum()) if exact_integer_area else float(weights.sum())
    record = {"expected": weight_sum, "scored": 0, "retained": 0, "probability_mass": [0.] * len(CHANNELS)}
    if probability is not None:
        require(probability.shape[:2] == weights.shape, "Posterior and exact geometric support differ")
        channel = probability.argmax(axis=-1)
        retention = weights[(channel == 2) | (channel == 3)].sum()
        record.update(scored=weight_sum, retained=int(retention) if exact_integer_area else float(retention),
                      probability_mass=[float(np.sum(weights * probability[..., c].astype(np.float64)))
                                        for c in range(len(CHANNELS))])
    return {**record, "area_units_per_um2": area_units}


def reduce_observations(rows):
    require(bool(rows) and len({row["area_units_per_um2"] for row in rows}) == 1,
            "Cannot combine empty or incommensurate positive-area denominators")
    units = rows[0]["area_units_per_um2"]
    areas = {key: sum(row[key] for row in rows) for key in ("expected", "scored", "retained")}
    expected, scored, retained = (areas[k] for k in ("expected", "scored", "retained"))
    if isinstance(expected, float) and math.isclose(retained, scored, rel_tol=0, abs_tol=1e-8):
        retained = scored
    require(0 <= retained <= scored <= expected, "Expected, scored, and retained positive-area counts differ")
    mass = [math.fsum(row["probability_mass"][c] for row in rows) for c in range(len(CHANNELS))]
    require(math.isclose(sum(mass), scored, abs_tol=1e-5, rel_tol=1e-6), "Raw probability mass does not close")
    return {"area_units_per_um2": units,
            "expected_positive_area_units": expected, "scored_positive_area_units": scored,
            "unavailable_positive_area_units": expected - scored, "leading_epithelial_area_units": retained,
            "raw_area_weighted_channel_means": dict(zip(CHANNELS, [m / scored if scored else None for m in mass], strict=True)),
            "p_NIE_plus_IE_mean_on_scored": (mass[2] + mass[3]) / scored if scored else None,
            "leading_epithelial_retention_on_scored": retained / scored if scored else None,
            "leading_epithelial_retention_minimum_on_frozen_support": retained / expected if expected else None}


def direct_union(mask, boxes):
    xs = sorted({b[i] for b in boxes for i in (0, 2)})
    ys = sorted({b[i] for b in boxes for i in (1, 3)})
    return sum(native_area.direct_area(mask, (x0, y0, x1, y1), 254)
               for x0, x1 in pairwise(xs)
               for y0, y1 in pairwise(ys)
               if any(b[0] <= x0 < x1 <= b[2] and b[1] <= y0 < y1 <= b[3] for b in boxes))


def component_weights(labels, sizes, component, core):
    x0, y0, x1, y1 = component["core_cells_xyxy_half_open"]
    require(0 <= x0 < x1 <= 256 and 0 <= y0 < y1 <= 256, "Locked component leaves its exact core")
    rect = (core[0] + x0 * 1000, core[1] + y0 * 1000, core[0] + x1 * 1000, core[1] + y1 * 1000)
    sx, sy = rect[0] // 254, rect[1] // 254
    tx, ty = (rect[2] + 253) // 254, (rect[3] + 253) // 254
    label = component["native_component_label"]
    n = component["native_component_positive_cells"]
    require(1 <= label < len(sizes) and n == sizes[label], "Original component identity or support changed")
    weights = source_area_quanta(labels[sy:ty, sx:tx] == label, rect, native_offset_xy=(sx, sy))
    require(int(weights.sum()) == n * 254**2, "Locked complete component area does not close")
    return weights, (slice(y0, y1), slice(x0, x1))


def ternopil(args, run, scope, proof):
    expected_cases = scope["e407_per_field_same_primary_and_repeat"]
    joined = read(args.e399_join, scope["e399_join"], private=True)
    field_out, field_reads, all_cores = {}, {}, []
    all_components = defaultdict(list)
    for row in sorted(joined, key=lambda a: a["case"]):
        case = row["case"]
        manifest_pin = expected_cases[case]
        ref = read(args.e407_first / f"{case}.json", manifest_pin, private=True)
        mask_rgb = native_image(Path(row["normalized_mask"]), row["normalized_mask_sha256"], readiness.TER_CELLS, "L")
        require(np.all((mask_rgb == 0) | (mask_rgb == 255)), "Original exact normalized mask values changed")
        mask = mask_rgb == 255
        rgb = native_image(Path(row["source_he"]), row["source_he_sha256"], readiness.TER_CELLS, "RGB")
        archive_name = Path(ref["exact_area_archive"])
        require(archive_name == Path(archive_name.name) and archive_name.suffix == ".npz", "Unexpected E407 archive path")
        path = exact(args.e407_first / archive_name, ref["exact_area_archive_sha256"], private=True)
        exact(args.e407_repeat / archive_name, ref["exact_area_archive_sha256"], private=True)
        field_reads[case] = {"native_source_rgb_sha256": row["source_he_sha256"],
                             "native_positive_mask_sha256": row["normalized_mask_sha256"],
                             "archive_metadata_sha256": manifest_pin, "exact_area_archive_sha256": ref["exact_area_archive_sha256"]}
        labels, _ = ndimage.label(mask, structure=np.ones((3, 3), dtype=np.int8))
        sizes = np.bincount(labels.ravel())
        boxes = ref["center_core_bounds_xyxy_quanta_row_major"]
        support = proof["field_positive_geometry"][case]
        require(direct_union(mask, boxes) == support["covered_union_area_quanta2"]
                and int(mask.sum()) * 254**2 == support["total_author_positive_area_quanta2"],
                "Exact independent fixed-core union/native positive area differs")
        components = ref["component_reference_arrays"]
        require(len({c["native_component_label"] for c in components}) == len(components),
                "The 433 original stratum must use one row per distinct complete component")
        per_core, per_component = {}, defaultdict(list)
        core_rows = []
        with np.load(path, allow_pickle=False) as archive:
            expected_members = ref["full_core_arrays_row_major"] + [c["exact_area_array"] for c in components]
            require(len(archive.files) == len(expected_members) and set(archive.files) == set(expected_members),
                    "Original exact core and component archive inventory differs")
            for idx, (core, member) in enumerate(zip(boxes, ref["full_core_arrays_row_major"], strict=True)):
                weights = source_area_quanta(mask, core)
                require(np.array_equal(archive[member], weights)
                        and int(weights.sum()) == native_area.direct_area(mask, core, 254),
                        "Native core area expression, archive and independent exact projection disagree")
                raw = score(run, f"ternopil-{case}-core-{idx:02d}", rgb, TER_PITCH, relative_core(core), (0, 0),
                            {"core_bounds_xyxy_quanta": core, "source_rgb_sha256": row["source_he_sha256"]})
                center = raw[CORE, CORE] if raw is not None else None
                obs = observation(center, weights, 1_000_000)
                per_core[f"core-{idx:02d}"] = reduce_observations([obs])
                core_rows.append(obs)
                for component in (c for c in components if c["core_index_row_major_zero_based"] == idx):
                    weights, region = component_weights(labels, sizes, component, core)
                    require(np.array_equal(archive[component["exact_area_array"]], weights),
                            "Independent native sparse component area differs from E407 archive")
                    obs = observation(center[region] if center is not None else None, weights, 1_000_000)
                    area = obs["expected"]
                    bin_id = SIZE_BINS[0 if area < 100_000_000 else 1 if area < 400_000_000 else 2]
                    per_component[bin_id].append(obs)
        reduction = {"fixed_core_union_geometry": support, "core_area_instances": reduce_observations(core_rows),
                     "per_core": per_core, "assigned_complete_components": summarize_components(per_component)}
        all_cores.extend(core_rows)
        for bin_id, rows in per_component.items():
            all_components[bin_id].extend(rows)
        field_out[case] = reduction
    require([len(all_components[b]) for b in SIZE_BINS] == [43, 281, 109], "Locked E419 size-bin counts differ")
    require(sum(o["expected"] for group in all_components.values() for o in group) == 2698421 * 254**2,
            "Expected nonduplicated complete-component area changed")
    union = {key: sum(row[key] for row in proof["field_positive_geometry"].values()) for key in (
        "covered_union_area_quanta2", "geometrically_uncovered_positive_area_quanta2", "total_author_positive_area_quanta2")}
    return {"fixed_core_union_geometry": union, "core_area_instances": reduce_observations(all_cores),
            "assigned_complete_components": summarize_components(all_components), "fields": field_out}, field_reads


def summarize_components(groups):
    combined = [obs for rows in groups.values() for obs in rows]
    return {"all": {"components": len(combined), **reduce_observations(combined)},
            "size_bins": {key: {"components": len(rows), **reduce_observations(rows)} for key, rows in groups.items()}}


def regional_contrast(tumor, fibrosis):
    metrics = ("p_NIE_plus_IE_mean_on_scored", "leading_epithelial_retention_on_scored")
    return {k: tumor[k] - fibrosis[k] if tumor[k] is not None and fibrosis[k] is not None else None for k in metrics}


def lyon(args, run, scope, proof):
    geom = read(args.e347_geometry, scope["e347_geometry_same_primary_and_repeat"], private=True)
    crop = read(args.e347_crop_manifest, scope["e347_crop_manifest"], private=True)
    metrics, digests = {}, {}
    for role in readiness.LYON_ROLES:
        context = crop["contexts"][role]
        bounds = np.asarray(context["maximum_bounds_xyxy"], dtype=np.int64)
        source = disks.local_rgb(args.e347_crop_manifest.parent, context, bounds)
        center = [Fraction(str(v)) for v in geom["contexts"][role]["center_tiff_edge_xy"]]
        digests[role] = context["native_context_sha256"]
        metrics[role] = {}
        for variant in proof["nominal_native_pitch_hypotheses_um_per_px"]:
            pitch = Fraction(str(variant["mpp_nominal"]))
            scale = variant["id"]
            lower = tuple(c * pitch - PATCH // 2 for c in center)
            raw = score(run, f"lyon-{role}-{scale}", source, pitch, lower, tuple(map(int, bounds[:2])),
                        {"source_rgb_sha256": digests[role]})
            result = {}
            for kind, radius in [("primary_55_nominal_um", Fraction(55, 2)),
                                 ("fixed_author_native_px", AUTHOR_NATIVE_DIAMETER * pitch / 2)]:
                region, weights = disk_on_one_um_grid(float(radius))
                obs = observation(raw[region] if raw is not None else None, weights, 1)
                result[kind] = {"nominal_radius_um": float(radius), **reduce_observations([obs])}
            metrics[role][scale] = result
    contrasts = {scale: {kind: regional_contrast(metrics["tumor_control"][scale][kind], metrics["fibrous_control"][scale][kind])
                         for kind in metrics["tumor_control"][scale]} for scale in readiness.LYON_SCALES}
    return {"regional_disk_summaries": metrics, "tumor_minus_fibrosis_at_each_nominal_scale": contrasts}, digests


def inventory():
    positive = {f"ternopil-{case}-core-{idx:02d}" for case in ("ID0002", "ID0004", "ID0005", "ID0006") for idx in range(9)}
    controls = {f"lyon-{role}-{scale}" for role in readiness.LYON_ROLES for scale in readiness.LYON_SCALES}
    return positive, controls


def authorized_local(args, lock):
    root = args.out
    owner(root.parent, directory=True)
    require(not root.exists() and not root.is_symlink(), "Use a fresh owner-only run directory")
    contract, proof, docs = metadata(args, lock)
    model, torch = load_model(args, lock["pins"], docs["e432_lock"])
    root.mkdir(mode=0o700)
    (root / "raw").mkdir(mode=0o700)
    run = {"out": root, "model": model, "torch": torch, "slots": {}}
    scope = contract["owner_metadata_sha256"]
    positive, ter_reads = ternopil(args, run, scope, proof["positive_ternopil"])
    control, lyon_reads = lyon(args, run, scope, proof["separate_lyon_m2_nominal_control"])
    expected_t, expected_l = inventory()
    require(set(run["slots"]) == expected_t | expected_l, "Frozen 42-slot forward inventory changed")
    reduced = {
        "experiment": "E435", "protocol_sha256": LOCK_SHA,
        "ternopil_source_positive_area": positive,
        "lyon_nominal_regional_controls": control,
        "scope_limit": "Public source positive visibility and separate region-level controls with nominal calibration only",
    }
    reduced_sha = write(root / "reduction.private.json", reduced)
    receipt = {
        "experiment": "E435", "protocol_sha256": LOCK_SHA, "worker_sha256": sha(Path(__file__)),
        "e433_proof_sha256": lock["pins"]["e433_proof"],
        "e432_public_compatibility_sha256": lock["pins"]["e432_public_compatibility"],
        "e432_strict_assigned_tensor_digest": lock["pins"]["e432_strict_assigned_tensor_digest"],
        "checkpoint_sha256": docs["e427"]["publisher"]["artifact_sha256"],
        "raw_probability_contract": {"shape_y_x_channel": [PATCH, PATCH, len(CHANNELS)], "dtype": "float32",
                                     "channels": list(CHANNELS), "leading_tie": "lowest_channel_index"},
        "threads": {"intra_op": 4, "inter_op": 1}, "slots": run["slots"],
        "read_sha256": {"e433_cached_owner_metadata": scope, "ternopil": ter_reads, "lyon": lyon_reads,
                        "e347_blind_quality_seal": docs["e347_quality"]["operator_seal_sha256"],
                        "e432_exact_static_receipt": lock["pins"]["e432_checkpoint_static"],
                        "e432_owner_first_receipt": lock["pins"]["e432_owner_first"],
                        "e432_owner_repeat_receipt": lock["pins"]["e432_owner_repeat"],
                        "e431_exact_runtime_overlay_manifest": docs["e432_lock"]["source_pins"][
                            "e431_owner_only_runtime_overlay_manifest_sha256"]},
        "reduction_sha256": reduced_sha,
    }
    write(root / "score-receipt.private.json", receipt)


def validate_run(root, lock):
    owner(root, directory=True)
    owner(root / "raw", directory=True)
    receipt_path = root / "score-receipt.private.json"
    owner(receipt_path)
    receipt = json.loads(receipt_path.read_bytes())
    expected = inventory()
    require(receipt["protocol_sha256"] == LOCK_SHA and receipt["worker_sha256"] == sha(Path(__file__))
            and receipt["e432_strict_assigned_tensor_digest"] == lock["pins"]["e432_strict_assigned_tensor_digest"]
            and set(receipt["slots"]) == expected[0] | expected[1], "Recorded run has a different scope or code")
    reduced = read(root / "reduction.private.json", receipt["reduction_sha256"], private=True)
    counts = {}
    raw_files = set()
    for kind, group in zip(("ternopil", "lyon"), expected, strict=True):
        counts[kind] = {"scored": 0, "missing": 0}
        for slot in sorted(group):
            row = receipt["slots"][slot]
            state = row["state"]
            if state == "scored":
                name = f"raw/{slot}.npy"
                require(row["raw_file"] == name, "Unexpected raw archive path")
                path = exact(root / name, row["raw_file_sha256"], private=True)
                raw = np.load(path, allow_pickle=False)
                require(valid_probability(raw) and tensor_sha(raw) == row["raw_probability_sha256"],
                        "Stored per-slot probability or byte digest changed")
                raw_files.add(path.name)
            else:
                require(state == "missing" and row["reason"] == "invalid_author_probability_contract"
                        and not any(k.startswith("raw_") for k in row), "Missing slot was replaced or changed")
            counts[kind][state] += 1
    require({p.name for p in (root / "raw").iterdir()} == raw_files, "Stored raw inventory includes extra fields")
    return sha(receipt_path), counts, reduced


def compare(args, lock):
    require(args.first.resolve() != args.repeat.resolve(), "Use two separately run stages")
    first, repeat = (validate_run(path, lock) for path in (args.first, args.repeat))
    require(first == repeat, "Independent raw archive or numeric reduction receipts differ")
    digest, counts, reduced = first
    write(args.out, {**reduced, "status": "exact_independent_replay_with_all_slots" if all(
        c["missing"] == 0 for c in counts.values()) else "exact_independent_replay_with_unavailable_slots",
        "slot_counts": counts, "raw_owner_receipt_sha256_both_passes": digest,
        "exact_owner_raw_file_and_reduction_byte_parity": True,
        "independent_native_union_core_component_and_disk_area_arithmetic_verified": True})


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--lock", type=Path, required=True)
    modes = parser.add_subparsers(dest="mode", required=True)
    preparation = modes.add_parser("prepare", help="Pinned JSON/plan checks and synthetic fractional geometry only")
    live = modes.add_parser("authorized-local", help="Exact 42 cached native patch readout after separate approval")
    parity = modes.add_parser("compare", help="Compare two completed, authorized native score receipts")
    for p in (preparation, live, parity):
        p.add_argument("--out", type=Path, required=True)
    for p in (preparation, live):
        for label in ("public", "e399_join", "e407_first", "e407_repeat", "e347_geometry", "e347_repeat",
                      "e347_crop_manifest", "e347_quality_seal"):
            p.add_argument("--" + label.replace("_", "-"), type=Path, required=True)
    for label in ("e432_stage", "e431_runtime"):
        live.add_argument("--" + label.replace("_", "-"), type=Path, required=True)
    live.add_argument("--authorization", required=True, choices=["exact-E435-42-frozen-public-reference-patches"])
    parity.add_argument("--first", type=Path, required=True)
    parity.add_argument("--repeat", type=Path, required=True)
    args = parser.parse_args()
    lock = read(args.lock, LOCK_SHA)
    if args.mode == "compare":
        compare(args, lock)
    else:
        os.umask(0o077)
        if args.mode == "authorized-local":
            authorized_local(args, lock)
        else:
            _, proof, _ = metadata(args, lock)
            resources = dict(proof["resources"])
            resources["compatible_cached_checkpoint_bytes"] = resources.pop("checkpoint_bytes_pending_compatibility")
            write(args.out, {"experiment": "E435", "status": "prepared_metadata_and_synthetic_geometry_only",
                             "protocol_sha256": LOCK_SHA, "worker_sha256": sha(Path(__file__)),
                             "e433_proof_sha256": lock["pins"]["e433_proof"],
                             "e432_public_compatibility_sha256": lock["pins"]["e432_public_compatibility"],
                             "slot_counts": [len(x) for x in inventory()], "resources": resources,
                             "exact_1um_cell_support_for_all_frozen_slots": True,
                             "source_array_or_learned_checkpoint_bodies_opened": False,
                             "synthetic_geometry": synthetic()})


if __name__ == "__main__":
    main()
