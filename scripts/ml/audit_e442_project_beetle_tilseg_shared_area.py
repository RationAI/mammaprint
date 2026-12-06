"""Join two separately verified project score archives on the exact frozen shared area."""

import argparse
import io
import os
import re
from collections import Counter, defaultdict
from fractions import Fraction
from itertools import pairwise, product
from pathlib import Path

import numpy as np

from scripts.ml import audit_e441_project_beetle_footprints as beetle
from scripts.ml.audit_e435_distilled_beetle_native_readout import (
    exact,
    owner,
    read,
    require,
    sha,
    tensor_sha,
    valid_probability,
    write,
)


LOCK_SHA = "8ac19fed3a1cfda8a5ae8a7d8946a051bc32d7b89c8bcf44d0d1505a8af07efc"
PITCH = Fraction("0.242797397769517")
NATIVE = PITCH.numerator
UM = PITCH.denominator
WIDTH = 896
TILTILE = 50
BEETLE_CHANNELS = ("Unknown", "Other", "NIE", "IE", "Necrosis")
TILSEG_CHANNELS = ("broad_epithelium", "other", "pooled_stroma")
DIRECTIONS = ("higher", "lower", "tie", "unknown")
ROLES = ("target", "comparator")
AVAIL_SCORE, BLANK = 0, 1
FLOAT32_UNIT = 1 << 149
HEX64 = re.compile(r"[a-f0-9]{64}")


def at(path, digest, *, private=True):
    require(path.suffix == ".json", "Expected a frozen JSON metadata or provenance receipt")
    return read(path, digest, private=private)


def sign(value):
    if value is None:
        return "unknown"
    return "higher" if value > 0 else "lower" if value < 0 else "tie"


def axes(native_left, field_left, beetle_left_um, *, width=WIDTH, ncell=NATIVE, umcell=UM, tstep=TILTILE, bsize=448):
    """Merge the exact two score cutline sets in footprint-relative integer ticks."""
    shift = Fraction(beetle_left_um) * umcell - native_left * ncell
    require(shift.denominator == 1, "BEETLE cutline is off the frozen exact physical tick lattice")
    origin_b = int(shift)
    origin_t = (field_left - native_left) * ncell
    step_t = tstep * ncell
    end = width * ncell
    boundaries = {0, end}
    for origin, step in [(origin_t, step_t), (origin_b, umcell)]:
        low = (-origin) // step + 1
        high = (end - origin - 1) // step
        boundaries.update(origin + k * step for k in range(low, high + 1))
    cut = [((a - origin_t) // step_t, (a - origin_b) // umcell, b - a) for a, b in pairwise(sorted(boundaries))]
    require(sum(w for _, _, w in cut) == end and all(t >= 0 and 0 <= b < bsize and w > 0 for t, b, w in cut),
            "Two output lattices do not fully cover the unchanged footprint")
    return cut


def literal_axis(native_left, field_left, beetle_left_um, *, width=WIDTH, ncell=NATIVE, umcell=UM, tstep=TILTILE):
    """Independent oracle assigns each individual source pixel interval to both score lattices."""
    votes = defaultdict(int)
    origin = Fraction(beetle_left_um) * umcell
    require(origin.denominator == 1, "Literal intersection cell phase is not representable")
    for i in range(native_left, native_left + width):
        left, right = i * ncell, (i + 1) * ncell
        t = (i - field_left) // tstep
        for b in range((left - int(origin)) // umcell, (right - int(origin) - 1) // umcell + 1):
            cell_left = int(origin) + b * umcell
            votes[t, b] += min(right, cell_left + umcell) - max(left, cell_left)
    return dict(votes)


def projected(cut, index):
    masses = defaultdict(int)
    for row in cut:
        masses[row[index]] += row[2]
    return dict(masses)


def projected_csr(x, y, ny):
    wx, wy = projected(x, 0), projected(y, 0)
    result = {}
    for ix, iy in product(wx, wy):
        require(wx[ix] % NATIVE == wy[iy] % NATIVE == 0, "TILseg marginal has a fractional native pixel")
        result[ix * ny + iy] = (wx[ix] // NATIVE) * (wy[iy] // NATIVE)
    return result


def geometry(args, lock):
    pins = lock["pins"]
    for key, name in [("e421_worker", "audit_e421_tilseg_project_fields.py"),
                      ("e434_worker", "audit_e434_e430_tilseg_exact_footprints.py"),
                      ("e441_worker", "audit_e441_project_beetle_footprints.py")]:
        exact(Path(__file__).with_name(name), pins[key])
    f441 = at(args.e441_prepare_first, pins["e441_metadata_fixture_both"])
    require(f441 == at(args.e441_prepare_repeat, pins["e441_metadata_fixture_both"])
            and f441["worker_sha256"] == pins["e441_worker"] and f441["verified_24_fixed_slots"],
            "Independent E441 geometry/runtime preflight changed")
    e434 = at(args.e434_plan, pins["e434_plan_both"])
    e439 = at(args.e439_plan, pins["e439_plan_both"])
    scope = at(args.e421_first_geometry / "scope.private.json", pins["e421_scope_both"])
    require(e434 == at(args.e434_repeat, pins["e434_plan_both"]) and e439 == at(args.e439_repeat, pins["e439_plan_both"])
            and scope == at(args.e421_repeat_geometry / "scope.private.json", pins["e421_scope_both"])
            and scope["worker_sha256"] == pins["e421_worker"] and e434["preflight_worker_sha256"] == pins["e434_worker"]
            and e434["e421_scope_sha256"] == pins["e421_scope_both"] and e434["e421_lock_sha256"] == scope["lock_sha256"]
            and PITCH == beetle.PITCH, "Original E421/E434/E439 exact replay lineage differed")
    closure = at(args.e430_closure / "blinded-closure-receipt.private.json", pins["e430_closure"])
    matrix = at(args.e430_closure / "ordinal-matrix.private.json", closure["blinded_artifact_sha256"]["ordinal-matrix.private.json"])
    require(closure["pair_routing_or_model_output_opened"] is False, "E430 ordinal matrix lacks its blinded closure")
    ordinals = {row["tile_alias"]: row for row in matrix["tiles"]}
    # E441's inherited source and context gates perform metadata-only reads here.
    e441, needed, _, learn_pins, _ = beetle.metadata(args)
    recovery = beetle.recovery(args, needed)
    require(len(e441) == len(e434["pairs"]) == len(scope["fields"]) == 12 and len(ordinals) == 24 and len(recovery) == 6
            and pins["e440_verified_receipt"] == beetle.E440_RECEIPT_SHA, "Frozen context or pair census changed")
    frozen, seen = [], set()
    for original, field, bpair in zip(e434["pairs"], scope["fields"], e441, strict=True):
        key = (original["source_case_private"], original["source_field_private"])
        require(key == (field["case"], field["field"])
                and original["anonymous_case"] == bpair["anonymous_case"] and original["field_role"] == bpair["field_role"],
                "Exact case, field and BEETLE slot ordering differ")
        name, digest = field["e421_field_file"], field["e421_field_sha256"]
        require(Path(name).name == name and name.endswith(".private.npz") and ".scores." not in name,
                "Preflight only permits the originally fixed pre-score CSR archive")
        original_geometry = exact(args.e421_first_geometry / name, digest, private=True).read_bytes()
        require(original_geometry == exact(args.e421_repeat_geometry / name, digest, private=True).read_bytes(),
                "Duplicate pre-score CSR sources differ")
        with np.load(io.BytesIO(original_geometry), allow_pickle=False) as dat:
            cells, weights, offsets, xy = (dat[k] for k in ("cells", "weights", "offsets", "xy_l0"))
        members, ranks = {}, []
        for role in ROLES:
            s = original["members"][role]
            b = bpair["original_members"][role]["member"]
            alias = s["alias_private"]
            rank = ordinals[alias]
            ranks.append(None if rank["gradability"] == "ungradable" else rank["ordinals"][beetle.FEATURE])
            require(alias not in seen and alias == b["alias_private"]
                    and s["reader_gradability"] == rank["gradability"] and s["native_xyxy_private"] == b["footprint_l0_xyxy"],
                    "Immutable aliases, morphology, or footprint differs")
            seen.add(alias)
            box = b["footprint_l0_xyxy"]
            cutlines = [axes(box[i], field["l0_xyxy"][i], v) for i, v in enumerate(bpair["original_members"][role]["lower"])]
            for i, (cut, v) in enumerate(zip(cutlines, bpair["original_members"][role]["lower"], strict=True)):
                require({(t, j): w for t, j, w in cut} == literal_axis(box[i], field["l0_xyxy"][i], v),
                        "Merged cutline partitions fail literal native-pixel strip oracle")
                got = projected(cut, 1)
                prior = {j: Fraction(w) for j, w in enumerate(e439["positive_axis_weights_um_exact_fraction"]) if Fraction(w)}
                require({j: Fraction(w, UM) for j, w in got.items()} == prior,
                        "Distilled exact 1µm footprint weights differ from E439/E441 fixed marginals")
            got = projected_csr(*cutlines, original["score_grid_wh"][1])
            old = s["original_field_row_private"]
            lo, hi = offsets[old:old + 2]
            require(list(xy[old]) == box[:2] and got == dict(zip(s["native_50px_flat_indices"], s["native_overlap_px2"], strict=True))
                    == dict(zip(cells[lo:hi].tolist(), weights[lo:hi].tolist(), strict=True)) and sum(got.values()) == WIDTH**2,
                    "Projected joint lattice did not preserve the exact E421 CSR area or row")
            restored = not b["full_context_eligible"]
            src_digest = recovery[alias]["complete_rgb_sha256"] if restored else bpair["source"]["canonical_rgb_sha256"]
            members[role] = {"cutlines": cutlines, "footprint_native": box, "e421_csr": list(got.items()), "alias": alias,
                             "patch_lower": b["input_lower_xy_um_fraction"], "patch_outward_l0": b["input_outward_l0_xyxy"],
                             "e441_source": "E440" if restored else "E420", "e441_source_digest": src_digest,
                             "original_selection_only": bpair["original_members"][role]["original_selection_only"]}
        direction = sign(ranks[0] - ranks[1]) if None not in ranks else "unknown"
        require(direction == bpair["reader_direction"] == original["frozen_reader_directions"][beetle.FEATURE],
                "Frozen cohesive-epithelial appearance sign changed")
        frozen.append({"pair_id": bpair["pair_id"], "anonymous_case": bpair["anonymous_case"], "field_role": bpair["field_role"],
                       "e421_key": list(key), "e421_score_grid_xy": original["score_grid_wh"],
                       "e421_score_filename": original["future_e421_score_file"], "e430_reader_direction": direction,
                       "members": members})
    require(seen == set(ordinals), "The exact preexisting 24 member aliases were not all retained")
    return {"experiment": "E442", "protocol_sha256": LOCK_SHA, "worker_sha256": sha(Path(__file__)),
            "learned_or_rgb_opened": False,
            "e421_lock_sha256": scope["lock_sha256"], "e420_handoff_sha256": e434["e420_handoff_sha256"],
            "e420_remaining_receipt_sha256": e434["e420_remaining_receipt_sha256"],
            "strict_e432_assigned_tensor_digest": learn_pins["e432_strict_assigned_tensor_digest"], "pairs": frozen}


def binary32_units(value):
    n, d = float(value).as_integer_ratio()
    return n << (149 - (d.bit_length() - 1))


def weighted(values, weights, area, channels, epi):
    if not area:
        return {"raw_channel_means": None, "raw_leading_class_fraction": None,
                "grouped_epithelial_probability": None, "leading_epithelial_area_fraction": None}, (None, None)
    soft, hard = [0] * len(channels), [0] * len(channels)
    nonzero = np.flatnonzero(weights)
    classes = values[nonzero].argmax(axis=1)
    for i, winner in zip(nonzero, classes, strict=True):
        weight = weights[i]
        hard[winner] += weight
        for ch, value in enumerate(values[i]):
            soft[ch] += weight * binary32_units(value)
    require(sum(hard) == area and abs(Fraction(sum(soft), area * FLOAT32_UNIT) - 1) <= Fraction(2, 1_000_000),
            "All stored raw class support should close over the shared scoring area")
    prob = Fraction(sum(soft[i] for i in epi), area * FLOAT32_UNIT)
    leading = Fraction(sum(hard[i] for i in epi), area)
    return {"raw_channel_means": {c: float(Fraction(m, area * FLOAT32_UNIT)) for c, m in zip(channels, soft, strict=True)},
            "raw_leading_class_fraction": {c: float(Fraction(m, area)) for c, m in zip(channels, hard, strict=True)},
            "grouped_epithelial_probability": float(prob), "leading_epithelial_area_fraction": float(leading)}, (prob, leading)


def shared(member, status, t_prob, b_prob, *, native=NATIVE, um=UM, width=WIDTH):
    x, y = member["cutlines"]
    tx, bx, wx = list(zip(*x, strict=True))
    ty, by, wy = list(zip(*y, strict=True))
    idx_t = np.add.outer(np.asarray(tx) * status.shape[1], np.asarray(ty))
    idx_b = np.add.outer(np.asarray(bx), np.asarray(by) * b_prob.shape[1])
    atom_area = np.multiply.outer(np.asarray(wx, dtype=object), np.asarray(wy, dtype=object))
    chosen = status.ravel()[idx_t] == AVAIL_SCORE
    score_area = int(atom_area[chosen].sum())
    csr_area_px2 = sum(v for i, v in member["e421_csr"] if status.ravel()[i] == AVAIL_SCORE)
    nominal = (width * native)**2
    require(int(atom_area.sum()) == nominal and score_area == csr_area_px2 * native**2,
            "The exact shared scored union differs from the original classified native pixels")
    wt = np.zeros(status.size, dtype=object)
    wb = np.zeros(b_prob.shape[0] * b_prob.shape[1], dtype=object)
    np.add.at(wt, idx_t[chosen], atom_area[chosen])
    np.add.at(wb, idx_b[chosen], atom_area[chosen])
    require(wt.sum() == wb.sum() == score_area, "Model denominator mismatch on exact shared support")
    t, exact_t = weighted(t_prob.reshape(-1, 3), wt, score_area, TILSEG_CHANNELS, (0,))
    b, exact_b = weighted(b_prob.reshape(-1, 5), wb, score_area, BEETLE_CHANNELS, (2, 3))
    return {"nominal_native_area_px2": width**2, "scored_shared_native_area_px2": csr_area_px2,
            "excluded_tilseg_blank_native_area_px2": width**2 - csr_area_px2,
            "verified_beetle_missing_native_area_px2": 0,
            "scored_shared_nominal_um2": float(Fraction(score_area, um**2)),
            "excluded_tilseg_blank_nominal_um2": float(Fraction(nominal - score_area, um**2)),
            "tilseg": t, "beetle": b}, {"tilseg": exact_t, "beetle": exact_b}


def synthetic():
    # Literal single-tick oracle has deliberately non-square score arrays and both axis phases differ.
    x0, y0, width, ncell, umcell, tstep = 1, 2, 8, 1, 2, 3
    try:
        axes(x0, 0, Fraction(1, 3), width=width, ncell=ncell, umcell=umcell, tstep=tstep, bsize=6)
    except ValueError:
        pass
    else:
        raise ValueError("An unrepresentable physical source phase was accepted")
    x = axes(x0, 0, Fraction(1, 2), width=width, ncell=ncell, umcell=umcell, tstep=tstep, bsize=6)
    y = axes(y0, 0, Fraction(0), width=width, ncell=ncell, umcell=umcell, tstep=tstep, bsize=6)
    status = np.zeros((3, 4), dtype=np.uint8)
    status[0, 1] = status[1, 2] = BLANK
    t = np.empty((3, 4, 3), dtype=np.float32)
    b = np.empty((5, 6, 5), dtype=np.float32)
    for ix, iy in np.ndindex(status.shape):
        p = ((ix + 2 * iy) % 4) / 4
        t[ix, iy] = [p, 1 - p, 0] if status[ix, iy] == AVAIL_SCORE else [np.nan] * 3
    for iy, ix in np.ndindex(b.shape[:2]):
        p = ((2 * ix + iy) % 5) / 8
        b[iy, ix] = [.5, 0, .5 - p, p, 0]
    csr = Counter((ix // tstep) * status.shape[1] + iy // tstep
                  for ix in range(x0, x0 + width) for iy in range(y0, y0 + width))
    member = {"cutlines": (x, y), "e421_csr": list(csr.items())}
    got, values = shared(member, status, t, b, native=ncell, um=umcell, width=width)
    inst = [(t[ix // tstep, iy // tstep], b[iy // umcell, (ix - 1) // umcell])
            for ix in range(x0, x0 + width) for iy in range(y0, y0 + width) if status[ix // tstep, iy // tstep] == AVAIL_SCORE]
    require(got["scored_shared_native_area_px2"] == len(inst) and 0 < len(inst) < width**2,
            "Literal asymmetric-axis blank score fixture area differs")
    for i, (model, channels, epi) in enumerate((("tilseg", TILSEG_CHANNELS, (0,)), ("beetle", BEETLE_CHANNELS, (2, 3)))):
        rows = [v[i] for v in inst]
        means = [sum(Fraction(float(r[j])) for r in rows) / len(rows) for j in range(len(channels))]
        top = Counter(int(np.argmax(r)) for r in rows)
        require(got[model]["raw_channel_means"] == dict(zip(channels, map(float, means), strict=True))
                and values[model] == (sum(means[j] for j in epi), Fraction(sum(top[j] for j in epi), len(rows))),
                "Independent literal matched soft mean, dyadic sign or hard class area mismatch")
    missing, vals = shared(member, np.ones_like(status), np.full_like(t, np.nan), b, native=ncell, um=umcell, width=width)
    require(missing["scored_shared_native_area_px2"] == 0 and missing["excluded_tilseg_blank_native_area_px2"] == width**2
            and all(sign(v[0]) == "unknown" for v in vals.values()) and sign(Fraction(0)) == "tie"
            and got["beetle"]["raw_leading_class_fraction"]["Unknown"] == 1,
            "No-assessable area, exact tie, or genuine BEETLE Unknown convention changed")
    return {"literal_asymmetric_axis_per_tick_exact_shared_area_and_mass": True,
            "tilseg_blank_and_all_blank_do_not_score": True,
            "beetle_unknown_is_scored_and_lowest_index_ties_preserved": True,
            "grouped_epithelial_contrast_exact_dyadic_ties": True,
            "unrepresentable_physical_source_phase_rejected": True}


def receipts(first, repeat, filename, digest):
    require(HEX64.fullmatch(digest) and first.resolve() != repeat.resolve(),
            "External exact replay receipt digest and independent score directories required")
    for folder in (first, repeat):
        owner(folder, directory=True)
    a = at(first / filename, digest)
    require(a == at(repeat / filename, digest), "Both immutable exact source receipts must match")
    return a


def raw_pair(first, repeat, filename, digest):
    a = exact(first / filename, digest, private=True).read_bytes()
    require(a == exact(repeat / filename, digest, private=True).read_bytes(), "The two exact raw archives differ")
    return io.BytesIO(a)


def verified_inputs(args, plan, pins):
    if not HEX64.fullmatch(args.e421_receipt_sha) or not HEX64.fullmatch(args.e441_receipt_sha):
        raise ValueError("Both externally verified exact provider digests are required before opening any raw score")
    til = receipts(args.e421_first, args.e421_repeat, "raw-receipt.private.json", args.e421_receipt_sha)
    btl = receipts(args.e441_first, args.e441_repeat, "score-receipt.private.json", args.e441_receipt_sha)
    b_slots = {f"{p['pair_id']}-{r}": p["members"][r] for p in plan["pairs"] for r in ROLES}
    t_files = {p["e421_score_filename"] for p in plan["pairs"]}
    require(til["experiment"] == "E421" and til["actual_release_has_no_cleanup"] is True
            and "synthetic_fixture_only_no_rgb_no_model" not in til and til["worker_sha256"] == pins["e421_worker"]
            and til["scope_sha256"] == pins["e421_scope_both"] and til["lock_sha256"] == plan["e421_lock_sha256"]
            and all(til[k] == plan[k] for k in ("e420_handoff_sha256", "e420_remaining_receipt_sha256"))
            and [r["file"] for r in til["fields"]] == [p["e421_score_filename"] for p in plan["pairs"]],
            "Authorized E421 lineage, field count or release contract changed")
    require(btl["experiment"] == "E441" and btl["worker_sha256"] == pins["e441_worker"]
            and btl["original_e439_plan_sha256"] == pins["e439_plan_both"]
            and btl["original_e434_plan_sha256"] == pins["e434_plan_both"]
            and btl["original_e430_paired_readout_sha256"] == beetle.E430_SHA
            and btl["original_e420_handoff_sha256"] == plan["e420_handoff_sha256"]
            and btl["verified_e440_recovery_receipt_sha256"] == pins["e440_verified_receipt"]
            and btl["strict_e432_assigned_tensor_digest"] == plan["strict_e432_assigned_tensor_digest"]
            and btl["raw_probability_axis_order"] == "y,x,channel" and btl["channel_order"] == list(BEETLE_CHANNELS)
            and btl["threads"] == [4, 1] and set(btl["slots"]) == set(b_slots),
            "Authorized E441 strict checkpoint, source, namespace or all-slot coverage changed")
    for folder in (args.e421_first, args.e421_repeat):
        require({p.name for p in folder.iterdir()} == t_files | {"raw-receipt.private.json"},
                "Exact E421 score census has extra or missing files")
    for folder in (args.e441_first, args.e441_repeat):
        owner(folder / "raw", directory=True)
        require({p.name for p in (folder / "raw").iterdir()} == {f"{s}.npy" for s in b_slots},
                "Exact E441 score census has extra or missing slots")
        exact(folder / "reduction.private.json", btl["reduction_sha256"], private=True)
    t_inputs, b_inputs = {}, {}
    for pair, row in zip(plan["pairs"], til["fields"], strict=True):
        require([row["case"], row["field"]] == pair["e421_key"], "Raw E421 field identity changed")
        with np.load(raw_pair(args.e421_first, args.e421_repeat, row["file"], row["sha256"]), allow_pickle=False) as dat:
            require(set(dat.files) == {"status", "probability"}, "Original E421 raw schema changed")
            states, probs = dat["status"], dat["probability"]
        good, bad = states == AVAIL_SCORE, states == BLANK
        require(states.shape == tuple(pair["e421_score_grid_xy"]) and states.dtype == np.uint8
                and probs.shape == (*states.shape, 3) and probs.dtype == np.float32 and (good | bad).all()
                and good.sum() == row["scored_native_cells"] and bad.sum() == row["blank_native_cells"]
                and np.isnan(probs[bad]).all() and np.isfinite(probs[good]).all()
                and ((probs[good] >= 0) & (probs[good] <= 1)).all()
                and np.max(np.abs(probs[good].sum(axis=1, dtype=np.float64) - 1), initial=0) <= 2e-6,
                "Raw E421 scored/blank support or probability contract changed")
        t_inputs[pair["pair_id"]] = states, probs
    for slot, member in b_slots.items():
        row = btl["slots"][slot]
        filename = f"raw/{slot}.npy"
        require(row["state"] == "scored" and row["raw_file"] == filename
                and row["original_private_alias"] == member["alias"]
                and row["original_896_footprint_l0_xyxy"] == member["footprint_native"]
                and row["patch_lower_xy_um_fraction"] == member["patch_lower"]
                and row["source_outward_l0_xyxy"] == member["patch_outward_l0"]
                and row["cached_or_restored"] == member["e441_source"] and row["source_context_sha256"] == member["e441_source_digest"]
                and row["selection_evidence_only"] == member["original_selection_only"]
                and Fraction(row["source_native_pitch_um_fraction"]) == PITCH,
                "An E441 score slot does not bind to the exact original fixed footprint and genuine context")
        values = np.load(raw_pair(args.e441_first, args.e441_repeat, filename, row["raw_file_sha256"]), allow_pickle=False)
        require(valid_probability(values) and tensor_sha(values) == row["raw_probability_sha256"],
                "Exact stored BEETLE float32 Y,X posterior differs from the original authored receipt")
        b_inputs[slot] = values
    return t_inputs, b_inputs


def summarize_rows(rows):
    def crosstab(first, second):
        counts = Counter((first(p), second(p)) for p in rows)
        return {a: {b: counts[a, b] for b in DIRECTIONS} for a in DIRECTIONS}

    def direction(model, endpoint):
        return lambda pair: pair["differences"][model][f"{endpoint}_direction"]

    sources = ("tilseg", "beetle")
    endpoints = ("soft_grouped_epithelial", "hard_grouped_epithelial")

    def reader(pair):
        return pair["e430_reader_direction"]

    models = {}
    model_agreement = {}
    for model in sources:
        models[model] = {}
        for endpoint in endpoints:
            differences = [p["differences"][model][endpoint] for p in rows if p["differences"][model][endpoint] is not None]
            models[model][endpoint] = {"supported_pairs": len(differences),
                                       "equal_pair_mean_delta": sum(differences) / len(differences) if differences else None,
                                       "cohesive_appearance_by_model_direction": crosstab(reader, direction(model, endpoint))}
    for endpoint in endpoints:
        model_agreement[endpoint] = crosstab(direction("tilseg", endpoint), direction("beetle", endpoint))
    return {"fixed_pairs": len(rows), "model_separate_summaries": models, "tilseg_by_beetle_direction_table": model_agreement,
            "total_nominal_native_area_instances_px2": sum(m["nominal_native_area_px2"] for p in rows for m in p["members"].values()),
            "scored_shared_native_area_instances_px2": sum(m["scored_shared_native_area_px2"] for p in rows for m in p["members"].values()),
            "excluded_blank_native_area_instances_px2": sum(m["excluded_tilseg_blank_native_area_px2"] for p in rows for m in p["members"].values())}


def report(args, lock):
    plan = at(args.owner_plan, args.owner_plan_sha)
    require(plan["experiment"] == "E442" and plan["worker_sha256"] == sha(Path(__file__))
            and plan["protocol_sha256"] == LOCK_SHA and plan["learned_or_rgb_opened"] is False
            and len(plan["pairs"]) == 12, "Use exact duplicated preflight protocol before accessing raw receipts")
    t, b = verified_inputs(args, plan, lock["pins"])
    rows = []
    provenance = {}
    for pair in plan["pairs"]:
        pid = pair["pair_id"]
        stats, fractions = {}, {}
        provenance[pid] = {}
        for role, member in pair["members"].items():
            stats[role], fractions[role] = shared(member, *t[pid], b[f"{pid}-{role}"])
            provenance[pid][role] = member["original_selection_only"]
        diffs = {}
        for model in ("tilseg", "beetle"):
            diffs[model] = {}
            for i, endpoint in enumerate(("soft_grouped_epithelial", "hard_grouped_epithelial")):
                left, right = (fractions[r][model][i] for r in ROLES)
                delta = left - right if left is not None and right is not None else None
                diffs[model][endpoint] = float(delta) if delta is not None else None
                diffs[model][f"{endpoint}_direction"] = sign(delta)
        label = {k: pair[k] for k in ("pair_id", "anonymous_case", "field_role", "e430_reader_direction")}
        rows.append({**label, "members": stats, "differences": diffs})
    os.umask(0o077)
    owner(args.private_out.parent, directory=True)
    anchor = write(args.private_out, {"experiment": "E442", "pairs": rows, "original_fixed_selection_evidence_only": provenance})
    write(args.out, {"experiment": "E442", "protocol_sha256": LOCK_SHA,
                     "verified_e421_two_pass_score_receipt_sha256": args.e421_receipt_sha,
                     "verified_e441_two_pass_score_receipt_sha256": args.e441_receipt_sha,
                     "owner_only_scored_summary_sha256": anchor,
                     "by_case": {k: summarize_rows([r for r in rows if r["anonymous_case"] == k]) for k in sorted({r["anonymous_case"] for r in rows})},
                     "overall": summarize_rows(rows), "original_fixed_pairs": rows,
                     "class_and_coverage_note": "BEETLE Unknown is scored class area. Unscored TILseg blank native area is removed for both.",
                     "comparison_scope": "Four retrospectively selected cases, reviewer-by-case confounding, area-matched morphology only"})


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--lock", required=True, type=Path)
    modes = parser.add_subparsers(dest="mode", required=True)
    prep = modes.add_parser("prepare", help="Pinned geometry, sealed ordinals and synthetic oracle only")
    actual = modes.add_parser("authorized-shared-readout", help="Read verified dual replay scores after separate explicit approval")
    for mode in (prep, actual):
        mode.add_argument("--out", type=Path, required=True)
    prep.add_argument("--e440-plan", type=Path, dest="plan", required=True)
    for name in ("e439-plan", "e439-repeat", "e420-handoff", "e420-request-plan", "e434-plan", "e434-repeat",
                 "e430-pair-readout", "e430-closure", "e440-root", "e441-prepare-first", "e441-prepare-repeat",
                 "e421-first-geometry", "e421-repeat-geometry", "private-out"):
        prep.add_argument(f"--{name}", type=Path, required=True)
    for name in ("e421-first", "e421-repeat", "e441-first", "e441-repeat", "owner-plan", "private-out"):
        actual.add_argument(f"--{name}", type=Path, required=True)
    for name in ("e421-receipt-sha", "e441-receipt-sha", "owner-plan-sha"):
        actual.add_argument(f"--{name}", required=True)
    actual.add_argument("--authorization", required=True, choices=["exact-E442-dual-provider-shared-area-24-tiles"])
    args = parser.parse_args()
    lock = at(args.lock, LOCK_SHA, private=False)
    if args.mode == "authorized-shared-readout":
        report(args, lock)
        return
    os.umask(0o077)
    owner(args.private_out.parent, directory=True)
    plan = geometry(args, lock)
    checks = synthetic()
    digest = write(args.private_out, plan)
    widths = [len(axis) for row in plan["pairs"] for m in row["members"].values() for axis in m["cutlines"]]
    write(args.out, {"experiment": "E442", "status": "ready_metadata_and_synthetic_only",
                     "worker_sha256": sha(Path(__file__)), "protocol_sha256": LOCK_SHA,
                     "owner_only_geometry_plan_sha256": digest, "pairs": 12, "original_members": 24,
                     "original_csr_area_vectors_exactly_recovered": 24,
                     "beetle_area_marginals_and_literal_native_strip_partitions_verified_axes": len(widths),
                     "cutline_intervals_per_axis_range": [min(widths), max(widths)],
                     "native_nominal_area_per_member_px2": WIDTH**2,
                     "native_area_exclusions_unknown_until_both_verified_readouts": True,
                     "cutline_pitch_fraction_um_per_native_px": str(PITCH), "synthetic": checks,
                     "e421_or_e441_raw_probability_receipts_or_image_bodies_opened": False})


if __name__ == "__main__":
    main()
