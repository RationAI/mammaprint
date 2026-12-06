"""Reproduce the sealed E280 matched-field frozen-head score receipt."""

import argparse
import itertools
import json
import os
from pathlib import Path

import numpy as np
from threadpoolctl import threadpool_limits

from scripts.ml import audit_e258_contiguous_adverse_layout as prior


SEALED_SCORES_SHA = "da1a2645ca11aedc7ea7376c13411e6f7f414c20e82951ed146b7c72f0928a2a"
E258_LOCK_SHA = "11081117bce7fd84e84d7180cc7692ac2cad0cb2e7401b3e8f9585c8a92ff5bb"
FIELD_NAMES = {"original-A", "original-B", "control-A", "control-B"}
TILE_REMOVAL_TOL = 1e-6


def direct(row, kept):
    retained = (
        row["x"][kept].mean(axis=0, dtype="float64").astype("float32").astype("float64")
    )
    return float(retained @ row["w"] + row["b"])


def effect(row, tile_set, original_baseline):
    retained_count = len(tile_set) - int(tile_set.sum())
    if retained_count <= 0:
        raise ValueError("Frozen field removal must leave original tiles")
    moved = direct(row, ~tile_set)
    difference = moved - original_baseline
    expected = -float(row["z"][tile_set].sum()) / retained_count
    if abs(difference - expected) >= TILE_REMOVAL_TOL:
        raise ValueError(
            "Exact retained mean disagrees with the frozen deletion identity"
        )
    return {
        "removed_tiles": int(tile_set.sum()),
        "index_shift": difference,
        "toward_sign": difference > 0,
        "crosses_zero": moved >= 0,
        "fraction_original_distance_toward_zero": difference / (-original_baseline),
    }


def compare_fields(row, windows, score_arrays, matches, width, original_baseline):
    xy, mpp, epi, cancer = score_arrays
    ep, ca = epi > 0.50, cancer > 0.90
    rules = {
        "full": np.ones(len(xy), dtype=bool),
        "strict_AND": ~(ep & ca),
        "strict_OR": ~(ep | ca),
    }
    if set(windows) != FIELD_NAMES or {match["field"] for match in matches} != {
        "A",
        "B",
    }:
        raise ValueError("The four original matched fields must be present")
    masks = {}
    fields = {}
    for name, window in windows.items():
        box = np.asarray(window["physical_xyxy_um"]).reshape(2, 2)
        if not np.allclose(box[1] - box[0], width, atol=prior.GEOMETRY_TOL, rtol=0):
            raise ValueError("The protected matched field size differs from the lock")
        lo = box[0] - prior.GEOMETRY_TOL
        hi = box[1] + prior.GEOMETRY_TOL
        inside = ((xy * mpp >= lo) & ((xy + prior.FOOTPRINT) * mpp <= hi)).all(axis=1)
        if not inside.any():
            raise ValueError("A protected field has no complete original footprints")
        masks[name] = inside
        fields[name] = {
            "total_rows": int(inside.sum()),
            "epithelial_score_mean": float(epi[inside].mean()),
            "cancer_score_mean": float(cancer[inside].mean()),
            "threshold_state_rows": {
                "neither": int((inside & ~ep & ~ca).sum()),
                "epithelial_only": int((inside & ep & ~ca).sum()),
                "cancer_only": int((inside & ~ep & ca).sum()),
                "both": int((inside & ep & ca).sum()),
            },
            "effects": {
                key: effect(row, mask & inside, original_baseline)
                for key, mask in rules.items()
            },
        }
    if np.max(np.array(list(masks.values())).sum(0)) != 1:
        raise ValueError("The four original complete-footprint masks must be disjoint")
    for match in matches:
        name = match["field"]
        if (
            fields[f"original-{name}"]["total_rows"] != match["reference_count"]
            or fields[f"control-{name}"]["total_rows"] != match["control_count"]
        ):
            raise ValueError(
                "Complete original footprint counts differ from the sealed match"
            )
    pair_effects = {}
    for name in ("original", "control"):
        inside = masks[f"{name}-A"] | masks[f"{name}-B"]
        pair_effects[name] = {
            key: effect(row, mask & inside, original_baseline)
            for key, mask in rules.items()
        }
    return fields, pair_effects


def run(args):
    scores = prior.read(args.sealed_scores, SEALED_SCORES_SHA)
    notes_sha = scores["blind_notes_sha256"]
    prior.pinned(args.blinded_notes, notes_sha)
    reference = prior.pinned(
        args.reference_receipt, scores["verified_first_score_receipt_sha256"]
    )
    selection_sha = scores["source_selection_sha256"]
    selection = prior.read(args.selection, selection_sha)
    geometry = prior.read(
        args.protected_geometry, selection["protected_geometry_sha256"]
    )
    matching = selection["selection"]
    lock = prior.read(args.lock, matching["lock_sha256"])
    if (
        lock["experiment"] != "E280"
        or not selection["normalized_accession_family_differs_from_E271"]
    ):
        raise ValueError("The selected grouped-training E280 source differs")

    ordinal = geometry["selected_case_ordinal"]
    native = prior.pinned(
        args.native_geometry,
        lock["pins"]["E265_native_coordinate_and_tissue_values_sha256"],
    )
    with np.load(native, allow_pickle=False) as arrays:
        xy = arrays[f"p{ordinal}_xy"]
        mpp = arrays[f"p{ordinal}_mpp"]
        tissue = arrays[f"p{ordinal}_tissue"]
        epi, cancer = arrays[f"p{ordinal}_mask"].T
    source = prior.read(args.e258_lock, E258_LOCK_SHA)["source_sha256"]
    e193_lock = prior.read(args.e193_lock, source["e193_input_lock"])
    loader = prior.load_worker(
        args.e193_worker, source["e193_complete_bag_reader"], "e280_e193_exact_bag"
    )
    with threadpool_limits(limits=2, user_api="blas"):
        row = next(
            itertools.islice(
                loader.training_inputs(e193_lock["inputs_sha256"]), ordinal, None
            )
        )
        if (
            not np.array_equal(row["xy"], xy)
            or not np.array_equal(row["mpp"], mpp)
            or not np.array_equal(row["score"], tissue)
            or row["sign"] != 1
            or row["baseline"] >= 0
        ):
            raise ValueError("Original grouped head or native tile geometry differs")
        original_baseline = direct(row, np.ones(len(xy), dtype=bool))
        if abs(original_baseline - row["baseline"]) > prior.TOL:
            raise ValueError("Unmodified exact frozen head failed original row parity")
        fields, pairs = compare_fields(
            row,
            geometry["protected_windows"],
            (xy, mpp, epi, cancer),
            matching["matches"],
            lock["control_selection"]["field_width_um"],
            original_baseline,
        )
    if (
        abs(pairs["original"]["full"]["index_shift"] - matching["selected_E262_shift"])
        > prior.TOL
    ):
        raise ValueError("The original E262 paired shift failed exact replay")
    receipt = {
        "experiment": "E280",
        "one_selected_grouped_training_OOF_slide": True,
        "previous_E262_pair_reproduced": True,
        "all_four_disjoint_complete_footprints": True,
        "source_selection_sha256": selection_sha,
        "blind_notes_sha256": notes_sha,
        "fields": fields,
        "pair_effects": pairs,
    }
    payload = (
        json.dumps(receipt, sort_keys=True, allow_nan=False, indent=2) + "\n"
    ).encode()
    if payload != reference.read_bytes():
        raise ValueError("The frozen score receipt differs byte-for-byte")
    with args.output.open("xb") as handle:
        handle.write(payload)
    return prior.sha(args.output)


def main():
    os.umask(0o077)
    parser = argparse.ArgumentParser(description=__doc__)
    for name in (
        "lock",
        "selection",
        "sealed-scores",
        "protected-geometry",
        "native-geometry",
        "blinded-notes",
        "e258-lock",
        "e193-lock",
        "e193-worker",
        "reference-receipt",
        "output",
    ):
        parser.add_argument(f"--{name}", type=Path, required=True)
    print(run(parser.parse_args()))


if __name__ == "__main__":
    main()
