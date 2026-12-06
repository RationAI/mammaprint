"""Certify an ordered score vector without exporting any individual score."""

import hashlib
import re

import numpy as np


BIN_RECIPROCAL = 10_000_000_000
GRID = 4096
GROUPS = 16
BOUND = 1 / BIN_RECIPROCAL
MIN_MARGIN = 1.5e-12
SCOPE = "e130_normalized_family_purged_training_oof_alpha100"
FORMAT = {"bin_reciprocal": BIN_RECIPROCAL, "phase_grid": GRID, "groups": GROUPS}
DOMAIN = b"mammaprint/e153/e130-training-oof/ordered-bins/v1\0"


def finite_vector(score):
    values = np.asarray(score)
    if (
        values.ndim != 1
        or len(values) < GROUPS
        or values.dtype != np.dtype("float64")
        or not np.isfinite(values).all()
    ):
        raise ValueError("Attestation expects a finite float64 score vector")
    return values


def cell(value, phase):
    """Use integer arithmetic throughout, including for negative scores."""
    numerator, denominator = float(value).as_integer_ratio()
    index, rest = divmod(
        numerator * BIN_RECIPROCAL * GRID - phase * denominator, denominator * GRID
    )
    return index, min(rest, denominator * GRID - rest) / (
        denominator * GRID * BIN_RECIPROCAL
    )


def phase_groups(values, phases):
    if len(phases) != GROUPS or any(
        type(p) is not int or not 0 <= p < GRID for p in phases
    ):
        raise ValueError("Attestation phase grid or group count differs")
    return zip(np.array_split(finite_vector(values), GROUPS), phases, strict=True)


def digest_bins(values, phases):
    digest = hashlib.sha256(DOMAIN)
    for group, phase in phase_groups(values, phases):
        bins = np.array([cell(value, phase)[0] for value in group], dtype="<i8")
        digest.update(bins.tobytes())
    return digest.hexdigest()


def choose_phases(values):
    score = finite_vector(values)
    shifts = np.arange(GRID) / GRID
    result = []
    for group in np.array_split(score, GROUPS):
        residues = []
        for value in group:
            a, b = float(value).as_integer_ratio()
            residues.append((a * BIN_RECIPROCAL % b) / b)
        wrapped = (np.array(residues)[:, None] - shifts + 0.5) % 1 - 0.5
        result.append(int(np.argmax(np.abs(wrapped).min(axis=0))))
    return result


def minimum_margin(values, phases):
    return min(
        cell(value, phase)[1]
        for group, phase in phase_groups(values, phases)
        for value in group
    )


def compile_proof(reference, source):
    ref = finite_vector(reference)
    phases = choose_phases(ref)
    if minimum_margin(ref, phases) < MIN_MARGIN:
        raise ValueError("E130 scores are too close to a portable attestation boundary")
    return {
        "schema_version": 1,
        "scope": SCOPE,
        "source": source,
        "training_rows": len(ref),
        "quantization": FORMAT.copy(),
        "phase_indices": phases,
        "ordered_bins_sha256": digest_bins(ref, phases),
    }


def verify_proof(proof, values, source):
    score = finite_vector(values)
    if (
        not isinstance(proof, dict)
        or set(proof)
        != {
            "schema_version",
            "scope",
            "source",
            "training_rows",
            "quantization",
            "phase_indices",
            "ordered_bins_sha256",
        }
        or type(proof["schema_version"]) is not int
        or proof["schema_version"] != 1
        or proof["scope"] != SCOPE
        or proof["source"] != source
        or type(proof["training_rows"]) is not int
        or proof["training_rows"] != len(score)
        or not isinstance(proof["quantization"], dict)
        or set(proof["quantization"]) != set(FORMAT)
        or any(type(v) is not int for v in proof["quantization"].values())
        or proof["quantization"] != FORMAT
        or not isinstance(proof["phase_indices"], list)
        or not isinstance(proof["ordered_bins_sha256"], str)
        or not re.fullmatch(r"[0-9a-f]{64}", proof["ordered_bins_sha256"])
    ):
        raise ValueError("E130 attestation schema, ordering or source pins differ")
    if digest_bins(score, proof["phase_indices"]) != proof["ordered_bins_sha256"]:
        raise ValueError(
            "Ordered E130 score attestation differs; use the protected rowwise check for diagnosis"
        )
