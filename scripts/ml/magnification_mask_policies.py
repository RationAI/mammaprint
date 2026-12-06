"""Read the mask policies and exact development roster shared by both CPU stages."""

from __future__ import annotations

import csv
import hashlib
import io
import math
import re
from pathlib import Path
from typing import TypedDict


SPLITS = ("train", "val")
VARIANTS = ("tissue", "cm5")
GATES = ("and", "or")
THRESHOLD_PAIRS = ((0.25, 0.50), (0.50, 0.90))
RADII_UM = (0.0, 869.12, 1738.24)


class RosterRow(TypedDict):
    slide_id: str
    split: str
    record_num: str
    fold: int


def _policy_value(value: object, name: str, *, upper: float = math.inf) -> float:
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise ValueError(f"Expected a numeric {name}")
    if not math.isfinite(value) or not 0 <= value <= upper:
        raise ValueError(f"Invalid {name}: {value!r}")
    if value != round(value, 2):
        raise ValueError(f"{name} requires at most two decimal places: {value!r}")
    return float(value or 0)


def policies(searches: list[dict] | None = None) -> list[dict]:
    """Return the controls and configured mask policies in bundle column order."""
    if searches is None:
        searches = [
            {"gate": gate, "threshold_pairs": [list(pair)], "radii_um": list(RADII_UM)}
            for pair in THRESHOLD_PAIRS
            for gate in GATES
        ]
    if not isinstance(searches, list) or not searches:
        raise ValueError("Set searches to a nonempty list of mask searches")
    specs = [{"id": variant} for variant in VARIANTS]
    seen = set(VARIANTS)
    for search in searches:
        if not isinstance(search, dict) or set(search) != {
            "gate",
            "threshold_pairs",
            "radii_um",
        }:
            raise ValueError(
                "Each mask search needs gate, threshold_pairs, and radii_um"
            )
        gate, pairs, radii = (
            search["gate"],
            search["threshold_pairs"],
            search["radii_um"],
        )
        if gate not in GATES:
            raise ValueError(f"Unknown gate: {gate!r}")
        if not isinstance(pairs, list) or not pairs:
            raise ValueError("A mask search needs at least one threshold pair")
        if not isinstance(radii, list) or not radii:
            raise ValueError("A mask search needs at least one radius")
        radius_values = [_policy_value(radius, "radius") for radius in radii]
        for pair in pairs:
            if not isinstance(pair, list) or len(pair) != 2:
                raise ValueError(
                    "A threshold pair must contain epithelial and cancer cutoffs"
                )
            epithelial = _policy_value(pair[0], "epithelium threshold", upper=1)
            cancer = _policy_value(pair[1], "cancer threshold", upper=1)
            for radius in radius_values:
                policy_id = f"{gate}_e{epithelial:.2f}_c{cancer:.2f}_r{radius:.2f}um"
                if policy_id in seen:
                    raise ValueError(f"Duplicate mask policy {policy_id}")
                seen.add(policy_id)
                specs.append(
                    {
                        "id": policy_id,
                        "gate": gate,
                        "epithelium_threshold": epithelial,
                        "cancer_threshold": cancer,
                        "radius_um": radius,
                    }
                )
    return specs


def cm5_fallback_limits(level: dict) -> dict[str, int] | None:
    limits = level.get("cm5_fallback_max")
    if limits is None:
        return None
    if (
        not isinstance(limits, dict)
        or set(limits) != set(SPLITS)
        or any(type(value) is not int or value < 0 for value in limits.values())
    ):
        raise ValueError(
            "CM5 fallback limits require nonnegative integers for train and val"
        )
    return limits


def load_reference_roster(config: dict) -> dict[str, RosterRow] | None:
    """Verify and load a fixed training/validation roster and its grouped folds."""
    reference = config.get("reference_roster")
    if reference is None:
        return None
    if not isinstance(reference, dict) or set(reference) != {"path", "sha256"}:
        raise ValueError("Reference roster requires path and sha256")
    path, checksum = reference["path"], reference["sha256"]
    if not isinstance(path, str) or not path.strip():
        raise ValueError("Set a reference roster path")
    if not isinstance(checksum, str) or not re.fullmatch(r"[a-f0-9]{64}", checksum):
        raise ValueError("Set an exact lowercase SHA-256 for the reference roster")
    raw = Path(path).read_bytes()
    if hashlib.sha256(raw).hexdigest() != checksum:
        raise ValueError("Reference roster checksum mismatch")

    rows = csv.DictReader(io.StringIO(raw.decode("utf-8-sig"), newline=""))
    columns = rows.fieldnames or []
    if len(columns) != 4 or set(columns) != {"slide_id", "split", "record_num", "fold"}:
        raise ValueError(
            "Reference roster must have slide_id, split, record_num, and fold"
        )
    slides: dict[str, RosterRow] = {}
    assignment: dict[str, tuple[str, int]] = {}
    for line, row in enumerate(rows, start=2):
        if None in row or not all(row.values()):
            raise ValueError(f"Malformed reference roster row {line}")
        slide_id = row["slide_id"].strip()
        split = row["split"].strip()
        record = row["record_num"].strip()
        try:
            fold = int(row["fold"])
        except ValueError as exc:
            raise ValueError(
                f"Reference roster row {line} needs an integer fold"
            ) from exc
        if (
            not slide_id
            or slide_id in slides
            or not record
            or split not in SPLITS
            or (fold <= 0 if split == "train" else fold != 0)
        ):
            raise ValueError(f"Invalid or duplicate reference roster row {line}")
        if assignment.setdefault(record, (split, fold)) != (split, fold):
            raise ValueError(f"A reference record spans splits or folds at row {line}")
        slides[slide_id] = {
            "slide_id": slide_id,
            "split": split,
            "record_num": record,
            "fold": fold,
        }
    if {slide["split"] for slide in slides.values()} != set(SPLITS):
        raise ValueError("Reference roster must contain training and validation slides")
    return slides
