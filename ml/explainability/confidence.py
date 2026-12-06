"""Selective-prediction labels, a precomputed training reference, and a parity gate.

Confidence is the distance of the raw regression output from the class threshold,
``|prediction - class_threshold|``. Tiers and thresholds are fixed in configuration
(frozen before the explained cohort is scored); nothing here is fitted.
"""

from __future__ import annotations

import hashlib
import math
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import torch
from omegaconf import DictConfig, OmegaConf


CONFIDENCE_COLUMNS = ("prediction_abs_margin", "confidence_tier", "prediction_confident")
UNCONFIDENT = "Unconfident"


def confidence_settings(config: DictConfig) -> dict[str, Any] | None:
    """Validated ``explain.confidence`` block, or ``None`` when disabled."""
    block = OmegaConf.select(config, "explain.confidence", default=None)
    if block is None or not bool(block.get("enabled", False)):
        return None
    settings = OmegaConf.to_container(block, resolve=True)
    threshold = float(settings["class_threshold"])
    primary = float(settings["primary"])
    tiers = []
    for tier in settings["tiers"]:
        value = float(tier["threshold"])
        label = str(tier["label"]).strip()
        if not label or not math.isfinite(value) or value <= 0:
            raise ValueError("Confidence tiers need a label and a positive threshold.")
        tiers.append({"label": label, "threshold": value})
    tiers.sort(key=lambda tier: -tier["threshold"])
    if len({tier["threshold"] for tier in tiers}) != len(tiers):
        raise ValueError("Confidence tier thresholds must be unique.")
    if primary not in [tier["threshold"] for tier in tiers]:
        raise ValueError("explain.confidence.primary must equal one tier threshold.")
    return {"class_threshold": threshold, "primary": primary, "tiers": tiers}


def confidence_tier(prediction: float, settings: dict[str, Any]) -> tuple[float, str, bool]:
    """Return ``(|margin|, tier label, confident)`` for one raw prediction."""
    margin = abs(float(prediction) - settings["class_threshold"])
    label = UNCONFIDENT
    for tier in settings["tiers"]:
        if margin >= tier["threshold"]:
            label = tier["label"]
            break
    return margin, label, margin >= settings["primary"]


def add_confidence_columns(
    frame: pd.DataFrame, settings: dict[str, Any] | None, *, column: str
) -> pd.DataFrame:
    if settings is None:
        return frame
    frame = frame.copy()
    values = [
        confidence_tier(value, settings) if pd.notna(value) else (None, None, None)
        for value in frame[column]
    ]
    for index, name in enumerate(CONFIDENCE_COLUMNS):
        frame[name] = [value[index] for value in values]
    return frame


def load_precomputed_baseline(
    path: str | Path, expected_sha256: str | None, feature_dim: int
) -> tuple[torch.Tensor, int, str]:
    """Load a training tile-mean vector (``mean``) and its ``tile_count`` from .npz."""
    path = Path(path)
    with path.open("rb") as stream:
        digest = hashlib.file_digest(stream, "sha256").hexdigest()
    if not expected_sha256 or digest != expected_sha256:
        raise ValueError(f"Precomputed baseline checksum mismatch for {path}.")
    with np.load(path, allow_pickle=False) as data:
        mean = np.asarray(data["mean"], dtype=np.float64)
        count = int(data["tile_count"])
    if mean.shape != (feature_dim,) or not np.isfinite(mean).all() or count <= 0:
        raise ValueError("Precomputed baseline must be a finite (D,) mean with tiles.")
    return torch.from_numpy(mean.astype(np.float32)), count, digest


def check_parity(
    slide_keys: pd.DataFrame,
    reference_path: str | Path,
    tolerance: float,
    *,
    restricted: bool,
    settings: dict[str, Any] | None,
) -> dict[str, Any]:
    """Compare explained predictions with an independent reference; raise on mismatch."""
    reference = pd.read_csv(reference_path, dtype={"slide_id": str})
    if not {"slide_id", "predicted_index"} <= set(reference.columns):
        raise ValueError("Parity reference needs slide_id and predicted_index columns.")
    ours = slide_keys.loc[
        slide_keys["status"] == "ok", ["slide_id", "prediction_mammaprint_index"]
    ]
    joined = ours.merge(reference, on="slide_id", how="inner")
    missing = sorted(set(reference["slide_id"]) - set(ours["slide_id"]))
    difference = (joined["prediction_mammaprint_index"] - joined["predicted_index"]).abs()
    result: dict[str, Any] = {
        "reference_rows": len(reference),
        "compared": len(joined),
        "missing_from_explanations": len(missing) if not restricted else None,
        "max_abs_difference": float(difference.max()) if len(joined) else None,
        "tolerance": float(tolerance),
    }
    if settings is not None and len(joined):
        cuts = [settings["class_threshold"]] + [
            settings["class_threshold"] + sign * tier["threshold"]
            for tier in settings["tiers"]
            for sign in (-1, 1)
        ]
        near = [
            min(abs(value - cut) for cut in cuts) <= tolerance
            for value in joined["predicted_index"]
        ]
        result["slides_within_tolerance_of_a_cut"] = int(sum(near))
    if not len(joined) or (not restricted and missing):
        raise ValueError(f"Parity reference does not cover the explained cohort: {result}")
    if result["max_abs_difference"] > tolerance:
        raise ValueError(f"Prediction parity failed: {result}")
    return result
