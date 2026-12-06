"""Compare pinned breast masks on registered sparse-carcinoma fields."""

from __future__ import annotations

import argparse
import csv
import json
import re
from hashlib import sha256
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np
import shapely
from sklearn.metrics import roc_auc_score, roc_curve

from preprocessing.slide_statistics import file_digest, write_json


THRESHOLD_SHA = "6c546eea96a3a3432cd22c87ed882e2612938b3297962c812b4e6f1a6610f194"
CONTEXT = 1344
FOOTPRINT = 256
SPACING = {"beetle_total_epithelium": 0.5, "beetle_invasive": 0.5, "skrede_tumour": 1.0}
PRIMARY = "beetle_total_epithelium"
REFERENCE = "skrede_tumour"
RECIPE = "e61-wide-context-exact-grid-v1"
ALIAS = re.compile(r"[A-Z][A-Z0-9_-]{1,23}")
POSITIVE_GROUPS = ("sparse_invasive", "sparse_carcinoma")
STRATA = (
    *POSITIVE_GROUPS,
    "zero",
    "dcis_only",
    "mixed",
    "reader_discordant",
    "higher_cellularity",
)


def lock(path, expected):
    raw = path.read_bytes()
    if sha256(raw).hexdigest() != expected:
        raise ValueError(f"Pinned input checksum mismatch: {path.name}")
    return json.loads(raw)


def vec(value, size):
    if (
        not isinstance(value, list)
        or len(value) != size
        or any(type(x) not in (int, float) for x in value)
    ):
        raise ValueError(
            f"Expected a vector of {size} numeric coordinates or measurements"
        )
    arr = np.array(value, dtype=np.float64)
    if not np.isfinite(arr).all():
        raise ValueError("Coordinates or measurements are nonfinite")
    return arr


def group(field):
    r1, r2 = vec(field["cellularity_percent"], 2)
    if min(r1, r2) < 0 or max(r1, r2) > 100:
        raise ValueError("Both rating units are percentages between zero and 100")
    histology = field["histology"]
    basis = field["histology_basis"]
    if (
        histology not in ("unknown", "invasive", "dcis_only", "mixed")
        or (
            histology != "unknown"
            and basis
            not in ("same_field_identity_points", "two_reader_blind_he_consensus")
        )
        or (histology == "unknown" and basis != "unverified")
    ):
        raise ValueError("Subtype requires verified same-field identity evidence")
    bins = tuple(
        "zero" if x == 0 else "sparse" if x <= 30 else "higher" for x in (r1, r2)
    )
    if len(set(bins)) != 1 or (bins[0] == "zero" and histology != "unknown"):
        return "reader_discordant"
    if histology in ("dcis_only", "mixed"):
        return histology
    if bins[0] == "sparse":
        return "sparse_invasive" if histology == "invasive" else "sparse_carcinoma"
    return "zero" if bins[0] == "zero" else "higher_cellularity"


def geometry(field):
    """Use actual shared annotation geometry in the registered native pixel frame."""
    mpp = vec(field["native_mpp_xy"], 2)
    size = vec(field["native_size_xy"], 2)
    center = vec(field["center_native_xy"], 2)
    if np.any(mpp <= 0) or np.any(size <= 0) or np.any(size != np.floor(size)):
        raise ValueError("Invalid native raster size or spacing")
    if field["registration"] != "both_readers_same_native_geometry":
        return center * mpp, "reader_geometry_unverified"
    support = shapely.geometry.shape(field["common_annotation_geometry_native"])
    if (
        support.geom_type not in ("Polygon", "MultiPolygon")
        or support.is_empty
        or not support.is_valid
    ):
        raise ValueError(
            "Expected the valid native polygonal geometry shared by both readers"
        )
    if not shapely.box(0, 0, *size).covers(support):
        raise ValueError("The registered annotation geometry extends beyond the source")
    extent = (np.array(support.bounds)[2:] - np.array(support.bounds)[:2]) * mpp
    if extent.min() < FOOTPRINT:
        return center * mpp, "annotation_support_smaller_than_256_um"
    half_native = FOOTPRINT / 2 / mpp
    square = shapely.box(*(center - half_native), *(center + half_native))
    if not support.covers(square):
        return center * mpp, "common_annotation_does_not_cover_256_um_square"
    center_um = center * mpp
    if np.any(center_um - CONTEXT / 2 < 0) or np.any(
        center_um + CONTEXT / 2 > size * mpp
    ):
        return center_um, "wide_context_outside_source"
    return center_um, None


def scores(root, entry, center, thresholds):
    if not np.allclose(vec(entry["center_um_xy"], 2), center, rtol=0, atol=1e-8):
        raise ValueError("Mask origins do not match the fixed physical center")
    rel = Path(entry["posterior_file"])
    if rel.name != str(rel) or rel.suffix != ".npz":
        raise ValueError("Expected a local posterior file name")
    path = root / rel
    if file_digest(path) != entry["posterior_sha256"]:
        raise ValueError("A posterior file checksum differs")
    with np.load(path, allow_pickle=False) as arrays:
        if set(arrays.files) != set(SPACING):
            raise ValueError("Unexpected channels in paired posterior files")
        result = {}
        for arm, spacing in SPACING.items():
            q = arrays[arm]
            side = int(FOOTPRINT / spacing)
            if (
                q.shape != (side, side)
                or q.dtype != np.float32
                or not np.isfinite(q).all()
                or q.min() < 0
                or q.max() > 1
            ):
                raise ValueError(
                    f"Invalid native model grid or probabilities for {arm}"
                )
            result[f"{arm}_mean"] = float(q.mean(dtype=np.float64))
            result[f"{arm}_retained"] = float(np.mean(q >= thresholds[arm]))
        if np.any(arrays["beetle_invasive"] > arrays["beetle_total_epithelium"] + 2e-7):
            raise ValueError("BEETLE total epithelium omits invasive probability")
    return result


def comparisons(fields):
    donors = sorted({row["donor"] for row in fields})
    paired, discrimination = [], []
    for donor in donors:
        subject = [row for row in fields if row["donor"] == donor]
        for stratum in STRATA:
            included = [row for row in subject if row["group"] == stratum]
            if not included:
                continue
            rates = {
                arm: float(np.mean([row[f"{arm}_retained"] for row in included]))
                for arm in SPACING
            }
            paired.append(
                {
                    "donor": donor,
                    "group": stratum,
                    "fields": len(included),
                    **rates,
                    "total_minus_skrede": rates[PRIMARY] - rates[REFERENCE],
                    "invasive_minus_skrede": rates["beetle_invasive"]
                    - rates[REFERENCE],
                }
            )
        for stratum in POSITIVE_GROUPS:
            included = [row for row in subject if row["group"] in (stratum, "zero")]
            truth = np.array([row["group"] == stratum for row in included])
            if len(set(truth)) != 2:
                continue
            auc, matched = {}, {}
            for arm in SPACING:
                values = [row[f"{arm}_mean"] for row in included]
                auc[arm] = roc_auc_score(truth, values)
                fpr, tpr, _ = roc_curve(truth, values)
                matched[f"{arm}_empirical_specificity_at_95pct_sensitivity"] = float(
                    1 - fpr[tpr >= 0.95].min()
                )
            discrimination.append(
                {
                    "donor": donor,
                    "positive_group": stratum,
                    "positive_fields": int(truth.sum()),
                    "zero_fields": int((~truth).sum()),
                    **auc,
                    **matched,
                    "total_minus_skrede": auc[PRIMARY] - auc[REFERENCE],
                }
            )
    return paired, discrimination


def write_rows(path, rows):
    if rows:
        with path.open("w", newline="") as stream:
            writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
            writer.writeheader()
            writer.writerows(rows)


def run(
    annotations, annotation_sha, predictions, prediction_sha, threshold_lock, output
):
    if output.exists() or not output.parent.is_dir():
        raise ValueError("Use a new private output under an existing directory")
    reference = lock(annotations, annotation_sha)
    pred = lock(predictions, prediction_sha)
    thresholds = lock(threshold_lock, THRESHOLD_SHA)["thresholds"]
    if (
        reference["schema_version"] != 1
        or reference["rating_unit"] != "percent"
        or pred["schema_version"] != 1
        or pred["geometry_lock_sha256"] != reference["geometry_lock_sha256"]
        or pred["context_um"] != CONTEXT
        or pred["footprint_um"] != FOOTPRINT
        or pred["context_recipe"] != RECIPE
        or pred["posterior_spacing_um"] != SPACING
    ):
        raise ValueError("Annotation or prior physical inference contract differs")
    mapped = {row["alias"]: row for row in pred["fields"]}
    if len(mapped) != len(pred["fields"]):
        raise ValueError("Duplicate posterior aliases")
    seen, seen_places, by_slide, excluded, results = set(), set(), {}, [], []
    for field in reference["fields"]:
        alias, donor = field["alias"], field["donor_alias"]
        slide = field["slide_alias"]
        if (
            not all(ALIAS.fullmatch(s) for s in (alias, donor, slide))
            or alias in seen
            or field["challenge_split"] != "test"
        ):
            raise ValueError(
                "Duplicate or malformed aliases, or donor outside the held-out split"
            )
        center, reason = geometry(field)
        stratum = group(field)
        native_meta = (donor, field["native_mpp_xy"], field["native_size_xy"])
        if by_slide.setdefault(slide, native_meta) != native_meta:
            raise ValueError(
                "A source slide maps to conflicting donor or native metadata"
            )
        placement = (slide, *center)
        if not reason and placement in seen_places:
            raise ValueError("Duplicate physical anchor within a source slide")
        if not reason:
            seen_places.add(placement)
        seen.add(alias)
        if reason or alias not in mapped:
            if reason and alias in mapped:
                raise ValueError(
                    "Posterior exists for an ineligible registered geometry"
                )
            excluded.append(
                {
                    "alias": alias,
                    "donor": donor,
                    "group": stratum,
                    "reason": reason or "paired_wide_context_posterior_unavailable",
                }
            )
            continue
        result = scores(predictions.parent, mapped[alias], center, thresholds)
        results.append(
            {
                "alias": alias,
                "donor": donor,
                "group": stratum,
                "histology": field["histology"],
                **result,
            }
        )
    if not seen or not set(mapped) <= seen:
        raise ValueError("Unexpected scoring roster")
    paired, discrimination = comparisons(results)
    summary = {}
    for arm in SPACING:
        summary[arm] = {
            "zero_consensus_unflagged_area": float(
                1 - np.mean([r[arm] for r in paired if r["group"] == "zero"])
            )
            if any(r["group"] == "zero" for r in paired)
            else None,
            **{
                f"{stratum}_equal_donor_mean_retained_area": float(
                    np.mean([r[arm] for r in paired if r["group"] == stratum])
                )
                if any(r["group"] == stratum for r in paired)
                else None
                for stratum in STRATA
            },
        }
    primary = {}
    for stratum in (*POSITIVE_GROUPS, "zero"):
        values = np.array(
            [r["total_minus_skrede"] for r in paired if r["group"] == stratum]
        )
        draws = (
            np.random.default_rng(20261205).choice(
                values, (2000, len(values)), replace=True
            )
            if len(values) >= 4
            else None
        )
        primary[stratum] = {
            "donors": len(values),
            "equal_donor_delta_retained_area": float(values.mean())
            if len(values)
            else None,
            "descriptive_donor_bootstrap_p025_p975": np.quantile(
                draws.mean(axis=1), [0.025, 0.975]
            ).tolist()
            if draws is not None
            else None,
        }
    with TemporaryDirectory(prefix=".e94-eval-", dir=output.parent) as temp:
        stage = Path(temp) / "result"
        stage.mkdir(mode=0o700)
        write_rows(stage / "fields.private.csv", results)
        write_rows(stage / "exclusions.private.csv", excluded)
        write_rows(stage / "by-donor.private.csv", paired)
        write_rows(stage / "field-discrimination-by-donor.private.csv", discrimination)
        write_json(
            stage / "report.json",
            {
                "annotation_sha256": annotation_sha,
                "posterior_sha256": prediction_sha,
                "threshold_sha256": THRESHOLD_SHA,
                "context_um": CONTEXT,
                "footprint_um": FOOTPRINT,
                "planned_fields": len(seen),
                "scored_fields": len(results),
                "status": "scored" if results else "no_eligible_paired_fields",
                "excluded_fields": len(excluded),
                "scored_group_counts": {
                    s: sum(r["group"] == s for r in results) for s in STRATA
                },
                "scored_donors": len({r["donor"] for r in results}),
                "summary": summary,
                "primary_total_epithelium_minus_skrede": primary,
                "artifacts": {p.name: file_digest(p) for p in sorted(stage.iterdir())},
            },
        )
        stage.rename(output)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for key in ("annotations", "predictions", "threshold-lock", "output"):
        parser.add_argument(f"--{key}", type=Path, required=True)
    parser.add_argument("--annotation-sha256", required=True)
    parser.add_argument("--prediction-sha256", required=True)
    args = parser.parse_args()
    run(
        args.annotations,
        args.annotation_sha256,
        args.predictions,
        args.prediction_sha256,
        args.threshold_lock,
        args.output,
    )
