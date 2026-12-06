"""Bound frozen CM5 scores over independent selections of near-cutoff tiles."""

from __future__ import annotations

import argparse
import json
import os
from dataclasses import dataclass
from pathlib import Path
from time import perf_counter

import numpy as np
from threadpoolctl import threadpool_limits

from preprocessing.slide_statistics import file_digest
from scripts.ml.compartment_summary_inference import RAW, score_features
from scripts.ml.evaluate_cm5_cutoff_sensitivity import (
    ARCHIVED,
    E26,
    E26_MANIFEST,
    E26_PREDICTIONS,
    E30,
    E49,
    LOWER,
    NOMINAL,
    UPPER,
    Pool,
    Reference,
    load_pool,
    load_reference,
)
from scripts.ml.fit_magnification_mask_screen import write_rows
from scripts.ml.pool_cm5_cutoff_sensitivity import POLICIES, STRIDE, THRESHOLDS, WIDTH
from scripts.ml.run_independent_compartment_comparison import (
    HEAD_DIGESTS,
    load_head,
    score_l4,
)
from scripts.ml.run_l1_mask_pool_ridge import check_file
from scripts.ml.run_l2_cm5_mutils_surrogate import publish


E57 = Path("/private/tmp/e57-cm5-cutoff.s1SN6UaD/real-pooled")
E57_MANIFEST = "2f00c69c9f6edc9114fafcaa54ca35f2e2cfdcac3796ff7e31a149652a601b8a"
FIELDS = {
    "slide_ids",
    "core_counts",
    "core_means",
    "band_offsets",
    "band_embeddings",
    "band_xy",
    "band_scores",
}
U32 = float(np.finfo(np.float32).eps) / 2
SUBNORMAL_HALF32 = float(np.finfo(np.float32).smallest_subnormal) / 2
U64 = np.finfo(np.float64).eps / 2


@dataclass(frozen=True)
class Band:
    counts: np.ndarray
    means: np.ndarray
    offsets: np.ndarray
    embeddings: np.ndarray
    xy: np.ndarray
    scores: np.ndarray

    def span(self, row: int) -> slice:
        return slice(int(self.offsets[row]), int(self.offsets[row + 1]))


@dataclass(frozen=True)
class Extrema:
    analytic: np.ndarray
    witness_means: np.ndarray
    band_indices: tuple[np.ndarray, np.ndarray]
    rounding_allowance: float


def _checked(path: Path, sha: str) -> Path:
    return check_file({"path": str(path), "sha256": sha})


def _read_manifest(folder: Path, digest: str) -> dict:
    return json.loads(_checked(folder / "manifest.json", digest).read_bytes())


def _verify_manifests(new: dict, prior: dict, ref: Reference) -> None:
    for data in (new, prior):
        if (
            data["roster_sha256"] != ref.roster_sha256
            or tuple(data["thresholds"]) != THRESHOLDS
            or set(data["level_reports"]) != {"2", "4"}
        ):
            raise ValueError(
                "Pool manifest differs from the frozen E57 roster or cutoffs"
            )
    if (
        new["e57_pool_manifest_sha256"] != E57_MANIFEST
        or tuple(prior["policies"]) != POLICIES
    ):
        raise ValueError(
            "Band manifest does not reference the independently frozen E57 pool"
        )


def load_band(folder: Path, level: int, report: dict, slides: tuple[str, ...]) -> Band:
    name = f"l{level}.npz"
    if report["artifact"] != name:
        raise ValueError(f"Unexpected L{level} band filename")
    with np.load(_checked(folder / name, report["sha256"]), allow_pickle=False) as data:
        if len(data.files) != len(FIELDS) or set(data.files) != FIELDS:
            raise ValueError(f"Unexpected L{level} band fields")
        if tuple(data["slide_ids"].tolist()) != slides:
            raise ValueError(f"L{level} band does not share the frozen roster order")
        band = Band(
            data["core_counts"],
            data["core_means"],
            data["band_offsets"],
            data["band_embeddings"],
            data["band_xy"],
            data["band_scores"],
        )
    n = len(slides)
    if (
        band.scores.ndim != 1
        or band.scores.dtype != np.float64
        or band.counts.shape != (n,)
        or band.counts.dtype.kind not in "iu"
        or (band.counts <= 0).any()
        or band.means.shape != (n, WIDTH)
        or band.means.dtype != np.float64
        or band.offsets.shape != (n + 1,)
        or band.offsets.dtype.kind not in "iu"
        or band.offsets[0] != 0
        or band.offsets[-1] != len(band.scores)
        or (band.offsets[1:] < band.offsets[:-1]).any()
        or band.embeddings.shape != (len(band.scores), WIDTH)
        or band.embeddings.dtype != np.float32
        or band.xy.shape != (len(band.scores), 2)
        or band.xy.dtype.kind not in "iu"
        or (band.xy < 0).any()
    ):
        raise ValueError(f"Invalid L{level} core or band array dimensions and types")
    if (
        not np.isfinite(band.means).all()
        or not np.isfinite(band.embeddings).all()
        or (np.abs(band.means) > np.finfo(np.float32).max).any()
        or not np.isfinite(band.scores).all()
        or not ((band.scores > THRESHOLDS[0]) & (band.scores <= THRESHOLDS[2])).all()
    ):
        raise ValueError(f"Invalid L{level} means, embeddings, or boundary scores")
    return band


def _repool(core: np.ndarray, count: int, selected: np.ndarray) -> np.ndarray:
    return (count * core + selected.sum(axis=0, dtype=np.float64)) / (
        count + len(selected)
    )


def verify_band(band: Band, e57: Pool, level: int) -> dict:
    if not np.array_equal(band.counts, e57.counts[:, UPPER]):
        raise ValueError(f"L{level} core counts differ from the E57 upper policy")
    worst = {"lower": 0.0, "nominal": 0.0, "upper": 0.0}
    for row, count in enumerate(band.counts):
        span = band.span(row)
        xy = band.xy[span].astype(np.int64)
        optional = band.embeddings[span]
        nominal = band.scores[span] > THRESHOLDS[1]
        if len(xy) and (
            ((xy - xy[0]) % STRIDE).any() or len(np.unique(xy, axis=0)) != len(xy)
        ):
            raise ValueError(f"L{level} band has an off-grid or duplicate tile")
        expected = e57.counts[row]
        if (
            count + len(optional) != expected[LOWER]
            or count + nominal.sum() != expected[NOMINAL]
        ):
            raise ValueError(
                f"L{level} band does not reconstruct E57 lower and nominal membership"
            )
        core = band.means[row]
        rebuilt = (
            ("lower", LOWER, _repool(core, int(count), optional)),
            ("nominal", NOMINAL, _repool(core, int(count), optional[nominal])),
            ("upper", UPPER, core),
        )
        for name, policy, mean in rebuilt:
            stored = e57.means[row, policy].astype(np.float64)
            # The prior mean is float32. Allow float64 regrouping near a float32 midpoint.
            rounding = (
                U32 * np.abs(mean)
                + SUBNORMAL_HALF32
                + 1e-12 * np.maximum(1, np.abs(mean))
            )
            if (np.abs(stored - mean) > rounding).any():
                raise ValueError(
                    f"L{level} reconstructed {name} means do not match E57"
                )
            delta = float(
                np.max(np.abs(mean.astype(np.float32).astype(float) - stored))
            )
            worst[name] = max(worst[name], delta)
    nominal_tiles = int(np.count_nonzero(band.scores > THRESHOLDS[1]))
    return {
        "slides": len(band.counts),
        "core_tiles": int(band.counts.sum()),
        "optional_tiles": len(band.scores),
        "nominal_optional_tiles": nominal_tiles,
        "optional_tiles_above_lower_only": len(band.scores) - nominal_tiles,
        "slides_with_optional_tiles": int(np.count_nonzero(np.diff(band.offsets))),
        "rebuilt_float32_mean_max_abs_difference": worst,
    }


def affine_extrema(
    core: np.ndarray, count: int, optional: np.ndarray, weight: np.ndarray
) -> Extrema:
    """For each size k, the k smallest or largest tile projections are optimal."""
    projection = optional.astype(np.float64) @ weight
    numerator = count * float(core @ weight)
    sizes = count + np.arange(len(optional) + 1, dtype=np.float64)
    limits, witnesses, chosen = [], [], []
    for sign in (1, -1):
        ordered = np.argsort(sign * projection, kind="stable")
        average = (numerator + np.r_[0.0, np.cumsum(projection[ordered])]) / sizes
        k = int(np.argmin(sign * average))
        indices = np.sort(ordered[:k])
        limits.append(average[k])
        chosen.append(indices)
        witnesses.append(_repool(core, count, optional[indices]).astype(np.float32))
    # Every feasible mean is a convex combination of the core mean and band vectors.
    largest = np.abs(core)
    if len(optional):
        largest = np.maximum(largest, np.max(np.abs(optional), axis=0))
    magnitudes = np.abs(weight)
    rounding = float(magnitudes @ (U32 * largest + SUBNORMAL_HALF32))
    # Bound accumulated double arithmetic separately, using the magnitude before
    # cancellations in the tile projections and prefix sums.
    operation_budget = 4 * len(weight) + 2 * len(optional) + 16
    gamma = operation_budget * U64 / (1 - operation_budget * U64)
    rounding += gamma * max(1.0, float(magnitudes @ largest))
    return Extrema(
        np.array(limits), np.stack(witnesses), (chosen[0], chosen[1]), rounding
    )


def _aggregate(
    model: str,
    target: np.ndarray,
    nominal: np.ndarray,
    analytic: np.ndarray,
    witnesses: np.ndarray,
    allowance: np.ndarray,
    uniform: np.ndarray,
) -> tuple[dict, list[dict]]:
    lower, upper = analytic[:, 0] - allowance, analytic[:, 1] + allowance
    if ((uniform < lower[:, None]) | (uniform > upper[:, None])).any():
        raise ValueError(
            "An existing uniform E57 cutoff score falls outside the band bounds"
        )
    if ((witnesses < lower[:, None]) | (witnesses > upper[:, None])).any():
        raise ValueError("A float32 witness falls outside the analytic rounding bounds")
    nominal_sign = nominal >= 0
    wrong = nominal_sign != (target >= 0)
    strong = np.abs(target) >= 0.30
    witnessed = np.where(nominal_sign, witnesses[:, 0] < 0, witnesses[:, 1] >= 0)
    possible = np.where(nominal_sign, lower < 0, upper >= 0)
    if np.any(witnessed & ~possible):
        raise ValueError("A witnessed sign flip must lie inside the rounding bounds")
    analytic_flip = np.where(nominal_sign, analytic[:, 0] < 0, analytic[:, 1] >= 0)
    bound_only = possible & ~witnessed
    worst_shift = np.maximum(np.abs(lower - nominal), np.abs(upper - nominal))
    summary = {
        "model": model,
        "slides": len(target),
        "nominal_wrong_signs": int(wrong.sum()),
        "strong_slides": int(strong.sum()),
        "strong_nominal_wrong_signs": int((strong & wrong).sum()),
        "analytic_sign_flips": int(analytic_flip.sum()),
        "witnessed_sign_flips": int(witnessed.sum()),
        "possible_sign_flips": int(possible.sum()),
        "bound_only_indeterminate_signs": int(bound_only.sum()),
        "certified_invariant_signs": int((~possible).sum()),
        "witnessed_recovered": int((witnessed & wrong).sum()),
        "witnessed_introduced": int((witnessed & ~wrong).sum()),
        "possible_recovered": int((possible & wrong).sum()),
        "possible_introduced": int((possible & ~wrong).sum()),
        "strong_witnessed_recovered": int((strong & witnessed & wrong).sum()),
        "strong_witnessed_introduced": int((strong & witnessed & ~wrong).sum()),
        "strong_possible_recovered": int((strong & possible & wrong).sum()),
        "strong_possible_introduced": int((strong & possible & ~wrong).sum()),
        "upper_bound_absolute_shift_median": float(np.median(worst_shift)),
        "upper_bound_absolute_shift_p95": float(np.quantile(worst_shift, 0.95)),
        "upper_bound_absolute_shift_max": float(worst_shift.max()),
        "max_effective_allowance": float(allowance.max()),
    }
    cases = [
        {
            "model": model,
            "recorded_index": float(target[i]),
            "strong": int(strong[i]),
            "nominal_wrong": int(wrong[i]),
            "nominal_score": float(nominal[i]),
            "min_analytic": float(analytic[i, 0]),
            "max_analytic": float(analytic[i, 1]),
            "min_witness": float(witnesses[i, 0]),
            "max_witness": float(witnesses[i, 1]),
            "min_bound": float(lower[i]),
            "max_bound": float(upper[i]),
            "rounding_allowance": float(allowance[i]),
            "analytic_flip": int(analytic_flip[i]),
            "witnessed_flip": int(witnessed[i]),
            "bound_only_flip": int(bound_only[i]),
            "possible_flip": int(possible[i]),
        }
        for i in range(len(target))
    ]
    return summary, cases


def _components(band: Band, weight: np.ndarray) -> list[Extrema]:
    return [
        affine_extrema(band.means[i], int(count), band.embeddings[band.span(i)], weight)
        for i, count in enumerate(band.counts)
    ]


def _values(components: list[Extrema], attribute: str) -> np.ndarray:
    return np.array([getattr(item, attribute) for item in components])


def evaluate(
    ref: Reference, l2: Band, l4: Band, p2: Pool, p4: Pool, e30: dict, e49: dict
):
    weight, bias = e30["stage_one_weight"], float(e30["stage_one_intercept"])
    slopes = e49["l2_l4_weights"]
    fusion_weights = e49["base_weights"] * slopes[:, None]
    fusion_bias = float(e49["l2_l4_intercept"][0] + e49["base_intercepts"] @ slopes)
    raw_l2 = _components(l2, weight)
    fusion_l2 = _components(l2, fusion_weights[0])
    fusion_l4 = _components(l4, fusion_weights[1])

    def raw(means):
        return score_features(e30, means, {}, (RAW,))[RAW]

    def fused(mean2, mean4):
        return score_l4(e49, mean2, mean4)[:, 1]

    parity = float(np.max(np.abs(raw(p2.means[:, ARCHIVED]) - ref.raw_l2)))
    if parity > 1e-10:
        raise ValueError("E30 raw L2 does not reproduce the archived E26 prediction")
    cutoffs = (LOWER, NOMINAL, UPPER)
    raw_uniform = np.column_stack([raw(p2.means[:, j]) for j in cutoffs])
    fusion_uniform = np.column_stack(
        [fused(p2.means[:, j], p4.means[:, j]) for j in cutoffs]
    )
    raw_analytic = _values(raw_l2, "analytic") + bias
    fusion_analytic = (
        _values(fusion_l2, "analytic") + _values(fusion_l4, "analytic") + fusion_bias
    )
    raw_means = _values(raw_l2, "witness_means")
    fusion_means2 = _values(fusion_l2, "witness_means")
    fusion_means4 = _values(fusion_l4, "witness_means")
    raw_witness = np.column_stack([raw(raw_means[:, i]) for i in range(2)])
    fusion_witness = np.column_stack(
        [fused(fusion_means2[:, i], fusion_means4[:, i]) for i in range(2)]
    )
    raw_rounding = _values(raw_l2, "rounding_allowance") + 16 * U64 * abs(bias)
    fusion_bias_scale = float(
        abs(e49["l2_l4_intercept"][0]) + np.abs(e49["base_intercepts"]) @ np.abs(slopes)
    )
    fusion_rounding = (
        _values(fusion_l2, "rounding_allowance")
        + _values(fusion_l4, "rounding_allowance")
        + 16 * U64 * fusion_bias_scale
    )
    summary, cases = [], []
    for name, uniform, analytical, witness, rounding in (
        ("e30_raw_l2_cm5", raw_uniform, raw_analytic, raw_witness, raw_rounding),
        (
            "e49_l2_l4_fusion",
            fusion_uniform,
            fusion_analytic,
            fusion_witness,
            fusion_rounding,
        ),
    ):
        row, private = _aggregate(
            name, ref.target, uniform[:, 1], analytical, witness, rounding, uniform
        )
        summary.append(row)
        cases.extend(
            {"case_key": f"C{i + 1:03d}", "slide_id": slide, **data}
            for i, (slide, data) in enumerate(zip(ref.slides, private, strict=True))
        )
    tiles = {
        "e30_l2": (l2, raw_l2),
        "e49_l2": (l2, fusion_l2),
        "e49_l4": (l4, fusion_l4),
    }
    witness_indices = {}
    for key, (band, components) in tiles.items():
        for i, end in enumerate(("min", "max")):
            selections = [
                band.offsets[row] + match.band_indices[i]
                for row, match in enumerate(components)
            ]
            witness_indices[f"{key}_{end}_offsets"] = np.r_[
                0, np.cumsum([len(x) for x in selections])
            ]
            witness_indices[f"{key}_{end}_indices"] = np.concatenate(selections)
    return summary, cases, witness_indices, parity


def run(
    band_root: Path,
    band_digest: str,
    output: Path,
    e57_root: Path = E57,
    e26: Path = E26,
    e30: Path = E30,
    e49: Path = E49,
) -> None:
    start = perf_counter()
    if output.exists():
        raise FileExistsError(output)
    current, previous = (
        _read_manifest(band_root, band_digest),
        _read_manifest(e57_root, E57_MANIFEST),
    )
    ref = load_reference(e26)
    _verify_manifests(current, previous, ref)
    l2, l4 = (
        load_band(band_root, k, current["level_reports"][str(k)], ref.slides)
        for k in (2, 4)
    )
    p2, p4 = (
        load_pool(e57_root, k, previous["level_reports"][str(k)], ref.slides)
        for k in (2, 4)
    )
    levels = {str(k): verify_band(b, p, k) for k, b, p in ((2, l2, p2), (4, l4, p4))}
    heads = {
        name: load_head({"path": str(path), "sha256": HEAD_DIGESTS[name]}, name)
        for name, path in (("compartment", e30), ("l4_comparator", e49))
    }
    with threadpool_limits(limits=2, user_api="blas"):
        summary, cases, witnesses, parity = evaluate(
            ref, l2, l4, p2, p4, heads["compartment"], heads["l4_comparator"]
        )

    def write(stage):
        write_rows(stage / "bounds-summary.csv", summary)
        write_rows(stage / "case-bounds.private.csv", cases)
        np.savez_compressed(stage / "witness-tiles.private.npz", **witnesses)

    publish(
        output,
        {
            "scope": "affine-mask score bounds on previously used archived validation",
            "bound_scope": "independent optional tile inclusion on each level, conditioned on fixed core means",
            "witness_scope": "analytic rank-prefix selections with float32 means scored by the original heads",
            "rounding_bound": "float32 storage allowance plus float64 score arithmetic guard",
            "witness_tile_schema": "Row offsets follow C001 onward in case-bounds.private.csv; indices are zero-based in the input band arrays for their level",
            "band_manifest_sha256": band_digest,
            "e57_manifest_sha256": E57_MANIFEST,
            "band_config_sha256": current["config_sha256"],
            "band_level_sha256": {
                key: row["sha256"] for key, row in current["level_reports"].items()
            },
            "e57_level_sha256": {
                key: row["sha256"] for key, row in previous["level_reports"].items()
            },
            "roster_sha256": ref.roster_sha256,
            "e26_manifest_sha256": E26_MANIFEST,
            "e26_predictions_sha256": E26_PREDICTIONS,
            "heads_sha256": {name: HEAD_DIGESTS[name] for name in heads},
            "e30_archived_parity_max_abs_difference": parity,
            "validation_slides_with_training_family": ref.validation_slides_with_training_family,
            "slides": len(ref.slides),
            "strong_abs_index_cutoff": 0.30,
            "levels": levels,
            "fit_count": 0,
            "worker_sha256": file_digest(Path(__file__)),
            "elapsed_seconds": perf_counter() - start,
        },
        write,
    )
    print(
        json.dumps(
            {"slides": len(ref.slides), "models": len(summary), "levels": levels},
            sort_keys=True,
        )
    )


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--band", type=Path, required=True)
    parser.add_argument("--band-manifest-sha256", required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--e57-pooled", type=Path, default=E57)
    parser.add_argument("--e26", type=Path, default=E26)
    parser.add_argument("--e30", type=Path, default=E30)
    parser.add_argument("--e49", type=Path, default=E49)
    args = parser.parse_args()
    os.umask(0o077)
    run(
        args.band,
        args.band_manifest_sha256,
        args.output,
        args.e57_pooled,
        args.e26,
        args.e30,
        args.e49,
    )


if __name__ == "__main__":
    main()
