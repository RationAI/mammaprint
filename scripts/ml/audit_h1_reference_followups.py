"""Audit sealed training OOF scores for E504 through E506."""

from __future__ import annotations

import argparse
import csv
import hashlib
import json
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np
from sklearn.metrics import roc_auc_score

from scripts.ml.assemble_e492_train_inputs import (
    FORMAT_ROOTS,
    LOCK_SHA,
    array_digest,
    detector,
)
from scripts.ml.backfill_e287_a2_reporting_intervals import sending_groups
from scripts.ml.fit_e498_l1_cm5_feature_fusion import load_training
from scripts.ml.fit_magnification_mask_screen import auc_draws, stratified_record_draws
from scripts.ml.magnification_mask_policies import load_reference_roster
from scripts.ml.run_e492_nested_optimus_mitosis import (
    ARMS,
    INCUMBENT,
    OPTIMUS,
    THRESHOLDS,
    risk_coverage,
)


ROOT = Path(__file__).resolve().parents[2]
LOOP = ROOT / "outputs/mask-error-driven-loop-20261205"
E492_FIT = LOOP / "e492-optimus-mitosis/results"
DETECTOR_SUMMARY = ROOT / "outputs/2026-12-06-mitosis-fcos/full-summary.parquet"
E498_MANIFEST = "6599d983d183e22131e868f625e8726864baef1752f4a53f2918756abd6f16f9"
E492_MANIFEST = "69d01ad0e2eaee5adce89f0586f08262a7e0ac3a2c1a954ecbddf671b80a4db8"
E503_MANIFEST = "f27eb3d3029102f6e285fce35a54e4cf4e40e3c14fd7b563935c0ce67d91aa8e"
E141_CROSSWALK = "1a15064e81242d81d979ba2c5cb08ad41e1d3f1e42ab9bdff75886c596b1f912"
E143_FREEZE = "8991b2c372b27a66f120c2518ce11346bd56e6cf5a5643f0f34cd534003adcef"
SEED = 20261206
DRAWS = 2000
DENSITY = OPTIMUS + "_mitosis"
RAW_H1 = "h_optimus_1"
MODEL_LABELS = {
    RAW_H1: "H-optimus-1 reference",
    OPTIMUS: "H-optimus-1 stacker",
    DENSITY: "H-optimus-1 stacker + density",
    INCUMBENT: "Raw L2 incumbent",
}


def sha(path):
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def verified_document(path, expected):
    if sha(path) != expected:
        raise ValueError(f"Unexpected source digest for {path.name}")
    return json.loads(path.read_bytes())


def csv_rows(path):
    with path.open(newline="", encoding="utf-8-sig") as stream:
        return list(csv.DictReader(stream))


def verified_predictions(
    manifest_path, manifest_sha, predictions_path, ids, folds, arms
):
    proof = verified_document(manifest_path, manifest_sha)
    if (
        proof["train_rows"] != 1428
        or proof["scope"] != "train_oof"
        or proof["test_inputs"]
        or proof.get("archive_inputs")
        or proof.get("archived_validation_used")
        or sha(predictions_path) != proof["artifacts"]["predictions.private.npz"]
    ):
        raise ValueError("Training-only fixed prediction scope or digest changed")
    with np.load(predictions_path, allow_pickle=False) as archive:
        if (
            set(archive.files) != {"ids", "folds", *arms}
            or not np.array_equal(archive["ids"], ids)
            or not np.array_equal(archive["folds"], folds)
        ):
            raise ValueError(
                "Prediction row layout differs from the original training cohort"
            )
        scores = {arm: archive[arm] for arm in arms}
    if any(v.shape != (1428,) or not np.isfinite(v).all() for v in scores.values()):
        raise ValueError("Expected finite grouped OOF scores for every original row")
    return scores


def metadata(config, ids, families):
    lock = verified_document(LOOP / "e492-training-source-lock.json", LOCK_SHA)
    roster = load_reference_roster(config)
    format_by_id = {}
    with Path(config["data_mapping"]["path"]).open(
        newline="", encoding="utf-8-sig"
    ) as stream:
        for row in csv.DictReader(stream):
            if row["split"] != "train":
                continue
            path = Path(row["path"])
            if path.stem not in roster or roster[path.stem]["split"] != "train":
                continue
            ext = path.suffix.casefold()
            if path.parent != FORMAT_ROOTS.get(ext) or path.stem in format_by_id:
                raise ValueError("An original training format is ambiguous")
            format_by_id[path.stem] = ext[1:]
    formats = np.asarray([format_by_id[slide] for slide in ids], dtype="<U4")
    years = np.asarray([int(name.partition("/")[0]) for name in families], dtype="<i8")
    if (
        array_digest(formats) != lock["format_array_sha256"]
        or array_digest(years) != lock["accession_year_array_sha256"]
    ):
        raise ValueError("Format or accession year differs from the E492 input receipt")
    return formats, years, lock


def reference_parity(directory):
    receipt = verified_document(directory / "manifest.json", E503_MANIFEST)
    delta = receipt["train_oof_rowwise_parity_vs_e498_max_abs"]
    if (
        receipt["test_rows_opened"] != 0
        or receipt["deployment_fit_slides"] != 1428
        or receipt["e498_parity_manifest_sha256"] != E498_MANIFEST
        or not 0 <= delta <= 1e-10
    ):
        raise ValueError("E503 differs from the E90 matched parity result")
    return delta


def ci(values):
    vals = np.asarray(values, dtype=float)
    finite = vals[np.isfinite(vals)]
    if len(finite) < 0.95 * len(vals):
        return None
    return np.quantile(finite, [0.025, 0.975]).tolist()


def safe_ratio(num, den):
    num, den = np.asarray(num, dtype=float), np.asarray(den, dtype=float)
    return np.divide(
        num, den, out=np.full(np.broadcast(num, den).shape, np.nan), where=den != 0
    )


def bootstrap_weights(draws, row_count):
    return np.asarray(
        [np.bincount(draw, minlength=row_count) for draw in draws], dtype=np.float64
    )


def select_metrics(y, score, threshold):
    accept = np.abs(score) >= threshold
    error = (score >= 0) != (y >= 0)
    high = y < 0
    strong_high = y <= -0.30
    strong_low = y >= 0.30
    return (
        {
            "threshold": float(threshold),
            "slides": len(y),
            "answered": int(accept.sum()),
            "coverage": float(accept.mean()),
            "agreement_answered": float((~error)[accept].mean())
            if accept.any()
            else None,
            "wrong_answered": int((accept & error).sum()),
            "high_risk_answered": int((accept & high).sum()),
            "low_risk_answered": int((accept & ~high).sum()),
            "strong_high_risk_answered": int((accept & strong_high).sum()),
            "strong_high_risk_wrong_answered": int(
                (accept & strong_high & error).sum()
            ),
            "strong_low_risk_answered": int((accept & strong_low).sum()),
            "strong_low_risk_wrong_answered": int((accept & strong_low & error).sum()),
        },
        accept,
        error,
    )


def density_review(y, predictions, draws, weights):
    base, density = predictions[OPTIMUS], predictions[DENSITY]
    published = next(
        row
        for row in csv_rows(E492_FIT / "contrasts.csv")
        if row["candidate"] == DENSITY and row["baseline"] == OPTIMUS
    )
    change_auc = roc_auc_score(y >= 0, density) - roc_auc_score(y >= 0, base)
    delta_auc = auc_draws(y >= 0, density, draws) - auc_draws(y >= 0, base, draws)
    if not np.allclose(
        [change_auc, *ci(delta_auc)],
        [
            float(published[k])
            for k in ("delta_auroc", "delta_auroc_ci_low", "delta_auroc_ci_high")
        ],
        rtol=0,
        atol=1e-12,
    ):
        raise ValueError("The density AUROC contrast differs from E492")
    replays = risk_coverage(y, {x: predictions[x] for x in (OPTIMUS, DENSITY)})
    stored = {
        (r["arm"], float(r["threshold"])): r
        for r in csv_rows(E492_FIT / "risk-coverage.csv")
    }
    for row in replays:
        previous = stored[row["arm"], row["threshold"]]
        for field in ("answered", "wrong_answered", "strong_wrong_answered"):
            if row[field] != int(previous[field]):
                raise ValueError("The fixed risk-coverage counts differ from E492")
    directions = {}
    for name, eligible in (
        ("strong_high_risk", y <= -0.30),
        ("strong_low_risk", y >= 0.30),
    ):
        base_error = (base >= 0) != (y >= 0)
        density_error = (density >= 0) != (y >= 0)
        contrast = (density_error.astype(int) - base_error.astype(int)) * eligible
        directions[name] = {
            "slides": int(eligible.sum()),
            "without_density_misses": int((base_error & eligible).sum()),
            "with_density_misses": int((density_error & eligible).sum()),
            "corrected": int((eligible & base_error & ~density_error).sum()),
            "introduced": int((eligible & ~base_error & density_error).sum()),
            "delta_miss_rate": float(contrast.sum() / eligible.sum()),
            "delta_miss_rate_ci": ci(
                safe_ratio(weights @ contrast, weights @ eligible)
            ),
        }
    thresholds = []
    for t in THRESHOLDS:
        a, _, ae = select_metrics(y, base, t)
        b, _, be = select_metrics(y, density, t)
        strong_high = y <= -0.30
        am = (np.abs(base) >= t) & ae & strong_high
        bm = (np.abs(density) >= t) & be & strong_high
        extra = weights @ (bm.astype(int) - am.astype(int))
        thresholds.append(
            {
                "without_density": a,
                "with_density": b,
                "paired_delta_high_risk_missed_and_answered_per_strong_high_risk_slide_ci": ci(
                    safe_ratio(extra, weights @ strong_high)
                ),
            }
        )
    return {
        "delta_auroc": float(change_auc),
        "delta_auroc_ci": ci(delta_auc),
        "directions_at_zero_cutoff": directions,
        "same_numeric_cutoffs": thresholds,
        "reproduced_published_e492": True,
        "precision_review": "Detector precision requires a blinded human read.",
    }


def coverage_row(y, score, threshold, weights):
    row, accept, error = select_metrics(y, score, threshold)
    row["agreement_answered_ci"] = ci(
        safe_ratio(weights @ (accept & ~error), weights @ accept)
    )
    row["coverage_ci"] = ci((weights @ accept) / weights.sum(1))
    return row


def least_selective_threshold(y, score, aim):
    error = (score >= 0) != (y >= 0)
    order = np.argsort(-np.abs(score), kind="stable")
    margin = np.abs(score[order])
    endpoints = np.r_[np.flatnonzero(np.diff(margin) != 0), len(order) - 1]
    eligible = endpoints[np.cumsum(~error[order])[endpoints] / (endpoints + 1) >= aim]
    return float(margin[eligible[-1]]) if len(eligible) else None


def selective_review(y, predictions, weights):
    fixed, matched, candidate = {}, {}, {}
    for name in MODEL_LABELS:
        score = predictions[name]
        fixed[name] = [coverage_row(y, score, t, weights) for t in THRESHOLDS]
        margins = np.sort(np.abs(score))[::-1]
        rows = []
        for share in np.linspace(0.30, 1.00, 71):
            index = max(0, min(len(y) - 1, round(share * len(y)) - 1))
            row = coverage_row(
                y, score, margins[index] if share < 1.0 else 0.0, weights
            )
            rows.append({"requested_coverage": round(float(share), 2), **row})
        matched[name] = rows
        candidate[name] = []
        for aim in (0.85, 0.90, 0.95):
            threshold = least_selective_threshold(y, score, aim)
            candidate[name].append(
                {
                    "target_agreement": aim,
                    "descriptive_training_fit": coverage_row(
                        y, score, threshold, weights
                    )
                    if threshold is not None
                    else None,
                }
            )
    paired = []
    for share in (0.50, 0.80, 1.00):
        selected = {}
        agrees = {}
        for arm in (RAW_H1, INCUMBENT):
            row = next(r for r in matched[arm] if r["requested_coverage"] == share)
            selected[arm] = row
            _, accept, error = select_metrics(y, predictions[arm], row["threshold"])
            agrees[arm] = safe_ratio(weights @ (accept & ~error), weights @ accept)
        paired.append(
            {
                "requested_coverage": share,
                "h1": selected[RAW_H1],
                "l2_incumbent": selected[INCUMBENT],
                "paired_delta_agreement_ci": ci(agrees[RAW_H1] - agrees[INCUMBENT]),
            }
        )
    return {
        "scope": "Fixed original training OOF, no archive or test",
        "fixed_thresholds_e491": fixed,
        "matched_coverage_curves": matched,
        "candidate_thresholds_for_future_independent_assessment": candidate,
        "paired_h1_vs_l2_at_prespecified_coverage_points": paired,
        "selection_note": "Same-data target-agreement threshold estimates are descriptive. No threshold was selected on held assessment data.",
    }


def stratum(y, score, families, mask, *, infer):
    y, score, families = y[mask], score[mask], families[mask]
    high = y < 0
    pred_high = score < 0
    strong_high = y <= -0.30
    residual = score - y
    if not len(y):
        return {"slides": 0, "families": 0}
    result = {
        "slides": len(y),
        "families": len(set(families)),
        "recorded_high_risk": int(high.sum()),
        "predicted_high_risk": int(pred_high.sum()),
        "strong_high_risk_slides": int(strong_high.sum()),
        "strong_high_risk_misses": int((strong_high & ~pred_high).sum()),
        "mean_predicted_index": float(score.mean()),
        "mean_recorded_index": float(y.mean()),
        "mean_prediction_minus_recorded_index": float(residual.mean()),
        "mae": float(np.abs(residual).mean()),
        "auroc": float(roc_auc_score(high, -score)) if len(set(high)) == 2 else None,
    }
    if not infer:
        return result
    draws = stratified_record_draws(high, families, DRAWS, SEED)
    weights = bootstrap_weights(draws, len(y))
    result["mean_residual_ci"] = ci((weights @ residual) / weights.sum(1))
    result["predicted_minus_recorded_high_risk_share"] = float(
        pred_high.mean() - high.mean()
    )
    result["high_risk_residual"] = float(residual[high].mean()) if high.any() else None
    result["nonnegative_residual"] = (
        float(residual[~high].mean()) if (~high).any() else None
    )
    if len(set(families[high])) >= 5 and len(set(families[~high])) >= 5:
        result["auroc_ci"] = ci(auc_draws(high, -score, draws))
    return result


def robustness_review(y, scores, families, formats, years, sites, eligible_sites):
    raw = scores[RAW_H1]
    shift = {}
    sets = {"format": formats, "accession_year": years, "sending_institution": sites}
    for kind, values in sets.items():
        groups = (
            eligible_sites if kind == "sending_institution" else sorted(set(values))
        )
        views = {}
        for group in groups:
            mask = values == group
            views[str(group)] = {
                "h1": stratum(y, raw, families, mask, infer=True),
                "l2_incumbent": stratum(
                    y, scores[INCUMBENT], families, mask, infer=False
                ),
            }
        shift[kind] = views
    formats_ci = bootstrap_weights(
        stratified_record_draws(y >= 0, families, DRAWS, SEED), len(y)
    )
    tiff = formats == "tiff"
    residual = raw - y
    diff = safe_ratio(formats_ci @ (residual * tiff), formats_ci @ tiff)
    diff -= safe_ratio(formats_ci @ (residual * ~tiff), formats_ci @ ~tiff)
    return {
        "scope": "Fixed original grouped training OOF, descriptive subgroups",
        "groups": shift,
        "format_tiff_minus_mrxs_mean_residual": float(
            residual[tiff].mean() - residual[~tiff].mean()
        ),
        "format_tiff_minus_mrxs_mean_residual_ci": ci(diff),
        "linked_sending_institution_rows": int((sites != "").sum()),
        "unlinked_sending_institution_rows": int((sites == "").sum()),
        "anonymous_sending_institution_count": len(set(sites) - {""}),
        "preeligible_institution_count": len(eligible_sites),
        "preeligible_institution_rows": int(np.isin(sites, eligible_sites).sum()),
        "interpretation_scope": "Sending institution is the original pathology sender, not the assay-processing laboratory. Models were held out by family, not by format, year, or sender. Subgroup intervals are descriptive without multiple-comparison adjustment.",
    }


def make_plot(result, output):
    from matplotlib.figure import Figure
    from matplotlib.ticker import PercentFormatter

    fig = Figure(figsize=(9.4, 4.5), layout="constrained")
    left, right = fig.subplots(1, 2)
    colors = ("#006ba4", "#999999", "#ca5433", "#5c4895")
    for arm, color in zip(MODEL_LABELS, colors, strict=True):
        rows = result["matched_coverage_curves"][arm]
        cover = [row["coverage"] for row in rows]
        agreement = [row["agreement_answered"] for row in rows]
        high_errors = [row["strong_high_risk_wrong_answered"] for row in rows]
        left.plot(cover, agreement, color=color, label=MODEL_LABELS[arm], linewidth=1.8)
        right.plot(cover, high_errors, color=color, linewidth=1.8)
    left.set_ylabel("Sign agreement on answered slides")
    left.yaxis.set_major_formatter(PercentFormatter(1))
    left.legend(loc="lower left", frameon=False, fontsize=8)
    right.set_ylabel("Strong high-risk misses kept among 246 slides")
    for axis in (left, right):
        axis.set_xlabel("Share of training slides answered")
        axis.xaxis.set_major_formatter(PercentFormatter(1))
        axis.grid(alpha=0.2)
    fig.suptitle("Selective prediction on 1,428 original grouped training OOF slides")
    fig.savefig(output, dpi=190)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for name in (
        "config",
        "e492-predictions",
        "e498-local-fit",
        "e503-local-fit",
        "e141-crosswalk",
        "e143-protected-linkage-freeze",
        "output",
    ):
        parser.add_argument(f"--{name}", type=Path, required=True)
    parse = parser.parse_args()
    if parse.output.exists() or not parse.output.parent.is_dir():
        parser.error("Use a new output directory under an existing parent")
    config = json.loads(parse.config.read_bytes())
    ids, families, folds, y, features = load_training(config)
    del features
    e498_arms = (
        RAW_H1,
        "virchow2",
        "nested_feature_mixture",
        "fixed_equal_feature_mixture",
    )
    sources = (E492_FIT / "manifest.json", parse.e498_local_fit / "manifest.json")
    predictions = verified_predictions(
        sources[0], E492_MANIFEST, parse.e492_predictions, ids, folds, ARMS
    )
    predictions[RAW_H1] = verified_predictions(
        sources[1],
        E498_MANIFEST,
        parse.e498_local_fit / "predictions.private.npz",
        ids,
        folds,
        e498_arms,
    )[RAW_H1]
    score_delta = reference_parity(parse.e503_local_fit)
    h1_auroc = roc_auc_score(y >= 0, predictions[RAW_H1])
    if abs(h1_auroc - 0.8579548472775564) > 1e-12:
        raise ValueError("Published E90 H1 OOF parity failed")
    if (
        sha(parse.e141_crosswalk) != E141_CROSSWALK
        or sha(parse.e143_protected_linkage_freeze) != E143_FREEZE
    ):
        raise ValueError("The private E141/E143 linkage input changed")
    formats, years, lock = metadata(config, ids, families)
    domains, _, supported = sending_groups(parse, ids, families, folds)
    draws = stratified_record_draws(y >= 0, families, DRAWS, SEED)
    weights = bootstrap_weights(draws, len(y))
    local_density = detector(ids, lock, DETECTOR_SUMMARY)
    density_result = density_review(y, predictions, draws, weights)
    density_result["local_detector_summary"] = {
        "sha256": lock["detector_full_summary_sha256"],
        "typed_training_density_witness_sha256": lock[
            "detector_training_numeric_witness_sha256"
        ],
        "training_slides_verified": len(local_density),
        "slides_with_positive_density": int((local_density > 0).sum()),
    }
    outputs = {
        "e504-density-directional.json": density_result,
        "e505-selective-prediction.json": selective_review(y, predictions, weights),
        "e506-format-year-sender.json": robustness_review(
            y, predictions, families, formats, years, domains, supported
        ),
    }
    with TemporaryDirectory(prefix=".h1-audit-", dir=parse.output.parent) as temp:
        stage = Path(temp) / "results"
        stage.mkdir()
        for name, report in outputs.items():
            report.update(
                train_slides=len(y),
                normalized_families=len(set(families)),
                bootstrap_draws=DRAWS,
                seed=SEED,
                e492_manifest_sha256=E492_MANIFEST,
                e498_local_manifest_sha256=E498_MANIFEST,
                e503_manifest_sha256=E503_MANIFEST,
                e503_e498_max_abs_oof_parity=score_delta,
            )
            (stage / name).write_text(
                json.dumps(report, indent=2, allow_nan=False) + "\n"
            )
        make_plot(
            outputs["e505-selective-prediction.json"],
            stage / "e505-selective-prediction.png",
        )
        stage.rename(parse.output)
    print(f"Verified E504 through E506 on {len(y)} grouped training OOF rows")


if __name__ == "__main__":
    main()
