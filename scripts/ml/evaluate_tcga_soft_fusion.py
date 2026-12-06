"""Cross-fit one monotone regional mask score on sealed TCGA reference pixels."""

from __future__ import annotations

import argparse
import math
from collections import defaultdict
from pathlib import Path
from tempfile import TemporaryDirectory
from time import perf_counter
from types import SimpleNamespace

import numpy as np
from scipy.optimize import minimize
from scipy.special import expit, logit
from sklearn.metrics import roc_auc_score

from preprocessing.slide_statistics import file_digest, write_json
from scripts.ml.compare_tcga_mask_models import (
    load_comparison,
    load_manifest,
    specificity_at_count,
    write_rows,
)


METHODS = ("skrede", "beetle_total", "nonnegative_fusion")
TARGET = 0.95
PENALTY = 0.01


def load_cases(root: Path, manifest_relative: str, pin: str, paths):
    manifest_path = root / manifest_relative
    manifest = load_manifest(manifest_path, pin)
    if manifest["primary_context_um"] != 1344:
        raise ValueError("The source comparison has the wrong context")
    fields, labels, skrede, beetle = load_comparison(
        SimpleNamespace(
            e60_fields=paths[0],
            e60_fields_sha256=manifest["e60_fields_sha256"],
            skrede=paths[1],
            skrede_sha256=manifest["skrede_manifest_sha256"],
            beetle=paths[2],
            beetle_sha256=manifest["beetle_manifest_sha256"],
        )
    )
    counts = {
        name: int((labels == code).sum())
        for name, code in (("malignant", 2), ("nonmalignant", 1), ("unreviewed", 0))
    }
    if counts != manifest["inputs"]:
        raise ValueError("Reviewed support does not match the sealed comparison")
    cases = defaultdict(list)
    for i, field in enumerate(fields):
        reviewed = labels[i] > 0
        scores = np.column_stack(
            (skrede[i, 1, 2][reviewed], (beetle[i, 1, 2] + beetle[i, 1, 3])[reviewed])
        )
        cases[field["case_alias"]].append((field["alias"], labels[i][reviewed], scores))
    return dict(cases)


def flatten(fields):
    return np.concatenate([f[1] for f in fields]), np.concatenate(
        [f[2] for f in fields]
    )


def logit_scores(scores):
    return logit(np.clip(scores.astype(np.float64), 1e-6, 1 - 1e-6))


def fit(cases):
    labels, scores, weights = [], [], []
    for fields in cases:
        y, p = flatten(fields)
        n = np.bincount(y, minlength=3)
        if min(n[1:]) == 0:
            raise ValueError("Both reviewed classes are required for each patient")
        labels.append(y)
        scores.append(p)
        weights.append(1.0 / (2 * len(cases) * n[y]))
    labels, scores, weights = (np.concatenate(x) for x in (labels, scores, weights))
    transformed = logit_scores(scores)
    center = np.average(transformed, axis=0, weights=weights)
    scale = np.sqrt(np.average((transformed - center) ** 2, axis=0, weights=weights))
    if min(scale) <= 0:
        raise ValueError("A fitted score has no variation")
    x = (transformed - center) / scale
    positive = labels == 2

    def objective(beta):
        slope = beta[1:]
        eta = beta[0] + x @ slope
        value = np.dot(weights, np.logaddexp(0.0, eta) - positive * eta)
        residual = weights * (expit(eta) - positive)
        grad = np.r_[residual.sum(), x.T @ residual + PENALTY * slope]
        return value + PENALTY * np.dot(slope, slope) / 2, grad

    result = minimize(
        objective,
        np.zeros(3),
        method="L-BFGS-B",
        jac=True,
        bounds=((None, None), (0, None), (0, None)),
        options={"ftol": 1e-13, "gtol": 1e-7, "maxiter": 200},
    )
    if not result.success:
        raise ValueError(f"Calibration failed: {result.message}")
    coeff = result.x
    raw = scores[positive]
    eta = coeff[0] + x[positive] @ coeff[1:]
    cutoff = [balanced_cutoff(s, weights[positive]) for s in (*raw.T, eta)]
    return center, scale, coeff, cutoff


def balanced_cutoff(values, weights):
    order = np.argsort(values)[::-1]
    cumulative = np.cumsum(weights[order], dtype=np.float64)
    return float(values[order[np.searchsorted(cumulative, TARGET * cumulative[-1])]])


def performance(y, score, cutoff):
    positive = y == 2
    negative = y == 1
    call = score >= cutoff
    tp = int((call & positive).sum())
    fp = int((call & negative).sum())
    return {
        "positive": int(positive.sum()),
        "negative": int(negative.sum()),
        "tp": tp,
        "fp": fp,
        "fn": int(positive.sum()) - tp,
    }


def held_metrics(experiment, case, fields, model):
    center, scale, coeff, cutoff = model
    y, scores = flatten(fields)
    eta = coeff[0] + ((logit_scores(scores) - center) / scale) @ coeff[1:]
    rows, field_rows = [], []
    for method, score, threshold in zip(METHODS, (*scores.T, eta), cutoff, strict=True):
        confusion = performance(y, score, threshold)
        oracle = specificity_at_count(
            y, score, math.ceil(TARGET * confusion["positive"])
        )
        rows.append(
            {
                "split": experiment,
                "case": case,
                "method": method,
                "cutoff": threshold,
                **confusion,
                "sensitivity": confusion["tp"] / confusion["positive"],
                "specificity": 1 - confusion["fp"] / confusion["negative"],
                "auroc": float(roc_auc_score(y == 2, score)),
                "ranking_specificity_at_95": oracle["specificity"],
                "ranking_achieved_sensitivity": oracle["sensitivity"],
            }
        )
        offset = 0
        for field, labels, _ in fields:
            field_rows.append(
                {
                    "split": experiment,
                    "case": case,
                    "method": method,
                    "field": field,
                    **performance(
                        labels, score[offset : offset + len(labels)], threshold
                    ),
                }
            )
            offset += len(labels)
    return rows, field_rows


def summary(rows):
    macro = []
    for split in dict.fromkeys(row["split"] for row in rows):
        selected = defaultdict(list)
        for row in rows:
            if row["split"] == split:
                selected[row["method"]].append(row)
        for name, values in selected.items():
            macro.append(
                {
                    "split": split,
                    "method": name,
                    "cases": len(values),
                    **{
                        k: float(np.mean([r[k] for r in values]))
                        for k in (
                            "sensitivity",
                            "specificity",
                            "auroc",
                            "ranking_specificity_at_95",
                        )
                    },
                }
            )
    loo = {row["case"]: {} for row in rows if row["split"] == "leave_patient_out"}
    for row in rows:
        if row["split"] == "leave_patient_out":
            loo[row["case"]][row["method"]] = row
    pairs = [(r[METHODS[1]], r[METHODS[2]]) for r in loo.values()]
    gain = float(np.mean([f["specificity"] - b["specificity"] for b, f in pairs]))
    sensitivity = float(np.mean([f["sensitivity"] for _, f in pairs]))
    worst = min(f["sensitivity"] - b["sensitivity"] for b, f in pairs)
    return macro, {
        "specificity_gain": gain,
        "candidate_sensitivity": sensitivity,
        "worst_patient_sensitivity_delta": worst,
        "advance": gain > 0 and sensitivity >= TARGET and worst >= -0.05,
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--lock", required=True, type=Path)
    parser.add_argument("--sha256", required=True)
    parser.add_argument("--output", required=True, type=Path)
    args = parser.parse_args()
    started = perf_counter()
    lock = load_manifest(args.lock, args.sha256)
    root = Path(lock["repo"])
    if file_digest(root / lock["protocol"]) != lock["protocol_sha256"]:
        raise ValueError("The frozen protocol has changed")
    cohorts = {
        name: load_cases(
            root,
            data["comparison"],
            data["comparison_sha256"],
            tuple(Path(data[k]) for k in ("fields", "skrede", "beetle")),
        )
        for name, data in lock["cohorts"].items()
    }
    first, second = cohorts["E61"], cohorts["E62"]
    if (len(first), len(second)) != (4, 6) or first.keys() & second.keys():
        raise ValueError("Expected the two frozen cohort sizes and disjoint aliases")
    cases = first | second
    fits = [("leave_patient_out", [x for x in cases if x != c], [c]) for c in cases]
    fits.extend(
        [
            ("E61_to_E62", list(first), list(second)),
            ("E62_to_E61", list(second), list(first)),
        ]
    )
    results, fields, model_log = [], [], []
    for split, training, held in fits:
        if set(training) & set(held):
            raise ValueError("A held patient is included in calibration")
        model = fit([cases[c] for c in training])
        model_log.append(
            {
                "split": split,
                "fitted": training,
                "held": held,
                "center": model[0].tolist(),
                "scale": model[1].tolist(),
                "coefficients": model[2].tolist(),
                "cutoffs": model[3],
            }
        )
        for case in held:
            rows, by_field = held_metrics(split, case, cases[case], model)
            results.extend(rows)
            fields.extend(by_field)
    macro, decision = summary(results)
    with TemporaryDirectory(prefix=".e71-", dir=args.output.parent) as temp:
        stage = Path(temp) / "result"
        stage.mkdir(mode=0o700)
        write_rows(stage / "patients.csv", results)
        write_rows(stage / "fields.csv", fields)
        write_rows(stage / "macro.csv", macro)
        write_json(stage / "fits.json", model_log)
        write_json(stage / "decision.json", decision)
        write_json(
            stage / "manifest.json",
            {
                "lock_sha256": args.sha256,
                "script_sha256": file_digest(Path(__file__)),
                "elapsed_seconds": perf_counter() - started,
                "artifacts": {p.name: file_digest(p) for p in stage.iterdir()},
            },
        )
        stage.rename(args.output)


if __name__ == "__main__":
    main()
