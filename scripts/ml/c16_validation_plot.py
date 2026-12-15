"""Plot the frozen C16 scores on the exact E652 validation cohort."""

import argparse
import base64
import hashlib
import json
from pathlib import Path
from textwrap import wrap

import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt
import numpy as np
from matplotlib.ticker import FuncFormatter
from threadpoolctl import threadpool_limits

from scripts.ml.e595_ridge_core import arm_metrics
from scripts.ml.panther_core import load_dev_cohort
from scripts.ml.run_e642_e636_test_inference import mark
from scripts.ml.run_e652_c16_validation_abstention import score_validation


def decimal(value, digits=3):
    return f"{value:.{digits}f}".replace(".", ",").replace("-", "−")


def prepare_figure(target, scores, output):
    if target.shape != (304,) or scores.shape != target.shape:
        raise ValueError("Expected the complete 304-slide validation cohort")
    if not np.isfinite(target).all() or not np.isfinite(scores).all():
        raise ValueError("Both validation vectors must be finite")
    gt_sd, pred_sd = float(target.std()), float(scores.std())
    if min(gt_sd, pred_sd) <= 0:
        raise ValueError("Both validation vectors must have positive variance")
    pearson = float(np.corrcoef(target, scores)[0, 1])
    slope = pearson * pred_sd / gt_sd
    intercept = float(scores.mean() - slope * target.mean())
    calibration_slope = pearson * gt_sd / pred_sd
    endpoint = max(1.0, float(np.ceil(max(np.abs(target).max(), np.abs(scores).max()) + 0.02)))
    fit_x = np.array([target.min(), target.max()])

    fig, ax = plt.subplots(figsize=(6.1, 6.15), facecolor="white")
    fig.subplots_adjust(left=0.15, right=0.91, top=0.78, bottom=0.16)
    ink, muted = "#172b39", "#405569"
    fig.text(0.10, 0.95, "PANTHER C16 + FCOS", fontsize=18, fontweight="bold", color=ink)
    fig.text(0.10, 0.91, "MammaPrint · validačná sada · 304 snímok", fontsize=11, color=muted)
    fig.text(0.10, 0.866, f"SD merania {decimal(gt_sd)}  ·  SD predikcie {decimal(pred_sd)}",
             fontsize=10, color=muted)
    fig.text(0.10, 0.832, f"Pearsonovo r {decimal(pearson)}  ·  Kalibračný sklon {decimal(calibration_slope)}",
             fontsize=10, color=muted)
    ax.set_axisbelow(True)
    ax.grid(color="#e6edf2", linewidth=0.65)
    ax.scatter(target, scores, s=14, color="#17768b", alpha=0.48, linewidths=0,
               label="Validačná snímka", zorder=2)
    ax.plot(fit_x, intercept + slope * fit_x, color="#103f59", linewidth=1.6,
            label="Trend predikcií", zorder=3)
    ax.plot([-endpoint, endpoint], [-endpoint, endpoint], color="#788692", linewidth=1.2,
            linestyle=(0, (4, 4)), label="Predikcia = GT", zorder=1)
    ax.set(xlim=(-endpoint, endpoint), ylim=(-endpoint, endpoint), aspect="equal",
           xlabel="Nameraný index (GT)", ylabel="Predikovaný index")
    for axis in (ax.xaxis, ax.yaxis):
        axis.set_major_formatter(FuncFormatter(lambda value, _: decimal(value, 1)))
    ax.tick_params(labelsize=8, length=0, pad=5, labelcolor=ink)
    for spine in ax.spines.values():
        spine.set_color("#cbd9e1")
    fig.legend(loc="lower center", bbox_to_anchor=(0.53, 0.036), ncols=3, frameon=False,
               labelcolor=muted, fontsize=9)
    fig.savefig(output, dpi=190)
    plt.close(fig)
    return {"gt_sd": gt_sd, "prediction_sd": pred_sd, "pearson": pearson,
            "calibration_slope": calibration_slope}


def run(config, scratch, output):
    mark(scratch, "validation-inputs")
    cohort = load_dev_cohort(config)
    target = cohort.target[cohort.val_idx]
    mark(scratch, "frozen-validation-scoring")
    scores, beta = score_validation(config, cohort, scratch)
    mark(scratch, "validation-parity")
    expected = config["witness"]
    tolerances = config["replay_tolerances"]
    if not np.allclose(beta, expected["validation_beta"], atol=tolerances["beta"], rtol=0):
        raise ValueError("Frozen fusion coefficients differ from E636")
    metrics = arm_metrics(target, scores)
    for key, value in metrics.items():
        tolerance = tolerances["index_mae" if key == "index_mae" else "other_metrics"]
        delta = abs(value - config["e652_validation_metrics"][key])
        if not np.isfinite(delta) or delta > tolerance:
            raise ValueError(f"Validation metric {key} differs from E652")
    mark(scratch, "validation-plot")
    return prepare_figure(target, scores, output) | {
        "slides": len(scores), "auroc": metrics["auroc"], "mae": metrics["index_mae"],
        "frozen_model_sha256": config["frozen_model"]["sha256"],
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, required=True)
    parser.add_argument("--scratch", type=Path, required=True)
    args = parser.parse_args()
    args.scratch.mkdir(parents=True, exist_ok=True)
    output = args.scratch / "panther-c16-validation-vs-gt.png"
    with threadpool_limits(limits=4):
        report = run(json.loads(args.config.read_bytes()), args.scratch, output)
    body = output.read_bytes()
    report["png_sha256"] = hashlib.sha256(body).hexdigest()
    print("C16_VALIDATION_METRICS " + json.dumps(report, allow_nan=False))
    for line in wrap(base64.b64encode(body).decode("ascii"), 4096):
        print("C16_VALIDATION_PNG " + line)


if __name__ == "__main__":
    main()
