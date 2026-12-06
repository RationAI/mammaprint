"""Score cached L2 CM5 slide means with the frozen ridge head and build confidence bucket reports.

CPU only. Reads the ridge-screening slide-statistics cache, the frozen E49 raw-L2 head
(ridge alpha=100 refit on 1,428 development-training slides) and the label mapping.
It refuses to score the test split unless the archived validation predictions are
reproduced. Outputs predictions, metrics and offline HTML bucket reports.

Usage: python -m scripts.ml.run_test_confidence_report --config job-config.json
"""

from __future__ import annotations

import argparse
import base64
import csv
import hashlib
import json
from pathlib import Path

import numpy as np
import pandas as pd
import pyarrow.parquet as pq

from scripts.ml.bucket_report.builder import build_report, load_config, subset_metrics


def sha256(path: Path) -> str:
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def checked(path: str | Path, digest: str) -> Path:
    path = Path(path)
    if sha256(path) != digest:
        raise ValueError(f"Checksum mismatch for {path}")
    return path


def load_means(path: Path) -> dict[str, np.ndarray]:
    table = pq.read_table(path, columns=["slide_id", "mean_raw", "tile_count"])
    ids = table.column("slide_id").to_pylist()
    means = table.column("mean_raw").to_pylist()
    counts = table.column("tile_count").to_pylist()
    out = {}
    for slide, vector, count in zip(ids, means, counts, strict=True):
        if count and vector is not None:
            out[slide] = np.asarray(vector, dtype=np.float64)
    return out


def load_mapping(path: Path) -> pd.DataFrame:
    frame = pd.read_csv(path, dtype=str)
    missing = {"record_num", "mammaprint_index", "path", "split"} - set(frame.columns)
    if missing:
        raise ValueError(f"Mapping lacks columns {sorted(missing)}")
    frame["slide_id"] = frame["path"].map(lambda value: Path(value).stem)
    if frame["slide_id"].duplicated().any():
        raise ValueError("Duplicate slide stems in mapping")
    frame["mammaprint_index"] = pd.to_numeric(frame["mammaprint_index"], errors="coerce")
    return frame


def score(means: dict[str, np.ndarray], ids: list[str], weights: np.ndarray, bias: float) -> np.ndarray:
    matrix = np.stack([means[slide] for slide in ids])
    if matrix.shape[1] != weights.shape[0] or not np.isfinite(matrix).all():
        raise ValueError("Unexpected slide-mean width or nonfinite values")
    return matrix @ weights + bias


def build_split_report(
    split: str,
    frame: pd.DataFrame,
    config_path: Path,
    output: Path,
    scratch: Path,
    viewer: dict[str, str],
) -> dict:
    staging = scratch / f"{split}-input"
    staging.mkdir(parents=True, exist_ok=True)
    slides = pd.DataFrame(
        {
            "slide_id": frame["slide_id"],
            "record_num": frame["record_num"],
            "mammaprint_index": frame["mammaprint_index"],
            "prediction_raw/mammaprint_index": frame["prediction"],
            "status": "ok",
            "viewer_url": [viewer.get(slide) for slide in frame["slide_id"]],
        }
    )
    slides.to_parquet(staging / "slides.parquet", index=False)
    manifest = {
        "explanation_run_id": None,
        "source_run_id": "E49 frozen raw L2 head (ridge alpha=100, L2 CM5 slide means)",
        "split": split,
        "cohort_metrics": {},
    }
    (staging / "manifest.json").write_text(json.dumps(manifest, indent=2))
    return build_report(staging, config_path, output, force=True)


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", required=True, type=Path)
    args = parser.parse_args()
    cfg = json.loads(args.config.read_text())
    output = Path(cfg["output_root"])
    scratch = Path(cfg["scratch"])
    output.mkdir(parents=True, exist_ok=True)
    scratch.mkdir(parents=True, exist_ok=True)

    params_path = scratch / "parameters.npz"
    params_path.write_bytes(base64.b64decode(Path(cfg["parameters_b64"]).read_text()))
    checked(params_path, cfg["parameters_sha256"])
    params = np.load(params_path)
    weights, bias = params["base_weights"][0].astype(np.float64), float(params["base_intercepts"][0])

    mapping = load_mapping(checked(cfg["mapping"]["path"], cfg["mapping"]["sha256"]))
    dev = load_means(checked(cfg["dev_stats"]["path"], cfg["dev_stats"]["sha256"]))
    test = load_means(checked(cfg["test_stats"]["path"], cfg["test_stats"]["sha256"]))

    # 1. Validation parity against the archived locked predictions.
    reference = pd.read_csv(cfg["validation_reference"], dtype={"slide_id": str})
    val = mapping[mapping["split"] == "val"].merge(reference, on="slide_id", how="inner")
    val = val[val["slide_id"].isin(dev)].copy()
    val["prediction"] = score(dev, val["slide_id"].tolist(), weights, bias)
    diff = np.abs(val["prediction"] - val["reference_prediction"])
    parity = {
        "validation_slides_matched": int(len(val)),
        "reference_rows": int(len(reference)),
        "max_abs_diff": float(diff.max()),
        "mean_abs_diff": float(diff.mean()),
        "same_sign": int((np.sign(val["prediction"]) == np.sign(val["reference_prediction"])).sum()),
        "tolerance": cfg["parity_tolerance"],
    }
    (output / "parity.json").write_text(json.dumps(parity, indent=2))
    if len(val) != len(reference) or parity["max_abs_diff"] > cfg["parity_tolerance"]:
        raise SystemExit(f"Validation parity failed: {parity}")

    # 2. Test predictions (labels joined only after scoring).
    test_rows = mapping[mapping["split"] == "test"].copy()
    missing = sorted(set(test_rows["slide_id"]) - set(test))
    test_rows = test_rows[test_rows["slide_id"].isin(test)].copy()
    test_rows["prediction"] = score(test, test_rows["slide_id"].tolist(), weights, bias)
    test_rows = test_rows[np.isfinite(test_rows["mammaprint_index"])]

    viewer = {}
    with Path(cfg["viewer_links"]).open() as stream:
        for row in csv.DictReader(stream):
            viewer[row["slide_id"]] = row["viewer_url"]

    config_path = Path(cfg["report_config"])
    report_config = load_config(config_path)
    results = {"parity": parity, "test_missing_stats": missing}
    for split, frame, links in (("test", test_rows, viewer), ("val", val, {})):
        result = build_split_report(
            split, frame, config_path, output / f"report-{split}", scratch, links
        )
        results[split] = {
            "report": result["report"],
            "included": result["included_slides"],
            "excluded": result["excluded_slides"],
            "without_links": result["slides_without_heatmap_link"],
            "confidence": result["confidence"],
        }
        margin = np.abs(frame["prediction"].to_numpy())
        tiers = []
        for value in margin:
            label = "Unconfident"
            for tier in report_config["confidence"]["tiers"]:
                if value >= tier["threshold"]:
                    label = tier["label"]
                    break
            tiers.append(label)
        export = pd.DataFrame(
            {
                "slide_id": frame["slide_id"],
                "record_num": frame["record_num"],
                "recorded_index": frame["mammaprint_index"],
                "predicted_index": frame["prediction"],
                "abs_predicted_index": margin,
                "confident": margin >= report_config["confidence"]["primary"],
                "confidence_tier": tiers,
            }
        )
        export.to_csv(output / f"predictions-{split}.private.csv", index=False)
    (output / "metrics.json").write_text(json.dumps(results, indent=2, default=float))
    summary = results["test"]["confidence"]
    print(json.dumps({"parity": parity, "test_missing_stats": len(missing),
                      "test_all": summary["all"], "test_confident": summary["confident"],
                      "test_unconfident": summary["unconfident"]}, indent=2, default=float))
    _ = subset_metrics  # imported for API stability checks
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
