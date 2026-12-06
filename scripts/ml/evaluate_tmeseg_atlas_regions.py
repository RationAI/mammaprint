"""Compare the two frozen TMEseg adapters on registered Visium HD breast regions."""

from __future__ import annotations

import argparse
import csv
import json
from pathlib import Path
from tempfile import TemporaryDirectory
from time import perf_counter

import numpy as np
import tensorflow as tf
from PIL import Image

from scripts.ml.run_tmeseg_breast_cpu import (
    configure,
    digest,
    load_model,
    require_hash,
)
from scripts.ml.run_tmeseg_breast_cpu import predict as predict_standard
from scripts.ml.run_tmeseg_breast_scale_check import align_logits


FIELDS = ("P26_HD", "P27_HD", "P29_HD", "P32_HD")
VARIANTS = ("050", "044")
GROUPS = ("blood_vessel", "invasive", "stroma_fibrous")
OFFSETS = ((0, 0), (2, 0), (-2, 0), (0, 2), (0, -2), (4, 0), (-4, 0), (0, 4), (0, -4))
PROTOCOL = "1f3a830c3cd48329eac91432d887ebf207991c815169e83e5b05b6ca9b66adb2"


def read_raster(field, variant):
    path = Path(field[f"rgb_{variant}_path"])
    require_hash(path, field[f"rgb_{variant}_sha256"])
    with Image.open(path) as image:
        if image.mode != "RGB" or image.size != (512, 512):
            raise ValueError("Expected a complete registered 512² RGB adapter raster")
        return np.asarray(image)


def posterior(model, rgb, variant):
    if variant == "050":
        return predict_standard(model, rgb)
    x = np.moveaxis(rgb.astype(np.float32) / 255.0, -1, 0)[None, ...]
    logits = model(pixel_values=tf.convert_to_tensor(x), training=False).logits
    if logits.shape != (1, 9, 128, 128):
        raise ValueError("Wrong pinned SegFormer output shape")
    tf.debugging.assert_all_finite(logits, "Nonfinite SegFormer logits")
    full = tf.image.resize(
        tf.transpose(logits, [0, 2, 3, 1]), (512, 512), method="bilinear"
    )[0].numpy()
    shared = align_logits(full)
    result = tf.nn.softmax(shared, axis=-1).numpy().transpose(2, 0, 1)
    if result.shape != (9, 448, 448) or not np.isfinite(result).all():
        raise ValueError("Invalid projected probabilities")
    np.testing.assert_allclose(result.sum(axis=0), 1.0, atol=1e-6)
    return result


def read_bins(field):
    path = Path(field["bins_path"])
    require_hash(path, field["bins_sha256"])
    with path.open(newline="") as stream:
        rows = list(csv.DictReader(stream))
    centers = np.array([(float(r["x_um"]), float(r["y_um"])) for r in rows])
    barcodes = [r["barcode"] for r in rows]
    labels = np.array([r["annotation"] for r in rows])
    if len(set(barcodes)) != len(rows) or not np.isfinite(centers).all():
        raise ValueError("Expected unique barcodes and finite bin centers")
    inside = ((centers >= 6) & (centers < 218)).all(axis=1)
    centers, labels = centers[inside], labels[inside]
    if min(np.count_nonzero(labels == label) for label in GROUPS) < 8:
        raise ValueError("A frozen field lacks minimum primary group support")
    return centers, labels


def disk_scores(scores, centers, shift):
    radius_px = 4
    center_px = (centers + shift) / 0.5
    base = np.floor(center_px).astype(int)
    delta_y, delta_x = np.mgrid[-radius_px : radius_px + 1, -radius_px : radius_px + 1]
    cols = base[:, [0]] + delta_x.ravel()
    rows = base[:, [1]] + delta_y.ravel()
    if min(cols.min(), rows.min()) < 0 or max(cols.max(), rows.max()) >= 448:
        raise ValueError("A shifted disk extends outside the common grid")
    dist2 = (cols + 0.5 - center_px[:, [0]]) ** 2 + (
        rows + 0.5 - center_px[:, [1]]
    ) ** 2
    included = dist2 <= radius_px**2
    return (scores[:, rows, cols] * included).sum(axis=2, dtype=np.float64).T / (
        included.sum(axis=1)[:, None]
    )


def evaluate(case, variant, probabilities, centers, labels):
    group_rows, contrasts = [], []
    for dx, dy in OFFSETS:
        disks = disk_scores(probabilities, centers, (dx, dy))
        attributes = {"case": case, "adapter": variant, "dx_um": dx, "dy_um": dy}
        groups = {}
        for label in sorted(set(labels)):
            by_group = disks[labels == label]
            vessel = by_group[:, 7]
            groups[label] = vessel
            group_rows.append(
                {
                    **attributes,
                    "annotation": label,
                    "bins": len(vessel),
                    "vessel_mean": float(vessel.mean()),
                    "blood_mean": float(by_group[:, 8].mean()),
                    "vessel_at_least_half": float((vessel >= 0.5).mean()),
                    "vessel_argmax": float((by_group.argmax(axis=1) == 7).mean()),
                }
            )
        vessel = groups["blood_vessel"]
        result = dict(attributes)
        for label in GROUPS[1:]:
            control = groups[label]
            result[f"contrast_vs_{label}"] = float(vessel.mean() - control.mean())
            if dx == dy == 0:
                pairs = vessel[:, None] - control
                result[f"auroc_vs_{label}"] = float(
                    ((pairs > 0) + 0.5 * (pairs == 0)).mean()
                )
            else:
                result[f"auroc_vs_{label}"] = None
        contrasts.append(result)
    return group_rows, contrasts


def decision(group_rows, contrasts, cases):
    result = {}
    columns = ("contrast_vs_invasive", "contrast_vs_stroma_fibrous")
    for variant in VARIANTS:
        donors = {}
        for case in cases:
            donors_rows = [
                r for r in contrasts if r["case"] == case and r["adapter"] == variant
            ]
            zero = next(r for r in donors_rows if r["dx_um"] == r["dy_um"] == 0)
            minima = {key: min(r[key] for r in donors_rows) for key in columns}
            nominal = {
                r["annotation"]: r["vessel_at_least_half"]
                for r in group_rows
                if r["case"] == case
                and r["adapter"] == variant
                and r["dx_um"] == r["dy_um"] == 0
            }
            donors[case] = {
                **minima,
                "pass": min(minima.values()) > 0
                and min(zero[key] for key in columns) >= 0.05
                and nominal["blood_vessel"] >= 0.25
                and nominal["invasive"] <= 0.05,
            }
        n_passed = sum(d["pass"] for d in donors.values())
        result[variant] = {
            "donors": donors,
            "passed_donors": n_passed,
            "advance": n_passed >= 3 if cases == FIELDS else None,
        }
    return result


def write_csv(path, rows):
    with path.open("w", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def write_json(path, value):
    path.write_text(json.dumps(value, sort_keys=True, indent=2, allow_nan=False) + "\n")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("fields", "protocol", "checkpoint", "output"):
        parser.add_argument("--" + name, type=Path, required=True)
    parser.add_argument("--fields-sha256", required=True)
    parser.add_argument("--allow-p26-attrition", action="store_true")
    args = parser.parse_args()
    if args.output.exists():
        raise FileExistsError(args.output)
    started = perf_counter()
    require_hash(args.fields, args.fields_sha256)
    require_hash(args.protocol, PROTOCOL)
    fields = json.loads(args.fields.read_bytes())["fields"]
    cases = tuple(f["case"] for f in fields)
    if cases != FIELDS and not (args.allow_p26_attrition and cases == FIELDS[1:]):
        raise ValueError(
            "Expected the fixed roster or the disclosed P26 acquisition loss"
        )
    configure(4)
    model, load_info = load_model(args.checkpoint)
    scores, groups, contrasts = [], [], []
    for field in fields:
        centers, labels = read_bins(field)
        variants = []
        for variant in VARIANTS:
            mask = posterior(model, read_raster(field, variant), variant)
            variants.append(mask)
            group, pairs = evaluate(field["case"], variant, mask, centers, labels)
            groups.extend(group)
            contrasts.extend(pairs)
        scores.append(variants)
    with TemporaryDirectory(prefix=".e79-", dir=args.output.parent) as temp:
        stage = Path(temp) / "result"
        stage.mkdir(mode=0o700)
        arrays = stage / "registered-posteriors.npz"
        np.savez_compressed(
            arrays, cases=cases, adapters=VARIANTS, probabilities=scores
        )
        write_csv(stage / "groups.csv", groups)
        write_csv(stage / "contrasts.csv", contrasts)
        write_json(stage / "decision.json", decision(groups, contrasts, cases))
        write_json(
            stage / "manifest.json",
            {
                "field_manifest_sha256": args.fields_sha256,
                "protocol_sha256": PROTOCOL,
                "script_sha256": digest(Path(__file__)),
                "artifacts": {p.name: digest(p) for p in sorted(stage.iterdir())},
                "label_map": model.config.id2label,
                "planned_cases": FIELDS,
                "observed_cases": cases,
                "acquisition_attrition": [case for case in FIELDS if case not in cases],
                "checkpoint_load": load_info,
                "checkpoint_sha256": digest(args.checkpoint / "tf_model.h5"),
                "tensorflow_version": tf.__version__,
                "elapsed_seconds": perf_counter() - started,
                "threads": 4,
            },
        )
        stage.rename(args.output)


if __name__ == "__main__":
    main()
