"""Probe the frozen CD31-supervised H&E DL Angio mask on four STHELAR fields."""

from __future__ import annotations

import argparse
import hashlib
import importlib.util
import json
from pathlib import Path
from tempfile import TemporaryDirectory
from time import perf_counter

import numpy as np
import torch
from PIL import Image
from sklearn.metrics import roc_auc_score

from preprocessing.slide_statistics import file_digest, write_json
from scripts.ml.evaluate_sthelar_vascular_cells import (
    GROUPS,
    OFFSETS,
    disk_means,
    load_centroids,
)
from scripts.ml.evaluate_tcga_skrede_mask_reference import write_rows


CASE_IDS = ("breast_s0", "breast_s1", "breast_s3", "breast_s6")
LOCKS = {
    "author_module": "3f5d8c038a2e22d1740ee0e9c2f5588d936cd0f6467b2de45b489bd8f7051b05",
    "fields": "bc49f44fc158f406ccd5475a1e8bed4669cdd6993d0c3016da970afaf2f4f87b",
    "tmeseg_standard": "4835f735ab2daed623c6a3a61726657510f8d2434cc8dcd13dd3c0733bab8d28",
    "tmeseg_companion": "7369068524433accc05ef01161efcf8c8521be5ef78233a85173f02835b3e423",
    "protocol": "3fd26bc8b69b4c619dcf9303d241ad041280e0cad643822ad9c88181d2f1ea15",
}
WEIGHT_BYTES = 245418993
WEIGHT_SHA256 = "954da820fd9e3ff6edee10f1ad3e9dd530984d81c09938746de3942795b30aa1"
WEIGHT_MD5 = "62e9a0a88c32f864c6df6ddcdff61827"
CENTER = slice(16, 432)
RGB_BOX = (464, 464, 880, 880)


def check_digest(path, expected):
    if file_digest(path) != expected:
        raise ValueError(f"Checksum mismatch: {path.name}")


def load_model(author_module, weights, threads):
    if weights.stat().st_size != WEIGHT_BYTES:
        raise ValueError("Wrong size for pinned public checkpoint")
    with weights.open("rb") as stream:
        if hashlib.file_digest(stream, "md5").hexdigest() != WEIGHT_MD5:
            raise ValueError("Published MD5 does not match the checkpoint")
    check_digest(weights, WEIGHT_SHA256)
    torch.set_num_threads(threads)
    torch.set_num_interop_threads(1)
    spec = importlib.util.spec_from_file_location("locked_dl_angio", author_module)
    if spec is None or spec.loader is None:
        raise ValueError("Missing frozen model implementation")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    model = module.MixedModelSimple(module.ResNetUNet(2, pretrained=False)).cpu()
    state = torch.load(weights, map_location="cpu", weights_only=True)
    model.load_state_dict(state, strict=True)
    return model.eval()


@torch.inference_mode()
def predict(model, fields):
    output = []
    for field in fields:
        path = Path(field["rgb_path"])
        check_digest(path, field["rgb_sha256"])
        with Image.open(path) as image:
            if image.mode != "RGB" or image.size != (1344, 1344):
                raise ValueError("Expected registered 1344² RGB")
            rgb = np.asarray(image.crop(RGB_BOX), dtype=np.float32) / 255.0
        batch = torch.from_numpy(np.moveaxis(rgb, -1, 0).copy())[None, ...]
        logits, *_ = model(batch)
        if logits.shape != (1, 2, 416, 416) or not torch.isfinite(logits).all():
            raise ValueError("The published model returned invalid mask logits")
        output.append(logits.softmax(dim=1)[0].numpy())
    return np.stack(output)


def load_tmeseg(path):
    with np.load(path, allow_pickle=False) as data:
        if tuple(data["cases"]) != CASE_IDS:
            raise ValueError("TMEseg field roster changed")
        probabilities = data["probabilities"]
    if probabilities.shape != (4, 9, 448, 448):
        raise ValueError("Expected four E75/E76 multiclass predictions")
    return probabilities


def evaluate(fields, prediction_sets):
    groups, contrasts = [], []
    for idx, field in enumerate(fields):
        cells = Path(field["cells_path"])
        check_digest(cells, field["cells_sha256"])
        centers, names = load_centroids(cells)
        valid = ((centers >= 14) & (centers < 210)).all(axis=1)
        centers, names = centers[valid], names[valid]
        if set(names) != set(GROUPS):
            raise ValueError("A field lacks one of the published reference groups")
        for model, sets, channel in prediction_sets:
            for dx, dy in OFFSETS:
                means = disk_means(sets[idx], centers, (dx, dy))
                attributes = {
                    "case": field["case"],
                    "model": model,
                    "shift_x_um": dx,
                    "shift_y_um": dy,
                }
                summary = {}
                for group in GROUPS:
                    score = means[names == group]
                    result = score[:, channel]
                    summary[group] = result
                    groups.append(
                        {
                            **attributes,
                            "group": group,
                            "nuclei": len(result),
                            "vessel_mean": float(result.mean()),
                            "fraction_at_least_half": float((result >= 0.5).mean()),
                            "vessel_argmax_fraction": float(
                                (score.argmax(axis=1) == channel).mean()
                            ),
                        }
                    )
                vascular = summary["Blood_vessel"]
                row = dict(attributes)
                for control in ("Fibroblast", "Epithelial"):
                    values = summary[control]
                    row[f"vessel_minus_{control.lower()}"] = float(
                        vascular.mean() - values.mean()
                    )
                    pair = np.concatenate((vascular, values))
                    targets = np.arange(len(pair)) < len(vascular)
                    row[f"auroc_vs_{control.lower()}"] = (
                        float(roc_auc_score(targets, pair)) if dx == dy == 0 else None
                    )
                contrasts.append(row)
    return groups, contrasts


def gate(contrasts):
    report = {}
    delta_columns = ("vessel_minus_fibroblast", "vessel_minus_epithelial")
    for model in ("dl_angio", "tmeseg_050", "tmeseg_044"):
        per_donor = {}
        for case in CASE_IDS:
            rows = [r for r in contrasts if r["case"] == case and r["model"] == model]
            zero = next(r for r in rows if r["shift_x_um"] == r["shift_y_um"] == 0)
            minima = {key: min(r[key] for r in rows) for key in delta_columns}
            per_donor[case] = {
                "minimum_contrasts_over_shifts": minima,
                "pass": min(minima.values()) > 0
                and all(zero[key] >= 0.05 for key in delta_columns),
            }
        report[model] = {
            "donors": per_donor,
            "passed_donors": sum(result["pass"] for result in per_donor.values()),
        }
    return {
        "models": report,
        "advance_candidate_to_external_contours": report["dl_angio"]["passed_donors"]
        >= 3,
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for name in (*LOCKS, "weights", "output"):
        parser.add_argument("--" + name.replace("_", "-"), type=Path, required=True)
    parser.add_argument("--threads", type=int, default=4)
    args = parser.parse_args()
    if args.output.exists() or args.threads < 1:
        raise ValueError("Expected a new output directory and positive thread count")
    for key, digest in LOCKS.items():
        check_digest(getattr(args, key), digest)
    started = perf_counter()
    fields = json.loads(args.fields.read_bytes())["fields"]
    if tuple(field["case"] for field in fields) != CASE_IDS:
        raise ValueError("The locked STHELAR field order changed")
    model = load_model(args.author_module, args.weights, args.threads)
    candidate = predict(model, fields)
    # Padded values are outside every allowed nucleus disk and carry no scores.
    shared = np.zeros((4, 2, 448, 448), dtype=candidate.dtype)
    shared[:, :, CENTER, CENTER] = candidate
    prediction_sets = (
        ("dl_angio", shared, 1),
        ("tmeseg_050", load_tmeseg(args.tmeseg_standard), 7),
        ("tmeseg_044", load_tmeseg(args.tmeseg_companion), 7),
    )
    groups, contrasts = evaluate(fields, prediction_sets)
    with TemporaryDirectory(prefix=".e78-", dir=args.output.parent) as temp:
        stage = Path(temp) / "result"
        stage.mkdir(mode=0o700)
        np.savez_compressed(
            stage / "registered-posteriors.npz", cases=CASE_IDS, probabilities=candidate
        )
        write_rows(stage / "groups.csv", groups)
        write_rows(stage / "contrasts.csv", contrasts)
        write_json(stage / "decision.json", gate(contrasts))
        write_json(
            stage / "manifest.json",
            {
                "weights_sha256": WEIGHT_SHA256,
                "published_weight_md5": WEIGHT_MD5,
                "inputs": LOCKS,
                "worker_sha256": file_digest(Path(__file__)),
                "artifacts": {p.name: file_digest(p) for p in sorted(stage.iterdir())},
                "torch_version": torch.__version__,
                "input_um_per_pixel": 0.5,
                "candidate_extent_xyxy_core_um": [8, 8, 216, 216],
                "threads": args.threads,
                "elapsed_seconds": perf_counter() - started,
            },
        )
        stage.rename(args.output)


if __name__ == "__main__":
    main()
