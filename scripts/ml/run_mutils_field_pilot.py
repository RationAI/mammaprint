"""Score registered 20x H&E fields using the published MuTILs fold-1 weights on CPU."""

import argparse
import csv
import hashlib
import json
import re
import resource
import sys
from pathlib import Path
from time import perf_counter

import numpy as np
import torch
from PIL import Image


MODEL_SHA256 = "c0386961eb71d6ab1bbedf9623faa6d10a9cf29d036d86df9b917b501162c448"
INPUT_SIZE = 1024
NUCLEUS_MPP = 0.5
REGION_MPP = 1.0
FIELD_ID = re.compile(r"[A-Za-z0-9][A-Za-z0-9_-]{0,63}")


def _sha(path: Path) -> str:
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def _read_field(
    record: dict, directory: Path
) -> tuple[Image.Image, tuple[int, int, int, int]]:
    name = record["id"]
    if not isinstance(name, str) or not FIELD_ID.fullmatch(name):
        raise ValueError(f"Invalid anonymous field ID {name!r}")
    path = directory / f"{name}.png"
    if _sha(path) != record["sha256"]:
        raise ValueError(f"Crop digest mismatch for {name}")
    with Image.open(path) as source:
        if (
            source.format != "PNG"
            or source.mode != "RGB"
            or source.size != (INPUT_SIZE, INPUT_SIZE)
        ):
            raise ValueError(
                f"Expected a {INPUT_SIZE} by {INPUT_SIZE} RGB PNG for {name}"
            )
        image = source.copy()
    if record["author_mpp"] != NUCLEUS_MPP or record["valid_xyxy"] != [
        0,
        0,
        INPUT_SIZE,
        INPUT_SIZE,
    ]:
        raise ValueError(
            f"Expected a complete crop at {NUCLEUS_MPP} microns per pixel for {name}"
        )
    left, top, right, bottom = map(round, record["central_xyxy"])
    if not (0 <= left < right <= INPUT_SIZE and 0 <= top < bottom <= INPUT_SIZE):
        raise ValueError(f"The analysis footprint falls outside the crop for {name}")
    return image, (left, top, right, bottom)


def _add_nucleus_fractions(row: dict, classes, cells) -> None:
    valid_classes = [name for name in classes if name not in ("EXCLUDE", "BACKGROUND")]
    class_columns = {
        "constrained": "Classif.StandardClass",
        "unconstrained": "Unconstrained.Classif.StandardClass",
    }
    for mode, column in class_columns.items():
        counts = {} if cells is None else cells[column].value_counts().to_dict()
        total = sum(counts.get(name, 0) for name in valid_classes)
        row[f"{mode}_nuclei_total"] = total
        for name in valid_classes:
            count = int(counts.get(name, 0))
            row[f"{mode}_nuclei_count_{name}"] = count
            row[f"{mode}_nuclei_fraction_{name}"] = count / total if total else None


def run(checkpoint: Path, manifest: Path, output: Path, threads: int) -> None:
    from histolab.tile import Tile
    from MuTILs_Panoptic.configs.MuTILsWSIRunConfigs import default_cnorm_kwargs
    from MuTILs_Panoptic.configs.panoptic_model_configs import (
        MuTILsParams,
        RegionCellCombination,
    )
    from MuTILs_Panoptic.mutils_panoptic.MuTILsInference import (
        ROI,
        BatchData,
        ROIInferenceProcessor,
        ROIPostProcessor,
        ROIPreProcessor,
    )
    from MuTILs_Panoptic.utils.MiscRegionUtils import (
        load_trained_mutils_model,
        logits2preds,
    )

    start = perf_counter()
    if _sha(checkpoint) != MODEL_SHA256:
        raise ValueError("This pilot requires the official MuTILs fold-1 checkpoint")
    if torch.cuda.is_available():
        raise RuntimeError("Disable CUDA before running this CPU-only pilot")
    if threads < 1:
        raise ValueError("Threads must be positive")
    manifest_bytes = manifest.read_bytes()
    fields = json.loads(manifest_bytes)["fields"]
    if not fields or len({record["id"] for record in fields}) != len(fields):
        raise ValueError("The manifest must have unique anonymous fields")
    if output.exists():
        raise FileExistsError(output)
    torch.set_num_threads(threads)
    torch.set_num_interop_threads(1)

    config = MuTILsParams()
    config.model_params = config.model_params.copy()
    # These are the authors' whole-slide inference dimensions at 0.5 and 1 µm/px.
    region_size = int(INPUT_SIZE * NUCLEUS_MPP / REGION_MPP)
    assert (config.model_params["hpf_mpp"], config.model_params["roi_mpp"]) == (
        NUCLEUS_MPP,
        REGION_MPP,
    )
    config.model_params.update(
        training=False, roi_side=region_size, hpf_side=INPUT_SIZE, topk_hpf=1
    )
    model = load_trained_mutils_model(str(checkpoint), config)
    if model.training or {p.device.type for p in model.parameters()} != {"cpu"}:
        raise RuntimeError("Expected the frozen author model in CPU evaluation mode")
    preprocessor = ROIPreProcessor(
        None,
        [],
        {
            "hres_mpp": NUCLEUS_MPP,
            "roi_side_hres": INPUT_SIZE,
            "roi_side_lres": region_size,
            "cnorm": True,
            "cnorm_kwargs": default_cnorm_kwargs(),
        },
    )
    infer = ROIInferenceProcessor(None, None, {"model": model, "device": "cpu"})
    region_codes = RegionCellCombination.REGION_CODES
    nucleus_codes = RegionCellCombination.NUCLEUS_CODES
    postprocessor = ROIPostProcessor(
        0,
        None,
        {
            "hres_mpp": NUCLEUS_MPP,
            "roi_side_hres": INPUT_SIZE,
            "discard_edge_hres": 0,
            "filter_stromal_whitespace": False,
            "min_nucl_size": 5,
            "max_nucl_size": 90,
            "no_watershed_lbls": {
                nucleus_codes[name]
                for name in ("StromalCellNOS", "ActiveStromalCellNOS")
            },
        },
    )
    staging = output.with_name(f".{output.name}.partial")
    staging.mkdir(mode=0o700, parents=True, exist_ok=False)
    (staging / "input-manifest.json").write_bytes(manifest_bytes)
    rows = []
    for index, record in enumerate(fields):
        started = perf_counter()
        name = record["id"]
        image, (left, top, right, bottom) = _read_field(record, manifest.parent)
        preprocessor.roi = ROI(
            number=index,
            coords=[0, 0, INPUT_SIZE, INPUT_SIZE],
            name=name,
            model="fold1",
            batch=BatchData(),
            hres_ignore=np.array([]),
            img=None,
        )
        preprocessor._provide_input(
            Tile(image, (0, 0, INPUT_SIZE, INPUT_SIZE), mpp=NUCLEUS_MPP)
        )
        roi = preprocessor.roi
        predictions = infer.inference(roi)
        np.testing.assert_array_equal(
            predictions["hpf_hres_bounds"].numpy(), [[0, 0, INPUT_SIZE, INPUT_SIZE]]
        )
        assert predictions["hpf_region_logits"].shape == (
            1,
            len(region_codes) - 1,
            INPUT_SIZE,
            INPUT_SIZE,
        )
        assert predictions["hpf_nuclei"].shape == (
            1,
            len(nucleus_codes) - 1,
            INPUT_SIZE,
            INPUT_SIZE,
        )
        decoded = postprocessor.refactor_inference(
            predictions, hres_ignore=roi.hres_ignore
        )
        cells = None
        if decoded is None:
            # The author postprocessor returns no object data when too few nuclei survive.
            regions = logits2preds(predictions["hpf_region_logits"])[0]
            regions[roi.hres_ignore] = 0
            masks = np.zeros((INPUT_SIZE, INPUT_SIZE, 3), dtype=np.uint8)
            masks[..., 0] = regions
        else:
            masks = decoded["combined_mask"]
            nuclei = decoded["classif_df"]
            in_footprint = nuclei["Identifier.CentroidX"].between(
                left, right - 1
            ) & nuclei["Identifier.CentroidY"].between(top, bottom - 1)
            cells = nuclei.loc[in_footprint]
            cells.to_csv(staging / f"{name}-nuclei.csv", index=False)
        central = masks[top:bottom, left:right, 0]
        counts = np.bincount(central.ravel(), minlength=len(region_codes))
        row = {
            "id": name,
            "footprint_pixels": central.size,
            "has_nuclei_objects": decoded is not None,
        }
        row.update(
            {
                f"region_fraction_{label}": float(counts[code] / central.size)
                for label, code in region_codes.items()
            }
        )
        _add_nucleus_fractions(row, nucleus_codes, cells)
        mask_path = staging / f"{name}-mask.png"
        Image.fromarray(masks).save(mask_path)
        row["mask_sha256"] = _sha(mask_path)
        row["seconds"] = perf_counter() - started
        rows.append(row)
        print(f"{name} scored in {row['seconds']:.2f} seconds", flush=True)

    with (staging / "scores.csv").open("w", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    artifact_sha256 = {path.name: _sha(path) for path in sorted(staging.iterdir())}
    peak_rss = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
    result = {
        "fields": len(rows),
        "model_sha256": MODEL_SHA256,
        "manifest_sha256": artifact_sha256["input-manifest.json"],
        "artifact_sha256": artifact_sha256,
        "device": "cpu",
        "torch": torch.__version__,
        "torch_threads": torch.get_num_threads(),
        "torch_interop_threads": torch.get_num_interop_threads(),
        "peak_rss_bytes": peak_rss if sys.platform == "darwin" else peak_rss * 1024,
        "wall_seconds": perf_counter() - start,
        "region_codes": region_codes,
        "nucleus_codes": nucleus_codes,
        "raw_mask_channels": ["region", "nucleus", "nuclear_edge"],
        "mpp": NUCLEUS_MPP,
        "context_mpp": REGION_MPP,
        "normalization": "author Macenko defaults",
    }
    (staging / "run.json").write_text(json.dumps(result, indent=2) + "\n")
    staging.rename(output)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--checkpoint", type=Path, required=True)
    parser.add_argument("--manifest", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--threads", type=int, default=4)
    args = parser.parse_args()
    run(args.checkpoint, args.manifest, args.output, args.threads)


if __name__ == "__main__":
    main()
