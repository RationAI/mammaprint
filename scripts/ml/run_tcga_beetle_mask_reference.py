"""Score the frozen TCGA footprints with the published BEETLE CPU model."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from tempfile import TemporaryDirectory
from time import perf_counter

import numpy as np

from preprocessing.slide_statistics import file_digest, write_json
from scripts.ml.beetle_roi_inference import (
    CHECKPOINT_SHA256,
    CONTEXTS,
    CORE,
    RUNTIME_LABELS,
    SPACING_UM,
    BeetleROI,
)
from scripts.ml.prepare_tcga_beetle_fields import original_artifact
from scripts.ml.run_skrede_tumour_field_pilot import max_rss_mib


SCORE_ARTIFACT = "reviewed-footprints-native.npz"


def load_manifest(path: Path, expected: str) -> dict:
    if file_digest(path) != expected:
        raise ValueError(f"Manifest digest changed: {path.name}")
    return json.loads(path.read_bytes())


def check_probabilities(probabilities: np.ndarray, channel_axis: int) -> None:
    if (
        probabilities.dtype != np.float32
        or not np.isfinite(probabilities).all()
        or probabilities.min() < 0
        or probabilities.max() > 1
    ):
        raise ValueError("Invalid float32 softmax probabilities")
    np.testing.assert_allclose(probabilities.sum(axis=channel_axis), 1, atol=5e-6)


def run(args: argparse.Namespace) -> None:
    started = perf_counter()
    if args.output.exists():
        raise FileExistsError(args.output)
    manifest = load_manifest(args.fields / "manifest.json", args.fields_sha256)
    # The reference manifest locks geometry only here. No reference arrays are
    # read by the frozen scorer.
    reference = load_manifest(args.e60_manifest, args.e60_fields_sha256)
    fields = manifest["fields"]
    expected_cases = args.expected_case_count
    if (
        manifest["e60_manifest_sha256"] != args.e60_fields_sha256
        or manifest["output_mpp_xy"] != [SPACING_UM, SPACING_UM]
        or manifest["footprint_pixels"] != CORE
        or expected_cases <= 0
        or len(fields) != 4 * expected_cases
        or len({field["case_alias"] for field in fields}) != expected_cases
        or len({field["alias"] for field in fields}) != len(fields)
    ):
        raise ValueError("Unexpected roster of locked native-resolution footprints")
    for native, old in zip(fields, reference["fields"], strict=True):
        for key in ("alias", "case_alias", "center_um_xy", "tile_level0_bounds_xyxy"):
            if native[key] != old[key]:
                raise ValueError(f"Reference placement changed: {key}")

    model = BeetleROI(args.preflight, args.threads)
    scores = np.empty(
        (len(fields), len(CONTEXTS), len(RUNTIME_LABELS), CORE, CORE), dtype=np.float32
    )
    receipts = []
    for index, field in enumerate(fields):
        alias = field["alias"]
        tile = original_artifact(
            args.fields, field["tile"], f"{alias}-tile.png", CORE, "RGB"
        )
        paired = []
        for context_index, side in enumerate(CONTEXTS):
            spec = field["size"][str(side)]
            rgb = original_artifact(
                args.fields, spec, f"{alias}-{side}.png", side, "RGB"
            )
            start = (side - CORE) // 2
            stop = start + CORE
            core = (start, start, stop, stop)
            if spec["roi_xyxy"] != list(core) or not np.array_equal(
                tile, rgb[start:stop, start:stop]
            ):
                raise ValueError(f"Native RGB footprint changed for {alias}")
            paired.append(rgb)
            result = model.predict_center(rgb, spacing_um=SPACING_UM, center_xyxy=core)
            if (
                result.center_xyxy != core
                or result.probabilities.shape != scores.shape[2:]
            ):
                raise ValueError(f"Unexpected native output geometry for {alias}")
            check_probabilities(result.probabilities, channel_axis=0)
            scores[index, context_index] = result.probabilities
            receipts.append(
                {
                    "alias": alias,
                    "physical_context_um": side // 2,
                    "native_context_pixels": side,
                    "forward_seconds": result.seconds,
                    "windows_scored": result.windows,
                    "windows_full_grid": result.full_windows,
                }
            )
        outer = (CONTEXTS[1] - CONTEXTS[0]) // 2
        common = slice(outer, outer + CONTEXTS[0])
        if not np.array_equal(paired[0], paired[1][common, common]):
            raise ValueError(f"Nested RGB context geometry changed for {alias}")
        print(f"Scored {alias} at both physical sizes", flush=True)

    args.output.parent.mkdir(mode=0o700, parents=True, exist_ok=True)
    with TemporaryDirectory(prefix=".tcga-beetle-", dir=args.output.parent) as temp:
        folder = Path(temp) / "result"
        folder.mkdir(mode=0o700)
        np.savez_compressed(
            folder / SCORE_ARTIFACT,
            aliases=[field["alias"] for field in fields],
            context_um=[side // 2 for side in CONTEXTS],
            classes=list(RUNTIME_LABELS),
            probabilities=scores,
        )
        backend_path = Path(__file__).with_name("beetle_roi_inference.py")
        write_json(
            folder / "manifest.json",
            {
                "artifacts": {SCORE_ARTIFACT: file_digest(folder / SCORE_ARTIFACT)},
                "author_revision": "369da870702f5e3d47736ac37ce2879499bb0501",
                "inference_fork_revision": "92cf757fac30a0e73a7a5f7caa5cd58bd08a4660",
                "backend_sha256": file_digest(backend_path),
                "worker_sha256": file_digest(Path(__file__)),
                "checkpoint_sha256": CHECKPOINT_SHA256,
                "device": "cpu",
                "e60_fields_sha256": args.e60_fields_sha256,
                "native_fields_sha256": args.fields_sha256,
                "elapsed_seconds": perf_counter() - started,
                "fold": 0,
                "footprint_pixels": CORE,
                "mpp": SPACING_UM,
                "peak_rss_mib": max_rss_mib(),
                "torch_threads": args.threads,
                "fields": receipts,
            },
        )
        folder.rename(args.output)
    print(file_digest(args.output / "manifest.json"))


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("preflight", "fields", "e60-manifest", "output"):
        parser.add_argument(f"--{name}", type=Path, required=True)
    parser.add_argument("--fields-sha256", required=True)
    parser.add_argument("--e60-fields-sha256", required=True)
    parser.add_argument("--expected-case-count", type=int, default=4)
    parser.add_argument("--threads", type=int, default=4)
    run(parser.parse_args())


if __name__ == "__main__":
    main()
