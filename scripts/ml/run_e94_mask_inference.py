"""Prepare paired native-grid E94 posterior files with the pinned E61 adapters."""

from __future__ import annotations

import argparse
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np
from PIL import Image

from preprocessing.slide_statistics import file_digest, write_json
from scripts.ml.evaluate_e94_mask_retention import (
    ALIAS,
    CONTEXT,
    FOOTPRINT,
    RECIPE,
    SPACING,
    lock,
    vec,
)
from scripts.ml.prepare_tcga_mask_reference_fields import resize_area_axis


ARM_KEYS = {
    "beetle": ("beetle_total_epithelium", "beetle_invasive"),
    "skrede": ("skrede_tumour",),
}


def canonical_context(root, spec, spacing):
    """Use the prior area-grid input recipe on a native, verified context read."""
    mpp = vec(spec["native_mpp_xy"], 2)
    size = vec(spec["native_size_xy"], 2)
    if np.any(mpp <= 0) or np.any(size <= 0) or np.any(size != np.floor(size)):
        raise ValueError("Invalid native spacing or slide size")
    center = vec(spec["center_native_xy"], 2) * mpp
    native_bounds = vec(spec["native_context_bounds_xyxy"], 4)
    start = (center - CONTEXT / 2) / mpp
    stop = (center + CONTEXT / 2) / mpp
    exact = np.r_[np.floor(start), np.ceil(stop)]
    if (
        not np.array_equal(exact, native_bounds)
        or np.any(exact[:2] < 0)
        or np.any(exact[2:] > size)
    ):
        raise ValueError("The native 1344 µm context lacks exact in-source coverage")
    path = Path(spec["native_context_png"])
    if (
        path.name != str(path)
        or path.suffix != ".png"
        or file_digest(root / path) != spec["native_context_sha256"]
    ):
        raise ValueError("Native context PNG identity differs from its manifest")
    dims = tuple((exact[2:] - exact[:2]).astype(int))
    with Image.open(root / path) as image:
        if image.mode != "RGB" or image.size != dims:
            raise ValueError("Expected the locked full native context in RGB")
        rgb = np.asarray(image)
    side = int(CONTEXT / spacing)
    edges_x, edges_y = np.linspace(start - exact[:2], stop - exact[:2], side + 1).T
    grid = resize_area_axis(resize_area_axis(rgb, edges_x, axis=1), edges_y, axis=0)
    return np.clip(np.rint(grid), 0, 255).astype(np.uint8), center


def predictor(args):
    if args.arm == "beetle":
        from scripts.ml.beetle_roi_inference import RUNTIME_LABELS, BeetleROI

        model = BeetleROI(args.assets, args.threads)

        def score(rgb):
            p = model.predict_center(rgb, center_pixels=512).probabilities
            names = list(RUNTIME_LABELS)
            invasive = p[names.index("invasive epithelium")]
            return {
                "beetle_invasive": invasive,
                "beetle_total_epithelium": invasive
                + p[names.index("non-invasive epithelium")],
            }

        return score
    import torch

    from scripts.ml.run_skrede_tumour_field_pilot import load_model, predict

    torch.set_num_threads(args.threads)
    model, normalize, _ = load_model(args.assets, args.skrede_checkpoint)

    def score(rgb):
        start = (rgb.shape[0] - FOOTPRINT) // 2
        end = start + FOOTPRINT
        p, _ = predict(model, normalize, rgb, (start, start, end, end))
        return {"skrede_tumour": p[2]}

    return score


def receipt(output, geometry_sha, fields, **provenance):
    write_json(
        output / "manifest.json",
        {
            "schema_version": 1,
            "geometry_lock_sha256": geometry_sha,
            "context_um": CONTEXT,
            "footprint_um": FOOTPRINT,
            "context_recipe": RECIPE,
            "posterior_spacing_um": SPACING,
            "fields": fields,
            **provenance,
        },
    )


def infer(args, stage):
    scope = lock(args.context_manifest, args.context_sha256)
    if (
        scope["schema_version"] != 1
        or scope["context_recipe"] != RECIPE
        or not scope["fields"]
    ):
        raise ValueError("Expected the frozen E94 wide-native-context manifest")
    run = predictor(args)
    spacing = SPACING[ARM_KEYS[args.arm][0]]
    records, aliases = [], set()
    for spec in scope["fields"]:
        alias = spec["alias"]
        if (
            not ALIAS.fullmatch(alias)
            or alias in aliases
            or spec["challenge_split"] not in ("test", "external")
        ):
            raise ValueError(
                "Bad or repeated alias, or context outside the scoring scope"
            )
        aliases.add(alias)
        rgb, center = canonical_context(args.context_manifest.parent, spec, spacing)
        data = run(rgb)
        if set(data) != set(ARM_KEYS[args.arm]):
            raise ValueError("Model channels differ from the frozen contract")
        path = stage / f"{alias}.npz"
        np.savez_compressed(path, **data)
        records.append(
            {
                "alias": alias,
                "center_um_xy": center.tolist(),
                "posterior_file": path.name,
                "posterior_sha256": file_digest(path),
                "native_context_sha256": spec["native_context_sha256"],
                "model_rgb_shape": list(rgb.shape),
                "model_input_mpp_xy": [spacing] * 2,
            }
        )
    receipt(
        stage,
        scope["geometry_lock_sha256"],
        records,
        arm=args.arm,
        context_manifest_sha256=args.context_sha256,
        model_pin=loaded_model_pin(args.arm),
        inference_worker_sha256=file_digest(Path(__file__)),
    )


def loaded_model_pin(arm):
    if arm == "beetle":
        import inspect

        from scripts.ml.beetle_roi_inference import CHECKPOINT_SHA256, BeetleROI

        return {
            "checkpoint_sha256": CHECKPOINT_SHA256,
            "fold": 0,
            "backend_sha256": file_digest(Path(inspect.getsourcefile(BeetleROI))),
        }
    from scripts.ml.run_skrede_tumour_field_pilot import MODEL_SHA256, SOURCE_REVISION
    from scripts.ml.run_skrede_tumour_field_pilot import __file__ as worker

    return {
        "checkpoint_sha256": MODEL_SHA256,
        "source_revision": SOURCE_REVISION,
        "backend_sha256": file_digest(Path(worker)),
    }


def combine(args, stage):
    manifests = {
        "beetle": (args.beetle_manifest, args.beetle_sha256),
        "skrede": (args.skrede_manifest, args.skrede_sha256),
    }
    reads = {arm: lock(path, expected) for arm, (path, expected) in manifests.items()}
    ref = reads["beetle"]
    for arm, record in reads.items():
        if record["arm"] != arm or any(
            record[key] != ref[key]
            for key in (
                "schema_version",
                "geometry_lock_sha256",
                "context_manifest_sha256",
                "context_um",
                "footprint_um",
                "context_recipe",
                "posterior_spacing_um",
            )
        ):
            raise ValueError("Unmatched model geometry or context receipts")
    keys = {arm: {row["alias"]: row for row in m["fields"]} for arm, m in reads.items()}
    if (
        not keys["beetle"]
        or set(keys["beetle"]) != set(keys["skrede"])
        or any(len(keys[arm]) != len(reads[arm]["fields"]) for arm in keys)
    ):
        raise ValueError("The two frozen models did not score the same unique roster")
    fields = []
    for alias in sorted(keys["beetle"]):
        if not ALIAS.fullmatch(alias):
            raise ValueError("Unexpected field alias")
        a, b = keys["beetle"][alias], keys["skrede"][alias]
        if (a["center_um_xy"], a["native_context_sha256"]) != (
            b["center_um_xy"],
            b["native_context_sha256"],
        ):
            raise ValueError("Model outputs differ in center or original RGB bytes")
        output = {}
        for arm, row in (("beetle", a), ("skrede", b)):
            spacing = SPACING[ARM_KEYS[arm][0]]
            side = int(CONTEXT / spacing)
            if row["model_input_mpp_xy"] != [spacing] * 2 or row["model_rgb_shape"] != [
                side,
                side,
                3,
            ]:
                raise ValueError(
                    "Unexpected model input scale or wide-context dimensions"
                )
            rel = Path(row["posterior_file"])
            path = manifests[arm][0].parent / rel
            if rel.name != str(rel) or file_digest(path) != row["posterior_sha256"]:
                raise ValueError("Model posterior identity mismatch")
            with np.load(path, allow_pickle=False) as arrays:
                if set(arrays.files) != set(ARM_KEYS[arm]):
                    raise ValueError("Unexpected model posterior channels")
                output.update({name: arrays[name] for name in arrays.files})
        path = stage / f"{alias}.npz"
        np.savez_compressed(path, **output)
        fields.append(
            {
                "alias": alias,
                "center_um_xy": a["center_um_xy"],
                "posterior_file": path.name,
                "posterior_sha256": file_digest(path),
            }
        )
    receipt(
        stage,
        ref["geometry_lock_sha256"],
        fields,
        context_manifest_sha256=ref["context_manifest_sha256"],
        inference_manifest_sha256={arm: value[1] for arm, value in manifests.items()},
        model_pins={arm: model.get("model_pin") for arm, model in reads.items()},
    )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    modes = parser.add_subparsers(dest="mode", required=True)
    worker = modes.add_parser("infer")
    worker.add_argument("--arm", choices=ARM_KEYS, required=True)
    worker.add_argument("--assets", type=Path, required=True)
    worker.add_argument("--skrede-checkpoint", type=Path)
    worker.add_argument("--threads", type=int, default=4, choices=range(1, 5))
    worker.add_argument("--context-manifest", type=Path, required=True)
    worker.add_argument("--context-sha256", required=True)
    merger = modes.add_parser("combine")
    for arm in ARM_KEYS:
        merger.add_argument(f"--{arm}-manifest", type=Path, required=True)
        merger.add_argument(f"--{arm}-sha256", required=True)
    for mode in (worker, merger):
        mode.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    if args.output.exists() or not args.output.parent.is_dir():
        raise ValueError("Supply a new private output under an existing directory")
    if args.mode == "infer" and args.arm == "skrede" and args.skrede_checkpoint is None:
        parser.error("--skrede-checkpoint is required for Skrede")
    with TemporaryDirectory(prefix=".e94-inference-", dir=args.output.parent) as temp:
        stage = Path(temp) / "result"
        stage.mkdir(mode=0o700)
        (infer if args.mode == "infer" else combine)(args, stage)
        stage.rename(args.output)


if __name__ == "__main__":
    main()
