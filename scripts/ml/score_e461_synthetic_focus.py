"""Reproduce the two exact E452 model workers on predeclared synthetic blur."""

import argparse
import json
import math
import os
from pathlib import Path

import numpy as np

from scripts.ml import acquire_e420_project_native_he as custody
from scripts.ml import audit_e452_negative_native_model_scoring as source
from scripts.ml import restore_e440_project_beetle_context as exact


REPORT = Path("outputs/mask-error-driven-loop-20261205")
PROTOCOL = REPORT / "e461-negative-focus-intervention.md"
SOURCE_LOCK = REPORT / "e452-negative-native-model-scoring-runtime-lock.json"
SOURCE_LOCK_SHA = "e467b744d0c614368a9ced8912c6b887fa663b751f998279a7bafb36ada6a745"
DOSES = {"sigma_0_5_um": 0.5, "sigma_1_0_um": 1.0}
MODELS = ("tilseg", "beetle")
require = source.require


def radius(dose):
    return int(4.0 * (dose / float(source.PITCH)) + 0.5)


def box_with_halo(box, rim):
    return (box[0] - rim, box[1] - rim, box[2] + rim, box[3] + rim)


def gaussian(rgb, dose):
    if dose == 0:
        return rgb
    from scipy import ndimage

    output = np.empty_like(rgb)
    for channel in range(3):
        soft = ndimage.gaussian_filter(
            rgb[:, :, channel],
            sigma=dose / float(source.PITCH),
            output=np.float64,
            mode="reflect",
            radius=radius(dose),
        )
        np.rint(soft, out=soft)
        np.clip(soft, 0, 255, out=soft)
        output[:, :, channel] = soft
    return output


def synthetic():
    rng = np.random.default_rng(46120261206)
    rgb = rng.integers(0, 256, size=(38, 41, 3), dtype=np.uint8)
    rgb[:, :, 2] = 87
    require(gaussian(rgb, 0) is rgb, "Dose zero is not the identical source array")
    for dose in DOSES.values():
        rim = radius(dose)
        sigma = dose / float(source.PITCH)
        kernel = np.exp(-0.5 * (np.arange(-rim, rim + 1) / sigma) ** 2)
        kernel /= math.fsum(kernel)
        padded = np.pad(rgb, ((rim, rim), (rim, rim), (0, 0)), mode="symmetric")
        window = np.lib.stride_tricks.sliding_window_view(
            padded, (len(kernel),) * 2, axis=(0, 1)
        )
        oracle = np.rint(
            np.einsum("xycij,i,j->xyc", window, kernel, kernel, optimize=True)
        ).astype(np.uint8)
        found = gaussian(rgb, dose)
        require(
            np.array_equal(found, oracle) and np.all(found[:, :, 2] == 87),
            "Independent half-sample reflection, Gaussian weights or channel isolation differ",
        )
        clipped = gaussian(rgb[2:-2, 1:-1], dose)
        require(
            np.array_equal(
                found[2 + rim : -2 - rim, 1 + rim : -1 - rim],
                clipped[rim:-rim, rim:-rim],
            ),
            "A translated actual native halo should produce identical interior scores",
        )
    return {
        "untouched_zero_dose_identity": True,
        "independent_original_grid_convolution_rounding": True,
        "real_interior_halo_equivalence": True,
        "constant_channel_preservation": True,
    }


def source_manifest(root):
    return source.load_neutral(
        argparse.Namespace(neutral=root, neutral_sha256=source.NEUTRAL_SHA)
    )


def document_sha():
    return exact.sha_file(PROTOCOL)


def gates(protocol_sha):
    require(
        document_sha() == protocol_sha,
        "Prespecified E461 protocol drifted",
    )
    source.locked(argparse.Namespace(lock=SOURCE_LOCK, lock_sha256=SOURCE_LOCK_SHA))


def stage(args):
    test = synthetic()
    baseline = source_manifest(args.neutral)
    dose = DOSES[args.dose]
    rim = radius(dose)
    members = {r["alias"]: r for r in baseline["members"]}
    original = {
        name: source.original_rgb(args.neutral, row) for name, row in members.items()
    }
    for row in members.values():
        require(
            source.inside(box_with_halo(row["til_grid"], rim), row["frame"])
            and source.inside(box_with_halo(row["footprint"], rim), row["frame"]),
            "An original central TILseg or endpoint footprint depends on restored-edge fill",
        )
    duplicates = 0
    for group in baseline["global_native_scoring_groups"]:
        for cell in group:
            if len(cell["contributors"]) == 2:
                a, b = cell["contributors"]
                x, y = cell["xy"]
                box = box_with_halo((x, y, x + source.EDGE, y + source.EDGE), rim)
                require(
                    np.array_equal(
                        source.clipped(original[a], members[a]["frame"], box),
                        source.clipped(original[b], members[b]["frame"], box),
                    ),
                    "One duplicated score cell has inconsistent true Gaussian halo pixels",
                )
                duplicates += 1
    require(duplicates == 77, "Expected 77 verified duplicate real Gaussian halos")
    source.new_output(args.out)
    rgb_dir = args.out / "rgb"
    rgb_dir.mkdir(mode=0o700)
    dose_members = []
    for name, member in members.items():
        result = gaussian(original[name], dose)
        require(
            not np.array_equal(result, original[name]),
            "A non-zero dose had no native pixel effect",
        )
        path = rgb_dir / member["filename"]
        with path.open("xb") as stream:
            np.save(stream, result, allow_pickle=False)
        dose_members.append({**member, "rgb_sha256": exact.sha_file(path)})
    receipt = {
        "experiment": "E461",
        "protocol_sha256": args.protocol_sha256,
        "scoring_worker_sha256": exact.sha_file(Path(__file__)),
        "neutral_source_sha256": source.NEUTRAL_SHA,
        "dose": args.dose,
        "sigma_micrometers": dose,
        "gaussian_radius_native_pixels": rim,
        "original_grid_has_only_real_gaussian_halos": True,
        "verified_true_duplicate_halos": duplicates,
        "members": dose_members,
        "synthetic": test,
    }
    print(source.private_write(args.out / "stage-receipt.private.json", receipt))


def staged_manifest(approved, path, sha, dose, protocol_sha):
    custody.private_directory(path)
    custody.private_directory(path / "rgb")
    receipt = source.private(path / "stage-receipt.private.json", sha, limit=25_000)
    require(
        receipt["experiment"] == "E461"
        and receipt["protocol_sha256"] == protocol_sha
        and receipt["scoring_worker_sha256"] == exact.sha_file(Path(__file__))
        and receipt["neutral_source_sha256"] == source.NEUTRAL_SHA
        and receipt["dose"] == dose
        and receipt["sigma_micrometers"] == DOSES[dose]
        and receipt["gaussian_radius_native_pixels"] == radius(DOSES[dose])
        and receipt["original_grid_has_only_real_gaussian_halos"]
        and receipt["verified_true_duplicate_halos"] == 77,
        "Uncertified Gaussian source image receipt",
    )
    require(
        [
            {k: v for k, v in row.items() if k != "rgb_sha256"}
            for row in receipt["members"]
        ]
        == [
            {k: v for k, v in row.items() if k != "rgb_sha256"}
            for row in approved["members"]
        ]
        and {p.name for p in (path / "rgb").iterdir()}
        == {r["filename"] for r in approved["members"]},
        "Perturbation changed the immutable neutral source geometry or inventory",
    )
    return {**approved, "members": receipt["members"]}


def score(args):
    approved = source_manifest(args.neutral)
    manifest = staged_manifest(
        approved, args.stage, args.stage_sha256, args.dose, args.protocol_sha256
    )
    args.neutral = args.stage
    source.new_output(args.out)
    if args.model == "tilseg":
        results = source.tilseg_scores(args, manifest, args.out)
    else:
        from scripts.ml import audit_e435_distilled_beetle_native_readout

        source.b435 = audit_e435_distilled_beetle_native_readout
        (args.out / "raw").mkdir(mode=0o700)
        results = source.beetle_scores(args, manifest, args.out)
    receipt = {
        **results,
        "experiment": "E461",
        "protocol_sha256": args.protocol_sha256,
        "scoring_worker_sha256": exact.sha_file(Path(__file__)),
        "untouched_E452_worker_sha256": exact.sha_file(Path(source.__file__)),
        "neutral_source_sha256": source.NEUTRAL_SHA,
        "staged_sha256": args.stage_sha256,
        "dose": args.dose,
        "mode": args.model,
    }
    print(source.private_write(args.out / "score-receipt.private.json", receipt))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--protocol-sha256", required=True)
    sub = parser.add_subparsers(dest="phase", required=True)
    sub.add_parser("prepare")
    stage_inputs = sub.add_parser("stage")
    scoring = sub.add_parser("score")
    for cmd in (stage_inputs, scoring):
        cmd.add_argument("--dose", required=True, choices=DOSES)
        cmd.add_argument("--neutral", required=True, type=Path)
        cmd.add_argument("--out", required=True, type=Path)
    scoring.add_argument("--model", required=True, choices=MODELS)
    scoring.add_argument("--stage", required=True, type=Path)
    scoring.add_argument("--stage-sha256", required=True)
    for arg in ("checkpoint", "e431-runtime", "e432-stage"):
        scoring.add_argument(f"--{arg}", type=Path)
    args = parser.parse_args()
    os.umask(0o077)
    gates(args.protocol_sha256)
    if args.phase == "prepare":
        print(json.dumps(synthetic(), sort_keys=True))
    elif args.phase == "stage":
        stage(args)
    else:
        require(
            args.checkpoint is not None
            if args.model == "tilseg"
            else args.e431_runtime is not None and args.e432_stage is not None,
            "Exact audited CPU model inputs required",
        )
        score(args)


if __name__ == "__main__":
    main()
