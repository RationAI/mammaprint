"""Reproduce E461 digital defocus on the sealed E470 neutral fields."""

import argparse
import os
from pathlib import Path

import numpy as np

from scripts.ml import score_e461_synthetic_focus as blur
from scripts.ml import score_e470_outcome_neutral_visibility as original


REPORT = blur.REPORT
LOCK = REPORT / "e474-fresh-synthetic-focus-reproduction-protocol.md"
LOCK_SHA = "1c9d7eab12882f6841959ecb82a9822fba753adac33b78ae725f8c3b3c2f6789"
E470_PREP_SHA = "17c67b592f04ecac1b3b3b8627e59a47698a968c5b5f86bd1cd1779f38c36a42"
E470_VERIFY_SHA = "bd0c812bf1851e796b61a9ecc009d6f17d429be4d46b6056aa71e0954b2977c3"
E470_WORKER_SHA = "7018560640b8e0f0c910c9bde5e3bc54e13bf25754ec453025f722272b3b924c"
BLUR_WORKER_SHA = "f0f3b2ae7be3f8df20acb04df440a90565c7ca25256666c4ee7dcdff37eff9d5"
E466_WORKER_SHA = "886bb3ea7ac8455d1e0b425280740337427adde2b3b4cd4343c4db24f78c1940"
SOURCE_SHA = "9aed86e613f6d09a9267230c101a841897b58a77e07b78791631b58a1741d48b"
MODELS = ("tilseg", "beetle")
DOSES = blur.DOSES
old, require, e420 = original.old, original.require, original.e420
sha_file = original.e440.sha_file


def verify_worker_scope():
    require(
        sha_file(LOCK) == LOCK_SHA
        and sha_file(Path(blur.__file__)) == BLUR_WORKER_SHA
        and sha_file(Path(original.__file__)) == E470_WORKER_SHA,
        "Original frozen E474 protocol, E461 Gaussian or E470 model runtime differs",
    )
    original.check_worker_pins()


def sources(root):
    e420.private_directory(root)
    e420.private_directory(root / "rgb")
    manifest = old.private(root / "manifest.private.json", SOURCE_SHA, limit=30_000)
    return manifest, original.validate_neutral(manifest)


def prepare(args):
    selftest = blur.synthetic()
    live, members = sources(args.neutral)
    dose = DOSES[args.dose]
    margin = blur.radius(dose)
    require(
        all(
            old.inside(blur.box_with_halo(member["footprint"], margin), member["frame"])
            and old.inside(
                blur.box_with_halo(member["til_grid"], margin), member["frame"]
            )
            for member in members.values()
        ),
        "The original E470 assessment or score lattice lacks a real unreflected Gaussian halo",
    )
    old.new_output(args.out)
    rgb_dir = args.out / "rgb"
    rgb_dir.mkdir(mode=0o700)
    new = []
    for member in live["members"]:
        pixels = old.original_rgb(args.neutral, member)
        perturbed = blur.gaussian(pixels, dose)
        require(
            not np.array_equal(perturbed, pixels),
            "The named nonzero dose had no objective pixel effect",
        )
        file = rgb_dir / member["filename"]
        with file.open("xb") as target:
            np.save(target, perturbed, allow_pickle=False)
        new.append(member | {"rgb_sha256": sha_file(file)})
    new_spec = live | {"members": new}
    original.validate_neutral(new_spec)
    return {
        "experiment": "E474",
        "protocol_sha256": LOCK_SHA,
        "worker_sha256": sha_file(Path(__file__)),
        "original_E470_neutral_sha256": SOURCE_SHA,
        "dose": args.dose,
        "sigma_micrometers": dose,
        "radius_native_pixels": margin,
        "original_score_and_assessment_halos_use_real_native_pixels_only": True,
        "custody_unopened": True,
        "synthetic": selftest,
        "staged_manifest": new_spec,
    }


def staged_manifest(approved, path, digest, dose):
    e420.private_directory(path)
    e420.private_directory(path / "rgb")
    record = old.private(path / "stage-receipt.private.json", digest, limit=30_000)
    require(
        record["experiment"] == "E474"
        and record["protocol_sha256"] == LOCK_SHA
        and record["worker_sha256"] == sha_file(Path(__file__))
        and record["original_E470_neutral_sha256"] == SOURCE_SHA
        and record["dose"] == dose
        and record["sigma_micrometers"] == DOSES[dose]
        and record["radius_native_pixels"] == blur.radius(DOSES[dose])
        and record["original_score_and_assessment_halos_use_real_native_pixels_only"]
        and record["custody_unopened"],
        "The perturbed E474 input is not bound to the exact synthetic intervention",
    )
    staged = record["staged_manifest"]
    require(
        all(approved[k] == staged[k] for k in approved if k != "members")
        and [
            {k: v for k, v in member.items() if k != "rgb_sha256"}
            for member in approved["members"]
        ]
        == [
            {k: v for k, v in member.items() if k != "rgb_sha256"}
            for member in staged["members"]
        ]
        and {p.name for p in (path / "rgb").iterdir()}
        == {r["filename"] for r in approved["members"]},
        "A named synthetic dose changed original order, coordinates, or support",
    )
    return staged, original.validate_neutral(staged)


def scoring(args):
    approved, _ = sources(args.neutral)
    manifest, idx = staged_manifest(approved, args.stage, args.stage_sha, args.dose)
    args.neutral = args.stage
    old.new_output(args.out)
    if args.model == "tilseg":
        extra = original.tilseg(args, manifest, idx, args.out)
    else:
        extra = original.beetle(args, manifest, args.out)
    return {
        **extra,
        "experiment": "E474",
        "model": args.model,
        "worker_sha256": sha_file(Path(__file__)),
        "E470_worker_sha256": E470_WORKER_SHA,
        "original_E470_neutral_sha256": SOURCE_SHA,
        "protocol_sha256": LOCK_SHA,
        "dose": args.dose,
        "staging_receipt_sha256": args.stage_sha,
        "custody_unopened": True,
    }


def main():
    os.umask(0o077)
    verify_worker_scope()
    parser = argparse.ArgumentParser(description=__doc__)
    subs = parser.add_subparsers(dest="phase", required=True)
    subs.add_parser("synthetic")
    stage = subs.add_parser("prepare")
    score = subs.add_parser("score")
    for cmd in (stage, score):
        cmd.add_argument("--neutral", type=Path, required=True)
        cmd.add_argument("--out", type=Path, required=True)
        cmd.add_argument("--dose", required=True, choices=DOSES)
    score.add_argument("--model", required=True, choices=MODELS)
    score.add_argument("--stage", type=Path, required=True)
    score.add_argument("--stage-sha", required=True)
    for name in ("checkpoint", "e431-runtime", "e432-stage"):
        score.add_argument(f"--{name}", type=Path)
    args = parser.parse_args()
    if args.phase == "synthetic":
        print(e420.encoded(blur.synthetic()).decode(), end="")
    elif args.phase == "prepare":
        print(old.private_write(args.out / "stage-receipt.private.json", prepare(args)))
    else:
        require(
            args.checkpoint is not None
            if args.model == "tilseg"
            else args.e431_runtime is not None and args.e432_stage is not None,
            "Choose the audited exact local CPU model runtime",
        )
        print(old.private_write(args.out / "score-receipt.private.json", scoring(args)))


if __name__ == "__main__":
    main()
