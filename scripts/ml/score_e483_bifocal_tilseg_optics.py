"""Replay the exact E415/E470 TILseg scorer on neutral optical RGB crops."""

import argparse
import os
import re
from pathlib import Path

import numpy as np
from PIL import Image

from scripts.ml import score_e470_outcome_neutral_visibility as original


ROOT = Path("outputs/mask-error-driven-loop-20261205")
PROTOCOL_SHA = "b05756a0e3890cbb72f0161cb9bb7f92b46eb7a91009ccb25ed549589bfb1a34"
E470_WORKER_SHA = "7018560640b8e0f0c910c9bde5e3bc54e13bf25754ec453025f722272b3b924c"
CELLS = 272
old, require, t416, e420 = original.old, original.require, original.t416, original.e420
sha = original.e440.sha_file


def manifest(args):
    require(
        sha(ROOT / "e483-bifocal-tilseg-optical-protocol.md") == PROTOCOL_SHA
        and sha(Path(original.__file__)) == E470_WORKER_SHA,
        "Original frozen E483 protocol or E470 CPU scoring path changed",
    )
    original.check_worker_pins()
    path = args.source
    e420.private_directory(path)
    e420.private_directory(path / "rgb")
    e420.read_private(
        path / "staging-proof.private.json",
        args.stage_sha,
        digest_only=True,
        limit=30_000,
    )
    report = old.private(path / "manifest.private.json", args.manifest_sha, limit=4_000)
    reads = report["staged_RGB_sha256"]
    require(
        set(report)
        == {
            "experiment",
            "source_plan_sha256",
            "protocol_sha256",
            "cells_per_alias",
            "staged_RGB_sha256",
            "scanner_z_or_source_labels_present",
        }
        and report["protocol_sha256"] == PROTOCOL_SHA
        and report["experiment"] == "E483"
        and report["scanner_z_or_source_labels_present"] is False
        and report["cells_per_alias"] == CELLS
        and len(reads) == 10
        and all(re.fullmatch(r"V[A-F0-9]{14}", a) for a in reads)
        and {p.name for p in (path / "rgb").iterdir()} == {a + ".npy" for a in reads},
        "Neutral optical scope or score roster changed",
    )
    return reads


def raw_scores(model, original_tiles):
    positions, pending = [], []
    status = np.full(CELLS, t416.SCORED, dtype=np.uint8)
    probs = np.full((CELLS, 3), np.nan, dtype=np.float32)

    def flush():
        if pending:
            data = np.stack(pending).astype(np.float32) / np.float32(255)
            found = np.asarray(model.predict(data, verbose=0))
            original.valid_tile_prob(found, len(pending))
            probs[positions] = found
            pending.clear()
            positions.clear()

    for cell, tile in enumerate(original_tiles):
        resized = np.asarray(Image.fromarray(tile).resize((48, 48)))
        if t416.blank(resized):
            status[cell] = t416.BLANK
        else:
            positions.append(cell)
            pending.append(resized)
            if len(pending) == t416.AUTHOR_BATCH:
                flush()
    flush()
    original.valid_tile_prob(
        probs[status == t416.SCORED], int(np.count_nonzero(status == t416.SCORED))
    )
    require(
        np.all(np.isnan(probs[status == t416.BLANK])),
        "Blank cell acquired an epithelial score",
    )
    return status, probs


def score(args):
    reads = manifest(args)
    model, runtime = original.til_model(args.checkpoint)
    old.new_output(args.out)
    files = {}
    for alias, digest in sorted(reads.items()):
        src = args.source / "rgb" / (alias + ".npy")
        e420.read_private(src, digest, digest_only=True, limit=10_000_000)
        tiles = np.load(src, mmap_mode="r", allow_pickle=False)
        require(
            tiles.dtype == np.uint8
            and tiles.shape == (CELLS, 50, 50, 3)
            and tiles.flags.c_contiguous,
            "Exact prepared model-scale RGB crops changed",
        )
        status, probability = raw_scores(model, tiles)
        dest = args.out / (alias + ".til.npz")
        with dest.open("xb") as stream:
            np.savez_compressed(stream, status=status, probability=probability)
        files[alias] = {
            "sha256": sha(dest),
            "status_bytes_sha256": old.tensor_sha(status),
            "raw_prob_bytes_sha256": old.tensor_sha(probability),
            "input_RGB_sha256": digest,
        }
    receipt = {
        "experiment": "E483",
        "worker_sha256": sha(Path(__file__)),
        "causal_optical_labels_or_roles_opened": False,
        "E470_worker_sha256": E470_WORKER_SHA,
        "protocol_sha256": PROTOCOL_SHA,
        "neutral_manifest_sha256": args.manifest_sha,
        "optical_and_native_support_stage_proof_sha256": args.stage_sha,
        "runtime": runtime,
        "score_files_by_opaque_alias": files,
        "total_tiles": len(files) * CELLS,
    }
    print(old.private_write(args.out / "score-receipt.private.json", receipt))


def main():
    os.umask(0o077)
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("source", "out", "checkpoint"):
        parser.add_argument(f"--{name}", type=Path, required=True)
    for name in ("manifest-sha", "stage-sha"):
        parser.add_argument(f"--{name}", required=True)
    score(parser.parse_args())


if __name__ == "__main__":
    main()
