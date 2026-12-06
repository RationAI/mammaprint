"""Replay the E458 texture-transition operator before opening fresh case roles."""

import argparse
import hashlib
import json
import os
from collections import Counter
from pathlib import Path

import numpy as np

from scripts.ml import audit_e458_registered_focus_transition as fixed


ROOT = Path("outputs/mask-error-driven-loop-20261205")
PROTOCOL_SHA = "cf5e83f559d9215c7fc91a36facd330bbe381527c99fe879065feebf56481be4"
OPERATOR_SHA = "18963c65f062cf9ebabb359de96a4ee30ae4096d2290bd1e6a26305876807941"
E468_PUBLIC_SHA = "6617c85dcc088fa4d1c1a382e5d49588068fec09fb189a3c630723053f93e6e0"
E468_PRIVATE_SHA = "7ab28d436a388f016e065d978263a4984f556acb57e815c68a3427c20371830b"
seal, require = fixed.seal, fixed.require


def state(row):
    if row["arm_support"][fixed.L0]["evaluable_coordinates"] == 0:
        return "insufficient_support"
    if row["native_winner"] is None:
        return "evaluable_without_native_winner"
    if any(match is None for match in row["same_sign_scale_matches"].values()):
        return "native_winner_without_two_scale_matches"
    return "native_winner_reproduced_in_both_coarse_arms"


def array_at(root, frame, name, side):
    basename = frame[f"{name}_rgb_filename"]
    path = root / basename
    require(
        path.parent == root and basename.endswith(".npy"),
        "Verified input array path changed",
    )
    seal.owner(path)
    with path.open("rb") as stream:
        observed_sha = hashlib.file_digest(stream, "sha256").hexdigest()
    require(
        observed_sha == frame[f"{name}_rgb_sha256"],
        "Verified input array content changed",
    )
    rgb = np.load(path, mmap_mode="r", allow_pickle=False)
    require(
        rgb.shape == (side, side, 3)
        and rgb.dtype == np.uint8
        and rgb.flags.c_contiguous,
        "Expected exact verified RGB storage",
    )
    return rgb


def main():
    p = argparse.ArgumentParser(description=__doc__)
    for path in ("native", "output", "aggregate"):
        p.add_argument(f"--{path}", required=True, type=Path)
    args = p.parse_args()
    os.umask(0o077)
    for folder in (args.native, args.output.parent, args.aggregate.parent):
        seal.owner(folder, directory=True)
    seal.pinned(
        ROOT / "e471-blind-fresh-native-focus-protocol.md", PROTOCOL_SHA, private=False
    )
    seal.pinned(Path(fixed.__file__), OPERATOR_SHA, private=False)
    public = json.loads(
        seal.pinned(args.native / "receipt.deidentified.json", E468_PUBLIC_SHA)
    )
    require(
        public["status"] == "verified_exact_native_contexts"
        and public["verified_zero_phase_checks"] == 80
        and public["registered_exact_native_frames"] == 16
        and public["protected_receipt_sha256"] == E468_PRIVATE_SHA,
        "Expected complete real E468 capture",
    )
    source = json.loads(
        seal.pinned(args.native / "receipt.private.json", E468_PRIVATE_SHA)
    )
    frames = source["frames"]
    require(
        len(frames) == len({row["frame_id"] for row in frames}) == 16,
        "Original field inventory changed",
    )
    (_, geometry, controls) = fixed.load_lock()
    summaries = []
    for frame in frames:
        footprint = frame["footprint_native_xyxy"]
        require(
            all(value % fixed.DOWN == 0 for value in footprint)
            and len(frame["registration_complete_and_four_chunks"]) == 5
            and all(
                row["native_phase_xy"] == [0, 0]
                for row in frame["registration_complete_and_four_chunks"]
            ),
            "Exact L2-aligned focus footprint and zero-phase proof required",
        )
        native = fixed.exact_crop(
            array_at(args.native, frame, "native", 1846),
            footprint,
            frame["context_native_xyxy"],
            fixed.DOWN,
        )
        l2 = fixed.exact_crop(
            array_at(args.native, frame, "registered_l2", 456),
            [value // fixed.DOWN for value in footprint],
            frame["registered_l2_xyxy"],
            1,
        )
        measures = fixed.scan(native, l2, geometry, controls)
        require(
            all(
                axis["tested_coordinates"] == 189 for axis in measures["axes"].values()
            ),
            "Original E458 axis grid differs",
        )
        summaries.append(
            {
                "frame_id": frame["frame_id"],
                **measures,
                "states": {
                    name: state(axis) for name, axis in measures["axes"].items()
                },
            }
        )
    data = {
        "experiment": "E471",
        "source_scope_sha256": E468_PRIVATE_SHA,
        "members": summaries,
    }
    digest = seal.write(args.output, seal.encode(data))
    aggregate = {
        "experiment": "E471",
        "stage": "role_blind_pre_readout",
        "original_fields": len(summaries),
        "axis_state_counts": dict(
            Counter(value for row in summaries for value in row["states"].values())
        ),
        "fields_with_both_axis_scans_unsupported": sum(
            set(row["states"].values()) == {"insufficient_support"} for row in summaries
        ),
        "common_tissue_fraction_quantiles": np.quantile(
            [row["common_tissue_fraction"] for row in summaries], (0, 0.5, 1)
        ).tolist(),
        "private_neutral_measurement_sha256": digest,
        "source_verified_receipt_sha256": E468_PUBLIC_SHA,
        "protocol_sha256": PROTOCOL_SHA,
    }
    seal.write(args.aggregate, seal.encode(aggregate))


if __name__ == "__main__":
    main()
