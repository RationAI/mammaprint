"""Screen every published tumor-zero stromal anchor at exact 256 µm support."""

from __future__ import annotations

import argparse
import os
import shutil
import subprocess
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np
from PIL import Image

from preprocessing.slide_statistics import file_digest, write_json
from scripts.preprocessing.prepare_e99_ilc_native import (
    AUTHOR_RGB,
    CONTEXT,
    DONOR,
    FOOTPRINT,
    MAX_PER_GROUP,
    box_for_um,
    checked_json,
    read_spots,
    verified_assets,
)


def anchors(folder, mpp, native_size, map_size):
    coords, published = read_spots(folder)
    small = (
        (published[:, 0] == 0)
        & (published[:, [4, 5]].sum(axis=1) > 0)
        & np.array([r[1] == "1" for r in coords])
    )
    records, out = [], 0
    for i in np.flatnonzero(small):
        row = coords[i]
        center = np.array([int(row[5]) + 0.5, int(row[4]) + 0.5])
        edges = np.r_[
            (center - FOOTPRINT / (2 * mpp)) / 2, (center + FOOTPRINT / (2 * mpp)) / 2
        ]
        if (edges[:2] < 0).any() or (edges[2:] > map_size).any():
            out += 1
            continue
        context = box_for_um(center, mpp, CONTEXT)
        has_context = not ((context[:2] < 0).any() or (context[2:] > native_size).any())
        records.append((row[0], center, edges, has_context))
    return records, int(small.sum()), out


def encode_outputs(command, palette, scratch, output, entries):
    if not entries:
        return
    boxes = []
    for row in entries:
        x0, y0, x1, y1 = row["label_bbox_map_xyxy"]
        boxes.extend(
            (
                str(scratch / f"{row['alias']}.index"),
                str(x0),
                str(y0),
                str(x1 - x0),
                str(y1 - y0),
            )
        )
    subprocess.run([*command, *boxes], check=True)
    lut = np.zeros(256, dtype=np.uint8)
    mapping = {
        AUTHOR_RGB[class_id]: index + 1 for index, class_id in enumerate((0, 4, 5, 10))
    }
    for i, rgb in enumerate(
        map(tuple, np.fromfile(palette, dtype=np.uint8).reshape(-1, 3).tolist())
    ):
        lut[i] = mapping.get(rgb, 0)
    for row in entries:
        x0, y0, x1, y1 = row["label_bbox_map_xyxy"]
        labels = lut[
            np.fromfile(scratch / f"{row['alias']}.index", dtype=np.uint8).reshape(
                y1 - y0, x1 - x0
            )
        ]
        path = output / f"{row['alias']}-classes.png"
        Image.fromarray(labels).save(path)
        row.update(label_file=path.name, label_sha256=file_digest(path))


def run(args):
    original = checked_json(args.candidates, args.candidates_sha256)
    proof = original["registration_receipt"]
    registration = args.candidates.parent / proof["basename"]
    verified = checked_json(registration, proof["sha256"])
    if (
        verified["donor"] != DONOR
        or verified["map_origin_native_xy"] != [0, 0]
        or verified["map_step_native_xy"] != [2, 2]
    ):
        raise ValueError(
            "The expanded area scan requires the exact verified original native ST64 map grid"
        )
    if args.output.exists() or not args.output.parent.is_dir():
        raise ValueError("Use a new owner-private output under an existing directory")
    mpp, native_size, map_size = [
        np.array(verified[key])
        for key in ("native_mpp_xy", "native_size_xy", "annotation_size_xy")
    ]
    probes, small_count, out = anchors(args.assets, mpp, native_size, map_size)
    hi_w, hi_h = verified["spot_reconstruction"]["working_hires_size_xy"]
    with TemporaryDirectory(prefix=".e99-control-", dir=args.output.parent) as temp:
        scratch = Path(temp)
        output = scratch / "result"
        output.mkdir(mode=0o700)
        plan = scratch / "spots.txt"
        plan.write_text(
            str(len(probes))
            + "\n"
            + "\n".join(" ".join(str(x) for x in row[2]) for row in probes)
            + "\n"
        )
        palette = scratch / "palette.rgb"
        result = scratch / "fractions.csv"
        command = [
            str(args.sampler.resolve()),
            str(args.assets / f"{DONOR}.png"),
            str(palette),
            str(scratch / "scaled.index"),
            str(hi_w),
            str(hi_h),
        ]
        subprocess.run([*command, "--fractions", str(plan), str(result)], check=True)
        fractions = np.loadtxt(result, delimiter=",", ndmin=2)
        if (
            fractions.shape != (len(probes), 5)
            or not np.isfinite(fractions).all()
            or not np.allclose(fractions.sum(axis=1), 1, atol=1e-10, rtol=0)
        ):
            raise ValueError("Invalid exact original-map area fractions")
        tumor, stroma, in_situ = (
            fractions[:, 1],
            fractions[:, 2:4].sum(axis=1),
            fractions[:, 4],
        )
        any_tumor = tumor > 1e-10
        zero_stroma = ~any_tumor & (stroma >= 0.70 - 1e-10)
        pure = zero_stroma & (in_situ <= 1e-10)
        has_context = np.array([row[3] for row in probes])
        old_centers = {tuple(row["center_native_xy"]) for row in original["candidates"]}
        added = []
        for i in sorted(
            np.flatnonzero(pure & has_context), key=lambda x: (-stroma[x], probes[x][0])
        ):
            _, center, edges, _ = probes[i]
            if tuple(center) in old_centers:
                continue
            low, high = edges.reshape(2, 2)
            added.append(
                {
                    "alias": f"F{len(original['candidates']) + len(added) + 1:02d}",
                    "center_native_xy": center.tolist(),
                    "label_bbox_map_xyxy": np.r_[np.floor(low), np.ceil(high)]
                    .astype(int)
                    .tolist(),
                }
            )
            if len(added) == MAX_PER_GROUP:
                break
        encode_outputs(command, palette, scratch, output, added)
        shutil.copyfile(registration, output / registration.name)
        for row in original["candidates"]:
            path = args.candidates.parent / row["label_file"]
            if file_digest(path) != row["label_sha256"]:
                raise ValueError("An original candidate label changed")
            shutil.copyfile(path, output / path.name)
        write_json(
            output / "candidate.json",
            original | {"candidates": [*original["candidates"], *added]},
        )
        quantiles = (0.0, 0.25, 0.50, 0.75, 0.95, 1.0)
        write_json(
            output / "negative-anchor-summary.json",
            {
                "donor_alias": "D01",
                "initial_small_spot_stroma_only": small_count,
                "map_geometry_exclusions": out,
                "complete_256um_map_fields": len(probes),
                "native_context_geometry_exclusions": int((~has_context).sum()),
                "any_tumor_in_256um_field": int(any_tumor.sum()),
                "any_tumor_fraction_quantiles_all": np.quantile(
                    tumor, quantiles
                ).tolist(),
                "gained_tumor_fraction_quantiles_positive_only": np.quantile(
                    tumor[any_tumor], quantiles
                ).tolist()
                if any_tumor.any()
                else [],
                "quantile_probabilities": quantiles,
                "zero_tumor_ge_70pct_stroma": int(zero_stroma.sum()),
                "zero_tumor_ge_70pct_stroma_no_in_situ": int(pure.sum()),
                "eligible_stroma_only_with_native_context": int(
                    (pure & has_context).sum()
                ),
                "new_candidate_labels": len(added),
                "original_candidates_retained": len(original["candidates"]),
                "area_counting": "exact original class-map cell overlap with the continuous physical 256 µm square",
            },
        )
        if args.output.exists():
            raise FileExistsError(args.output)
        os.rename(output, args.output)
    print(
        f"Screened {len(probes)} exact negative-anchor footprints and added {len(added)} eligible controls.",
        flush=True,
    )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for flag in (
        "assets",
        "native-receipt",
        "auxiliary-receipt",
        "candidates",
        "sampler",
        "output",
    ):
        parser.add_argument(f"--{flag}", type=Path, required=True)
    parser.add_argument("--candidates-sha256", required=True)
    args = parser.parse_args()
    os.umask(0o077)
    verified_assets(args.assets, args.native_receipt, args.auxiliary_receipt)
    run(args)


if __name__ == "__main__":
    main()
