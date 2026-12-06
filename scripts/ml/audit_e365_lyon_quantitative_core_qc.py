"""Measure locked H&E core texture and compare it with prior blinded review."""

import argparse
import json
import os
from pathlib import Path

import numpy as np
from PIL import Image
from scipy import ndimage

from scripts.ml.run_e115_public_focus_stress import file_sha256, luma


LOCK_SHA = "3f500e8a99e09a5d69a1ee6beb15c70f016a7ea3017b5e75ba6a9ff9fbba6f4c"
REFERENCES = {
    "M2": "4ffa715772bb8e77b32b82e975ec39dc19936cca0475744f69eb1d77a31ea212",
    "M5": "2505cf92805cf87589cb2585ce5d2cbb65782f90cc8782c630c954cdd8e2cf4a",
}
ROLES = {"interface", "tumor_control", "fibrous_control"}


def read(path, digest):
    if path.is_symlink() or file_sha256(path) != digest:
        raise ValueError(f"Pinned input changed: {path.name}")
    return json.loads(path.read_bytes())


def write(path, content):
    with path.open("x") as stream:
        json.dump(content, stream, indent=2, sort_keys=True, allow_nan=False)
        stream.write("\n")


def sobel_energy(gray, mpp):
    gy = ndimage.sobel(gray, axis=0, mode="reflect")[1:-1, 1:-1] / (8 * mpp)
    gx = ndimage.sobel(gray, axis=1, mode="reflect")[1:-1, 1:-1] / (8 * mpp)
    return float(np.mean(gx**2 + gy**2))


def quantify(rgb, mpp):
    gray = luma(rgb)
    interior = gray[1:-1, 1:-1]
    energy = sobel_energy(gray, mpp)
    smoothed = ndimage.gaussian_filter(gray, 0.5 / mpp, mode="reflect", truncate=4)
    return {
        "sobel_energy": energy,
        "laplacian_variance": float(
            np.var(ndimage.laplace(gray, mode="reflect")[1:-1, 1:-1])
        ),
        "gaussian_half_um_energy_ratio": sobel_energy(smoothed, mpp) / energy
        if energy
        else None,
        "low_luminance_fraction": float(np.mean(interior < 0.90)),
    }


def measure(fields, mpp):
    results = {}
    manifest_hashes = []
    for path, digest in fields:
        manifest_hashes.append(digest)
        rows = read(path, digest)["fields"]
        if len(rows) != 3:
            raise ValueError("Exactly three anonymous native views required per packet")
        for row in rows:
            name, alias = row["file"], row["alias"]
            if (
                alias in results
                or Path(name).name != name
                or Path(name).suffix != ".png"
            ):
                raise ValueError("Duplicate alias or unexpected image path")
            image_path = path.parent / name
            if image_path.is_symlink() or file_sha256(image_path) != row["png_sha256"]:
                raise ValueError("The anonymous image changed")
            with Image.open(image_path, formats=["PNG"]) as image:
                if image.mode != "RGB" or list(image.size) != row["rgb_dimensions_xy"]:
                    raise ValueError("Invalid native RGB core")
                array = np.asarray(image)
            results[alias] = {
                "png_sha256": row["png_sha256"],
                "metrics": quantify(array, mpp),
            }
    if len(results) != 6 or len(set(manifest_hashes)) != 2:
        raise ValueError("Exactly two distinct packets and six cores are required")
    return {
        "experiment": "E365",
        "lock_sha256": LOCK_SHA,
        "anonymous_manifest_sha256": manifest_hashes,
        "views": results,
    }


def ordering(rows, direction):
    result = {}
    for metric, higher_is_better in direction.items():
        a = [r["metrics"][metric] for r in rows if r["full_context_pass"]]
        b = [r["metrics"][metric] for r in rows if not r["full_context_pass"]]
        sign = 1 if higher_is_better else -1
        differences = [
            sign * (x - y) for x in a for y in b if x is not None and y is not None
        ]
        result[metric] = {
            "available_pairs": len(differences),
            "correctly_ordered": sum(v > 0 for v in differences),
            "ties": sum(v == 0 for v in differences),
        }
    return result


def join(measured, mapping, reader_seals):
    results = measured["views"]
    routes = mapping["rows"]
    if (
        measured["experiment"] != "E365"
        or measured["lock_sha256"] != LOCK_SHA
        or measured["anonymous_manifest_sha256"] != mapping["anonymous_manifest_sha256"]
        or not len(routes) == len(results) == 6
        or {row["alias"] for row in routes} != set(results)
        or {(row["capture"], row["role"]) for row in routes}
        != {(capture, role) for capture in REFERENCES for role in ROLES}
    ):
        raise ValueError("The protected join does not bind the same six frozen views")
    rows = []
    for row in routes:
        capture, role = row["capture"], row["role"]
        item = results[row["alias"]]
        reference = reader_seals[capture]["contexts"][role]
        if (
            item["png_sha256"] != row["png_sha256"]
            or reference["native_registration_pass"] is not True
        ):
            raise ValueError("Crop or original native registration changed")
        rows.append(
            {
                "capture": capture,
                "role": role,
                "full_context_pass": reference["he_quality_pass"],
                "metrics": item["metrics"],
            }
        )
    expected = {"M2": 3, "M5": 1}
    if {
        c: sum(r["full_context_pass"] for r in rows if r["capture"] == c)
        for c in REFERENCES
    } != expected:
        raise ValueError("Original full-context decisions changed")
    direction = {
        "sobel_energy": True,
        "laplacian_variance": True,
        "gaussian_half_um_energy_ratio": False,
        "low_luminance_fraction": True,
    }
    return {
        "experiment": "E365",
        "lock_sha256": LOCK_SHA,
        "original_full_context_seal_sha256": REFERENCES,
        "metric_higher_value_assigned_to_pass_for_ordering": direction,
        "rows": sorted(rows, key=lambda row: (row["capture"], row["role"])),
        "ordering_all_fixed_cores": ordering(rows, direction),
        "ordering_within_m5": ordering(
            [r for r in rows if r["capture"] == "M5"], direction
        ),
    }


def main():
    os.umask(0o077)
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--lock", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    sub = parser.add_subparsers(dest="stage", required=True)
    before = sub.add_parser("measure")
    before.add_argument(
        "--packet",
        nargs=2,
        action="append",
        required=True,
        metavar=("FIELDS_JSON", "SHA256"),
    )
    after = sub.add_parser("join")
    for name in ("metrics", "mapping", "m2-seal", "m5-seal"):
        after.add_argument(f"--{name}", type=Path, required=True)
    for name in ("metrics", "mapping"):
        after.add_argument(f"--{name}-sha256", required=True)
    args = parser.parse_args()
    lock = read(args.lock, LOCK_SHA)
    if args.stage == "measure":
        result = measure([(Path(p), h) for p, h in args.packet], lock["nominal_mpp"])
    else:
        result = join(
            read(args.metrics, args.metrics_sha256),
            read(args.mapping, args.mapping_sha256),
            {
                name: read(getattr(args, f"{name.lower()}_seal"), digest)
                for name, digest in REFERENCES.items()
            },
        )
        result["prejoin_metric_sha256"] = args.metrics_sha256
        result["private_join_sha256"] = args.mapping_sha256
    result["worker_sha256"] = file_sha256(Path(__file__))
    write(args.output, result)


if __name__ == "__main__":
    main()
