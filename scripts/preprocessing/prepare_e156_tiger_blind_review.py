"""Prepare two native, blinded E155 review windows without running a model."""

import argparse
import hashlib
import html
import json
import math
import os
import secrets
from pathlib import Path

import numpy as np
from PIL import Image


SOURCES = {
    "image.png": "50cd495924b6f946ca31cb5ad605f269440205cf78bcb619fb09e2360ecbe49b",
    "mask.png": "5a04833bf1bf98deee90cdea0a3ecb598be3c18efe8d50bc24a9f535f96d4f68",
    "input-analysis-lock.private.json": "c91084bdf6e73cda6f71f9a3973bbdd689f48985d89ffaa263304b0d395b5364",
    "acquisition.json": "1f9db269e0e6251919324e580d831cf7f0b5055dc49ed30c0bb6548992d86264",
    "geolock/geometry-lock.private.json": "2ab19211025c9d9d21fe161b4a88d71c486da440bf01d46aa8db58e4a9ae7fcd",
    "geolock/geometry-aggregate.json": "4967ac9bf096bc2ed225d1db78c61a6626caa28de118b6826317073718876366",
    "geolock/owner.private.npy": "119a09f675399ae4915f3b7ceee65ec26235ff9b40efdddd158b4451528cf335",
    "forward/posteriors.private.npz": "8a48e6638671b9bc4b218a7c96b20b77bcb7d41b16861b73a0b5ebc9f927401f",
    "forward/manifest.json": "0c6cd5da774a8a802bd2a8770d24b67fc50a4ed7dafaff7fd4e3439a05e25fd6",
    "pair-scores.private.json": "129b02b75b056acc7f87f1194b8e66487a15a50e9c2e14923f16f1f512677f61",
}
PROTOCOL_SHA = "4a1cd3f535039854366406eb76846f2de1e5352e87e707311edb5baf95ea00db"
MPP = 0.50
SIDE = 192
CHANNELS = ("tumor", "stroma", "inflam")
COLOR = np.array([25, 197, 250], dtype=np.float64)
MAX_OPACITY = 0.70
STROMA_ROLE = "tumor-associated stroma"


def sha(path):
    with path.open("rb") as handle:
        return hashlib.file_digest(handle, "sha256").hexdigest()


def locked(path, expected):
    if path.is_symlink() or sha(path) != expected:
        raise ValueError(f"Sealed file differs: {path.name}")
    return path


def read_sources(folder):
    inputs = {name: locked(folder / name, digest) for name, digest in SOURCES.items()}
    jsons = {
        name: json.loads(path.read_bytes())
        for name, path in inputs.items()
        if path.suffix == ".json"
    }
    prior = jsons["input-analysis-lock.private.json"]
    acquisition = jsons["acquisition.json"]
    geom = jsons["geolock/geometry-lock.private.json"]
    agg = jsons["geolock/geometry-aggregate.json"]
    fwd = jsons["forward/manifest.json"]
    width, height = geom["asset_shape"]
    x0, y0, x1, y1 = prior["native_xyxy"]
    if (
        (x1 - x0, y1 - y0) != (width, height)
        or prior["spacing_xy_um_nominal"] != [MPP, MPP]
        or agg["asset_summary"]["nominal_spacing_um"] != MPP
        or agg["asset_summary"]["size_xy_px"] != [width, height]
        or fwd["input_scale_nominal_um"] != MPP
        or fwd["outer_context_cropped_px"] != 32
        or not fwd["no_resize_of_native_rgb"]
        or not agg["geometry_threshold_passed"]
        or not agg["reference_threshold_passed"]
        or agg["model_outputs_precede_pair_lock"]
        or acquisition["protocol_sha256"] != SOURCES["input-analysis-lock.private.json"]
        or geom["input_lock_sha256"] != SOURCES["input-analysis-lock.private.json"]
        or geom["image_sha256"] != SOURCES["image.png"]
        or geom["geometry_aggregate_sha256"]
        != SOURCES["geolock/geometry-aggregate.json"]
        or geom["owner_sha256"] != SOURCES["geolock/owner.private.npy"]
        or fwd["reference_image_sha256"] != SOURCES["image.png"]
        or fwd["geometry_lock_sha256"] != SOURCES["geolock/geometry-lock.private.json"]
        or fwd["archive_sha256"] != SOURCES["forward/posteriors.private.npz"]
    ):
        raise ValueError(
            "Exact released RGB-to-posterior geometry could not be established"
        )
    rasters = []
    for role, mode in (("image", "RGB"), ("mask", "L")):
        name = f"{role}.png"
        if acquisition["assets"][role]["sha256"] != SOURCES[name]:
            raise ValueError(
                "The acquisition receipt does not bind the released rasters"
            )
        with Image.open(inputs[name]) as opened:
            if opened.mode != mode or opened.size != (width, height):
                raise ValueError("Original raster axes or mode differs")
            rasters.append(np.array(opened))
    rgb, mask = rasters
    support = np.load(inputs["geolock/owner.private.npy"], allow_pickle=False) >= 0
    expected_support = np.zeros((height, width), dtype=bool)
    expected_support[32:-32, 32:-32] = True
    with np.load(
        inputs["forward/posteriors.private.npz"], allow_pickle=False
    ) as archive:
        if tuple(archive["channels"]) != CHANNELS:
            raise ValueError("The stored channel order differs")
        posterior = archive["probabilities"]
    if (
        np.unique(mask).tolist() != [0, 1, 2]
        or not np.array_equal(support, expected_support)
        or posterior.shape != (len(CHANNELS), height, width)
        or posterior.dtype != np.dtype("float32")
        or not np.isfinite(posterior[:, support]).all()
        or not np.isnan(posterior[:, ~support]).all()
        or np.any(posterior[:, support] < 0)
        or np.any(posterior[:, support] > 1)
    ):
        raise ValueError("The stored label raster and posterior support disagree")
    return rgb, mask, posterior, support, geom, agg, jsons["pair-scores.private.json"]


def pair_key(row):
    return row["role"], tuple(row["immune_xy"]), tuple(row["unknown_xy"])


def square(row):
    immune = np.array(row["immune_exact_local_xy"], dtype=np.float64)
    control = np.array(row["unknown_xy"], dtype=np.float64) + 0.5
    center = (immune + control) / 2
    x, y = (math.floor(v - SIDE / 2 + 0.5) for v in center)
    return (x, y, x + SIDE, y + SIDE)


def disjoint(a, b):
    return a[2] <= b[0] or b[2] <= a[0] or a[3] <= b[1] or b[3] <= a[1]


def choose_fields(mask, posterior, support, geom, agg, scores):
    index = {pair_key(row): row for row in geom["pairs"]}
    if (
        len(index) != len(geom["pairs"])
        or len(index) != len(scores)
        or set(index) != {pair_key(row) for row in scores}
    ):
        raise ValueError("Pair score and geometry rosters differ")
    eligibles = []
    n_stroma = 0
    height, width = mask.shape
    for order, row in enumerate(scores):
        geom_row = index[pair_key(row)]
        if any(row[k] != v for k, v in geom_row.items()):
            raise ValueError(
                "Frozen pair values differ between score and geometry receipts"
            )
        if row["role"] != STROMA_ROLE:
            continue
        n_stroma += 1
        if [math.floor(v) for v in row["immune_exact_local_xy"]] != row["immune_xy"]:
            raise ValueError("Exact immune reference falls in a different native cell")
        for prefix in ("immune", "unknown"):
            x, y = row[f"{prefix}_xy"]
            if not (
                1 <= x < width - 1
                and 1 <= y < height - 1
                and support[y, x]
                and np.all(mask[y - 1 : y + 2, x - 1 : x + 2] == 2)
            ):
                raise ValueError(
                    "Frozen reference point fails the original stroma/mask pixel binding"
                )
            for channel, values in zip(CHANNELS, posterior[:, y, x], strict=True):
                if row[f"{prefix}_scores"][channel] != float(values):
                    raise ValueError(
                        "Point-score receipt differs from the aligned posterior cell"
                    )
        bbox = square(row)
        x0, y0, x1, y1 = bbox
        if not (
            0 <= x0 < x1 <= width
            and 0 <= y0 < y1 <= height
            and support[y0:y1, x0:x1].all()
        ):
            continue
        if not all(
            x0 <= x < x1 and y0 <= y < y1
            for x, y in (row["immune_xy"], row["unknown_xy"])
        ):
            raise ValueError(
                "Both original point cells must be included in the review square"
            )
        delta = row["immune_scores"]["inflam"] - row["unknown_scores"]["inflam"]
        eligibles.append((float(delta), order, bbox))
    if n_stroma != agg["match_counts"][STROMA_ROLE] or not eligibles:
        raise ValueError(
            "Complete stroma strata or fixed native contexts are unavailable"
        )
    high = min(eligibles, key=lambda a: (-a[0], a[1]))
    middle = float(np.median([row[0] for row in eligibles]))
    viable = [row for row in eligibles if disjoint(row[2], high[2])]
    if not viable:
        raise ValueError("No nonoverlapping same-size comparator in native support")
    median = min(viable, key=lambda a: (abs(a[0] - middle), a[1]))
    return [high, median], n_stroma, len(eligibles), len(viable)


def write_json(path, data):
    path.write_text(json.dumps(data, indent=2, sort_keys=True, allow_nan=False) + "\n")


def save_png(path, pixels):
    Image.fromarray(pixels).save(path)
    with Image.open(path) as check:
        if check.info or not np.array_equal(pixels, np.array(check)):
            raise ValueError("Reader image contains metadata or changed RGB pixels")


INSTRUCTIONS = {
    1: (
        "Review H&E first. For each window describe visible nuclear shapes, size, density and distribution around the center, the surrounding tissue architecture, and possible artifacts or uncertainty. "
        "Record observations by window alias and seal the notes before receiving the next stage. Describe what is visible without assigning unobserved lineage or clinical diagnoses."
    ),
    2: (
        "Use the sealed H&E notes first. For each window describe where the cyan tint concentrates, which visible profiles or tissue compartments it covers or misses, and whether it is punctate, clustered, diffuse, or dominated by a boundary. "
        "Both windows use the same tint scale. No tint is the lowest response and full display tint is the highest response. Treat localization at individual cells as uncertain."
    ),
}


def pages(stage, fields, phase):
    text = INSTRUCTIONS[phase]
    figures = []
    for alias in fields:
        body = f'<figure><img src="{alias}-he.png" alt="H&amp;E"><figcaption>H&amp;E</figcaption></figure>'
        if phase == 2:
            body += f'<figure><img src="{alias}-tint.png" alt="Aligned tint"><figcaption>Aligned tint</figcaption></figure>'
        figures.append(
            f'<section><h2>{alias}</h2><div class="views">{body}</div></section>'
        )
    css = "body{font:16px system-ui;margin:2rem auto;max-width:70rem;padding:0 1rem;color:#172135}p{max-width:60rem}section{margin:2rem 0}.views{display:flex;flex-wrap:wrap;gap:12px}figure{margin:0}img{width:min(42vw,384px);min-width:192px;max-width:100%;image-rendering:pixelated;border:1px solid #838c98}figcaption{padding:4px}"
    header = "H&amp;E review" if phase == 1 else "Aligned overlay review"
    (stage / "index.html").write_text(
        f'<!doctype html><html lang="en"><meta charset="utf-8"><meta name="viewport" content="width=device-width, initial-scale=1"><title>{header}</title><style>{css}</style><main><h1>{header}</h1><p>{html.escape(text)}</p><p>Each image is 96 &times; 96 µm at nominal source spacing.</p>{"".join(figures)}</main></html>\n'
    )
    (stage / "response.md").write_text(
        f"# Review notes\n\n{text}\n\n"
        + "".join(
            f"## {alias}\n\n- Observations\n- Uncertainty\n\n" for alias in fields
        )
    )
    manifest = {
        "phase": phase,
        "aliases": fields,
        "native_size_xy_px": [SIDE, SIDE],
        "nominal_field_width_um": SIDE * MPP,
        "files_sha256": {p.name: sha(p) for p in sorted(stage.iterdir())},
    }
    write_json(stage / "manifest.json", manifest)
    for p in stage.iterdir():
        p.chmod(0o400)
    stage.chmod(0o500)


def run(args):
    locked(args.protocol, PROTOCOL_SHA)
    rgb, mask, posterior, support, geom, agg, scores = read_sources(args.source)
    selected, stroma, eligible, viable = choose_fields(
        mask, posterior, support, geom, agg, scores
    )
    args.output.mkdir(mode=0o700)
    stage1, stage2 = (args.output / name for name in ("he-first", "aligned-review"))
    for stage in (stage1, stage2):
        stage.mkdir(mode=0o700)
    aliases = ["H7Q", "V3M"]
    secrets.SystemRandom().shuffle(aliases)
    private = {}
    for alias, (delta, order, box), selection in zip(
        aliases, selected, ("highest", "nearest_median_nonoverlapping"), strict=True
    ):
        private[alias] = {
            "rule": selection,
            "signed_response_delta": delta,
            "sealed_pair_order": order,
            "native_local_xyxy": box,
            "continuous_immune_local_xy": scores[order]["immune_exact_local_xy"],
            "unknown_pixel_cell_xy": scores[order]["unknown_xy"],
        }
    frozen_path = args.output / "selection-lock.private.json"
    write_json(
        frozen_path,
        {
            "protocol_sha256": PROTOCOL_SHA,
            "source_sha256": SOURCES,
            "source_stroma_pairs": stroma,
            "complete_context_candidates": eligible,
            "nonoverlapping_comparator_candidates": viable,
            "alias_to_source": private,
        },
    )
    frozen_path.chmod(0o400)
    for alias, row in private.items():
        x0, y0, x1, y1 = row["native_local_xyxy"]
        crop = rgb[y0:y1, x0:x1]
        score = posterior[2, y0:y1, x0:x1].astype(np.float64)
        opacity = MAX_OPACITY * score[:, :, None]
        overlay = np.rint(crop * (1 - opacity) + COLOR * opacity).astype(np.uint8)
        if crop.shape != (SIDE, SIDE, 3) or overlay.shape != crop.shape:
            raise ValueError(
                "The display rectangles must use identical native geometry"
            )
        for stage in (stage1, stage2):
            save_png(stage / f"{alias}-he.png", crop)
        if (stage1 / f"{alias}-he.png").read_bytes() != (
            stage2 / f"{alias}-he.png"
        ).read_bytes():
            raise ValueError("The plain view changed between stages")
        save_png(stage2 / f"{alias}-tint.png", overlay)
    for phase, stage in enumerate((stage1, stage2), 1):
        pages(stage, sorted(aliases), phase)
    write_json(
        args.output / "readiness.private.json",
        {
            "selection_lock_sha256": sha(frozen_path),
            "stage_manifest_sha256": [
                sha(stage / "manifest.json") for stage in (stage1, stage2)
            ],
        },
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("source", "protocol", "output"):
        parser.add_argument(f"--{name}", type=Path, required=True)
    os.umask(0o077)
    run(parser.parse_args())
