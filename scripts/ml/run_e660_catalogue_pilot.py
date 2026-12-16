"""Prepare the XAI-A-22 catalogue pilot after receiving the pathologist's draft."""

import argparse
import base64
import csv
import hashlib
import io
import json
import random
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np

from preprocessing.slide_statistics import digest, file_digest, write_json
from scripts.ml.pool_magnification_masks import Archive, coordinates
from scripts.ml.run_e613_h1_concept_review_packet import (
    CM5_SELECTION_DIGEST,
    WSI_ROOTS,
    FreshReader,
    download_selection,
    frozen_coordinates,
    render_tile,
)


EXPERIMENT = "E660"
SIZE = 30
SEED = 20261216
TILE_EXTENT = 224
TEMPLATE = Path(__file__).with_name("xai_a22_pilot.html")
FIELDS = (
    "feature",
    "definition",
    "group",
    "visibility",
    "reference_relation",
    "expected_effect",
)


def read_catalogue(source):
    reader = csv.DictReader(io.StringIO(source.removeprefix("\ufeff"), newline=""))
    if tuple(reader.fieldnames or ()) != FIELDS:
        raise ValueError("Use the XAI-A-22 catalogue CSV columns")
    rows = []
    for row in reader:
        if None in row or any(
            not row[name] or not row[name].strip() for name in FIELDS
        ):
            raise ValueError("Every catalogue row must provide all six fields")
        row = {key: value.strip() for key, value in row.items()}
        if row["visibility"] not in {"tile", "context", "whole_slide"}:
            raise ValueError("Unrecognised catalogue visibility")
        if row["expected_effect"] not in {"increases", "decreases", "none", "n/a"}:
            raise ValueError("Unrecognised expected index direction")
        rows.append(row)
    if not rows or len({row["feature"].casefold() for row in rows}) != len(rows):
        raise ValueError("The catalogue needs distinct feature names")
    if not any(row["visibility"] != "whole_slide" for row in rows):
        raise ValueError("The catalogue needs tile or context features")
    return rows


def sample_parts(bag_sizes, *, size=SIZE, seed=SEED):
    """Draw uniformly among tiles on remaining slides, one draw per slide."""
    remaining = dict(sorted(bag_sizes.items()))
    if len(remaining) < size or any(count <= 0 for count in remaining.values()):
        raise ValueError("The pilot needs enough nonempty development slides")
    rng = random.Random(seed)
    selected = []
    for _ in range(size):
        index = rng.randrange(sum(remaining.values()))
        for slide, count in remaining.items():
            if index < count:
                selected.append((slide, index))
                del remaining[slide]
                break
            index -= count
    return selected


def load_development_counts(config):
    roster = Path(config["roster_path"])
    if file_digest(roster) != config["roster_sha256"]:
        raise ValueError("Development roster checksum mismatch")
    with roster.open(newline="") as stream:
        slides = {
            row["slide_id"] for row in csv.DictReader(stream) if row["split"] == "val"
        }

    root = Path(config["baseline_root"])
    manifest_path = root / "manifest.json"
    if file_digest(manifest_path) != config["baseline_manifest_sha256"]:
        raise ValueError("E563 manifest checksum mismatch")
    manifest = json.loads(manifest_path.read_bytes())
    pool = root / "pooled-h1_residual90.private.npz"
    if manifest["artifacts"][pool.name] != file_digest(pool):
        raise ValueError("E563 pooled counts checksum mismatch")
    with np.load(pool, allow_pickle=False) as data:
        counts = {
            str(slide): int(count)
            for slide, count in zip(data["slide_ids"], data["counts"], strict=True)
            if slide in slides
        }
    if len(counts) != 304 or set(counts) != slides or sum(counts.values()) != 870_352:
        raise ValueError(
            "Validation tile counts differ from the pinned Residual90 inventory"
        )
    return counts


def load_sample(config, counts, scratch):
    uri = config["validation_archive"]["uri"]
    if not uri.endswith("/embeddings_val"):
        raise ValueError("The pilot requires the validation archive")
    archive = Archive.open(uri)
    inventory = {
        slide: {"name": bag["name"], "bytes": bag["bytes"]}
        for slide, bag in archive.files.items()
    }
    if (
        set(inventory) != set(counts)
        or digest(inventory) != config["validation_archive"]["inventory_sha256"]
    ):
        raise ValueError("Validation embedding inventory checksum mismatch")
    sample = []
    for slide, index in sample_parts(counts):
        xy = coordinates(
            archive.table(slide, scratch, ["x", "y"]), TILE_EXTENT, "pilot bag"
        )
        xy = sorted(map(tuple, xy.tolist()))
        if len(xy) != counts[slide]:
            raise ValueError("A sampled bag differs from the verified tile count")
        sample.append((slide, *xy[index]))
    return sample


def jpeg_data(image):
    buffer = io.BytesIO()
    image.save(buffer, format="JPEG", quality=94)
    return "data:image/jpeg;base64," + base64.b64encode(buffer.getvalue()).decode(
        "ascii"
    )


def render_parts(sample, scratch):
    selection, archive = download_selection(scratch)
    slides = {slide for slide, _, _ in sample}
    geometry = {
        row["slide_id"]: row
        for row in selection["slides"]
        if row["split"] == "val" and row["slide_id"] in slides
    }
    if set(geometry) != slides:
        raise ValueError("Frozen selection lacks validation geometry")
    all_coordinates = frozen_coordinates(archive, slides)
    parts, private_rows = [], []
    for number, (slide, x, y) in enumerate(sample, 1):
        info = geometry[slide]
        path = Path(info["path"])
        if ".." in path.parts or not any(
            path.is_relative_to(root) for root in WSI_ROOTS
        ):
            raise ValueError("The selected slide is outside the approved mounts")
        if info["tile_extent_x"] != TILE_EXTENT or info["tile_extent_y"] != TILE_EXTENT:
            raise ValueError("The selected tile has unexpected dimensions")
        if expected := info.get("source_stat"):
            stat = path.stat()
            if [stat.st_size, stat.st_mtime_ns] != expected:
                raise ValueError("The selected slide changed after tiling")
        if (x, y) not in all_coordinates[slide]:
            raise ValueError("The selected tile is missing from the frozen selection")
        with FreshReader(str(path)) as reader:
            tile, context, scales = render_tile(
                reader, x, y, int(info["level"]), TILE_EXTENT
            )
        code = f"T{number:02d}"
        parts.append(
            {"id": code, "tile": jpeg_data(tile), "context": jpeg_data(context)}
        )
        private_rows.append(
            {"id": code, "slide_id": slide, "x": x, "y": y, "scales": scales}
        )
    return parts, private_rows


def make_html(catalogue, parts, packet_id):
    features = [
        {"id": f"F{i:03d}", "name": row["feature"], "definition": row["definition"]}
        for i, row in enumerate(catalogue, 1)
        if row["visibility"] != "whole_slide"
    ]
    data = json.dumps({"id": packet_id, "features": features, "parts": parts}).replace(
        "<", "\\u003c"
    )
    return TEMPLATE.read_text().replace(
        'id="packet">null</script>', f'id="packet">{data}</script>', 1
    )


def run(config, output, scratch):
    draft = config["catalogue_draft"]
    catalogue = read_catalogue(draft)
    counts = load_development_counts(config)
    sample = load_sample(config, counts, scratch)
    parts, private_rows = render_parts(sample, scratch)
    catalogue_sha = hashlib.sha256(draft.encode()).hexdigest()
    packet_id = digest({"catalogue_sha256": catalogue_sha, "sample": sample})[:20]
    with TemporaryDirectory(prefix=".e660-", dir=output.parent) as temp:
        stage = Path(temp) / "result"
        stage.mkdir(mode=0o700)
        (stage / "pilot.html").write_text(
            make_html(catalogue, parts, packet_id), encoding="utf-8"
        )
        (stage / "catalogue_draft.csv").write_text(draft, encoding="utf-8")
        write_json(stage / "sample.private.json", private_rows)
        receipt = {
            "experiment": EXPERIMENT,
            "packet_id": packet_id,
            "slides": len(sample),
            "tiles": len(parts),
            "seed": SEED,
            "split": "val",
            "catalogue_sha256": catalogue_sha,
            "selection_sha256": CM5_SELECTION_DIGEST,
            "html_sha256": file_digest(stage / "pilot.html"),
            "private_sample_sha256": file_digest(stage / "sample.private.json"),
        }
        write_json(stage / "receipt.json", receipt)
        if output.exists() or output.is_symlink():
            raise FileExistsError("Use a new pilot output directory")
        stage.rename(output)
    return receipt


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--scratch", type=Path, required=True)
    args = parser.parse_args()
    if args.output.exists() or args.output.is_symlink():
        parser.error("Use a new pilot output directory")
    print(
        json.dumps(run(json.loads(args.config.read_bytes()), args.output, args.scratch))
    )


if __name__ == "__main__":
    main()
