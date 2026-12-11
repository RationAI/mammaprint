"""Freeze the E613 review selection and render the blinded concept-review packet.

Step 3 of E613. Reads the E613 contributions output (per-tile contributions, cluster
labels and the replayed E563 grouped OOF scores, verified against its manifest),
and reviews training slides only. The fixed rule
picks the 50 most negative and 50 most positive OOF predictions (one slide per
family) and every strong high-risk miss. For each slide, the two clusters whose
top-100 tiles push the index hardest in the slide's direction become panels of up
to four tiles drawn by a seeded sampler stratified on contribution rank. Each
predicted-high or predicted-low slide also gets one random same-slide panel matched
in tile count.

Pixels come from the native WSIs via the frozen L1 CM5 selection manifest (WSI path,
pyramid level, tile extent). For every shown tile the packet holds the exact
footprint at full resolution (level 0) and a 3 x 3 tile context at the embedding
level with the tile outlined.

The packet holds only opaque panel codes and tile letters. The reader sees no role,
cluster, prediction, assay value or slide identifier. ``custody/panel-roles.csv``
(roles and clusters, no slide identifiers) is withheld until ratings are locked;
``custody/*.private.*`` map codes to slides and stay on the volume.
"""

from __future__ import annotations

import argparse
import csv
import hashlib
import json
import math
import os
import re
import tarfile
from dataclasses import dataclass
from pathlib import Path, PurePosixPath
from tempfile import TemporaryDirectory
from time import perf_counter

import numpy as np


EXPERIMENT = "E613"
SEED = 20261211
CONTRIBUTION_FILES = (
    "tile-contributions.private.parquet",
    "slide-scores.private.parquet",
    "dictionary.npz",
)
STRONG = 0.30
TOP_TILES = 100
PANEL_TILES = 4
PANELS_PER_SLIDE = 2
PREDICTED_SLIDES = 50
SECOND_READER_FRACTION = 0.2
HIGH, LOW, MISS, CONTROL = (
    "high_risk_direction",
    "low_risk_direction",
    "miss_low_risk_direction",
    "random_control",
)
ROLES = (HIGH, LOW, MISS, CONTROL)
# The frozen L1 CM5 tile selection (Virchow2 embedding run) that defines the
# coordinates of every H-optimus-1 CM5 and residual90 bag.
CM5_SELECTION_RUN = "6d2c5bc4b2de4f2b9ef5987a163f2518"
CM5_SELECTION_DIGEST = (
    "aa2737f2baa1a0377d6fd77a8c368a94ade287b5bbe14ddf3e40663500c5224d"
)
WSI_ROOTS = (
    Path("/mnt/data/MOU/breast/mammaprint"),
    Path("/mnt/projects/quality_control/resampled_mammaprint"),
)
CONTEXT_TILES = 3
OUTLINE = (0, 0, 0)
MAX_HIRES_SIDE = 1024
LETTERS = "ABCDEFGH"
# Fixed blinded form. Values are the only allowed entries; "not_assessable" is
# excluded from the enrichment tests and reported separately.
CONCEPTS = {
    "gradability": ("gradable", "limited", "ungradable"),
    "nuclear_atypia": ("1", "2", "3", "not_assessable"),
    "tubule_formation": ("over_75pct", "10_to_75pct", "under_10pct", "not_assessable"),
    "mitoses_seen": ("yes", "no"),
    "tumour_cell_arrangement": ("loose", "dense", "not_assessable"),
    "lobular_or_discohesive_growth": ("yes", "no"),
    "dcis": ("yes", "no"),
    "adjacent_normal_ducts": ("yes", "no"),
    "fibrosis_or_stroma": ("yes", "no"),
    "tils": ("yes", "no"),
    "necrosis": ("yes", "no"),
    "fat": ("yes", "no"),
    "artefact_or_ink": ("yes", "no"),
}
DEFINITIONS = {
    "gradability": "Whole panel. Ungradable panels are excluded from all tests.",
    "nuclear_atypia": "Nottingham nuclear pleomorphism score of the tumour cells shown.",
    "tubule_formation": "Share of the tumour shown that forms tubules (Nottingham bins).",
    "mitoses_seen": "At least one unequivocal mitotic figure in any tile of the panel.",
    "tumour_cell_arrangement": "Loose (cells or small groups separated by stroma) or dense (solid sheets, nests).",
    "lobular_or_discohesive_growth": "Single-file, targetoid or discohesive tumour cells.",
    "dcis": "In situ carcinoma in any tile.",
    "adjacent_normal_ducts": "Benign ducts or lobules in any tile.",
    "fibrosis_or_stroma": "Fibrous or desmoplastic stroma covering at least 30% of the panel tissue.",
    "tils": "Stromal lymphocytes covering at least 10% of the stroma shown.",
    "necrosis": "Any tumour necrosis.",
    "fat": "Adipose tissue covering at least 10% of the panel.",
    "artefact_or_ink": "Ink, fold, blur, bubble, tear or debris covering at least 10% of any tile.",
}
SHEET_FIELDS = ("panel_code", "reader_id", *CONCEPTS, "note")
README = """# E613 blinded concept review

Each folder under `panels/` is one panel with up to four tiles from one slide,
lettered A-D. For every tile there are two images:

- `<panel>-<letter>-hires.png`: the exact tile area at full scanner resolution
  (about 112 x 112 um).
- `<panel>-<letter>-context.png`: a 3 x 3 tile neighbourhood at about 0.49 um per
  pixel with the tile outlined in black.

Rate the panel as a whole, looking at all its tiles. Fill one row per panel in your
rating sheet with exactly one of the allowed values per column
(`concept-dictionary.json`). Rate panels in the order of the sheet. Do not skip,
reorder or rename panels, and do not consult other readers. The panels come from
different slides and were chosen by a fixed rule; nothing about the selection,
the slide or any test result is given, and none should be inferred.

Use `not_assessable` when no tumour is shown or the feature cannot be judged. Put
any uncertainty in `note`. Return the completed sheet unchanged in format.
"""


# ------------------------------------------------------------------ inputs


def file_digest(path: Path) -> str:
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def verified_contributions(root: Path, manifest_sha256: str) -> dict[str, Path]:
    """Contribution files, verified against the pinned contributions manifest."""
    if not re.fullmatch(r"[a-f0-9]{64}", manifest_sha256 or ""):
        raise ValueError("Pin the verified E613 contributions manifest first")
    manifest_path = root / "manifest.json"
    if file_digest(manifest_path) != manifest_sha256:
        raise ValueError("The E613 contributions manifest differs from its pin")
    manifest = json.loads(manifest_path.read_bytes())
    if manifest.get("experiment") != EXPERIMENT:
        raise ValueError("The contributions manifest is not an E613 output")
    paths = {}
    for name in CONTRIBUTION_FILES:
        path = root / name
        if manifest["artifacts"].get(name) != file_digest(path):
            raise ValueError(f"{name} differs from the contributions manifest")
        paths[name] = path
    return paths


def training_scores(path: Path):
    """Replayed E563 grouped OOF scores, assay index and family of training slides."""
    import pyarrow.parquet as pq

    table = pq.read_table(path).to_pydict()
    rows = [i for i, split in enumerate(table["split"]) if split == "train"]

    def pick(name, dtype):
        return np.array([table[name][i] for i in rows], dtype=dtype)

    return (
        pick("slide_id", str),
        pick("e563_score", np.float64),
        pick("assay_index", np.float64),
        pick("family", str),
    )


def slide_tiles(path: Path, slides) -> dict[str, SlideTiles]:
    """Per-tile contributions of the requested slides, in stored x-then-y order."""
    import pyarrow as pa
    import pyarrow.compute as pc
    import pyarrow.parquet as pq

    columns = ["slide_id", "x", "y", "cluster", "effect", "contribution", "top_rank"]
    table = pq.read_table(path, columns=columns)
    ids = pc.cast(table["slide_id"], pa.string())
    table = table.filter(pc.is_in(ids, value_set=pa.array(sorted(slides))))
    frame = {name: table[name].to_numpy() for name in columns[1:]}
    owners = pc.cast(table["slide_id"], pa.string()).to_numpy(zero_copy_only=False)
    result = {}
    for slide in sorted(slides):
        rows = np.flatnonzero(owners == slide)
        if not len(rows):
            raise ValueError("A review slide has no stored tile contributions")
        result[slide] = SlideTiles(
            np.column_stack((frame["x"][rows], frame["y"][rows])).astype(np.int64),
            frame["cluster"][rows].astype(np.int64),
            frame["effect"][rows].astype(np.float64),
            frame["contribution"][rows].astype(np.float64),
            frame["top_rank"][rows].astype(np.int64),
        )
    return result


# ------------------------------------------------------------------ selection


@dataclass
class SlideTiles:
    xy: np.ndarray
    clusters: np.ndarray
    effects: np.ndarray
    contributions: np.ndarray
    top_rank: np.ndarray


def hash_hex(*parts) -> str:
    return hashlib.sha256(":".join(str(part) for part in parts).encode()).hexdigest()


def tile_keys(prefix: str, slide: str, xy: np.ndarray) -> np.ndarray:
    """Seeded per-tile sort keys that depend on the coordinates, not the row order."""
    return np.array(
        [hash_hex(SEED, prefix, slide, int(x), int(y)) for x, y in xy], dtype="<U64"
    )


def select_slides(ids, scores, target, families, count=None):
    """Extreme OOF predictions, one slide per family, and every strong high-risk miss.

    Every miss is kept, even two from one family. Miss families are kept out of the
    predicted-high and predicted-low lists, so each reviewed slide has one role and
    no family spans two roles.
    """
    count = PREDICTED_SLIDES if count is None else count
    misses = np.flatnonzero((target <= -STRONG) & (scores >= 0))
    ties = np.array([hash_hex(SEED, "slide", slide) for slide in ids])

    def take(values, excluded_rows, excluded_families):
        chosen, used = [], set(excluded_families)
        for row in np.lexsort((ties, values)):
            if int(row) in excluded_rows or families[row] in used:
                continue
            chosen.append(int(row))
            used.add(families[row])
            if len(chosen) == count:
                break
        return chosen

    missed = {families[r] for r in misses.tolist()}
    high = take(scores, set(misses.tolist()), missed)
    low = take(-scores, set(misses.tolist()), missed | {families[r] for r in high})
    return {HIGH: high, LOW: low, MISS: misses.tolist()}


def stratified_pick(slide, cluster, rows, tiles: SlideTiles, size=PANEL_TILES):
    """One seeded tile from each of up to ``size`` contribution-rank strata."""
    xy = tiles.xy[rows]
    ordered = rows[np.lexsort((xy[:, 1], xy[:, 0], -np.abs(tiles.effects[rows])))]
    picks = []
    for stratum in np.array_split(ordered, min(size, len(ordered))):
        keys = tile_keys(f"panel:{cluster}", slide, tiles.xy[stratum])
        picks.append(int(stratum[np.argmin(keys)]))
    return np.array(picks, dtype=np.int64)


def slide_panels(slide, direction, tiles: SlideTiles, clusters):
    """The clusters whose top-100 tiles push the index hardest in ``direction``."""
    top = tiles.top_rank >= 0
    sums = np.bincount(
        tiles.clusters[top], weights=tiles.contributions[top], minlength=clusters
    )
    present = np.bincount(tiles.clusters[top], minlength=clusters) > 0
    sign = -1.0 if direction == HIGH else 1.0
    candidates = np.flatnonzero(present & (sign * sums > 0))
    ranked = candidates[np.lexsort((candidates, -sign * sums[candidates]))]
    panels = []
    for position, cluster in enumerate(ranked[:PANELS_PER_SLIDE]):
        rows = np.flatnonzero(top & (tiles.clusters == cluster))
        panels.append(
            {
                "role": direction,
                "cluster": int(cluster),
                "panel_rank": position + 1,
                "cluster_top_tiles": len(rows),
                "cluster_top_contribution": float(sums[cluster]),
                "rows": stratified_pick(slide, int(cluster), rows, tiles),
            }
        )
    return panels


def control_panel(slide, tiles: SlideTiles, exclude, size):
    """Random same-slide tiles, matched in count, outside the slide's shown tiles."""
    candidates = np.setdiff1d(np.arange(len(tiles.xy)), exclude)
    if size <= 0 or len(candidates) < size:
        return None
    keys = tile_keys("control", slide, tiles.xy[candidates])
    rows = candidates[np.argsort(keys, kind="stable")[:size]]
    return {
        "role": CONTROL,
        "cluster": None,
        "panel_rank": 1,
        "cluster_top_tiles": None,
        "cluster_top_contribution": None,
        "rows": rows[np.lexsort((tiles.xy[rows, 1], tiles.xy[rows, 0]))],
    }


def panel_code(slide, role, cluster):
    return "P" + hash_hex(SEED, "code", slide, role, cluster)[:10].upper()


def canonical(tiles: SlideTiles) -> SlideTiles:
    """Tiles in x-then-y order, so sums and picks do not depend on stored order."""
    order = np.lexsort((tiles.xy[:, 1], tiles.xy[:, 0]))
    return SlideTiles(
        tiles.xy[order],
        tiles.clusters[order],
        tiles.effects[order],
        tiles.contributions[order],
        tiles.top_rank[order],
    )


def build_selection(ids, scores, target, families, tiles_by_slide, clusters):
    """Panels with opaque codes, their tiles and the 20% second-reader subset."""
    chosen = select_slides(ids, scores, target, families)
    panels = []
    for role in (HIGH, LOW, MISS):
        direction = HIGH if role == HIGH else LOW
        for row in chosen[role]:
            slide = str(ids[row])
            tiles = canonical(tiles_by_slide[slide])
            found = slide_panels(slide, direction, tiles, clusters)
            for panel in found:
                panel["role"] = role
            if role != MISS and found:
                shown = np.concatenate([panel["rows"] for panel in found])
                control = control_panel(slide, tiles, shown, len(found[0]["rows"]))
                if control is not None:
                    found.append(control)
            for panel in found:
                rows = panel.pop("rows")
                panel.update(
                    code=panel_code(slide, panel["role"], panel["cluster"]),
                    slide_id=slide,
                    slide_score=float(scores[row]),
                    assay_index=float(target[row]),
                    tiles=[
                        {
                            "x": int(tiles.xy[i, 0]),
                            "y": int(tiles.xy[i, 1]),
                            "cluster": int(tiles.clusters[i]),
                            "effect": float(tiles.effects[i]),
                            "contribution": float(tiles.contributions[i]),
                            "top_rank": int(tiles.top_rank[i]),
                        }
                        for i in rows
                    ],
                )
                panels.append(panel)
    codes = [panel["code"] for panel in panels]
    if len(set(codes)) != len(codes):
        raise ValueError("Panel codes collide")
    for role in ROLES:
        members = sorted(
            (p for p in panels if p["role"] == role),
            key=lambda p: hash_hex(SEED, "second", p["code"]),
        )
        subset = round(SECOND_READER_FRACTION * len(members))
        for position, panel in enumerate(members):
            panel["second_reader"] = position < subset
    panels.sort(key=lambda p: p["code"])
    return {
        "seed": SEED,
        "clusters": clusters,
        "rule": {
            "top_tiles_per_slide": TOP_TILES,
            "panels_per_slide": PANELS_PER_SLIDE,
            "tiles_per_panel": PANEL_TILES,
            "predicted_slides_per_side": PREDICTED_SLIDES,
            "second_reader_fraction": SECOND_READER_FRACTION,
        },
        "slides": {role: len(rows) for role, rows in chosen.items()},
        "panels": panels,
    }


def selection_summary(selection):
    """Counts only: no codes, scores or slide identifiers."""
    result = {"slides": selection["slides"], "roles": {}}
    for role in ROLES:
        members = [p for p in selection["panels"] if p["role"] == role]
        labels = np.array(
            [p["cluster"] for p in members if p["cluster"] is not None], dtype=np.int64
        )
        result["roles"][role] = {
            "panels": len(members),
            "tiles_shown": sum(len(p["tiles"]) for p in members),
            "second_reader_panels": sum(p["second_reader"] for p in members),
            "panels_per_cluster": np.bincount(
                labels, minlength=selection["clusters"]
            ).tolist(),
        }
    result["panels"] = len(selection["panels"])
    result["tiles_shown"] = sum(len(p["tiles"]) for p in selection["panels"])
    return result


def freeze_selection(paths, expected_misses):
    """The fixed review selection from the verified contribution files."""
    with np.load(paths["dictionary.npz"], allow_pickle=False) as dictionary:
        clusters = int(dictionary["centroids"].shape[0])
    ids, scores, target, families = training_scores(
        paths["slide-scores.private.parquet"]
    )
    chosen = select_slides(ids, scores, target, families)
    if len(chosen[MISS]) != expected_misses:
        raise ValueError("The strong high-risk miss count differs from E563")
    slides = {str(ids[row]) for rows in chosen.values() for row in rows}
    tiles = slide_tiles(paths["tile-contributions.private.parquet"], slides)
    return build_selection(ids, scores, target, families, tiles, clusters)


def selection_manifest(path: Path) -> dict:
    """Load a frozen selection manifest and check its canonical digest."""
    manifest = json.loads(path.read_text())
    body = {key: value for key, value in manifest.items() if key != "digest"}
    digest = hashlib.sha256(
        json.dumps(body, sort_keys=True, allow_nan=False).encode()
    ).hexdigest()
    if manifest.get("digest") != digest or digest != CM5_SELECTION_DIGEST:
        raise ValueError("The L1 CM5 selection manifest differs from its pin")
    if manifest.get("level") != 1:
        raise ValueError("Expected the level-1 CM5 selection")
    return manifest


def download_selection(work: Path):
    """Fetch the pinned selection manifest and frozen tile tables from MLflow."""
    from mlflow.artifacts import download_artifacts

    paths = {}
    for name in ("manifest.json", "frozen.tar.gz"):
        paths[name] = Path(
            download_artifacts(
                run_id=CM5_SELECTION_RUN,
                artifact_path=f"selection/{name}",
                dst_path=str(work),
            )
        )
    return selection_manifest(paths["manifest.json"]), paths["frozen.tar.gz"]


def frozen_coordinates(archive: Path, slides: set[str]) -> dict[str, set]:
    """Tile coordinates of the requested slides from the frozen selection tables."""
    import pyarrow as pa
    import pyarrow.parquet as pq

    found = {}
    with tarfile.open(archive, "r:gz") as contents:
        for member in contents:
            name = PurePosixPath(member.name)
            if (
                member.isfile()
                and len(name.parts) >= 2
                and name.parts[-2] == "tiles"
                and name.suffix == ".parquet"
                and name.stem in slides
            ):
                data = contents.extractfile(member).read()
                table = pq.read_table(pa.BufferReader(data), columns=["x", "y"])
                found[name.stem] = set(
                    zip(table["x"].to_pylist(), table["y"].to_pylist(), strict=True)
                )
    if set(found) != slides:
        raise ValueError("The frozen selection lacks tile tables for review slides")
    return found


def slide_geometry(manifest: dict, slides: set[str]) -> dict[str, dict]:
    """WSI path, level and tile extent of every review slide."""
    rows = {
        row["slide_id"]: row for row in manifest["slides"] if row["slide_id"] in slides
    }
    if set(rows) != slides:
        raise ValueError("The frozen selection lacks review slides")
    geometry = {}
    for slide, row in rows.items():
        path = Path(row["path"])
        if (
            not any(path.is_relative_to(root) for root in WSI_ROOTS)
            or ".." in path.parts
        ):
            raise ValueError("A review WSI lies outside the mounted WSI roots")
        if row["split"] != "train":
            raise ValueError("Only training slides are reviewed")
        if row["tile_extent_x"] != row["tile_extent_y"]:
            raise ValueError("Expected square tiles")
        if expected := row.get("source_stat"):
            stat = path.stat()
            if [stat.st_size, stat.st_mtime_ns] != expected:
                raise ValueError("A review WSI changed after tiling")
        geometry[slide] = {
            "path": str(path),
            "level": int(row["level"]),
            "extent": int(row["tile_extent_x"]),
        }
    return geometry


# ------------------------------------------------------------------ pixels


def open_slide(path: str):
    from ratiopath.openslide import OpenSlide

    return OpenSlide(path)


def read_errors() -> tuple:
    """Decoding errors that trigger the recorded fallback reads."""
    try:
        from openslide import OpenSlideError
    except ImportError:  # pragma: no cover - the Job always installs openslide
        return (OSError,)
    return (OpenSlideError, OSError)


class FreshReader:
    """A slide handle that is reopened after every decoding error.

    OpenSlide keeps the first read error on its handle and fails every later
    call, so the fallback reads, and the next tiles of the same slide, need a
    fresh handle. Geometry and properties are read once, at the first open.
    """

    def __init__(self, path: str, opener=open_slide):
        self.path, self.opener = path, opener
        self.handle = opener(path)
        self.level_downsamples = tuple(float(d) for d in self.handle.level_downsamples)
        self.properties = dict(getattr(self.handle, "properties", {}))
        self.reopens = 0

    def _call(self, name: str, *args):
        try:
            return getattr(self.handle, name)(*args)
        except read_errors():
            self.close()
            self.handle = self.opener(self.path)
            self.reopens += 1
            raise

    def read_region(self, location, level, size):
        return self._call("read_region", location, level, size)

    def read_tile(self, x, y, width, height, level):
        return self._call("read_tile", x, y, width, height, level)

    def close(self) -> None:
        close = getattr(self.handle, "close", None)
        if close is not None:
            close()

    def __enter__(self):
        return self

    def __exit__(self, *args):
        self.close()
        return False


def render_tile(reader, x: int, y: int, level: int, extent: int):
    """The exact footprint at level 0 and an outlined context view at ``level``.

    A source block that fails to decode does not stop the packet. The footprint
    falls back to the recorded tile level, the pixels the encoder saw, and the
    context to the next coarser level resized to the same view. The selection is
    unchanged and every fallback is recorded in ``tile-scale.json``.
    """
    from PIL import Image, ImageDraw

    errors = read_errors()
    downsample = float(reader.level_downsamples[level])
    x0, y0 = int(x * downsample), int(y * downsample)  # read_tile's truncation
    side = max(1, math.ceil(extent * downsample))
    hires_source = "level_0"
    try:
        hires = reader.read_region((x0, y0), 0, (side, side))
        hires = Image.alpha_composite(
            Image.new("RGBA", hires.size, (255, 255, 255, 255)), hires.convert("RGBA")
        ).convert("RGB")
    except errors:
        hires_source = "recorded_level"
        hires = Image.fromarray(reader.read_tile(x, y, extent, extent, level))
        side = extent
    if hires.size[0] > MAX_HIRES_SIDE:
        hires = hires.resize((MAX_HIRES_SIDE, MAX_HIRES_SIDE), Image.Resampling.LANCZOS)
    margin = extent * (CONTEXT_TILES - 1) // 2
    cx, cy = max(0, x - margin), max(0, y - margin)
    width = extent * CONTEXT_TILES
    context_source = "recorded_level"
    try:
        context = Image.fromarray(reader.read_tile(cx, cy, width, width, level))
    except errors:
        if level + 1 >= len(reader.level_downsamples):
            raise
        context_source = "next_coarser_level"
        factor = float(reader.level_downsamples[level + 1]) / downsample
        coarse = reader.read_tile(
            int(cx / factor),
            int(cy / factor),
            max(1, math.ceil(width / factor)),
            max(1, math.ceil(width / factor)),
            level + 1,
        )
        context = Image.fromarray(coarse).resize(
            (width, width), Image.Resampling.LANCZOS
        )
    left, top = x - cx, y - cy
    ImageDraw.Draw(context).rectangle(
        (left, top, left + extent - 1, top + extent - 1), outline=OUTLINE, width=2
    )
    sources = {"hires_source": hires_source, "context_source": context_source}
    mpp = {"hires_um_per_px": None, "context_um_per_px": None, **sources}
    properties = getattr(reader, "properties", {})
    if "openslide.mpp-x" in properties:
        base = float(properties["openslide.mpp-x"])
        hires_level_scale = 1.0 if hires_source == "level_0" else downsample
        mpp = {
            "hires_um_per_px": base * hires_level_scale * (side / hires.size[0]),
            "context_um_per_px": base * downsample,
            **sources,
        }
    return hires, context, mpp


def tile_letters(panel: dict) -> list[str]:
    """Letters in a seeded order unrelated to contribution rank or position."""
    order = sorted(
        range(len(panel["tiles"])),
        key=lambda i: hashlib.sha256(
            f"{SEED}:letter:{panel['code']}:{i}".encode()
        ).hexdigest(),
    )
    letters = [""] * len(order)
    for position, index in enumerate(order):
        letters[index] = LETTERS[position]
    return letters


# ------------------------------------------------------------------ packet


def write_csv(path: Path, fields, rows) -> None:
    with path.open("w", newline="", encoding="utf-8") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(fields))
        writer.writeheader()
        writer.writerows(rows)


def build_packet(selection, geometry, coordinates, stage: Path, opener=open_slide):
    """Write the blinded packet, the role table and the private key into ``stage``."""
    packet, custody = stage / "packet", stage / "custody"
    (packet / "panels").mkdir(parents=True)
    custody.mkdir()
    panels = sorted(selection["panels"], key=lambda p: p["code"])
    roles, key, scales = [], [], {}
    by_slide = {}
    for panel in panels:
        by_slide.setdefault(panel["slide_id"], []).append(panel)
    for slide in sorted(by_slide):
        spec = geometry[slide]
        with FreshReader(spec["path"], opener) as reader:
            for panel in by_slide[slide]:
                folder = packet / "panels" / panel["code"]
                folder.mkdir()
                for letter, tile in zip(
                    tile_letters(panel), panel["tiles"], strict=True
                ):
                    if (tile["x"], tile["y"]) not in coordinates[slide]:
                        raise ValueError("A review tile is not in the frozen selection")
                    hires, context, mpp = render_tile(
                        reader, tile["x"], tile["y"], spec["level"], spec["extent"]
                    )
                    stem = f"{panel['code']}-{letter}"
                    hires.save(folder / f"{stem}-hires.png", optimize=False)
                    context.save(folder / f"{stem}-context.png", optimize=False)
                    scales[stem] = mpp
                    key.append(
                        {
                            "panel_code": panel["code"],
                            "tile": letter,
                            "slide_id": slide,
                            "x": tile["x"],
                            "y": tile["y"],
                            "level": spec["level"],
                            "role": panel["role"],
                            "cluster": tile["cluster"],
                            "contribution": tile["contribution"],
                            "top_rank": tile["top_rank"],
                        }
                    )
    for panel in panels:
        roles.append(
            {
                "panel_code": panel["code"],
                "role": panel["role"],
                "cluster": "" if panel["cluster"] is None else panel["cluster"],
                "panel_rank": panel["panel_rank"],
                "tiles_shown": len(panel["tiles"]),
                "second_reader": int(panel["second_reader"]),
            }
        )
    blank = dict.fromkeys(SHEET_FIELDS, "")
    write_csv(
        packet / "rating-sheet-reader-1.csv",
        SHEET_FIELDS,
        [blank | {"panel_code": p["code"]} for p in panels],
    )
    second = sorted(
        (p for p in panels if p["second_reader"]),
        key=lambda p: hashlib.sha256(
            f"{SEED}:reader2:{p['code']}".encode()
        ).hexdigest(),
    )
    write_csv(
        packet / "rating-sheet-reader-2.csv",
        SHEET_FIELDS,
        [blank | {"panel_code": p["code"]} for p in second],
    )
    (packet / "concept-dictionary.json").write_text(
        json.dumps(
            {"values": CONCEPTS, "definitions": DEFINITIONS}, indent=2, sort_keys=True
        )
        + "\n"
    )
    (packet / "tile-scale.json").write_text(
        json.dumps(scales, indent=2, sort_keys=True) + "\n"
    )
    (packet / "README.md").write_text(README)
    write_csv(custody / "panel-roles.csv", roles[0].keys(), roles)
    key.sort(key=lambda row: (row["panel_code"], row["tile"]))
    write_csv(custody / "panel-key.private.csv", key[0].keys(), key)
    return {
        "panels": len(panels),
        "second_reader_panels": len(second),
        "tiles": len(key),
        "images": 2 * len(key),
        "slides": len(by_slide),
        "read_fallbacks": {
            "hires_from_recorded_level": sum(
                1 for s in scales.values() if s["hires_source"] != "level_0"
            ),
            "context_from_next_coarser_level": sum(
                1 for s in scales.values() if s["context_source"] != "recorded_level"
            ),
        },
        "roles": {
            role: sum(1 for p in panels if p["role"] == role)
            for role in sorted({p["role"] for p in panels})
        },
    }


def run(
    config, output: Path, scratch: Path, fetch=download_selection, opener=open_slide
):
    if output.exists() or not output.parent.is_dir() or not scratch.is_dir():
        raise ValueError(
            "Use a new output and an existing parent and scratch directory"
        )
    started = perf_counter()
    paths = verified_contributions(
        Path(config["contributions_root"]), config["contributions_manifest_sha256"]
    )
    # The selection is frozen from scores and contributions before any pixel is read.
    selection = freeze_selection(paths, config["expected_strong_high_risk_misses"])
    slides = {panel["slide_id"] for panel in selection["panels"]}
    manifest, archive = fetch(scratch)
    geometry = slide_geometry(manifest, slides)
    coordinates = frozen_coordinates(archive, slides)
    with TemporaryDirectory(prefix=".e613-packet-", dir=output.parent) as temp:
        stage = Path(temp) / "result"
        stage.mkdir(mode=0o700)
        summary = build_packet(selection, geometry, coordinates, stage, opener)
        (stage / "custody" / "review-selection.private.json").write_text(
            json.dumps(selection, indent=2, sort_keys=True, allow_nan=False) + "\n"
        )
        files = sorted(p for p in stage.rglob("*") if p.is_file())
        write_manifest = {
            "experiment": EXPERIMENT,
            "contributions_manifest_sha256": config["contributions_manifest_sha256"],
            "cm5_selection_digest": CM5_SELECTION_DIGEST,
            "files": {str(p.relative_to(stage)): file_digest(p) for p in files},
        }
        (stage / "manifest.json").write_text(
            json.dumps(write_manifest, indent=2, sort_keys=True) + "\n"
        )
        packet_files = {
            name: digest
            for name, digest in write_manifest["files"].items()
            if name.startswith("packet/")
        }
        packet_digest = hashlib.sha256(
            json.dumps(packet_files, sort_keys=True).encode()
        ).hexdigest()
        manifest_sha = file_digest(stage / "manifest.json")
        stage.rename(output)
    return {
        "experiment": EXPERIMENT,
        "selection": selection_summary(selection),
        "packet": summary,
        "packet_files_sha256": packet_digest,
        "manifest_sha256": manifest_sha,
        "elapsed_seconds": perf_counter() - started,
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--scratch", type=Path, required=True)
    args = parser.parse_args()
    os.umask(0o077)
    result = run(json.loads(args.config.read_bytes()), args.output, args.scratch)
    print(json.dumps(result, allow_nan=False, sort_keys=True), flush=True)


if __name__ == "__main__":
    main()
