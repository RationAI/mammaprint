"""Draw xOpat tile-removal maps for the E559 edge-fixed ridge arms on one slide.

Refits the full, edge-gated and erased alpha=100 ridges from the E559 slide means
(checked against E559's validation scores), scores the slide's tiles and writes
graded OME-TIFF masks of how removing each tile moves the predicted index. For a
mean model the removal effect is exact: (prediction - s_i) / (n - 1). Masks paint
each tile's central stride cell, so the 50% tile overlap does not double-count.
"""

from __future__ import annotations

import argparse
import json
import math
from pathlib import Path
from uuid import NAMESPACE_URL, uuid5

import numpy as np
import pandas as pd
import tifffile

from ml.explainability.tile_removal_viewer import SlideGeometry
from scripts.ml import run_e555_edge_reliance as e555
from scripts.ml.run_l2_cm5_assay_weighting import fit_weighted


ARMS = ("full", "edge200_outer", "erased")
EDGE_UM = 200.0
PARITY_TOLERANCE = 1e-5
SCALE_QUANTILE = 0.995
TILE = 256


def fit(x: np.ndarray, target: np.ndarray) -> tuple[np.ndarray, float]:
    x = x.astype(np.float64)
    return fit_weighted(x, x @ x.T, target, np.ones(len(x)))


def heads(e559: Path) -> tuple[dict, dict]:
    """Deployment heads fitted on all training slides, after an E559 parity check."""
    means = np.load(e559 / "means.npz")
    train = pd.read_csv(e559 / "slides_train.csv")
    val = pd.read_csv(e559 / "slides_val.csv")
    if not (
        (means["train_ids"] == train["slide"].to_numpy()).all()
        and (means["val_ids"] == val["slide"].to_numpy()).all()
    ):
        raise ValueError("E559 means and slide tables are out of order")
    target = train["target"].to_numpy(np.float64)
    purged = ~train["family"].isin(set(val["family"])).to_numpy()
    parity, fitted = {}, {}
    for arm in ARMS:
        x = means[f"train_{arm}"]
        coef, bias = fit(x[purged], target[purged])
        replay = means[f"val_{arm}"].astype(np.float64) @ coef + bias
        parity[arm] = float(np.max(np.abs(replay - val[f"score_{arm}"].to_numpy())))
        if parity[arm] > PARITY_TOLERANCE:
            raise ValueError(f"{arm}: validation replay differs by {parity[arm]:.3g}")
        fitted[arm] = fit(x, target)
    return fitted, parity


def slide_tiles(bag: Path, scan: Path, stem: str):
    frame = pd.read_parquet(bag)
    xy = frame[["x", "y"]].to_numpy(np.int64)
    x = np.stack(frame["embedding"].to_numpy()).astype(np.float32)
    slides = pd.read_parquet(scan / "slides.parquet")
    row = slides[slides["path"].map(lambda p: Path(p).stem) == stem]
    if len(row) != 1:
        raise ValueError(f"Expected one threshold-scan slide row for {stem}")
    row = row.iloc[0]
    rows = pd.read_parquet(
        scan / "tiles.parquet", columns=["x", "y"], filters=[("slide_id", "=", row.id)]
    )
    outer, _ = e555.edge_distances(
        rows.to_numpy(np.int64), xy, int(row.stride_x), float(row.mpp_x)
    )
    geometry = SlideGeometry(
        int(row.extent_x),
        int(row.extent_y),
        round(int(row.extent_x) * float(row.downsample)),
        round(int(row.extent_y) * float(row.downsample)),
        float(row.downsample),
        float(row.mpp_x),
        float(row.mpp_y),
        int(row.level),
    )
    return x, xy, outer, int(row.stride_x), int(row.tile_extent_x), geometry


def write_graded(
    path: Path, cells: np.ndarray, values: np.ndarray, geometry: SlideGeometry
) -> None:
    """Graded uint8 OME-TIFF pyramid; each cell (x0, y0, x1, y1) takes its value."""
    canvas = np.zeros((geometry.height, geometry.width), dtype=np.uint8)
    for (x0, y0, x1, y1), value in zip(cells.tolist(), values.tolist(), strict=True):
        canvas[y0:y1, x0:x1] = np.maximum(canvas[y0:y1, x0:x1], value)
    factors = [1]
    while math.ceil(max(geometry.width, geometry.height) / factors[-1]) > TILE:
        factors.append(factors[-1] * 2)
    path.parent.mkdir(parents=True, exist_ok=True)
    with tifffile.TiffWriter(path, bigtiff=True, ome=True) as writer:
        for i, factor in enumerate(factors):
            level = canvas[::factor, ::factor]
            metadata = {
                "axes": "YX",
                "UUID": str(uuid5(NAMESPACE_URL, "mammaprint:" + path.name)),
                "PhysicalSizeX": geometry.mpp_x,
                "PhysicalSizeY": geometry.mpp_y,
                "PhysicalSizeXUnit": "µm",
                "PhysicalSizeYUnit": "µm",
            }
            writer.write(
                level,
                photometric="minisblack",
                tile=(TILE, TILE),
                compression="zlib",
                subifds=len(factors) - 1 if i == 0 else None,
                subfiletype=1 if i else 0,
                metadata=metadata if i == 0 else None,
            )


def render(e559: Path, bag: Path, scan: Path, stem: str, out: Path) -> dict:
    fitted, parity = heads(e559)
    eraser = e555.Eraser(**dict(np.load(e559 / "eraser.npz")))
    x, xy, outer, stride, extent, geometry = slide_tiles(bag, scan, stem)
    edge = outer <= EDGE_UM
    inputs = {
        "full": (x, np.ones(len(x), bool)),
        "edge200_outer": (x[~edge], ~edge),
        "erased": (eraser(x), np.ones(len(x), bool)),
    }
    effects, summary = {}, {}
    for arm, (features, kept) in inputs.items():
        coef, bias = fitted[arm]
        scores = features.astype(np.float64) @ coef + bias
        prediction = float(scores.mean())
        removal = (prediction - scores) / (len(scores) - 1)
        effects[arm] = (removal, kept)
        stats = e555.loo_summary(-removal, edge[kept])
        summary[arm] = {
            "prediction": prediction,
            "tiles": int(kept.sum()),
            "edge_abs_removal_share": stats["edge_abs_loo_share"],
            "top1pct_lowering_at_edge": stats["top1pct_lowering_at_edge"],
            "top1pct_raising_at_edge": stats["top1pct_raising_at_edge"],
        }
    scale = float(
        np.quantile(
            np.abs(np.concatenate([r for r, _ in effects.values()])), SCALE_QUANTILE
        )
    )
    offset = (extent - stride) // 2
    cells = np.hstack((xy + offset, xy + offset + stride))
    cells = np.minimum(cells, [geometry.width, geometry.height] * 2)
    files = {}
    for arm, (removal, kept) in effects.items():
        level = np.clip(np.rint(255 * np.abs(removal) / scale), 1, 255).astype(np.uint8)
        for sign, name in ((1, "raises"), (-1, "lowers")):
            chosen = sign * removal > 0
            path = out / f"{stem}_{arm}_removal_{name}.ome.tif"
            write_graded(path, cells[kept][chosen], level[chosen], geometry)
            files[f"{arm}_{name}"] = path.name
    for name, chosen in (("kept", ~edge), ("dropped_edge", edge)):
        path = out / f"{stem}_edge200_{name}.ome.tif"
        write_graded(
            path, cells[chosen], np.full(chosen.sum(), 255, np.uint8), geometry
        )
        files[name] = path.name
    result = {
        "slide": stem,
        "edge_um": EDGE_UM,
        "tiles": len(x),
        "edge_tiles": int(edge.sum()),
        "validation_replay_max_abs_delta": parity,
        "intensity_scale_abs_removal_at_255": scale,
        "arms": summary,
        "files": files,
    }
    (out / f"{stem}_summary.json").write_text(json.dumps(result, indent=2) + "\n")
    return result


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--e559", type=Path, required=True, help="E559 output folder")
    parser.add_argument(
        "--bag", type=Path, required=True, help="Slide embedding parquet"
    )
    parser.add_argument(
        "--scan", type=Path, required=True, help="L2 threshold-scan folder"
    )
    parser.add_argument("--slide", required=True)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    print(
        json.dumps(
            render(args.e559, args.bag, args.scan, args.slide, args.out), indent=2
        )
    )


if __name__ == "__main__":
    main()
