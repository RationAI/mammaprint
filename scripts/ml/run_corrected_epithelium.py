"""Run an archived H1 L1 CM5 worker on corrected epithelium scores.

The archived ``epithelium_overlap`` counts every nonzero heatmap pixel as
epithelium, although the heatmaps store probability * 255. This entry point
leaves the original worker unchanged and replaces that one column, tile by tile,
with a pinned score. The config names the worker, the rerun ID and the scores.
"""

import argparse
import importlib
import json
from pathlib import Path

import numpy as np
import pyarrow as pa
import pyarrow.parquet as pq

from scripts.ml.pool_magnification_masks import Archive
from scripts.ml.run_l1_mask_pool_ridge import check_file


COLUMN = "epithelium_overlap"
# Fraction of tile pixels with probability above 0.5, and mean tile probability.
SCORES = ("epithelium_area_p50", "epithelium_mean_probability")


def load_scores(spec):
    """Index the pinned scores as slide -> (coordinates, values)."""
    if spec["column"] not in SCORES:
        raise ValueError(f"Expected one of {SCORES}")
    bags = {}
    for source in spec["files"].values():
        table = pq.read_table(
            check_file(source), columns=["slide_id", "x", "y", spec["column"]]
        ).combine_chunks()
        if any(column.null_count for column in table.columns):
            raise ValueError("Corrected epithelium scores contain nulls")
        xy = np.column_stack([table[key].to_numpy() for key in ("x", "y")])
        values = table[spec["column"]].to_numpy().astype(np.float64)
        if not np.isfinite(values).all() or ((values < 0) | (values > 1)).any():
            raise ValueError("Expected corrected epithelium scores in [0, 1]")
        slides, codes = np.unique(table["slide_id"].to_numpy(), return_inverse=True)
        order = np.lexsort((xy[:, 1], xy[:, 0], codes))
        bounds = np.flatnonzero(np.diff(codes[order])) + 1
        for slide, rows in zip(slides, np.split(order, bounds), strict=True):
            if slide in bags:
                raise ValueError("A slide has corrected scores in two splits")
            bags[slide] = xy[rows], values[rows]
    return bags


def correct_table(table, slide, bags):
    """Replace the archived column after an exact match on tile coordinates."""
    if slide not in bags:
        raise ValueError("A slide has no corrected epithelium scores")
    scored_xy, values = bags[slide]
    xy = np.column_stack([table[key].to_numpy() for key in ("x", "y")])
    order = np.lexsort((xy[:, 1], xy[:, 0]))
    if not np.array_equal(xy[order], scored_xy):
        raise ValueError("Corrected scores do not cover the archived tiles")
    corrected = np.empty(len(xy), dtype=np.float64)
    corrected[order] = values
    index = table.schema.get_field_index(COLUMN)
    if index < 0:
        raise ValueError(f"Missing or ambiguous {COLUMN} field")
    return table.set_column(index, COLUMN, pa.array(corrected))


def install(bags):
    """Correct every archive read that asks for the epithelium column."""
    read = Archive.table

    def table(self, slide_id, scratch, columns):
        archived = read(self, slide_id, scratch, columns)
        if COLUMN not in columns:
            return archived
        return correct_table(archived, slide_id, bags)

    Archive.table = table


def main():
    parser = argparse.ArgumentParser(description=__doc__, add_help=False)
    parser.add_argument("--config", type=Path, required=True)
    config = json.loads(parser.parse_known_args()[0].config.read_bytes())
    worker = importlib.import_module(config["rerun"]["worker"])
    worker.EXPERIMENT = config["rerun"]["experiment"]
    install(load_scores(config["epithelium_scores"]))
    # The worker parses the same command line, including its own options.
    worker.main()


if __name__ == "__main__":
    main()
