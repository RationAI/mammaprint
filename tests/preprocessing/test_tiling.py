"""Tile scores of the tiling pipeline, without Ray workers or mask files."""

import sys
import types
from unittest.mock import patch

import pandas as pd
import pytest


class Frame:
    """Run the two Ray Dataset calls of ``add_tile_overlap`` on a DataFrame."""

    def __init__(self, frame):
        self.frame = frame

    def with_column(self, name, value, **_):
        return Frame(self.frame.assign(**{name: value}))

    def map_batches(self, function, **_):
        return Frame(function(self.frame.copy()))

    def drop_columns(self, columns):
        return Frame(self.frame.drop(columns=columns))


@pytest.fixture(scope="module")
def tiling():
    # ratiopath needs the OpenSlide library, which these tests do not use.
    names = ("ratiopath", "ratiopath.ray", "ratiopath.tiling", "ratiopath.tiling.utils")
    modules = {name: types.ModuleType(name) for name in names}
    modules[names[1]].read_slides = None
    modules[names[2]].grid_tiles = modules[names[2]].tile_overlay_overlap = None
    modules[names[3]].row_hash = None
    with pytest.MonkeyPatch.context() as patched:
        # Not patch.dict, which would also drop torch and break later imports of it.
        for name, module in modules.items():
            patched.setitem(sys.modules, name, module)
        patched.delitem(sys.modules, "preprocessing.tiling", raising=False)
        import preprocessing.tiling as tiling_module

        yield tiling_module
        del sys.modules["preprocessing.tiling"]


def scores(tiling, fractions, keep):
    with patch.object(tiling, "tile_overlay_overlap", lambda *_: pd.Series(fractions)):
        result = tiling.add_tile_overlap(
            Frame(pd.DataFrame(index=range(len(fractions)))), None, "mask", "s", keep
        )
    return result.frame["s"]


def test_faint_probability_is_not_epithelial_area(tiling):
    # Value fractions per tile as ratiopath reports them. Arrow fills absent keys with None.
    faint = {"0": 0.25, "1": 0.5, "127": 0.25, "128": None}
    strong = {"0": 0.25, "1": None, "127": 0.25, "128": 0.25, "255": 0.25}
    tiles = [faint, strong, {}, None]
    epithelium = scores(tiling, tiles, "p50")
    assert epithelium.tolist() == [0.0, 0.5, 0.0, 0.0]
    assert scores(tiling, [faint], "p50").dtype == "float64"
    assert scores(tiling, tiles, "nonzero").tolist() == [0.75, 0.75, 0.0, 0.0]
    assert scores(tiling, [strong], "mean")[0] == pytest.approx(510 / 4 / 255)


def test_pipeline_scores_epithelium_as_p50_area(tiling):
    calls = {}

    class Tiles:
        """Accept every pipeline step and stop once the cancer score is requested."""

        def __getattr__(self, _):
            return lambda *args, **kwargs: self

    def record(tiles, roi, path_col, overlap_col, keep, background="0"):
        calls[overlap_col] = keep
        if overlap_col == "cancer_overlap":
            raise RuntimeError("all scores requested")
        return tiles

    from omegaconf import OmegaConf

    config = OmegaConf.create(
        {
            "dataset": {
                "mlflow_uris": {"tissue_masks": None, "cancer_masks": "cancer"},
                "paths": {
                    "epithelium_masks": "/masks",
                    "qc_masks": "/qc",
                    "data_mapping": "mapping.csv",
                },
            },
            "mpp": 0.97,
            "tile_extent": 224,
            "stride": 112,
            **{
                f"{name}_threshold": 0.5
                for name in ("tissue", "blur", "folding", "residual")
            },
        }
    )
    mapping = pd.DataFrame({"path": ["a"], "type": ["A"], "mammaprint_index": [0.1]})
    main = tiling.main
    while hasattr(main, "__wrapped__"):
        main = main.__wrapped__
    with (
        patch.object(tiling, "add_tile_overlap", record),
        patch.object(tiling, "read_slides", lambda *args, **kwargs: Tiles()),
        patch.object(tiling, "download_artifacts", lambda uri: uri),
        patch.object(tiling.pd, "read_csv", lambda path: mapping),
        patch.object(tiling.ray, "is_initialized", lambda: True),
        pytest.raises(RuntimeError, match="all scores requested"),
    ):
        main(config, None)
    assert calls == {
        "tissue_overlap": "nonzero",
        "blur_overlap": "zero",
        "folding_overlap": "zero",
        "residual_overlap": "zero",
        "epithelium_overlap": "p50",
        "cancer_overlap": "mean",
    }
