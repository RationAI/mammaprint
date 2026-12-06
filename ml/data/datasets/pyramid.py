"""Multi-scale pyramid slide dataset over precomputed tile embeddings.

Each item is one slide's ``MultiScaleBag`` — a list of aligned regions across
pyramid levels, anchored on the coarsest level (largest ``mpp`` = largest level-0
footprint); finer tiles are gathered by containment via
:func:`~ml.data.datasets.alignment.align_regions`. A level's footprint in shared
level-0 pixels is ``tile_extent * mpp``.

Driven by a ``levels`` map — one entry per pyramid level, each a data card
(:class:`~ml.typing.LevelSpec`). ``uris`` is a ``split -> URI`` map: the split is
materialised into physically separate artifacts upstream, so the dataset selects
``uris[split]`` and loads a pure artifact (no split filtering here).

MULTILEVEL: this module (and everything it imports below the ``alignment`` line)
is the multi-scale half of the data layer. The single-level path
(:class:`~ml.data.datasets.single_scale.SingleScaleDataset`) never imports this,
so removing/commenting the multilevel files leaves single-level fully working.
"""

import logging
from collections.abc import Mapping
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from torch.utils.data import Dataset

from ml.data.datasets._sources import (
    available_slides,
    download_level_sources,
    load_labeled_slides,
    split_uri,
)
from ml.data.datasets.alignment import LevelTiles, align_regions
from ml.data.datasets.labels import LabelMode, get_label
from ml.typing import LevelSpec, MultiScaleSample, Region, SlideMetadata


logger = logging.getLogger(__name__)


class PyramidSlideDataset(Dataset[MultiScaleSample]):
    """Per-slide multi-scale bags aligned across pyramid levels.

    Args:
        split: Which split to load (``train``/``val``/``test``). Selects each level's
            per-split artifact URI; the artifact is already pure (split materialised
            upstream), so no split filter is applied here.
        levels: Level -> data card (two or more levels). Keys may be ``int`` or
            ``"L<level>"``/``"<level>"`` strings. Each card carries ``mpp``,
            ``tile_extent`` and ``uris`` (a ``split -> URI`` map).
        data_mapping: Label CSV path (source of type/index labels, joined by stem).
        label_mode: ``"type"`` (classification) or ``"index"`` (regression).
    """

    def __init__(
        self,
        split: str,
        levels: Mapping[str | int, LevelSpec],
        data_mapping: str | Path,
        label_mode: str = "type",
    ) -> None:
        if not levels:
            raise ValueError("levels must contain at least one pyramid level.")

        self.label_mode = LabelMode(label_mode)
        self.cards: dict[int, LevelSpec] = {
            int(k): v for k, v in levels.items()
        }

        sources = {
            lvl: split_uri(dict(card), "uris", split, lvl)
            for lvl, card in self.cards.items()
        }
        self.level_dirs = download_level_sources(sources)

        slides = load_labeled_slides(data_mapping, self.label_mode)
        present = available_slides(self.level_dirs)
        self.slides = slides[slides["name"].isin(present)].reset_index(drop=True)

    def _level_extent(self, level: int) -> int:
        """Tile footprint in shared level-0 pixels = tile_extent * mpp."""
        card = self.cards[level]
        return round(card["tile_extent"] * card["mpp"])

    def _read_level(self, slide_name: str, level: int) -> pd.DataFrame:
        path = (self.level_dirs[level] / slide_name).with_suffix(".parquet")
        return pd.read_parquet(path)

    def __len__(self) -> int:
        return len(self.slides)

    def __getitem__(self, idx: int) -> MultiScaleSample:
        name = self.slides.iloc[idx]["name"]
        label = get_label(self.slides.iloc[idx], self.label_mode)
        metadata: SlideMetadata = {"slide_id": name}

        frames = {level: self._read_level(name, level) for level in self.cards}
        level_tiles = [
            LevelTiles(
                level=level,
                x=frame["x"].to_numpy(),
                y=frame["y"].to_numpy(),
                extent=self._level_extent(level),
            )
            for level, frame in frames.items()
        ]
        tiles = {
            level: _embedding_tensor(frame) for level, frame in frames.items()
        }
        regions: list[Region] = [
            {level: tiles[level][indices] for level, indices in region.items()}
            for region in align_regions(level_tiles)
        ]
        return regions, label, metadata


def _embedding_tensor(frame: pd.DataFrame) -> torch.Tensor:
    """Stack one level's per-tile embedding vectors into a (N, D) tensor."""
    return torch.from_numpy(np.stack(frame["embedding"].to_numpy())).float()


__all__ = ["PyramidSlideDataset"]
