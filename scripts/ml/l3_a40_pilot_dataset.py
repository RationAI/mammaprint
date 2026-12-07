"""Check the real spatial loader's admitted roster and every emitted bag."""

import json
from hashlib import sha256
from pathlib import Path

import torch

from ml.data.datasets.spatial_scale import SpatialScaleDataset
from scripts.ml.e529_l3_readiness import MAX_ROWS, SPLITS
from scripts.ml.l3_a40_pilot_inputs import PilotInputError, require


FEATURE_DIM = 2560


class CheckedL3SpatialScaleDataset(SpatialScaleDataset):
    """Keep the original loader and enforce the pilot's input invariants."""

    def __init__(
        self, split, levels, data_mapping, label_mode, *, attestation, attestation_sha
    ):
        require(
            split in SPLITS and label_mode == "index",
            "pilot dataset split or task differs",
        )
        require(set(levels) in ({3}, {"3"}), "pilot dataset level differs")
        level = next(iter(levels.values()))
        require(
            set(level["uris"]) == set(SPLITS)
            and all(Path(level["uris"][name]).is_absolute() for name in SPLITS),
            "pilot dataset requires only staged local train and validation paths",
        )
        try:
            encoded = Path(attestation).read_bytes()
            require(
                sha256(encoded).hexdigest() == attestation_sha,
                "pilot input lock digest differs",
            )
            lock = json.loads(encoded)
            require(
                sha256(Path(data_mapping).read_bytes()).hexdigest()
                == lock["projection_sha256"],
                "projected mapping digest differs from the pilot input lock",
            )
            admitted = lock["splits"][split]
            stems, rows = admitted["stems"], admitted["rows"]
            require(
                len(stems) == SPLITS[split][1]
                and len(set(stems)) == len(rows) == len(stems)
                and all(type(value) is int and value > 0 for value in rows)
                and max(rows) == MAX_ROWS[split],
                "pilot input lock roster or bag counts differ",
            )
            super().__init__(
                split=split,
                levels=levels,
                data_mapping=data_mapping,
                label_mode=label_mode,
                train_tile_cap=None,
                validate_index_split=True,
            )
            require(
                self.slides["name"].tolist() == stems and not self.empty_slides,
                "actual spatial loader roster differs from the input lock",
            )
        except PilotInputError:
            raise
        except (OSError, ValueError, TypeError, KeyError, RuntimeError):
            raise PilotInputError(
                "could not initialize the approved spatial loader"
            ) from None
        self._pilot_stems, self._pilot_rows = stems, rows

    def __getitem__(self, idx):
        try:
            bag, label, metadata = super().__getitem__(idx)
            require(
                metadata["slide_id"] == self._pilot_stems[idx]
                and bag.dtype == torch.float32
                and bag.shape == (self._pilot_rows[idx], FEATURE_DIM + 2)
                and torch.isfinite(bag).all().item(),
                "spatial loader emitted a mismatched or nonfinite bag",
            )
            require(
                label.shape == (1,) and torch.isfinite(label).all().item(),
                "spatial loader emitted a missing or nonfinite index",
            )
        except PilotInputError:
            raise
        except (OSError, ValueError, TypeError, KeyError, RuntimeError, IndexError):
            raise PilotInputError("could not load an admitted spatial bag") from None
        return bag, label, metadata
