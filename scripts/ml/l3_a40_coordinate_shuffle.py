"""Reassign paired spatial coordinates within one checked L3 bag."""

from hashlib import sha256

import numpy as np
import torch

from scripts.ml.l3_a40_pilot_dataset import CheckedL3SpatialScaleDataset


def permute_coordinates(bag, split, slide_id, fit_seed):
    digest = sha256(f"l3-pe-shuffle-v1:{fit_seed}:{split}:{slide_id}".encode()).digest()
    generator = np.random.Generator(np.random.PCG64(int.from_bytes(digest, "big")))
    permutation = generator.permutation(len(bag))
    shuffled = bag.clone()
    shuffled[:, -2:] = bag[torch.as_tensor(permutation, device=bag.device), -2:]
    return shuffled


class CoordinateControlDataset(CheckedL3SpatialScaleDataset):
    def __init__(self, split, *args, shuffle_coordinates, shuffle_fit_seed, **kwargs):
        super().__init__(split, *args, **kwargs)
        self.control_split = split
        self.shuffle_coordinates = shuffle_coordinates
        self.shuffle_fit_seed = shuffle_fit_seed

    def __getitem__(self, index):
        bag, label, metadata = super().__getitem__(index)
        if self.shuffle_coordinates:
            bag = permute_coordinates(
                bag, self.control_split, self._pilot_stems[index], self.shuffle_fit_seed
            )
        return bag, label, metadata
