"""Numeric P1 region features on the original common L2 tile lattice."""

from __future__ import annotations

import hashlib
from dataclasses import dataclass

import numpy as np
from sklearn.cluster import KMeans
from sklearn.decomposition import PCA


STRIDE_PIXELS = 112
WINDOW_STEPS = (4, 8, 12)
DIMENSIONS = 64
CONTEXT_TYPES = 8
HOTSPOT_SHARES = (0.10, 0.25, 0.50)
HETEROGENEITY_NAMES = ("sd", "p10", "p50", "p90", "max", "above_mean_0_1", "moran_i")


@dataclass(frozen=True)
class TileBag:
    slide: str
    origin_xy: tuple[int, int]
    stride_pixels: int
    xy: np.ndarray
    embeddings: np.ndarray


@dataclass(frozen=True)
class Regions:
    cells: np.ndarray
    counts: np.ndarray
    means: np.ndarray


@dataclass(frozen=True)
class PairedScale:
    steps: int
    cm5: Regions
    tissue: Regions
    tissue_for_cm5: np.ndarray


@dataclass(frozen=True)
class SlideRegions:
    slide: str
    cm5_tiles: np.ndarray
    shared_tile_coordinates: int
    scales: tuple[PairedScale, ...]


@dataclass(frozen=True)
class FitRows:
    features: np.ndarray
    families: np.ndarray


@dataclass(frozen=True)
class Dictionaries:
    pca: PCA
    tissue_context: KMeans
    within_scale: KMeans


@dataclass(frozen=True)
class Blocks:
    context: np.ndarray
    heterogeneity: np.ndarray
    hotspots: np.ndarray
    within_scale: np.ndarray


def finite_matrix(values, purpose):
    if (
        values.ndim != 2
        or values.dtype.kind != "f"
        or not len(values)
        or not values.shape[1]
        or not np.isfinite(values).all()
    ):
        raise ValueError(f"Expected a nonempty finite feature matrix for {purpose}")


def sorted_grid(bag: TileBag):
    """Use the acquisition origin, including when a bag omits its first tiles."""
    finite_matrix(bag.embeddings, "an original L2 bag")
    if (
        not bag.slide
        or bag.stride_pixels != STRIDE_PIXELS
        or len(bag.origin_xy) != 2
        or any(
            not isinstance(value, (int, np.integer))
            or not 0 <= value <= np.iinfo(np.int64).max
            for value in bag.origin_xy
        )
        or bag.xy.shape != (len(bag.embeddings), 2)
        or bag.xy.dtype.kind not in "iu"
        or np.any(bag.xy > np.iinfo(np.int64).max)
    ):
        raise ValueError("Invalid L2 slide, acquisition origin, stride, or coordinates")
    delta = bag.xy.astype(np.int64) - np.asarray(bag.origin_xy, dtype=np.int64)
    if (delta < 0).any() or (delta % bag.stride_pixels).any():
        raise ValueError("Tile locations must share the original L2 lattice")
    grid = delta // bag.stride_pixels
    order = np.lexsort((grid[:, 1], grid[:, 0]))
    grid = grid[order]
    if np.any(np.all(grid[1:] == grid[:-1], axis=1)):
        raise ValueError("Original L2 coordinates must be unique within a bag")
    return grid, bag.embeddings[order]


def region_means(grid, embeddings, steps):
    cells, inverse = np.unique(grid // steps, axis=0, return_inverse=True)
    inverse = inverse.ravel()
    sizes = np.bincount(inverse)
    sums = np.zeros((len(cells), embeddings.shape[1]), dtype=np.float64)
    np.add.at(sums, inverse, embeddings)
    return Regions(cells, sizes, sums / sizes[:, None])


def prepare_slide(cm5: TileBag, tissue: TileBag) -> SlideRegions:
    """Match one original slide and retain exact coordinate and region identities."""
    if (cm5.slide, cm5.origin_xy, cm5.stride_pixels) != (
        tissue.slide,
        tissue.origin_xy,
        tissue.stride_pixels,
    ):
        raise ValueError(
            "CM5 and tissue must share exact slide identity, origin, and stride"
        )
    cm5_grid, cm5_values = sorted_grid(cm5)
    tissue_grid, tissue_values = sorted_grid(tissue)
    if cm5_values.shape[1] != tissue_values.shape[1]:
        raise ValueError("CM5 and tissue must share the original encoder width")
    overlap = len(set(map(tuple, cm5_grid)).intersection(map(tuple, tissue_grid)))
    scales = []
    for steps in WINDOW_STEPS:
        left = region_means(cm5_grid, cm5_values, steps)
        right = region_means(tissue_grid, tissue_values, steps)
        tissue_index = {tuple(cell): i for i, cell in enumerate(right.cells)}
        try:
            matches = np.asarray([tissue_index[tuple(cell)] for cell in left.cells])
        except KeyError:
            raise ValueError(
                f"A CM5 window lacks matched tissue context at {steps} steps"
            ) from None
        scales.append(PairedScale(steps, left, right, matches))
    return SlideRegions(cm5.slide, cm5_values, overlap, tuple(scales))


def fit_dictionaries(
    tiles: FitRows, tissue_regions: FitRows, *, fit_families, held_families, seed: int
) -> Dictionaries:
    """Fit PCA and the two dictionaries on explicitly admitted, fit-side samples."""
    fit_families, held_families = set(fit_families), set(held_families)
    if not fit_families or fit_families & held_families:
        raise ValueError("The fit and held accession families must be disjoint")
    for rows in (tiles, tissue_regions):
        finite_matrix(rows.features, "fit-side dictionaries")
        if (
            rows.families.shape != (len(rows.features),)
            or not set(rows.families) <= fit_families
        ):
            raise ValueError("Dictionary inputs contain an unadmitted accession family")
    if tiles.features.shape[1] != tissue_regions.features.shape[1]:
        raise ValueError("Fit-side tiles and regions have different feature widths")
    pca = PCA(n_components=DIMENSIONS, svd_solver="randomized", random_state=seed)
    raw_tiles = tiles.features.astype(np.float64)
    pca.fit(raw_tiles)
    pca_tiles = pca.transform(raw_tiles)
    context = KMeans(n_clusters=CONTEXT_TYPES, n_init=10, random_state=seed)
    context.fit(pca.transform(tissue_regions.features.astype(np.float64)))
    clusters = KMeans(n_clusters=CONTEXT_TYPES, n_init=10, random_state=seed)
    clusters.fit(pca_tiles)
    return Dictionaries(pca, context, clusters)


def conditioned(labels, counts, projected_means, slide_mean):
    """Return shares followed by share-weighted, globally centered means."""
    total = int(counts.sum())
    shares = np.bincount(labels, weights=counts, minlength=CONTEXT_TYPES) / total
    deviations = np.zeros((CONTEXT_TYPES, DIMENSIONS))
    np.add.at(deviations, labels, counts[:, None] * (projected_means - slide_mean))
    return np.concatenate((shares, (deviations / total).ravel()))


def spatial_moran(cells, scores):
    """Moran's I on occupied rook-neighbor windows, undefined without edges or variance."""
    centered = scores - scores.mean()
    variance = float(centered @ centered)
    if variance == 0:
        return np.nan
    lookup = {tuple(cell): i for i, cell in enumerate(cells)}
    cross = 0.0
    edges = 0
    for i, (x, y) in enumerate(cells):
        for key in ((x + 1, y), (x, y + 1)):
            if (j := lookup.get(key)) is not None:
                cross += centered[i] * centered[j]
                edges += 1
    return len(scores) * cross / (edges * variance) if edges else np.nan


def summarize_regions(regions, scores, slide_score):
    return np.asarray(
        [
            scores.std(),
            *np.quantile(scores, (0.10, 0.50, 0.90)),
            scores.max(),
            (scores > slide_score + 0.1).mean(),
            spatial_moran(regions.cells, scores),
        ]
    )


def hotspot_means(counts, projected_means, scores):
    # Keep canonical source order for tied scores and weight by member tiles.
    order = np.argsort(-scores, kind="stable")
    hotspots = []
    for share in HOTSPOT_SHARES:
        selected = order[: int(np.ceil(share * len(order)))]
        hotspots.append(
            np.average(projected_means[selected], axis=0, weights=counts[selected])
        )
    return np.stack(hotspots)


def null_permutation(slide: str, steps: int, n: int, seed: int):
    key = hashlib.sha256(f"{seed}:{slide}:{steps}".encode()).digest()[:16]
    return np.random.default_rng(int.from_bytes(key, "big")).permutation(n)


def feature_blocks(
    slide: SlideRegions,
    dictionaries: Dictionaries,
    fold_ridge_weights: np.ndarray,
    fold_ridge_intercept: float,
    *,
    spatial_null_seed: int | None = None,
) -> Blocks:
    """Return F1/F2/F3 by window size alongside the within-scale control."""
    if (
        fold_ridge_weights.shape != (slide.cm5_tiles.shape[1],)
        or not np.isfinite(fold_ridge_weights).all()
        or not np.isfinite(fold_ridge_intercept)
    ):
        raise ValueError("Expected the fitted L2 ridge head for this fold")
    raw_mean = slide.cm5_tiles.mean(axis=0, dtype=np.float64)
    slide_mean = dictionaries.pca.transform(raw_mean[None, :])[0]
    slide_score = float(raw_mean @ fold_ridge_weights + fold_ridge_intercept)
    projected_tiles = dictionaries.pca.transform(slide.cm5_tiles.astype(np.float64))
    within_scale = conditioned(
        dictionaries.within_scale.predict(projected_tiles),
        np.ones(len(projected_tiles), dtype=np.int64),
        projected_tiles,
        slide_mean,
    )
    context, heterogeneity, hotspots = [], [], []
    for scale in slide.scales:
        cm5 = scale.cm5
        projected = dictionaries.pca.transform(cm5.means)
        labels = dictionaries.tissue_context.predict(
            dictionaries.pca.transform(scale.tissue.means[scale.tissue_for_cm5])
        )
        # An affine head commutes with the per-region mean of original tiles.
        scores = cm5.means @ fold_ridge_weights + fold_ridge_intercept
        if spatial_null_seed is not None:
            permutation = null_permutation(
                slide.slide, scale.steps, len(labels), spatial_null_seed
            )
            labels, scores = labels[permutation], scores[permutation]
        context.append(conditioned(labels, cm5.counts, projected, slide_mean))
        heterogeneity.append(summarize_regions(cm5, scores, slide_score))
        hotspots.append(hotspot_means(cm5.counts, projected, scores))
    return Blocks(
        np.stack(context), np.stack(heterogeneity), np.stack(hotspots), within_scale
    )
