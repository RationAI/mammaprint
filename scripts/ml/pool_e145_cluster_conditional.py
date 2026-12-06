"""Fit fold-excluded embedding dictionaries and pool intact L2 CM5 tile bags."""

from __future__ import annotations

import hashlib
import heapq
import itertools
import json
import os
import struct
from dataclasses import dataclass
from typing import TYPE_CHECKING

import numpy as np
import pyarrow as pa
import pyarrow.parquet as pq
from sklearn.cluster import KMeans
from threadpoolctl import threadpool_limits

from preprocessing.slide_statistics import _matrix
from scripts.ml.pool_e105_l2_conditional_evidence import (
    BATCH_ROWS,
    COLUMNS,
    STRIDE,
    WIDTH,
)
from scripts.ml.pool_magnification_masks import coordinates


if TYPE_CHECKING:
    from pathlib import Path


N_CLUSTERS = 8
TILES_PER_FAMILY = 64
FOLDS = (1, 2, 3, 4, 5)
SAMPLE_SALT = b"mammaprint:e145:virchow2:l2:cm5:v1"
INITIALIZATION_SEED = 20261205
MASS_TOL = 1e-10


@dataclass(frozen=True)
class Bag:
    xy: np.ndarray
    raw: np.ndarray
    order: np.ndarray
    mean: np.ndarray
    mean64: np.ndarray
    source_sha256: str = ""


@dataclass(frozen=True)
class FamilySample:
    keys: tuple
    raw: np.ndarray


@dataclass(frozen=True)
class Dictionary:
    centers: np.ndarray
    excluded_folds: tuple[int, ...]
    allowed_families_sha256: str
    sample_sha256: str
    centers_sha256: str
    fit_families: int
    fit_tiles: int
    inertia: float
    iterations: int


@dataclass(frozen=True)
class Features:
    counts: np.ndarray
    mean: np.ndarray
    occupancy: np.ndarray
    residuals: np.ndarray
    mean_squared_distance: float
    maximum_squared_distance: float
    max_absolute_residual_mass: float


def array_sha256(array):
    packed = np.asarray(array, dtype=array.dtype.newbyteorder("<"), order="C")
    return hashlib.sha256(memoryview(packed).cast("B")).hexdigest()


def allowed_families_sha256(families):
    packed = json.dumps(
        sorted(set(families)), ensure_ascii=False, separators=(",", ":")
    )
    return hashlib.sha256(packed.encode("utf-8")).hexdigest()


def read_bag(
    path: Path,
    sha256: str | None,
    count: int,
    reference: np.ndarray,
    *,
    width: int = WIDTH,
    stride: int = STRIDE,
    batch_rows: int = BATCH_ROWS,
):
    """Read one pinned bag and fix coordinate order independently of its row groups."""
    if (
        path.is_symlink()
        or count <= 0
        or batch_rows <= 0
        or reference.shape != (width,)
        or reference.dtype != np.float32
        or not np.isfinite(reference).all()
    ):
        raise ValueError("Invalid source geometry or frozen float32 mean")
    raw = np.empty((count, width), dtype=np.float32)
    offset = 0
    coordinate_chunks = []
    with path.open("rb") as stream:
        initial = os.fstat(stream.fileno())
        source_sha256 = hashlib.file_digest(stream, "sha256").hexdigest()
        if sha256 is not None and source_sha256 != sha256:
            raise ValueError("Pinned bag bytes changed")
        stream.seek(0)
        file = pq.ParquetFile(stream)
        schema = file.schema_arrow
        if any(schema.names.count(name) != 1 for name in COLUMNS):
            raise ValueError("Each original x, y and embedding column is required")
        embedding = schema.field("embedding").type
        if (
            file.metadata.num_rows != count
            or not (
                pa.types.is_list(embedding)
                or pa.types.is_large_list(embedding)
                or pa.types.is_fixed_size_list(embedding)
            )
            or embedding.value_type != pa.float32()
        ):
            raise ValueError("Pinned tile count or float32 embedding schema changed")
        for chunk in file.iter_batches(
            batch_size=batch_rows, columns=COLUMNS, use_threads=False
        ):
            stop = offset + len(chunk)
            if stop > count:
                raise ValueError("Tile count exceeds the original pinned count")
            raw[offset:stop] = _matrix(chunk["embedding"], width)
            coordinate_chunks.append(chunk.select(["x", "y"]))
            offset = stop
        final = os.fstat(stream.fileno())
        if (initial.st_size, initial.st_mtime_ns, initial.st_ctime_ns) != (
            final.st_size,
            final.st_mtime_ns,
            final.st_ctime_ns,
        ):
            raise ValueError("Pinned bag changed while decoding")
    if offset != count:
        raise ValueError("Pinned tile count differs from decoded rows")
    xy = coordinates(
        pa.Table.from_batches(coordinate_chunks), stride, "pinned original bag"
    )
    order = np.lexsort((xy[:, 1], xy[:, 0]))
    total = np.zeros(width, dtype=np.float64)
    for start in range(0, count, BATCH_ROWS):
        total += raw[order[start : start + BATCH_ROWS]].sum(axis=0, dtype=np.float64)
    mean64 = total / count
    mean = mean64.astype(np.float32)
    if not np.array_equal(mean, reference):
        raise ValueError("Original pooled float32 mean does not reproduce")
    return Bag(xy, raw, order, mean, mean64, source_sha256)


def candidate_keys(slide_id, xy):
    """Use a length prefix, signed native x/y edges and a fixed domain-separated hash."""
    slide_bytes = slide_id.encode("utf-8")
    initial = hashlib.blake2b(key=SAMPLE_SALT, digest_size=16)
    initial.update(struct.pack("<I", len(slide_bytes)))
    initial.update(slide_bytes)
    for index, (x, y) in enumerate(xy.tolist()):
        hashed = initial.copy()
        hashed.update(struct.pack("<qq", x, y))
        yield (hashed.digest(), slide_id, x, y), index


def update_family_sample(previous, slide_id, bag):
    """Merge a bag's first 64 by hash, which is enough for the family's global first 64."""
    chosen = heapq.nsmallest(TILES_PER_FAMILY, candidate_keys(slide_id, bag.xy))
    keys, indices = zip(*chosen, strict=True)
    raw = bag.raw[np.asarray(indices)]
    if previous is None:
        return FamilySample(keys, raw)
    candidates = previous.keys + keys
    if len(set(candidates)) != len(candidates):
        raise ValueError("A stable slide tile entered the family sample twice")
    combined = np.concatenate((previous.raw, raw))
    order = sorted(range(len(candidates)), key=candidates.__getitem__)[
        :TILES_PER_FAMILY
    ]
    return FamilySample(tuple(candidates[i] for i in order), combined[order])


def unit_vectors(raw):
    """Use float64 norms and a shared float32 normalized space."""
    vectors = raw.astype(np.float64)
    norms = np.linalg.norm(vectors, axis=1)
    np.divide(vectors, norms[:, None], out=vectors, where=norms[:, None] > 0)
    return vectors.astype(np.float32)


def dictionary_signatures(folds=FOLDS):
    if tuple(sorted(set(folds))) != tuple(folds) or len(folds) < 3:
        raise ValueError("Use at least three explicitly ordered unique fold ordinals")
    return dict(
        [(f"o{fold}", (fold,)) for fold in folds]
        + [(f"o{a}_i{b}", (a, b)) for a, b in itertools.combinations(folds, 2)]
    )


def fit_dictionary(samples, family_folds, excluded_folds):
    """Exclude a family if any original slide assigned it to a held fold."""
    if set(samples) != set(family_folds) or any(not v for v in family_folds.values()):
        raise ValueError("Family samples must exactly cover the locked fold membership")
    held = set(excluded_folds)
    allowed = sorted(
        f for f, folds in family_folds.items() if not held.intersection(folds)
    )
    if not allowed or not any(
        held.intersection(folds) for folds in family_folds.values()
    ):
        raise ValueError("Fit and held family membership must both exist")
    widths = {sample.raw.shape[1] for sample in samples.values()}
    spans = [len(samples[key].keys) for key in allowed]
    if len(widths) != 1 or any(n == 0 or n > TILES_PER_FAMILY for n in spans):
        raise ValueError("Invalid family sample scope")
    n_fit = sum(spans)
    if n_fit < N_CLUSTERS:
        raise ValueError("Too few fitting vectors for eight clusters")
    (width,) = widths
    x = np.empty((n_fit, width), dtype=np.float32)
    weight = np.empty(n_fit, dtype=np.float32)
    signature = hashlib.sha256()
    start = 0
    for family, n in zip(allowed, spans, strict=True):
        sample = samples[family]
        if (
            len(sample.raw) != n
            or sample.raw.dtype != np.float32
            or not np.isfinite(sample.raw).all()
            or sample.keys != tuple(sorted(set(sample.keys)))
        ):
            raise ValueError("Family sample contains changed or unsorted vectors")
        signature.update(
            json.dumps(
                [family, [(h.hex(), s, i, j) for h, s, i, j in sample.keys]],
                ensure_ascii=False,
                separators=(",", ":"),
            ).encode("utf-8")
            + b"\n"
        )
        signature.update(bytes.fromhex(array_sha256(sample.raw)))
        stop = start + n
        x[start:stop] = unit_vectors(sample.raw)
        weight[start:stop] = 1 / n
        start = stop
    if not np.allclose(
        np.add.reduceat(weight.astype(np.float64), np.r_[0, np.cumsum(spans)[:-1]]),
        1,
        atol=6e-8,
        rtol=0,
    ):
        raise ValueError("Sample weights did not give each eligible family unit mass")
    with threadpool_limits(limits=1, user_api="openmp"):
        model = KMeans(
            n_clusters=N_CLUSTERS,
            init="k-means++",
            n_init=1,
            max_iter=100,
            tol=1e-4,
            algorithm="lloyd",
            random_state=INITIALIZATION_SEED,
        ).fit(x, sample_weight=weight)
    # Pin a cluster order so returned storage does not depend on arbitrary model label names.
    centers = np.array(sorted(model.cluster_centers_.tolist()), dtype=np.float32)
    if len(np.unique(centers, axis=0)) != N_CLUSTERS or not np.isfinite(centers).all():
        raise ValueError(
            "Weighted K-means did not produce eight distinct finite centers"
        )
    return Dictionary(
        centers,
        tuple(excluded_folds),
        allowed_families_sha256(allowed),
        signature.hexdigest(),
        array_sha256(centers),
        len(allowed),
        n_fit,
        float(model.inertia_),
        int(model.n_iter_),
    )


def fit_dictionaries(samples, family_folds, *, folds=FOLDS):
    if set().union(*family_folds.values()) != set(folds):
        raise ValueError("Pseudo or real fold roster differs from its fixed fold list")
    return {
        name: fit_dictionary(samples, family_folds, excluded)
        for name, excluded in dictionary_signatures(folds).items()
    }


def assignments(normalized, centers):
    # A fixed contraction order and an explicit first-minimum convention cover ties.
    dot = np.einsum("nd,kd->nk", normalized, centers, optimize=False)
    norms = np.einsum("kd,kd->k", centers, centers, optimize=False)
    distances_without_tile_norm = norms - 2 * dot
    labels = distances_without_tile_norm.argmin(axis=1)
    distances = distances_without_tile_norm[
        np.arange(len(normalized)), labels
    ] + np.einsum("nd,nd->n", normalized, normalized, optimize=False)
    return labels, np.maximum(distances, 0)


def pool_bag(bag: Bag, dictionaries):
    """Assign unchanged tiles and separate cluster deviation mass from the intact mean."""
    n, width = bag.raw.shape
    if not dictionaries or not n:
        raise ValueError("A nonempty bag and compatible dictionaries are required")
    center_bank = {}
    counts, sums, distance_sums, distance_max = {}, {}, {}, {}
    for key, dictionary in dictionaries.items():
        if (
            dictionary.centers.shape != (N_CLUSTERS, width)
            or array_sha256(dictionary.centers) != dictionary.centers_sha256
        ):
            raise ValueError("Dictionary dimensions or fingerprint changed")
        center_bank[key] = dictionary.centers.astype(np.float64)
        counts[key] = np.zeros(N_CLUSTERS, dtype=np.int64)
        sums[key] = np.zeros((N_CLUSTERS, width), dtype=np.float64)
        distance_sums[key], distance_max[key] = 0.0, 0.0
    for start in range(0, n, BATCH_ROWS):
        raw = bag.raw[bag.order[start : start + BATCH_ROWS]]
        normalized = unit_vectors(raw).astype(np.float64)
        for key, centers in center_bank.items():
            labels, distances = assignments(normalized, centers)
            chunk_counts = np.bincount(labels, minlength=N_CLUSTERS)
            counts[key] += chunk_counts
            for index in np.flatnonzero(chunk_counts):
                sums[key][index] += raw[labels == index].sum(axis=0, dtype=np.float64)
            distance_sums[key] += float(distances.sum())
            distance_max[key] = max(distance_max[key], float(distances.max()))
    results = {}
    for key in dictionaries:
        c = counts[key]
        occupancy = c / n
        cluster_mean_mass = sums[key] / n
        residuals = cluster_mean_mass - occupancy[:, None] * bag.mean64
        closure = float(np.max(np.abs(residuals.sum(axis=0))))
        if (
            c.sum() != n
            or abs(float(occupancy.sum()) - 1) > MASS_TOL
            or closure > MASS_TOL
            or np.any(residuals[c == 0])
        ):
            raise ValueError(
                "Cluster count, mass, or empty support does not close to the intact mean"
            )
        results[key] = Features(
            c,
            bag.mean,
            occupancy,
            residuals,
            distance_sums[key] / n,
            distance_max[key],
            closure,
        )
    return results
