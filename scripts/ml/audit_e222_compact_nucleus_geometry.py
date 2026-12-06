"""Score exact MuTILs centroid geometry on a sealed E04 subset without opening images or outcomes."""

import argparse
import csv
from functools import lru_cache
import hashlib
import json
from pathlib import Path
import re
import resource
import sys
import time

import numpy as np
from PIL import Image
from scipy import ndimage
from scipy.spatial import cKDTree

from scripts.ml.audit_e113_exact_mask_pairs import cumulative_sum, overlap_sum

MPP = 0.50
RADIUS_PX = 40
BLOCK_PX = 128
SHUFFLES = 199
SEED = 20261206
TUMOR = 1
CANCER = 1
EXCLUDE = 0
BACKGROUND_NUCLEUS = 9
SUPPORT_SIZE = 1024
CODES = {
    "EXCLUDE": 0,
    "CancerEpithelium": 1,
    "StromalCellNOS": 2,
    "ActiveStromalCellNOS": 3,
    "TILsCell": 4,
    "ActiveTILsCell": 5,
    "NormalEpithelium": 6,
    "OtherCell": 7,
    "UnknownOrAmbiguousCell": 8,
    "BACKGROUND": 9,
}
LOCK_SHA = "0f6dce9c166da1ee5a442854b1d3580716a58ad9f230d29cde6dd344404dcaa9"


def verified(path, expected):
    if path.is_symlink():
        raise ValueError("An input is a symbolic link")
    with path.open("rb") as stream:
        actual = hashlib.file_digest(stream, "sha256").hexdigest()
    if actual != expected:
        raise ValueError("A checksum-pinned input changed")
    return path


def native_support(exact, valid):
    exact = np.asarray(exact, dtype=np.float64).reshape(2, 2)
    valid = np.asarray(valid, dtype=np.float64).reshape(2, 2)
    # The source worker admitted only pixel-index centroids inside round(roi).
    rounded = np.rint(exact)
    observed = np.array([np.maximum.reduce([exact[0], rounded[0], valid[0]]),
                         np.minimum.reduce([exact[1], rounded[1], valid[1]])])
    eroded = observed + [[RADIUS_PX, RADIUS_PX], [-RADIUS_PX, -RADIUS_PX]]
    if not np.all(eroded[0] < eroded[1]):
        raise ValueError("Verified common support has no 20 µm interior")
    return rounded, eroded


def inside_centers(xy, bounds):
    center = xy + 0.5
    return np.all((center >= bounds[0]) & (center < bounds[1]), axis=1)


def read_field(record, assets):
    field = record["field"]
    if re.fullmatch(r"[A-Za-z0-9][A-Za-z0-9_-]+", field) is None:
        raise ValueError("An input field identifier is invalid")
    mask_path = verified(assets / f"{field}-mask.png", record["labels_sha256"])
    with Image.open(mask_path) as image:
        if image.format != "PNG" or image.mode != "RGB" or image.size != (
            SUPPORT_SIZE, SUPPORT_SIZE
        ):
            raise ValueError("Unexpected verified MuTILs raster geometry")
        region = np.asarray(image)[:, :, 0].copy()
    if region.max() > 8:
        raise ValueError("Unexpected MuTILs regional class code")
    rounded, eroded = native_support(
        record["central_xyxy_author_px"], record["valid_xyxy_author_px"]
    )
    xys, labels, object_ids = [], [], set()
    points_path = verified(assets / f"{field}-nuclei.csv", record["nuclei_sha256"])
    with points_path.open(newline="") as stream:
        reader = csv.DictReader(stream)
        for row in reader:
            node_id = int(row["Identifier.ObjectCode"])
            if node_id in object_ids:
                raise ValueError("MuTILs object code is duplicated")
            object_ids.add(node_id)
            xys.append([int(row["Identifier.CentroidX"]), int(row["Identifier.CentroidY"])])
            labels.append(CODES[row["Classif.StandardClass"]])
    xy = np.array(xys, dtype=np.int64).reshape(-1, 2)
    labels = np.array(labels, dtype=np.uint8)
    if not inside_centers(xy, rounded).all():
        raise ValueError("An integer authored centroid leaves the sealed CSV support")
    retained = (labels != EXCLUDE) & (labels != BACKGROUND_NUCLEUS)
    xy, labels = xy[retained], labels[retained]
    if len(np.unique(xy, axis=0)) != len(xy):
        raise ValueError("Multiple classified objects share an authored pixel center")
    return region, xy, labels, eroded


@lru_cache(maxsize=6000)
def supercover(dx, dy):
    """Integer traversal of a segment between two pixel centers."""
    stepx, stepy = (1 if dx >= 0 else -1), (1 if dy >= 0 else -1)
    nx, ny = abs(dx), abs(dy)
    x = y = sx = sy = 0
    cells = [(x, y)]
    while sx < nx or sy < ny:
        x_next = (2 * sx + 1) * ny if sx < nx else None
        y_next = (2 * sy + 1) * nx if sy < ny else None
        if y_next is None or (x_next is not None and x_next < y_next):
            x += stepx
            sx += 1
        elif x_next is None or y_next < x_next:
            y += stepy
            sy += 1
        else:
            cells.extend(((x + stepx, y), (x, y + stepy)))
            x += stepx
            y += stepy
            sx += 1
            sy += 1
        cells.append((x, y))
    return np.array(cells, dtype=np.int64)


def candidate_edges(xy, region, in_anchor):
    tumor = region == TUMOR
    components, _ = ndimage.label(tumor)
    groups = components[xy[:, 1], xy[:, 0]]
    tumor_rows = np.flatnonzero(groups != 0)
    pairs = tumor_rows[cKDTree(xy[tumor_rows]).query_pairs(RADIUS_PX, output_type="ndarray")]
    pairs = pairs[
        (groups[pairs[:, 0]] == groups[pairs[:, 1]])
        & np.any(in_anchor[pairs], axis=1)
    ]
    if not len(pairs):
        return pairs
    shifts = xy[pairs[:, 1]] - xy[pairs[:, 0]]
    code = (shifts[:, 0] + RADIUS_PX) * (2 * RADIUS_PX + 1) + shifts[:, 1]
    order = np.argsort(code, kind="stable")
    pairs, shifts = pairs[order], shifts[order]
    _, first = np.unique(code[order], return_index=True)
    visible = np.zeros(len(pairs), dtype=bool)
    for lower, upper in zip(first, np.r_[first[1:], len(pairs)], strict=True):
        # Temporary arrays are bounded even for repeated horizontal segments.
        offsets = supercover(*[int(v) for v in shifts[lower]])
        for start in range(lower, upper, 2048):
            stop = min(start + 2048, upper)
            path = xy[pairs[start:stop, 0], None, :] + offsets[None, :, :]
            visible[start:stop] = tumor[path[..., 1], path[..., 0]].all(axis=1)
    return pairs[visible]


def shuffled_labels(labels, xy, region, crop_hash):
    row_region = region[xy[:, 1], xy[:, 0]]
    grouping = np.column_stack((row_region, xy // BLOCK_PX))
    _, blocks = np.unique(grouping, return_inverse=True, axis=0)
    word0, word1 = int(crop_hash[:8], 16), int(crop_hash[8:16], 16)
    generator = np.random.default_rng(np.random.SeedSequence([SEED, word0, word1]))
    permutations = np.broadcast_to(labels, (SHUFFLES + 1, len(labels))).copy()
    can_exchange_cancer = np.zeros(len(labels), dtype=bool)
    can_exchange_label = np.zeros(len(labels), dtype=bool)
    for block in np.unique(blocks):
        here = np.flatnonzero(blocks == block)
        obs = labels[here]
        if len(np.unique(obs)) < 2:
            continue
        can_exchange_label[here] = True
        can_exchange_cancer[here] = 0 < (obs == CANCER).sum() < len(obs)
        for trial in range(1, SHUFFLES + 1):
            permutations[trial, here] = generator.permutation(obs)
        replay = permutations[:, here]
        for c in np.unique(obs):
            if np.any((replay == c).sum(axis=1) != (obs == c).sum()):
                raise ValueError("Local shuffle changed a constrained class count")
    return permutations == CANCER, can_exchange_cancer, can_exchange_label


def angular_enclosure(directions, labels):
    """For each present ray, another present ray must lie forward by less than pi."""
    angles = np.mod(np.arctan2(directions[:, 1], directions[:, 0]), 2 * np.pi)
    order = np.argsort(angles, kind="stable")
    angles = angles[order]
    present = labels[:, order]
    extended = np.r_[angles, angles + 2 * np.pi]
    # At 40px radius distinct nonparallel integer rays have |sin(delta)|>=1/1600.
    # This tolerance excludes exact diameters/same rays only, despite atan2 rounding.
    first = np.searchsorted(extended, angles + 5e-12, side="right")
    stop = np.searchsorted(extended, angles + np.pi - 5e-12, side="left")
    prefix = np.column_stack((np.zeros(len(present), dtype=np.int16),
                              np.cumsum(np.tile(present, 2), axis=1, dtype=np.int16)))
    ahead = prefix[:, stop] > prefix[:, first]
    return (present.sum(axis=1) >= 3) & np.all(~present | ahead, axis=1)


def compact_counts(xy, edges, in_anchor, cancer):
    pairs = np.concatenate((edges, edges[:, ::-1]))
    pairs = pairs[in_anchor[pairs[:, 0]]]
    ix = np.argsort(pairs[:, 0], kind="stable")
    pairs = pairs[ix]
    nodes, first = np.unique(pairs[:, 0], return_index=True)
    alive = np.zeros(len(cancer), dtype=np.int64)
    relevant = np.zeros(len(xy), dtype=bool)
    for node, start, end in zip(nodes, first, np.r_[first[1:], len(pairs)] if len(first) else [], strict=True):
        neighbors = pairs[start:end, 1]
        if len(neighbors) < 3:
            continue
        dx = xy[neighbors] - xy[node]
        # Geometrically noncompact possible neighborhoods cannot affect shuffle enrichment.
        if not angular_enclosure(dx, np.ones((1, len(neighbors)),dtype=bool))[0]:
            continue
        relevant[node] = True
        relevant[neighbors] = True
        alive += cancer[:, node] & angular_enclosure(dx, cancer[:, neighbors])
    return alive, relevant


@lru_cache(maxsize=6000)
def reference_touched_cells(dx, dy):
    """Independent clip of the continuous segment against each closed pixel cell."""
    x = np.arange(min(0, dx), max(0, dx) + 1)
    y = np.arange(min(0, dy), max(0, dy) + 1)
    xx, yy = [g.ravel() for g in np.meshgrid(x, y)]
    entry = np.zeros(len(xx))
    exit = np.ones(len(xx))
    for cells, delta in ((xx, dx), (yy, dy)):
        if delta:
            a = (cells - 0.5) / delta
            b = (cells + 0.5) / delta
            entry = np.maximum(entry, np.minimum(a, b))
            exit = np.minimum(exit, np.maximum(a, b))
    selected = entry <= exit + 1e-13
    return np.column_stack((xx[selected], yy[selected]))


def independent_observed_count(xy, region, in_anchor, labels):
    tumor_indices = np.flatnonzero(
        (labels == CANCER) & (region[xy[:, 1], xy[:, 0]] == TUMOR)
    )
    cells = xy[tumor_indices]
    output = 0
    for i in np.flatnonzero(in_anchor[tumor_indices]):
        deltas = cells - cells[i]
        squared = np.square(deltas).sum(axis=1)
        edges = []
        for delta in deltas[(squared > 0) & (squared <= RADIUS_PX**2)]:
            offsets = reference_touched_cells(*map(int, delta))
            points = offsets + cells[i]
            if np.all(region[points[:, 1], points[:, 0]] == TUMOR):
                edges.append(delta)
        if len(edges) < 3:
            continue
        x, y = np.asarray(edges).T
        cross = x[:, None] * y[None, :] - y[:, None] * x[None, :]
        output += bool(np.all(np.any(cross > 0, axis=1)))
    return output


def area_measure(region, bounds):
    tumor, region_cells = overlap_sum(region == TUMOR, bounds, 1e-10)
    excluded, exclude_cells = overlap_sum(region == EXCLUDE, bounds, 1e-10)
    continuous = float(np.prod(bounds[1] - bounds[0]))
    if max(abs(region_cells - continuous), abs(exclude_cells - continuous)) > 1e-8:
        raise ValueError("Fractional raster denominator differs from exact area")
    second = cumulative_sum(region == TUMOR, bounds)
    second_excluded = cumulative_sum(region == EXCLUDE, bounds)
    if max(abs(tumor - second), abs(excluded - second_excluded)) > 1e-7:
        raise ValueError("Independent fractional area differs")
    return continuous * MPP**2 / 1e6, float(tumor/continuous), float(excluded/continuous)


def numeric(value):
    return {"mean": float(value.mean()), "min": float(value.min()), "max": float(value.max())}


def score(record, assets, index):
    region, xy, labels, eroded = read_field(record, assets)
    anchor = inside_centers(xy, eroded)
    pixel_in_tumor = region[xy[:, 1], xy[:, 0]] == TUMOR
    area_mm2, t_area, excluded = area_measure(region, eroded)
    edges = candidate_edges(xy, region, anchor)
    cancer, can_cancer, can_label = shuffled_labels(labels, xy, region, record["crop_sha256"])
    counts, relevant = compact_counts(xy, edges, anchor, cancer)
    simple = cancer[:, anchor].sum(axis=1)
    tumor_only = cancer[:, anchor & pixel_in_tumor].sum(axis=1)
    if np.any((counts > tumor_only) | (tumor_only > simple)):
        raise ValueError("Compact and baseline count containment failed")
    exchangeable = bool(np.any(relevant & can_cancer))
    if not exchangeable and np.any(counts != counts[0]):
        raise ValueError("Compact statistic varies without a relevant cancer-label swap")
    if index < 3 and independent_observed_count(xy, region, anchor, labels) != counts[0]:
        raise ValueError("Independent observed geometric replays disagree")
    return {
        "field_ordinal": index,
        "valid_eroded_area_mm2": area_mm2,
        "predicted_tumor_area_fraction": t_area,
        "author_EXCLUDE_area_fraction": excluded,
        "classified_anchor_centers": int(anchor.sum()),
        "classified_centers_available_to_neighborhoods": len(xy),
        "anchor_centers_in_predicted_tumor": int((anchor & pixel_in_tumor).sum()),
        "anchored_los_graph_edges": len(edges),
        "compact_cancer_anchor_count": int(counts[0]),
        "simple_cancer_anchor_count": int(simple[0]),
        "cancer_anchors_inside_predicted_tumor_count": int(tumor_only[0]),
        "compact_cancer_anchor_density_per_mm2": float(counts[0]/area_mm2),
        "simple_cancer_anchor_density_per_mm2": float(simple[0]/area_mm2),
        "cancer_in_predicted_tumor_density_per_mm2": float(tumor_only[0]/area_mm2),
        "locally_interchangeable_constrained_label_centers": int(can_label.sum()),
        "locally_interchangeable_cancer_status_anchors": int((anchor & can_cancer).sum()),
        "relevant_graph_points_with_interchangeable_cancer_status": int(
            (relevant & can_cancer).sum()
        ),
        "shuffled_simple_cancer_anchor_count": numeric(simple[1:]),
        "shuffled_compact_cancer_anchor_count": numeric(counts[1:]) if exchangeable else None,
        "compact_density_minus_mean_shuffle_per_mm2": float(
            (counts[0]-counts[1:].mean())/area_mm2
        ) if exchangeable else None,
    }


def synthetic_checks():
    all_tumor = np.ones((160,160),dtype=np.uint8)
    xy = np.array([[60,60],[70,60],[55,69],[55,51]])
    truth = np.full(len(xy),CANCER,dtype=np.uint8)
    anchor = np.ones(len(xy),dtype=bool)
    graph = candidate_edges(xy, all_tumor, anchor)
    assert compact_counts(xy,graph,anchor,truth[None,:]==CANCER)[0].item()==1
    assert independent_observed_count(xy,all_tumor,anchor,truth)==1

    ring = np.array([[40,55],[45,45],[55,40],[65,45],[70,55],[65,65],[55,70],[45,65]])
    hole = all_tumor.copy()
    hole[50:61,50:61]=2
    keep = np.ones(len(ring),dtype=bool)
    graph = candidate_edges(ring,hole,keep)
    assert not compact_counts(ring,graph,keep,keep[None,:])[0].item()
    assert independent_observed_count(ring,hole,keep,np.ones(len(ring),dtype=np.uint8))==0

    two = np.array([[30,40],[60,40]])
    both = np.ones(2,dtype=bool)
    severed = all_tumor.copy()
    severed[:,42:45]=2
    assert not len(candidate_edges(two,severed,both))
    bridge = all_tumor.copy()
    bridge[20:80,42:45]=2
    assert not len(candidate_edges(two,bridge,both))
    assert len(candidate_edges(two,all_tumor,both))==1
    assert len(candidate_edges(np.array([[20,30],[60,30]]),all_tumor,both))==1
    assert not len(candidate_edges(np.array([[20,30],[61,30]]),all_tumor,both))
    d = np.array([[1,0],[0,1],[-1,0]])
    assert not angular_enclosure(d,np.ones((1,3),dtype=bool))[0]

    for dx,dy in [(0,2),(4,7),(7,4),(-5,5),(6,2),(-5,-5),(40,0),(0,-40),(21,-15)]:
        assert set(map(tuple,supercover(dx,dy)))==set(map(tuple,reference_touched_cells(dx,dy)))
    rounded, interior = native_support([10.25,10,140.25,140],[0,0,160,160])
    np.testing.assert_array_equal(rounded,[[10,10],[140,140]])
    np.testing.assert_array_equal(inside_centers(np.array([[49,80],[50,80],[99,80],[100,80]]),interior),
                                  [False,True,True,False])
    area, tumor, excluded = area_measure(all_tumor,interior)
    assert area==((100-50.25)*(100-50))*.25/1e6 and tumor==1 and excluded==0

    labels = np.array([1,1,6,3],dtype=np.uint8)
    test_hash = "0123456789abcdef"*4
    first = shuffled_labels(labels,xy,all_tumor,test_hash)
    second = shuffled_labels(labels,xy,all_tumor,test_hash)
    for a,b in zip(first,second,strict=True):
        np.testing.assert_array_equal(a,b)
    assert np.all(first[0].sum(axis=1)==2) and first[1].all()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--selection",type=Path,required=True)
    parser.add_argument("--assets",type=Path,required=True)
    parser.add_argument("--lock",type=Path,required=True)
    parser.add_argument("--out",type=Path,required=True)
    parser.add_argument("--runtime",type=Path,required=True)
    args = parser.parse_args()
    start=time.monotonic()
    synthetic_checks()
    lock = json.loads(verified(args.lock,LOCK_SHA).read_text())
    selected = json.loads(verified(
        args.selection, lock["inputs_sha256"]["private_hash_order_selection_with_excluded_families"]
    ).read_text())
    records = selected["selected"]
    hashes = [r["crop_sha256"] for r in records]
    if len(set(hashes)) != 12 or hashes != sorted(hashes):
        raise ValueError("The fixed 12-field order changed")
    observations = [score(row,args.assets,i) for i,row in enumerate(records,1)]
    values = [row["compact_density_minus_mean_shuffle_per_mm2"] for row in observations
              if row["compact_density_minus_mean_shuffle_per_mm2"] is not None]
    result = {
        "experiment":"E222","preanalysis_lock_sha256":LOCK_SHA,
        "selected_fields":len(observations),
        "selected_families":len({r["family"] for r in records}),
        "field_pool_count_before_family_exclusion":112,
        "excluded_fields_by_related_case_family":selected["excluded_by_training_family"],
        "assay_scores_or_reader_labels_read":0,
        "model_forward_calls":0,"shuffles_per_field":SHUFFLES,
        "field_summary":{
            "median_compact_density_per_mm2":float(np.median([r["compact_cancer_anchor_density_per_mm2"] for r in observations])),
            "median_simple_density_per_mm2":float(np.median([r["simple_cancer_anchor_density_per_mm2"] for r in observations])),
            "median_tumor_area_fraction":float(np.median([r["predicted_tumor_area_fraction"] for r in observations])),
            "shuffle_defined_fields":len(values),
            "positive_compact_excess_fields":sum(x>0 for x in values),
            "zero_compact_excess_fields":sum(x==0 for x in values),
            "negative_compact_excess_fields":sum(x<0 for x in values),
            "median_compact_excess_per_mm2":float(np.median(values)) if values else None,
        },
        "first_two_observed_fields_independently_replayed":True,
        "synthetic_geometry_and_shuffle_checks_passed":True,
        "fields":observations,
    }
    for path, obj in ((args.out,result),(args.runtime,{
        "elapsed_seconds":time.monotonic()-start,
        "max_rss_bytes":resource.getrusage(resource.RUSAGE_SELF).ru_maxrss*(1 if sys.platform=="darwin" else 1024),
        "scoring_worker_sha256":hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
    })):
        with path.open("x") as stream:
            json.dump(obj,stream,indent=2,sort_keys=True,allow_nan=False)
            stream.write("\n")


if __name__=="__main__":
    main()
