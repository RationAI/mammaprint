"""Measure the released BCaCAD binary morphology against frozen author labels."""

import argparse
import hashlib
import json
from pathlib import Path

import cv2
import numpy as np
import skimage
from PIL import Image
from scipy import ndimage
from skimage.morphology import remove_small_holes, remove_small_objects

from scripts.ml import audit_e407_ternopil_components as native


PROTOCOL_SHA = "710544e949e4f8c72dfcd2ed0366a3ae95f7719bd4c07b87193abd37b2eefbca"
E409_LOCK_SHA = "35d0ba096c8557b2098efc9701249f86311c35d4cc9c972bf528c9fb6da6b6e5"
E409_RESULT_SHA = "961ff8b5f336e1635232c41522852e7606b2b6d1497de249d27173d8a61c013f"
PITCH = 254
STEP = 4000
PHASES = ((0, 0), (2000, 0), (0, 2000), (2000, 2000))
SUPPORT = ("full_support", "any_overlap")
STAGES = ("unprocessed", "remove_lt200", "complete_cascade")
SIZE_EDGES = (0, 100_000_000, 400_000_000, 3_200_000_000)
SIZE_KEYS = ("lt100_um2", "100_to_lt400_um2", "400_to_lt3200_um2", "ge3200_um2")


def lattice_cover(rect, phase, step):
    edges = np.asarray(rect, dtype=np.int64).reshape(2, 2)
    phase = np.asarray(phase, dtype=np.int64)
    indices = np.stack(((edges[0] - phase) // step, -((phase - edges[1]) // step)))
    return (indices * step + phase).ravel()


def source_area(rect, phase_rect, step):
    x0, y0, x1, y1 = phase_rect
    x = np.arange(x0, x1, step)
    y = np.arange(y0, y1, step)
    w = np.minimum(x + step, rect[2]) - np.maximum(x, rect[0])
    h = np.minimum(y + step, rect[3]) - np.maximum(y, rect[1])
    return h[:, None] * w


def morphology(binary):
    # scikit-image 0.26 renamed min_size and area_threshold to an
    # inclusive max_size. These values reproduce the author's strict cutoffs.
    removed = remove_small_objects(binary, max_size=199, connectivity=1)
    filled = remove_small_holes(removed, max_size=299, connectivity=1)
    closed = (
        cv2.morphologyEx(
            filled.astype(np.uint8), cv2.MORPH_CLOSE, np.ones((5, 5), np.uint8)
        )
        > 0
    )

    labels, _ = ndimage.label(binary)
    independent_removed = binary & (np.bincount(labels.ravel())[labels] >= 200)
    labels, _ = ndimage.label(~independent_removed)
    independent_filled = independent_removed | (
        np.bincount(labels.ravel())[labels] < 300
    )
    dilated = ndimage.maximum_filter(
        independent_filled, size=5, mode="constant", cval=0
    )
    independent_closed = ndimage.minimum_filter(
        dilated, size=5, mode="constant", cval=1
    )
    native.require(
        np.array_equal(removed, independent_removed)
        and np.array_equal(filled, independent_filled)
        and np.array_equal(closed, independent_closed),
        "Independent BCaCAD morphology disagrees",
    )
    return removed, filled, closed


def fixture():
    islands = np.zeros((64, 64), dtype=bool)
    islands[2:12, 2:22] = islands[24:34, 3:23] = True
    islands[2, 2] = False
    islands[12, 22] = True  # Diagonal contact must not rescue the 199-cell island.
    removed, _, _ = morphology(islands)
    native.require(
        not removed[:20].any() and removed[24:34, 3:23].all(), "199/200 cutoff failed"
    )

    holes = np.ones((64, 64), dtype=bool)
    holes[5:15, 3:33] = holes[30:40, 6:36] = False
    holes[5, 3] = True
    _, filled, _ = morphology(holes)
    native.require(
        filled[5:15, 3:33].all() and not filled[30:40, 6:36].any(),
        "299/300 cutoff failed",
    )

    mask = np.array([[1, 0, 1], [1, 1, 0]], dtype=bool)
    shape_rect = (0, 0, 9, 6)
    for phase in ((0, 0), (2, 0), (0, 2), (2, 2)):
        bounds = lattice_cover(shape_rect, phase, 4)
        exact = native.area_raster(mask, bounds, 4, 3)
        brute = np.zeros_like(exact)
        for y, row in enumerate(mask):
            for x, keep in enumerate(row):
                if keep:
                    for dy in range(3):
                        for dx in range(3):
                            brute[
                                (y * 3 + dy - bounds[1]) // 4,
                                (x * 3 + dx - bounds[0]) // 4,
                            ] += 1
        native.require(
            np.array_equal(brute, exact), "Exact sparse phase fixture failed"
        )


def pinned_components(mask, spec, old, opening):
    labels, _ = ndimage.label(mask, structure=np.ones((3, 3), dtype=np.int8))
    objects = ndimage.find_objects(labels)
    boxes = np.asarray([(x.start, y.start, x.stop, y.stop) for y, x in objects]) * PITCH
    counts = np.bincount(labels.ravel())[1:]
    dims = mask.shape[1] * PITCH, mask.shape[0] * PITCH
    cores = native.grid(dims, 512000, 256000)
    native.require(
        np.array_equal(cores, spec["center_core_bounds_xyxy_quanta_row_major"]),
        "E407 core geometry changed",
    )
    assignment, margins, *_ = native.component_positions(
        boxes, cores, dims, 512000, 256000
    )
    chosen = np.flatnonzero(assignment >= 0)
    refs = spec["component_reference_arrays"]
    actual = [(i + 1, assignment[i], counts[i], margins[i]) for i in chosen]
    expected = [
        tuple(
            row[k]
            for k in (
                "native_component_label",
                "core_index_row_major_zero_based",
                "native_component_positive_cells",
                "min_margin_coordinate_quanta",
            )
        )
        for row in refs
    ]
    sizes = counts[chosen] * PITCH**2
    native.require(
        actual == expected
        and len(chosen)
        == old["complete_in_fixed_core_deduplicated"]["components"]
        == opening["components"]
        and int(sizes.sum())
        == old["complete_component_retained_area_quanta2"]
        == opening["native_area_quanta2"]
        and int(counts.sum()) * PITCH**2 == old["total_mask_area_quanta2"],
        "Frozen E407/E409 component membership or exact area differs",
    )
    return labels, objects, boxes, chosen, sizes


def field_retention(mask, spec, old, opening):
    labels, objects, boxes, chosen, sizes = pinned_components(mask, spec, old, opening)
    field = (0, 0, mask.shape[1] * PITCH, mask.shape[0] * PITCH)
    retained = np.zeros(
        (len(PHASES), len(SUPPORT), len(STAGES), len(chosen)), dtype=np.int64
    )
    metrics = np.zeros((len(PHASES), len(SUPPORT), len(STAGES), 4), dtype=np.int64)
    for pi, phase in enumerate(PHASES):
        extent = lattice_cover(field, phase, STEP)
        union = native.area_raster(mask, extent, STEP, PITCH)
        covered = source_area(field, extent, STEP)
        native.require(
            int(union.sum()) == old["total_mask_area_quanta2"]
            and int(covered.sum()) == field[2] * field[3]
            and (union <= covered).all(),
            "Native whole-field projection did not conserve physical area",
        )
        accepted = np.empty((len(SUPPORT), len(STAGES), *union.shape), dtype=bool)
        unknown = covered - union
        for i, original in enumerate((union == STEP**2, union > 0)):
            removed, _, cascade = morphology(original)
            for j, keep in enumerate((original, removed, cascade)):
                accepted[i, j] = keep
                metrics[pi, i, j] = (
                    union[keep].sum(),
                    unknown[keep].sum(),
                    unknown[keep & ~original].sum(),
                    (STEP**2 - covered[keep]).sum(),
                )
        native.require(
            not (accepted[0] & ~accepted[1]).any(), "Full support exceeded any overlap"
        )
        assigned_union = np.zeros(union.shape, dtype=np.int64)
        for ci, index in enumerate(chosen):
            y, x = objects[index]
            crop = lattice_cover(boxes[index], phase, STEP)
            x0, y0, x1, y1 = (crop - np.tile(extent[:2], 2)) // STEP
            pixels = np.s_[y0:y1, x0:x1]
            component = native.area_raster(
                labels[y, x] == index + 1,
                crop,
                STEP,
                PITCH,
                native_offset_xy=(x.start, y.start),
            )
            native.require(
                int(component.sum()) == sizes[ci],
                "Component projection lost native area",
            )
            assigned_union[pixels] += component
            retained[pi, :, :, ci] = (
                accepted[..., pixels[0], pixels[1]] * component
            ).sum(axis=(-2, -1))
        native.require(
            int(assigned_union.sum()) == int(sizes.sum())
            and (assigned_union <= union).all()
            and (retained[pi] <= sizes).all()
            and (retained[pi, 1, 0] == sizes).all(),
            "Assigned component partition or permissive unprocessed closure failed",
        )
    return sizes, retained, metrics


def summarize(sizes, kept, totals):
    phases = {}
    for pi, (x, y) in enumerate(PHASES):
        phase = f"{x // 1000},{y // 1000}"
        phases[phase] = {}
        for i, support in enumerate(SUPPORT):
            phases[phase][support] = {}
            for j, stage in enumerate(STAGES):
                rows = kept[pi, i, j]
                whole, unclassified, added, outside = map(int, totals[pi, i, j])
                phases[phase][support][stage] = {
                    "complete_components_zero_partial_full": [
                        int((rows == 0).sum()),
                        int(((rows > 0) & (rows < sizes)).sum()),
                        int((rows == sizes).sum()),
                    ],
                    "retained_complete_component_area_quanta2": int(rows.sum()),
                    "retained_whole_field_label_area_quanta2": whole,
                    "unclassified_area_foreground_quanta2": unclassified,
                    "unclassified_area_added_vs_unprocessed_quanta2": added,
                    "area_foreground_outside_source_extent_quanta2": outside,
                }
    bands = np.searchsorted(SIZE_EDGES, sizes, side="right") - 1
    stable = {}
    for j, stage in enumerate(STAGES):
        erased = (kept[:, 1, j] == 0).all(axis=0)
        survives = (kept[:, 0, j] > 0).all(axis=0)
        uncertain = ~(erased | survives)
        stable[stage] = {}
        for key, select in (
            ("all", np.ones(len(sizes), dtype=bool)),
            *zip(SIZE_KEYS, (bands == i for i in range(len(SIZE_KEYS))), strict=True),
        ):
            stable[stage][key] = {
                "components": int(select.sum()),
                "native_area_quanta2": int(sizes[select].sum()),
                "erased_any_overlap_every_phase": int(
                    np.count_nonzero(erased & select)
                ),
                "retains_full_support_every_phase": int(
                    np.count_nonzero(survives & select)
                ),
                "unresolved": int(np.count_nonzero(uncertain & select)),
            }
    return {"by_phase": phases, "across_phases": stable}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--fixture-only", action="store_true")
    parser.add_argument("--operator-join", type=Path)
    parser.add_argument("--e407-reference", type=Path)
    parser.add_argument("--output", type=Path)
    args = parser.parse_args()
    cv2.setNumThreads(1)
    fixture()
    if args.fixture_only:
        return
    if not all((args.operator_join, args.e407_reference, args.output)):
        parser.error(
            "The pinned operator join, E407 reference and new output are required"
        )
    root = (
        Path(__file__).resolve().parents[2] / "outputs/mask-error-driven-loop-20261205"
    )
    protocol = (
        (root / "e501-bcacad-label-geometry.md")
        .read_bytes()
        .split(b"\n## Results\n", 1)[0]
    )
    native.require(
        hashlib.sha256(protocol).hexdigest() == PROTOCOL_SHA,
        "Frozen E501 protocol changed",
    )
    e409_rules = json.loads(
        native.pinned(
            root / "e409-ternopil-tumor-opening-lock.json", E409_LOCK_SHA
        ).read_bytes()
    )
    e409 = json.loads(
        native.pinned(
            root / "e409-ternopil-tumor-opening.json", E409_RESULT_SHA
        ).read_bytes()
    )
    e407 = json.loads(
        native.pinned(
            root / "e407-ternopil-tumor-components.json",
            e409_rules["e407_result_sha256"],
        ).read_bytes()
    )
    native.pinned(Path(native.__file__), e409_rules["e407_worker_sha256"])
    join = json.loads(
        native.pinned(
            args.operator_join, e409_rules["e399_operator_join_sha256"], private=True
        ).read_bytes()
    )
    native.require(
        tuple(sorted(row["case"] for row in join)) == native.CASES,
        "Unexpected frozen case roster",
    )
    cases = {}
    data = []
    for row in join:
        case = row["case"]
        spec = json.loads(
            native.pinned(
                args.e407_reference / f"{case}.json",
                e409_rules["e407_case_geometry_json_sha256"][case],
                private=True,
            ).read_bytes()
        )
        native.require(
            spec["case"] == case
            and spec["normalized_native_mask_sha256"] == row["normalized_mask_sha256"],
            "Case provenance changed",
        )
        native.pinned(
            args.e407_reference / spec["exact_area_archive"],
            spec["exact_area_archive_sha256"],
            private=True,
        )
        native.pinned(
            Path(row["original_mask"]), row["original_mask_sha256"], private=True
        )
        with Image.open(
            native.pinned(
                Path(row["normalized_mask"]),
                row["normalized_mask_sha256"],
                private=True,
            )
        ) as image:
            native.require(
                image.mode == "L" and image.size == (4096, 3286),
                "Frozen native mask shape changed",
            )
            raster = np.asarray(image)
        native.require(
            ((raster == 0) | (raster == 255)).all(), "Expected canonical binary labels"
        )
        values = field_retention(
            raster == 255,
            spec,
            e407["cases"][case],
            e409["cases"][case]["components"]["all"],
        )
        cases[case] = summarize(*values)
        data.append(values)
    sizes = np.concatenate([t[0] for t in data])
    native.require(
        len(sizes) == e409["pooled_components"]["all"]["components"] == 433,
        "Frozen aggregate denominator changed",
    )
    native.write(
        args.output,
        {
            "experiment": "E501",
            "protocol_sha256": PROTOCOL_SHA,
            "worker_sha256": native.sha(Path(__file__)),
            "e407_result_sha256": e409_rules["e407_result_sha256"],
            "e409_result_sha256": E409_RESULT_SHA,
            "e399_operator_join_sha256": e409_rules["e399_operator_join_sha256"],
            "e407_case_geometry_sha256": e409_rules["e407_case_geometry_json_sha256"],
            "opencv_version": cv2.__version__,
            "scikit_image_version": skimage.__version__,
            "coordinate_unit_um": 0.001,
            "native_pitch_um": 0.254,
            "output_pitch_um": 4,
            "whole_field_donor_count": len(cases),
            "whole_field_author_label_area_quanta2": sum(
                row["total_mask_area_quanta2"] for row in e407["cases"].values()
            ),
            "independent_morphology_arm_checks": len(cases)
            * len(PHASES)
            * len(SUPPORT),
            "assessed_components": len(sizes),
            "exact_component_rasters_checked": len(sizes) * len(PHASES),
            "source_rgb_or_model_opened": False,
            "synthetic_fixtures_passed": True,
            "cases": cases,
            "pooled": summarize(
                sizes,
                np.concatenate([t[1] for t in data], axis=-1),
                np.sum([t[2] for t in data], axis=0),
            ),
        },
    )


if __name__ == "__main__":
    main()
