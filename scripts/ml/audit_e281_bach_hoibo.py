"""Replay Høibø on four pinned BACH fields and join original regional annotations."""

import argparse
import hashlib
import importlib.util
import json
import os
import sys
from pathlib import Path
from zipfile import ZipFile

import numpy as np
import shapely

from scripts.ml import run_breast_epithelium_field_pilot as hoibo


ROOT = Path(__file__).resolve().parents[2]
REPORT = ROOT / "outputs/mask-error-driven-loop-20261205"
LOCK = REPORT / "e281-bach-hoibo-lock.json"
LESIONS = ("in_situ", "invasive")
STRATA = ("full", "boundary", "interior")
METHODS = ("area_avg_2x2_half_up", "antialiased_pillow_lanczos")
ASSESSMENT_UM = 512
INSET_UM = 20
ASSESSMENT = np.s_[256:768, 256:768]


def digest(path):
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def verify(path, expected):
    if path.is_symlink() or digest(path) != expected:
        raise ValueError(f"Pinned input changed: {path.name}")
    return path


def read(path, expected):
    return json.loads(verify(path, expected).read_bytes())


def import_worker(path, expected, alias):
    spec = importlib.util.spec_from_file_location(alias, verify(path, expected))
    module = importlib.util.module_from_spec(spec)
    sys.modules[alias] = module
    spec.loader.exec_module(module)
    return module


def write(path, value):
    with path.open("x") as stream:
        stream.write(
            json.dumps(value, indent=2, sort_keys=True, allow_nan=False) + "\n"
        )


def source_model(directory, pins):
    verify(Path(hoibo.__file__), pins["cpu_field_adapter"])
    model = verify(directory / "breast_epithelium_segmentation.onnx", pins["model"])
    assert pins["model"] == hoibo.MODEL_SHA256
    with ZipFile(
        verify(directory / "official-model.zip", pins["model_release_archive"])
    ) as archive:
        (member,) = archive.infolist()
        assert member.filename == "breast_epithelium_segmentation_single_output.onnx"
        assert (
            member.file_size == 6_982_964 and archive.read(member) == model.read_bytes()
        )
    metadata = read(
        directory / "official-pipeline.json", pins["fast_pipeline_metadata"]
    )
    pipeline = read(directory / "official-pipeline.zip", pins["fast_pipeline_text"])[
        "text"
    ]
    (dependency,) = metadata["needs"]
    assert dependency["id"] == "breast-epithelium-segmentation-model"
    assert dependency["license_name"] == "CC BY-SA 4.0"
    assert all(
        token in pipeline
        for token in (
            'Attribute classes "Background;invasive;benign;inSitu"',
            "Attribute patch-size 1024 1024",
            "Attribute patch-magnification 10",
            "Attribute scale-factor 0.00392156862",
            "Attribute patch-overlap 0.30",
            "Attribute mask-threshold 0.1",
        )
    )
    return model


def annotation_support(regions, field):
    raw = {
        label: shapely.union_all(
            [r.polygon for r in regions if r.label == label and r.polygon.is_valid]
        )
        for label in (*LESIONS, "benign")
    }
    valid_overlap = shapely.union_all(
        [
            raw["in_situ"] & raw["invasive"],
            raw["benign"] & (raw["in_situ"] | raw["invasive"]),
        ]
    )
    invalid_boxes = shapely.union_all(
        [shapely.box(*r.polygon.bounds) for r in regions if not r.polygon.is_valid]
    )
    ambiguous = valid_overlap | invalid_boxes
    exclusive = {label: shape - ambiguous for label, shape in raw.items()}
    unmarked = field - (shapely.union_all(list(raw.values())) | ambiguous)
    area = {
        label: float((shape & field).area)
        for label, shape in {
            **exclusive,
            "ambiguous": ambiguous,
            "unmarked": unmarked,
            "competing_labels": valid_overlap,
            "invalid_polygon_boxes": invalid_boxes,
        }.items()
    }
    assert (
        abs(
            sum(area[label] for label in (*exclusive, "ambiguous", "unmarked"))
            - field.area
        )
        < 1e-6
    )
    shapes = {}
    for label in LESIONS:
        region = exclusive[label]
        interior = shapely.buffer(region, -INSET_UM, quad_segs=16)
        shapes[label] = {
            "full": region & field,
            "boundary": (region - interior) & field,
            "interior": interior & field,
        }
    return shapes, area


def fractional_weights(shape, cells):
    shapely.prepare(shape)
    inside = shapely.covers(shape, cells)
    edge = (~inside) & shapely.intersects(shape, cells)
    weights = inside.astype("float64")
    weights[edge] = shapely.area(shapely.intersection(shape, cells[edge]))
    assert (weights >= 0).all() and (weights <= 1 + 1e-10).all()
    assert abs(weights.sum() - shape.area) <= max(1e-8, shape.area * 1e-10)
    return weights


def grid_weights(shapes, field):
    x0, y0, x1, y1 = field.bounds
    x, y = np.meshgrid(np.arange(x0, x1), np.arange(y0, y1))
    cells = shapely.box(x, y, x + 1, y + 1)
    weights = {
        stratum: {
            label: fractional_weights(shapes[label][stratum], cells)
            for label in LESIONS
        }
        for stratum in STRATA
    }
    for label in LESIONS:
        np.testing.assert_allclose(
            weights["boundary"][label] + weights["interior"][label],
            weights["full"][label],
            rtol=0,
            atol=1e-9,
        )
    for grid in weights.values():
        assert np.all(grid["in_situ"] + grid["invasive"] <= 1 + 1e-9)
    return weights


def original_input(slide, geometry, box):
    x0, y0, x1, y1 = box
    assert (
        geometry.mpp == (0.5, 0.5) and geometry.level == 0 and geometry.downsample == 1
    )
    assert float(slide.properties["aperio.MPP"].replace(",", ".")) == 0.5
    assert not any(
        0.97 * 0.95 <= 0.5 * factor <= 0.97 * 1.05 for factor in slide.level_downsamples
    )
    assert (
        0 <= x0 < x1 <= geometry.dimensions[0]
        and 0 <= y0 < y1 <= geometry.dimensions[1]
    )
    assert x1 - x0 == y1 - y0 == 2048
    raw = np.asarray(slide.read_region((x0, y0), 0, (2048, 2048)))
    assert raw.shape == (2048, 2048, 4) and np.all(raw[..., 3] == 255)
    for dy in (0, 1024):
        for dx in (0, 1024):
            separate = np.asarray(
                slide.read_region((x0 + dx, y0 + dy), 0, (1024, 1024))
            )
            assert np.array_equal(separate, raw[dy : dy + 1024, dx : dx + 1024])
    return np.ascontiguousarray(raw[..., :3])


def prepare_case(openslide, reader, resampler, sources, e279, e69, prior_cores):
    items = {}
    for kind in ("svs", "xml"):
        entry = sources[kind]
        path = sources["root"] / entry["path"]
        assert (
            path.resolve()
            == sources["root"].resolve() / "original" / f"{e279['public_slide']}.{kind}"
        )
        reader.source_bytes(path, entry)
        items[kind] = path
    best = e279["best"]
    native = np.asarray(best["context_level0_xyxy"])
    core = np.asarray(best["assessment_level0_xyxy"])
    assert np.array_equal(core - native, [512, 512, -512, -512])
    assert np.all(core % 2 == 0) and e279["same_field_at_least_5pct_each"] > 0
    assert np.array_equal((core[:2] + core[2:]) * 0.25, best["center_um_xy"])
    field = shapely.box(*(core * 0.5))
    assert field.area == ASSESSMENT_UM**2
    assert all((field & region).area == 0.0 for region in prior_cores)
    with openslide.OpenSlide(items["svs"]) as slide:
        geometry = reader.native(slide)
        assert list(geometry.dimensions) == e69["native_geometry"]["dimensions"]
        assert list(geometry.mpp) == e69["native_geometry"]["mpp"]
        rgb = original_input(slide, geometry, native)
    regions, xml_mpp = reader.parse_regions(items["xml"].read_bytes(), 0.5)
    assert abs(xml_mpp - 0.466667) < 1e-8
    shapes, area = annotation_support(regions, field)
    for label in LESIONS:
        assert abs(area[label] / field.area - best[f"{label}_fraction"]) < 1e-12
        assert area[label] >= 0.05 * field.area
    masks = grid_weights(shapes, field)
    model_rgb = {method: resampler.transform(rgb, method) for method in METHODS}
    assert all(
        image.dtype == np.uint8 and image.shape == (1024, 1024, 3)
        for image in model_rgb.values()
    )
    return (
        model_rgb,
        masks,
        {
            "svs_sha256": sources["svs"]["sha256"],
            "xml_sha256": sources["xml"]["sha256"],
            "rgb_sha256": reader.array_digest(rgb),
            "model_input_sha256": {
                method: reader.array_digest(image)
                for method, image in model_rgb.items()
            },
            "weights_sha256": {
                stratum: {
                    label: reader.array_digest(values)
                    for label, values in weights.items()
                }
                for stratum, weights in masks.items()
            },
            "assessment_area_um2": area,
            "context_quadrants_equal_and_fully_opaque": True,
        },
    )


def region_scores(posterior, winners, weights, area, common):
    if not common:
        return None
    w = weights * (common / area)
    assert abs(w.sum() - common) < 1e-8
    means = np.einsum("xyc,xy->c", posterior, w, dtype=np.float64) / common
    hard = np.bincount(winners.ravel(), weights=w.ravel(), minlength=4) / common
    assert abs(means.sum() - 1) < 1e-6 and abs(hard.sum() - 1) < 1e-10
    invasive, in_situ = means[1], means[3]
    return {
        "mean_probabilities": dict(zip(hoibo.CLASSES, means.tolist(), strict=True)),
        "argmax_area_fractions": dict(zip(hoibo.CLASSES, hard.tolist(), strict=True)),
        "mean_total_epithelial_probability": float(means[1:].sum()),
        "mean_invasive_minus_in_situ": float(invasive - in_situ),
        "mean_invasive_plus_in_situ": float(invasive + in_situ),
        "invasive_share_of_two_carcinoma_channels": float(
            invasive / (invasive + in_situ)
        )
        if invasive + in_situ > 0
        else None,
        "weak_carcinoma_channel_support": bool(invasive + in_situ < 0.05),
    }


def score_field(rgb, masks, session, model_input, model_output):
    scaled = rgb[None].astype(np.float32) * np.float32(1.0 / 255.0)
    (full,) = session.run([model_output], {model_input: scaled})
    assert full.shape == (1, 1024, 1024, 4) and np.isfinite(full).all()
    assert full.min() >= 0 and full.max() <= 1
    np.testing.assert_allclose(full.sum(axis=-1), 1.0, atol=1e-5, rtol=0)
    posterior = full[0][ASSESSMENT]
    winners = posterior.argmax(axis=-1)
    results = {}
    for stratum, weights in masks.items():
        areas = {label: float(values.sum()) for label, values in weights.items()}
        common = min(areas.values())
        scores = {
            label: region_scores(posterior, winners, values, areas[label], common)
            for label, values in weights.items()
        }
        contrast = (
            scores["invasive"]["mean_invasive_minus_in_situ"]
            - scores["in_situ"]["mean_invasive_minus_in_situ"]
            if common
            else None
        )
        results[stratum] = {
            "eligible_area_um2": areas,
            "equal_support_area_per_class_um2": common,
            "scores_by_author_label": scores,
            "invasive_minus_in_situ_paired_contrast": contrast,
        }
    return results, hashlib.sha256(full.tobytes()).hexdigest()


def summarize(donors):
    summary = {}
    for method in METHODS:
        summary[method] = {}
        for stratum in STRATA:
            contrasts = [
                row["models"][method][stratum]["invasive_minus_in_situ_paired_contrast"]
                for row in donors.values()
            ]
            values = [value for value in contrasts if value is not None]
            summary[method][stratum] = {
                "supported_donors": len(values),
                "positive_donors": sum(value > 0 for value in values),
                "median_paired_contrast": float(np.median(values)) if values else None,
            }
    return summary


def run(args):
    import onnxruntime as ort
    import openslide

    lock = read(LOCK, args.lock_sha256)
    pins = lock["source_sha256"]
    verify(
        REPORT / "e239-hoibo-rim-resampling-verification.json",
        pins["e239_numeric_result"],
    )
    e69 = read(args.e69_dir / "geometry-lock.json", pins["e69_geometry"])
    e70 = read(args.e70_dir / "alternate-geometry-lock.json", pins["e70_geometry"])
    e279 = read(args.e279_geometry, pins["e279_geometry"])
    src = read(args.acquisition / "acquisition-manifest.json", pins["e69_acquisition"])
    model = source_model(args.model_dir, pins)
    e69_reader = import_worker(
        args.e69_dir / "run_bach_geometry.py", pins["e69_parser"], "e281_e69_reader"
    )
    resampler = import_worker(
        args.e239_adapter, pins["e239_resampling_worker"], "e281_e239_resampler"
    )
    assert (
        resampler.METHODS == METHODS
        and e69["source_acquisition"]["sha256"] == pins["e69_acquisition"]
    )
    roster = lock["roster"]
    assert [row["public_slide"] for row in e279] == roster
    assert (
        [row["alias"] for row in e69["cases"]]
        == [row["alias"] for row in src["original_pairs"]]
        == roster
    )
    captures = {}
    receipts = {}
    for native, old, source in zip(
        e279, e69["cases"], src["original_pairs"], strict=True
    ):
        alias = old["alias"]
        prior_cores = list(old["fields"]) + [
            p
            for p in e70["fields"]
            if p["eligible"] and p["context_rgb_sha256"] and p["alias"] == alias
        ]
        prior_boxes = [
            shapely.box(*(np.asarray(row["core_level0_xyxy"]) * 0.5))
            for row in prior_cores
        ]
        rgb, masks, receipt = prepare_case(
            openslide,
            e69_reader,
            resampler,
            {**source, "root": args.acquisition},
            native,
            old,
            prior_boxes,
        )
        captures[alias] = (rgb, masks)
        receipts[alias] = receipt

    args.output.mkdir(mode=0o700, exist_ok=False)
    receipt = args.output / "before-scores.private.json"
    write(
        receipt,
        {
            "lock_sha256": args.lock_sha256,
            "model_sha256": pins["model"],
            "worker_sha256": digest(Path(__file__)),
            "cases": receipts,
        },
    )
    receipt.chmod(0o400)
    session, model_input, model_output = hoibo._session(ort, model, 4)
    donors = {}
    replay_hashes = {}
    for alias, (rgb, masks) in captures.items():
        models, replay_hashes[alias] = {}, {}
        for method, image in rgb.items():
            models[method], replay_hashes[alias][method] = score_field(
                image, masks, session, model_input, model_output
            )
        donors[alias] = {
            "assessment_area_um2": receipts[alias]["assessment_area_um2"],
            "models": models,
        }
    write(args.output / "posterior-hashes.private.json", replay_hashes)
    write(
        args.output / "aggregate.json",
        {
            "experiment": "E281",
            "lock_sha256": args.lock_sha256,
            "pre_score_receipt_sha256": digest(receipt),
            "worker_sha256": digest(Path(__file__)),
            "model_sha256": pins["model"],
            "providers": session.get_providers(),
            "threads": 4,
            "native_um_per_pixel": 0.5,
            "model_grid_um_per_pixel": 1.0,
            "context_um": 1024,
            "boundary_inset_um": INSET_UM,
            "assessment_um": ASSESSMENT_UM,
            "donors": donors,
            "summary": summarize(donors),
            "new_model_fits": 0,
            "new_image_or_model_transfers": 0,
            "cluster_jobs": 0,
        },
    )
    print(
        json.dumps({"donors": len(donors), "cpu_forwards": len(donors) * len(METHODS)})
    )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--lock-sha256", required=True)
    for name in (
        "e279-geometry",
        "e69-dir",
        "e70-dir",
        "acquisition",
        "model-dir",
        "e239-adapter",
        "output",
    ):
        parser.add_argument(f"--{name}", type=Path, required=True)
    os.umask(0o077)
    run(parser.parse_args())


if __name__ == "__main__":
    main()
