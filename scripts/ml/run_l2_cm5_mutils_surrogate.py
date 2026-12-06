"""Fit an outcome-blind MuTILs area surrogate on exact L2 Virchow2 tiles."""

from __future__ import annotations

import argparse
import csv
import hashlib
import json
import os
import re
from collections import defaultdict
from concurrent.futures import ThreadPoolExecutor
from functools import partial
from pathlib import Path
from tempfile import TemporaryDirectory
from time import perf_counter

import numpy as np
import pandas as pd
import pyarrow.parquet as pq
import requests
from PIL import Image
from scipy.stats import rankdata
from sklearn.metrics import roc_auc_score
from sklearn.model_selection import GroupKFold
from threadpoolctl import threadpool_limits

from ml.ridge_screening import ridge_path
from preprocessing.slide_statistics import _matrix, digest, file_digest
from scripts.ml.fit_magnification_mask_screen import auc_draws, write_rows
from scripts.ml.magnification_mask_policies import load_reference_roster
from scripts.ml.pool_magnification_masks import Archive, coordinates, load_scores
from scripts.ml.record_families import canonical_family as canonical_family
from scripts.ml.run_l2_cm5_outside_core_diagnostic import partial_scores


TEACHER = "tumor_plus_normal_region_fraction"
MASK_SHA256 = "c0386961eb71d6ab1bbedf9623faa6d10a9cf29d036d86df9b917b501162c448"
TRAINSIZE = 96
VALFIELDS = 112
LEVEL, STRIDE, TILE = 2, 112, 224
ALPHAS = (1.0, 10.0, 100.0, 1000.0)
SEED = 20261205
XOPAT = "https://xopat.rationai.cloud.trusted.e-infra.cz/api/raw"
LIST_API = (
    "https://mlflow-s3.rationai.cloud.trusted.e-infra.cz/api/2.0/mlflow/artifacts/list"
)
URI = re.compile(
    r"mlflow-artifacts:/3/([0-9a-f]{32})/artifacts/(l2_tissue_only_mask_embed_(?:train|val))"
)


def locked(spec):
    path = Path(spec["path"])
    if file_digest(path) != spec["sha256"]:
        raise ValueError(f"Locked asset checksum differs for {path.name}")
    return path


def json_lock(spec):
    return json.loads(locked(spec).read_bytes())


def csv_rows(path):
    with path.open(newline="", encoding="utf-8-sig") as stream:
        return list(csv.DictReader(stream))


def field_key(row):
    return row["slide_id"], int(row["x"]), int(row["y"])


def resolve_archive(config, split):
    spec = config["l2_tissue"][split]
    saved = json_lock(config["archive_manifest"])["embedding_inventory"][
        f"tissue/{split}"
    ]
    if (
        spec["uri"] != saved["artifact_uri"]
        or spec["inventory_sha256"] != saved["inventory_sha256"]
    ):
        raise ValueError(
            "Embedding source does not match the previously verified archive manifest"
        )
    match = URI.fullmatch(spec["uri"])
    if match:
        run_id, subpath = match.groups()
        if not subpath.endswith(f"_{split}"):
            raise ValueError("Embedding archive and requested split disagree")
        query = {"run_id": run_id, "path": subpath}
        entries = []
        with requests.Session() as session:
            while True:
                result = session.get(LIST_API, params=query, timeout=(12, 45))
                result.raise_for_status()
                page = result.json()
                entries.extend(page["files"])
                if not page.get("next_page_token"):
                    break
                query["page_token"] = page["next_page_token"]
        files = {}
        for item in entries:
            name = Path(item["path"])
            if not item["is_dir"] and name.suffix == ".parquet":
                if name.stem in files or name.parent.as_posix() != subpath:
                    raise ValueError("Duplicate or out-of-scope MLflow archive entry")
                files[name.stem] = {"name": name.name, "bytes": int(item["file_size"])}
        base = f"/secure_mlflow/3/{run_id}/artifacts/{subpath}"
        location = (None, base)
    else:
        archive = Archive.open(spec["uri"])
        if archive.directory is None:
            raise ValueError(
                "Only the locked internal tissue archives or local fixtures are supported"
            )
        location = (archive.directory, None)
        files = archive.files
    if len(files) != saved["files"] or digest(files) != spec["inventory_sha256"]:
        raise ValueError(
            "Live tissue inventory size or digest does not match the archive lock"
        )
    return location, files


def download(session, mount, destination, nbytes):
    for attempt in range(3):
        try:
            with session.get(
                XOPAT, params={"path": mount}, timeout=(10, 60), stream=True
            ) as response:
                response.raise_for_status()
                with destination.open("wb") as out:
                    for block in response.iter_content(2**20):
                        out.write(block)
            if destination.stat().st_size != nbytes:
                raise OSError("Stored Parquet size differs from the signed inventory")
            return
        except (requests.RequestException, OSError):
            destination.unlink(missing_ok=True)
            if attempt == 2:
                raise


def select_vectors(path, points, width):
    parquet = pq.ParquetFile(path)
    xy = coordinates(
        parquet.read(columns=["x", "y"], use_threads=False),
        STRIDE,
        "protected tissue bag",
    )
    lookup = {tuple(point): i for i, point in enumerate(xy) if tuple(point) in points}
    wanted = sorted((i, point) for point, i in lookup.items())
    features = {}
    start = 0
    for batch in (
        parquet.iter_batches(columns=["embedding"], batch_size=2048, use_threads=False)
        if wanted
        else ()
    ):
        stop = start + len(batch)
        current = [(i, point) for i, point in wanted if start <= i < stop]
        if current:
            take = [i - start for i, _ in current]
            block = _matrix(batch.column(0).take(take), width)
            features.update(
                {
                    point: vector
                    for (_, point), vector in zip(current, block, strict=True)
                }
            )
        if stop > wanted[-1][0]:
            break
        start = stop
    if len(features) != len(lookup):
        raise ValueError(
            "Parquet embedding stream did not reconcile with requested keys"
        )
    coord_sha = hashlib.sha256(
        np.ascontiguousarray(xy, dtype="<i8").tobytes()
    ).hexdigest()
    return features, coord_sha


def extract_slide(location, files, inventory, scratch, width, task):
    slide, points = task
    if slide not in files:
        return slide, {}, {"bag_sha256": None, "coordinate_sha256": None}
    directory, mount = location
    info = files[slide]
    receipt_root = scratch / "embedding-receipts"
    receipt_root.mkdir(mode=0o700, exist_ok=True)
    cache = receipt_root / digest([inventory, slide, sorted(points), width])
    if cache.exists():
        receipt = json.loads((cache / "receipt.json").read_bytes())
        path = locked(
            {"path": cache / "features.npz", "sha256": receipt.pop("extract_sha256")}
        )
        with np.load(path, allow_pickle=False) as arrays:
            features = {
                tuple(p): vector
                for p, vector in zip(arrays["xy"], arrays["embeddings"], strict=True)
            }
        return slide, features, receipt
    with TemporaryDirectory(prefix="e11-tissue-bag-", dir=scratch) as area:
        if directory is None:
            path = Path(area) / "bag.parquet"
            with requests.Session() as session:
                download(session, f"{mount}/{info['name']}", path, info["bytes"])
        else:
            path = directory / info["name"]
        features, coord_sha = select_vectors(path, points, width)
        receipt = {"bag_sha256": file_digest(path), "coordinate_sha256": coord_sha}
        stage = Path(area) / "result"
        stage.mkdir(mode=0o700)
        selected = sorted(features)
        vectors = (
            np.stack([features[point] for point in selected])
            if selected
            else np.empty((0, width), dtype=np.float32)
        )
        np.savez(stage / "features.npz", xy=selected, embeddings=vectors)
        (stage / "receipt.json").write_text(
            json.dumps(
                {**receipt, "extract_sha256": file_digest(stage / "features.npz")}
            )
            + "\n"
        )
        stage.rename(cache)
        return slide, features, receipt


def extract(config, split, tile_rows, scratch, workers):
    location, files = resolve_archive(config, split)
    requests_by_slide = defaultdict(set)
    for row in tile_rows:
        slide, x, y = field_key(row)
        requests_by_slide[slide].add((x, y))
    scan = load_scores(config["scores"], set(requests_by_slide), LEVEL, STRIDE, scratch)
    runner = partial(
        extract_slide,
        location,
        files,
        config["l2_tissue"][split]["inventory_sha256"],
        scratch,
        config["embedding_width"],
    )
    scores, features, receipts = {}, {}, {}
    with ThreadPoolExecutor(max_workers=workers) as pool:
        results = pool.map(runner, sorted(requests_by_slide.items()))
        for i in range(len(requests_by_slide)):
            try:
                slide, values, receipt = next(results)
            except Exception as exc:
                raise ValueError(
                    f"Protected tissue bag {i + 1} extraction failed ({type(exc).__name__})"
                ) from None
            features.update({(slide, *xy): vector for xy, vector in values.items()})
            receipts[slide] = receipt
            keys = np.asarray(sorted(requests_by_slide[slide]), dtype=np.int64)
            mask_scores = partial_scores(scan, slide, keys)
            scores.update(
                {
                    (slide, *xy): value
                    for xy, value in zip(keys.tolist(), mask_scores, strict=True)
                }
            )
            print(
                f"Extracted {split} tissue bag {i + 1}/{len(requests_by_slide)}",
                flush=True,
            )
    return features, scores, receipts


def region_fraction(mask, box):
    """Integrate fractional border pixels rather than silently rounding a tile."""
    left, top, right, bottom = map(float, box)
    if not (0 <= left < right <= mask.shape[1] and 0 <= top < bottom <= mask.shape[0]):
        raise ValueError("Projected tile is outside the teacher raster")
    x = np.arange(int(np.floor(left)), int(np.ceil(right)))
    y = np.arange(int(np.floor(top)), int(np.ceil(bottom)))
    wx = np.minimum(x + 1, right) - np.maximum(x, left)
    wy = np.minimum(y + 1, bottom) - np.maximum(y, top)
    return float((wy @ mask[np.ix_(y, x)] @ wx) / ((right - left) * (bottom - top)))


def validation_tiles(spec, roster):
    score_run_path = locked(spec["mutils_run"])
    score_run = json.loads(score_run_path.read_bytes())
    inputs = json_lock(spec["mutils_inputs"])
    field_manifest = json_lock(spec["mutils_manifest"])
    source_geometry = json_lock(spec["fast_geometry"])
    reader = {r["id"]: r for r in csv_rows(locked(spec["reader_lock"]))}
    fields = {r["id"]: r for r in field_manifest["fields"]}
    if not (
        score_run["model_sha256"] == MASK_SHA256
        and score_run["manifest_sha256"]
        == spec["mutils_manifest"]["sha256"]
        == inputs["input_manifest"]
        and len(fields) == len(reader) == VALFIELDS
        and fields.keys()
        == inputs["field_inputs"].keys()
        == source_geometry.keys()
        == reader.keys()
    ):
        raise ValueError("E04 model, field roster or hashes do not reconcile")
    result = []
    for name in sorted(fields):
        source = source_geometry[name]
        crop = fields[name]
        reference = inputs["field_inputs"][name]
        geometry_path = Path(spec["geometry_dir"]) / f"{name}.json"
        if file_digest(geometry_path) != reference["geometry_json"]:
            raise ValueError("E04 geometry sidecar differs from its acquisition hash")
        geometry = json.loads(geometry_path.read_bytes())
        box0 = np.asarray(geometry["source_field_xyxy_level0"])
        factor = float(source["native_factor"])
        native_box = np.rint(box0 / factor).astype(int)
        if not (
            geometry["source_path"] == source["path"]
            and crop == geometry["manifest"]
            and crop["sha256"] == reference["crop"]
            and source["native_level"] == LEVEL
            and np.allclose(
                box0,
                np.array(source["source_box"]) * source["source_factor"],
                atol=1e-8,
                rtol=0,
            )
            and np.allclose(box0 / factor, native_box, atol=1e-8, rtol=0)
            and (native_box[:2] % STRIDE == 0).all()
            and np.array_equal(native_box[2:] - native_box[:2], [2 * TILE, 2 * TILE])
            and crop["valid_xyxy"] == [0, 0, 1024, 1024]
        ):
            raise ValueError("E04 footprint does not map to four exact native L2 tiles")
        slide = Path(source["path"]).stem
        if roster[slide]["split"] != "val":
            raise ValueError("E04 validation source has non-validation membership")
        filename = f"{name}-mask.png"
        with Image.open(
            locked(
                {
                    "path": score_run_path.parent / filename,
                    "sha256": score_run["artifact_sha256"][filename],
                }
            )
        ) as image:
            if image.mode != "RGB" or image.size != (1024, 1024):
                raise ValueError("E04 teacher raster dimensions or channels differ")
            regions = np.asarray(image.getchannel("R"))
        codes = score_run["region_codes"]
        positive = np.isin(regions, [codes["TUMOR"], codes["NORMAL"]]).astype(float)
        left, top, right, bottom = crop["central_xyxy"]
        edges_x, edges_y = np.linspace(left, right, 3), np.linspace(top, bottom, 3)
        portions = []
        for row in range(2):
            for col in range(2):
                y, x = int(native_box[1] + TILE * row), int(native_box[0] + TILE * col)
                fraction = region_fraction(
                    positive,
                    (edges_x[col], edges_y[row], edges_x[col + 1], edges_y[row + 1]),
                )
                portions.append(fraction)
                result.append(
                    {
                        "field_id": name,
                        "slide_id": slide,
                        "x": x,
                        "y": y,
                        TEACHER: fraction,
                        "record_family": canonical_family(roster[slide]["record_num"]),
                        "native_l2_mpp_x": source["native_mpp"][0],
                        "native_l2_mpp_y": source["native_mpp"][1],
                        "geometry_sha256": reference["geometry_json"],
                        "teacher_mask_sha256": score_run["artifact_sha256"][filename],
                    }
                )
        if (
            abs(np.mean(portions) - region_fraction(positive, crop["central_xyxy"]))
            > 1e-12
        ):
            raise ValueError("The four positions do not reconstruct the teacher area")
    return result


def training_plan(spec, roster):
    records = json_lock(spec)
    if not (
        len(records) == TRAINSIZE
        and len({field_key(r) for r in records}) == TRAINSIZE
        and len({r["field_id"] for r in records}) == TRAINSIZE
    ):
        raise ValueError("Expected the locked distinct training teacher coordinates")
    result = []
    for row in records:
        slide, x, y = field_key(row)
        membership = roster[slide]
        family = canonical_family(membership["record_num"])
        if not (
            membership["split"] == "train"
            and family == row["record_group"]
            and row["level"] == LEVEL
            and row["stride_x"] == row["stride_y"] == STRIDE
            and row["tile_extent_x"] == row["tile_extent_y"] == TILE
            and row["l2_tile_xyxy"] == [x, y, x + TILE, y + TILE]
            and np.allclose(
                np.array(row["l2_tile_xyxy"]) * row["downsample"],
                row["l2_tile_level0_xyxy"],
                rtol=0,
                atol=1e-8,
            )
            and row["tissue_archive_coordinate"]["coordinate_member"]
        ):
            raise ValueError(
                "Training field does not reconcile with its native geometry and frozen train roster"
            )
        result.append(
            {
                "field_id": row["field_id"],
                "slide_id": slide,
                "x": x,
                "y": y,
                "record_family": family,
                "sampling_cohort": row["cohort"],
                "expected_coordinate_sha256": row["tissue_archive_coordinate"][
                    "coordinate_int64_xy_sha256"
                ],
            }
        )
    if len({r["record_family"] for r in result}) != TRAINSIZE:
        raise ValueError("Training teacher fields share a rankless record family")
    return result


def join_training_labels(rows, teacher_spec, geometry_dir):
    teacher = csv_rows(locked(teacher_spec))
    targets = {record["field_id"]: record for record in teacher}
    scoring = (
        json_lock(teacher_spec["scored_run"]) if "scored_run" in teacher_spec else None
    )
    if scoring is not None and (
        scoring["model_sha256"] != MASK_SHA256 or scoring["fields"] != TRAINSIZE
    ):
        raise ValueError("Training labels use a different MuTILs teacher")
    if (
        len(targets) != TRAINSIZE
        or len(teacher) != TRAINSIZE
        or {r["field_id"] for r in rows} != targets.keys()
    ):
        raise ValueError("Frozen training teacher labels and geometry coverage differ")
    result = []
    for row in rows:
        target = targets[row["field_id"]]
        if (
            scoring is not None
            and scoring["artifact_sha256"][f"{row['field_id']}-mask.png"]
            != target["mask_sha256"]
        ):
            raise ValueError("Training label mask differs from the frozen MuTILs run")
        locked(
            {
                "path": Path(geometry_dir) / f"{row['field_id']}.json",
                "sha256": target["native_geometry_sha256"],
            }
        )
        fraction = float(target[TEACHER])
        if (
            field_key(row) != field_key(target)
            or target["record_family"] != row["record_family"]
            or target["split"] != "train"
            or not 0 <= fraction <= 1
        ):
            raise ValueError("Training teacher label and native geometry differ")
        result.append({**row, TEACHER: fraction})
    return result


def join_tile_rows(rows, features, scores, receipts):
    output = []
    for row in rows:
        key = field_key(row)
        epi, cancer = scores[key]
        output.append(
            {
                **row,
                "has_embedding": key in features,
                "has_mask_scores": bool(np.isfinite([epi, cancer]).all()),
                "existing_epi": float(epi) if np.isfinite(epi) else None,
                "existing_cancer": float(cancer) if np.isfinite(cancer) else None,
                **receipts[row["slide_id"]],
            }
        )
    return output


def publish_cache(destination, binding, rows, features):
    def write(stage):
        write_rows(stage / "tiles.private.csv", rows)
        keys = sorted(features)
        np.savez(
            stage / "features.private.npz",
            slides=[p[0] for p in keys],
            xy=[p[1:] for p in keys],
            embeddings=np.stack([features[p] for p in keys]),
        )

    if not features:
        raise ValueError("No requested embedding was found")
    publish(destination, binding, write)


def publish(destination, details, write):
    if destination.exists():
        raise FileExistsError(destination)
    destination.parent.mkdir(mode=0o700, parents=True, exist_ok=True)
    with TemporaryDirectory(prefix=".e11-surrogate-", dir=destination.parent) as temp:
        stage = Path(temp) / "result"
        stage.mkdir(mode=0o700)
        write(stage)
        manifest = {
            **details,
            "artifacts": {p.name: file_digest(p) for p in sorted(stage.iterdir())},
        }
        (stage / "manifest.json").write_text(
            json.dumps(manifest, indent=2, sort_keys=True) + "\n"
        )
        stage.rename(destination)


def cache_binding(config):
    validated = {
        key: value["sha256"]
        for key, value in config["validation"].items()
        if key != "geometry_dir"
    }
    return digest(
        {
            "validation": validated,
            "roster": config["reference_roster"]["sha256"],
            "inventory": config["l2_tissue"]["val"]["inventory_sha256"],
            "scores": config["scores"]["sha256"],
            "archive_manifest": config["archive_manifest"]["sha256"],
            "embedding_width": config["embedding_width"],
        }
    )


def prepare(config, roster, scratch, output, workers):
    rows = validation_tiles(config["validation"], roster)
    features, scores, receipts = extract(config, "val", rows, scratch, workers)
    joined = join_tile_rows(rows, features, scores, receipts)
    publish_cache(
        output,
        {
            "validation_binding": cache_binding(config),
            "rows_requested": len(rows),
            "rows_with_embedding": sum(row["has_embedding"] for row in joined),
        },
        joined,
        features,
    )


def training_binding(config):
    return digest(
        {
            "geometry": config["train_geometry"]["sha256"],
            "roster": config["reference_roster"]["sha256"],
            "scores": config["scores"]["sha256"],
            "inventory": config["l2_tissue"]["train"]["inventory_sha256"],
            "archive_manifest": config["archive_manifest"]["sha256"],
            "embedding_width": config["embedding_width"],
        }
    )


def prepare_training(config, roster, scratch, output, workers):
    plan = training_plan(config["train_geometry"], roster)
    features, scores, receipts = extract(config, "train", plan, scratch, workers)
    joined = join_tile_rows(plan, features, scores, receipts)
    if any(
        row["coordinate_sha256"] != row["expected_coordinate_sha256"] for row in joined
    ):
        raise ValueError(
            "Training archive coordinate rows differ from the native acquisition lock"
        )
    publish_cache(
        output,
        {
            "training_binding": training_binding(config),
            "rows_requested": len(plan),
            "rows_with_embedding": sum(row["has_embedding"] for row in joined),
        },
        joined,
        features,
    )


def load_cache(path, binding_key, expected_binding):
    manifest = json.loads((path / "manifest.json").read_bytes())
    if manifest[binding_key] != expected_binding:
        raise ValueError("Prepared cache input lock differs from the current lock")
    for name in ("tiles.private.csv", "features.private.npz"):
        locked({"path": path / name, "sha256": manifest["artifacts"][name]})
    rows = csv_rows(path / "tiles.private.csv")
    with np.load(path / "features.private.npz", allow_pickle=False) as arrays:
        features = {
            (s, *xy): vector
            for s, xy, vector in zip(
                arrays["slides"], arrays["xy"], arrays["embeddings"], strict=True
            )
        }
    if {
        field_key(row) for row in rows if row["has_embedding"] == "True"
    } != features.keys():
        raise ValueError(
            "Prepared feature coordinates differ from the audited validation rows"
        )
    return rows, features


def fit_ridge(x, y, groups):
    folds = GroupKFold(n_splits=5, shuffle=True, random_state=SEED)
    cv = []
    for fold, (fit, assess) in enumerate(folds.split(x, y, groups), start=1):
        if set(groups[fit]) & set(groups[assess]):
            raise ValueError(
                "Record family crosses student training and assessment fold"
            )
        weight, bias = ridge_path(x[fit], y[fit], ALPHAS)
        predictions = np.clip(x[assess] @ weight + bias, 0, 1)
        for i, alpha in enumerate(ALPHAS):
            cv.append(
                {
                    "fold": fold,
                    "alpha": alpha,
                    "fit_tiles": len(fit),
                    "assessment_tiles": len(assess),
                    "teacher_mae": float(np.abs(y[assess] - predictions[:, i]).mean()),
                }
            )
    chosen = min(
        ALPHAS,
        key=lambda a: (np.mean([r["teacher_mae"] for r in cv if r["alpha"] == a]), -a),
    )
    weight, bias = ridge_path(x, y, (chosen,))
    return weight[:, 0], float(bias[0]), chosen, cv


def calibrate_old(train, name):
    available = [row for row in train if row[name] is not None]
    if len(available) < 2:
        raise ValueError("Too few training teacher tiles for old-score calibration")
    score = np.array([r[name] for r in available])
    target = np.array([r[TEACHER] for r in available])
    design = np.column_stack((score, np.ones(len(score))))
    if np.ptp(score) == 0:
        return np.array([0.0, target.mean()])
    return np.linalg.lstsq(design, target, rcond=None)[0]


def spearman(target, score):
    y, x = rankdata(target), rankdata(score)
    return float(np.corrcoef(y, x)[0, 1]) if np.ptp(y) and np.ptp(x) else np.nan


def boot_groups(groups, iterations):
    values = [np.flatnonzero(groups == g) for g in np.unique(groups)]
    rng = np.random.default_rng(SEED)
    return [
        np.concatenate([values[i] for i in rng.integers(len(values), size=len(values))])
        for _ in range(iterations)
    ]


def metrics_tile(rows, predicted, calibration):
    data = pd.DataFrame(
        [
            {**row, TEACHER: float(row[TEACHER])}
            for row in rows
            if field_key(row) in predicted and row["has_mask_scores"] == "True"
        ]
    )
    if data.empty:
        raise ValueError(
            "No common scored validation tiles for student and existing masks"
        )
    for col in ("existing_epi", "existing_cancer"):
        data[col] = data[col].astype(float)
    keys = ["slide_id", "x", "y"]
    repeat = data.groupby(keys)[TEACHER].agg(["size", "min", "max"])
    unique = data.groupby([*keys, "record_family"], as_index=False)[
        [TEACHER, "existing_epi", "existing_cancer"]
    ].mean()
    raw = np.array([predicted[field_key(row)] for row in unique.to_dict("records")])
    arrays = {"student": raw}
    for col in ("existing_epi", "existing_cancer"):
        arrays[col] = unique[col].to_numpy()
        slope, intercept = calibration[col]
        arrays[f"{col}_train_calibrated"] = slope * arrays[col] + intercept
    target = unique[TEACHER].to_numpy()
    draws = boot_groups(unique["record_family"].to_numpy(), 2000)
    amps, comparisons, scores = [], [], {}
    for name, raw_score in arrays.items():
        bounded = np.clip(raw_score, 0, 1)
        errors = bounded - target
        amps.append(
            {
                "arm": name,
                "spearman": spearman(target, raw_score),
                "mae": float(np.abs(errors).mean()),
                "rmse": float(np.sqrt(np.mean(errors**2))),
                "tiles": len(target),
                "record_families": unique["record_family"].nunique(),
            }
        )
        scores[name] = np.array(
            [
                [spearman(target[d], raw_score[d]), np.abs(errors[d]).mean()]
                for d in draws
            ]
        )
    for ref in amps[1:]:
        name = ref["arm"]
        delta = scores["student"] - scores[name]
        values = {m: amps[0][m] - ref[m] for m in ("spearman", "mae")}
        limits = np.nanquantile(delta, (0.025, 0.975), axis=0)
        comparisons.append(
            {
                "reference": name,
                "delta_spearman": values["spearman"],
                "delta_mae": values["mae"],
                "spearman_low": limits[0, 0],
                "spearman_high": limits[1, 0],
                "mae_low": limits[0, 1],
                "mae_high": limits[1, 1],
            }
        )
    duplicates = repeat[repeat["size"] > 1]
    return (
        amps,
        comparisons,
        {
            "teacher_repeated_tile_keys": len(duplicates),
            "max_repeated_teacher_range": float(
                (duplicates["max"] - duplicates["min"]).max()
            )
            if len(duplicates)
            else 0.0,
        },
    )


def metrics_fields(rows, predicted, reader_path):
    reader = {row["id"]: row for row in csv_rows(reader_path)}
    by_field = defaultdict(list)
    for row in rows:
        by_field[row["field_id"]].append(row)
    details, coverage = [], []
    for field, tile_rows in sorted(by_field.items()):
        read = reader[field]
        available = [r for r in tile_rows if field_key(r) in predicted]
        common = [r for r in available if r["has_mask_scores"] == "True"]
        coverage.append(
            {
                "field_id": field,
                "matched_pair": read["pair"],
                "tile_embeddings": len(available),
                "tile_embeddings_and_scores": len(common),
                "has_grade": bool(read["epithelial_grade"]),
                "new_read": read["prior_he"].lower() == "false",
            }
        )
        if not (
            len(tile_rows) == len(common) == 4
            and read["epithelial_grade"]
            and read["prior_he"].lower() == "false"
        ):
            continue
        details.append(
            {
                "field_id": field,
                "matched_pair": read["pair"],
                "visibly_epithelial_rich": int(float(read["epithelial_grade"]) >= 2),
                "student": float(
                    np.mean(
                        [np.clip(predicted[field_key(row)], 0, 1) for row in common]
                    )
                ),
                "teacher": float(np.mean([float(row[TEACHER]) for row in common])),
                "existing_epi": float(
                    np.mean([float(row["existing_epi"]) for row in common])
                ),
                "existing_cancer": float(
                    np.mean([float(row["existing_cancer"]) for row in common])
                ),
                "existing_l3_epi": float(read["epithelium_overlap"]),
            }
        )
    if not details:
        return [], [], coverage
    sample = pd.DataFrame(details)
    target = sample["visibly_epithelial_rich"].to_numpy(dtype=bool)
    if len(np.unique(target)) != 2:
        return [], details, coverage
    draws = [
        d
        for d in boot_groups(sample["matched_pair"].to_numpy(), 5000)
        if len(np.unique(target[d])) == 2
    ]
    names = ("student", "teacher", "existing_epi", "existing_cancer", "existing_l3_epi")
    values = {name: auc_draws(target, sample[name].to_numpy(), draws) for name in names}
    estimates = []
    for arm in names:
        score = float(roc_auc_score(target, sample[arm]))
        lo, hi = np.quantile(values[arm] - values["existing_epi"], (0.025, 0.975))
        estimates.append(
            {
                "arm": arm,
                "fields": len(target),
                "positive_fields": int(target.sum()),
                "matched_pairs": sample["matched_pair"].nunique(),
                "auroc": score,
                "delta_vs_existing_l2_epi": score
                - float(roc_auc_score(target, sample["existing_epi"])),
                "paired_delta_low": lo,
                "paired_delta_high": hi,
            }
        )
    return estimates, details, coverage


def fit(config, roster, training_cache, validation_cache, output, workers):
    started = perf_counter()
    train_requested = training_plan(config["train_geometry"], roster)
    val, val_features = load_cache(
        validation_cache, "validation_binding", cache_binding(config)
    )
    for row in val:
        row["record_family"] = canonical_family(roster[row["slide_id"]]["record_num"])
    if {row["record_family"] for row in train_requested} & {
        row["record_family"] for row in val
    }:
        raise ValueError("Training and validation share a rankless record family")
    prepared, features = load_cache(
        training_cache, "training_binding", training_binding(config)
    )
    if {field_key(row) for row in train_requested} != {
        field_key(row) for row in prepared
    }:
        raise ValueError("Training cache does not reproduce the requested coordinates")
    train = join_training_labels(
        prepared, config["train_teacher"], config["train_geometry"]["geometry_dir"]
    )
    for row in train:
        for column in ("existing_epi", "existing_cancer"):
            row[column] = float(row[column]) if row[column] else None
    usable = [row for row in train if row["has_embedding"] == "True"]
    if len({r["record_family"] for r in usable}) < 5:
        raise ValueError("Too few training record families have exact embeddings")
    x = np.stack([features[field_key(row)] for row in usable]).astype(float)
    y = np.array([row[TEACHER] for row in usable])
    groups = np.array([row["record_family"] for row in usable])
    with threadpool_limits(limits=workers, user_api="blas"):
        weight, intercept, alpha, cv = fit_ridge(x, y, groups)
    val_pred = {
        key: float(vector.astype(float) @ weight + intercept)
        for key, vector in val_features.items()
    }
    calibrations = {
        name: calibrate_old(usable, name)
        for name in ("existing_epi", "existing_cancer")
    }
    tile, tile_comparisons, repeat = metrics_tile(val, val_pred, calibrations)
    field, field_details, coverage = metrics_fields(
        val, val_pred, locked(config["validation"]["reader_lock"])
    )

    def write(stage):
        for name, rows in (
            ("training_cv.csv", cv),
            ("train_tiles.private.csv", train),
            ("tile_evaluation.csv", tile),
            ("tile_paired_comparisons.csv", tile_comparisons),
            ("field_evaluation.csv", field),
            ("field_predictions.private.csv", field_details),
            ("field_coverage.private.csv", coverage),
        ):
            if rows:
                write_rows(stage / name, rows)
        val_rows = [
            {**row, "student_prediction": val_pred.get(field_key(row))} for row in val
        ]
        write_rows(stage / "validation_tiles.private.csv", val_rows)
        np.savez(
            stage / "student_head.npz",
            weights=weight,
            intercept=intercept,
            alpha=alpha,
            **calibrations,
        )

    publish(
        output,
        {
            "scope": "outcome_blind_teacher_transfer_and_retrospective_held_family_H_and_E",
            "validation_binding": cache_binding(config),
            "validation_cache_manifest_sha256": file_digest(
                validation_cache / "manifest.json"
            ),
            "train_teacher_sha256": config["train_teacher"]["sha256"],
            "train_teacher_run_sha256": config["train_teacher"]
            .get("scored_run", {})
            .get("sha256"),
            "train_geometry_sha256": config["train_geometry"]["sha256"],
            "training_cache_manifest_sha256": file_digest(
                training_cache / "manifest.json"
            ),
            "training_tiles_requested": len(train),
            "training_tiles_used": len(usable),
            "training_record_families": len(set(groups)),
            "validation_tile_requests": len(val),
            "validation_unique_embeddings": len(val_features),
            "validation_complete_four_embedding_fields": sum(
                row["tile_embeddings"] == 4 for row in coverage
            ),
            "validation_complete_four_common_fields": sum(
                row["tile_embeddings_and_scores"] == 4 for row in coverage
            ),
            "fields_scored_on_new_H_and_E_reads": len(field_details),
            **repeat,
            "alphas": ALPHAS,
            "selected_alpha": alpha,
            "seed": SEED,
            "tile_endpoint": "Spearman on raw predictions; MAE and RMSE of bounded area on common exact distinct tile keys, repeated teacher contexts averaged",
            "field_endpoint": "New blinded H&E epithelial grade >=2 with four exact common tiles, paired bootstrap by original matched pair",
            "elapsed_seconds": perf_counter() - started,
        },
        write,
    )


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "mode", choices=("prepare-validation", "prepare-training", "fit")
    )
    for key in ("config", "scratch", "output"):
        parser.add_argument(f"--{key}", required=True, type=Path)
    parser.add_argument("--validation-cache", type=Path)
    parser.add_argument("--training-cache", type=Path)
    parser.add_argument("--workers", default=4, type=int)
    args = parser.parse_args()
    os.umask(0o077)
    if args.workers < 1:
        parser.error("--workers must be positive")
    if args.mode == "fit" and (
        args.validation_cache is None or args.training_cache is None
    ):
        parser.error("fit requires --validation-cache and --training-cache")
    args.scratch.mkdir(mode=0o700, parents=True, exist_ok=True)
    config = json.loads(args.config.read_bytes())
    roster = load_reference_roster(config)
    if roster is None:
        raise ValueError("An outcome-free reference roster is required")
    if args.mode == "prepare-validation":
        prepare(config, roster, args.scratch, args.output, args.workers)
    elif args.mode == "prepare-training":
        prepare_training(config, roster, args.scratch, args.output, args.workers)
    else:
        fit(
            config,
            roster,
            args.training_cache,
            args.validation_cache,
            args.output,
            args.workers,
        )


if __name__ == "__main__":
    main()
