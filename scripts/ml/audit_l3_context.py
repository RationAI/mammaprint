"""Audit the frozen L3 context head on high-index validation regressions."""

from __future__ import annotations

import argparse
import csv
import json
from dataclasses import dataclass
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np
import pandas as pd
import pyarrow as pa
import pyarrow.compute as pc
import pyarrow.parquet as pq
from PIL import Image, ImageDraw
from scipy.optimize import linear_sum_assignment
from scipy.spatial import cKDTree
from scipy.special import expit
from threadpoolctl import threadpool_limits

from preprocessing.slide_statistics import (
    _list_files,
    _local_dir,
    _staged_file,
    file_digest,
    write_json,
)
from scripts.ml.screen_l3_context import RADIUS, STRIDE, WIDTH, load_bag, load_mapping


MPP = 1.94
TILE = 224
WSI_ROOTS = (
    Path("/mnt/data/MOU/breast/mammaprint"),
    Path("/mnt/projects/quality_control/resampled_mammaprint"),
)
VAL_COUNT = 304
CASES = 8
CONTROLS_PER_CASE = 2
PROBABILITY_ATOL = 2e-6
SEED = 1
INPUT_FILES = (
    "features.parquet",
    "models.npz",
    "validation_predictions.csv",
    "inputs.json",
)
COUNTS = ("cm5_tiles", "tissue_tiles", "context_tiles")
MEANS = ("cm5_mean", "union_mean", "context_mean")


@dataclass(frozen=True)
class LinearScores:
    center: np.ndarray
    scale: np.ndarray
    weight: np.ndarray
    bias: float

    @classmethod
    def load(cls, archive, arm: str, width: int) -> LinearScores:
        center, scale, weight = (
            np.asarray(archive[f"{arm}_{name}"], dtype=np.float64)
            for name in ("center", "scale", "weight")
        )
        bias = float(archive[f"{arm}_bias"])
        if (
            any(
                v.shape != (width,) or not np.isfinite(v).all()
                for v in (center, scale, weight)
            )
            or (scale <= 0).any()
            or not np.isfinite(bias)
        ):
            raise ValueError(f"Invalid archived linear model for {arm}")
        return cls(center, scale, weight, bias)

    def logit(self, values: np.ndarray) -> np.ndarray:
        return ((values - self.center) / self.scale) @ self.weight + self.bias


def select_cases(ledger: pd.DataFrame) -> pd.DataFrame:
    """Globally pair each of eight regressions with two unique same-label controls."""
    ledger = ledger.sort_values("slide_id", kind="stable")
    core_correct = (ledger.cm5 >= 0.5) == ledger.label
    sep_correct = (ledger.separate >= 0.5) == ledger.label
    high = ledger.recorded_index.abs().ge(0.30)
    cases = ledger.loc[high & core_correct & ~sep_correct].reset_index(drop=True)
    pool = ledger.loc[high & core_correct & sep_correct].reset_index(drop=True)
    if len(cases) != CASES:
        raise ValueError(f"Expected {CASES} high-index regressions, found {len(cases)}")
    slots = np.repeat(np.arange(len(cases)), CONTROLS_PER_CASE)
    candidate_cases = cases.iloc[slots]

    def context_share(frame: pd.DataFrame) -> np.ndarray:
        return (
            frame.context_tiles / (frame.context_tiles + frame.cm5_tiles)
        ).to_numpy()

    gap = abs(
        candidate_cases.recorded_index.to_numpy()[:, None]
        - pool.recorded_index.to_numpy()
    )
    cost = (
        gap
        + abs(context_share(candidate_cases)[:, None] - context_share(pool))
        + 0.5 * abs(candidate_cases.cm5.to_numpy()[:, None] - pool.cm5.to_numpy())
    )
    cost += 10 * (
        (candidate_cases.context_tiles.to_numpy()[:, None] == 0)
        != (pool.context_tiles.to_numpy() == 0)
    )
    wrong_label = candidate_cases.label.to_numpy()[:, None] != pool.label.to_numpy()
    cost[wrong_label] = 1e6
    r, k = linear_sum_assignment(cost)
    if len(k) != len(slots) or wrong_label[r, k].any():
        raise ValueError(
            "Too few eligible same-label control slides for a complete match"
        )
    cases = cases.assign(
        role="regression", match_case=cases.slide_id, match_cost=0.0, index_gap=0.0
    )
    controls = pool.iloc[k].assign(
        role="control",
        match_case=cases.iloc[slots[r]].slide_id.to_numpy(),
        match_cost=cost[r, k],
        index_gap=gap[r, k],
    )
    return pd.concat([cases, controls], ignore_index=True)


def _cached_vectors(column: pa.ChunkedArray) -> np.ndarray:
    if column.type != pa.list_(pa.float32(), WIDTH) or column.null_count:
        raise ValueError("Expected a fixed-size float32 cached feature vector")
    flattened = pc.list_flatten(column.combine_chunks())
    if flattened.null_count:
        raise ValueError("Null element in cached feature vector")
    return flattened.to_numpy(zero_copy_only=False).reshape(len(column), WIDTH)


def read_run(run_dir: Path):
    cache = pq.read_table(
        run_dir / "features.parquet",
        columns=[
            "split",
            "slide_id",
            "label",
            "record_num",
            "recorded_index",
            *COUNTS,
            *MEANS,
        ],
        filters=[("split", "=", "val")],
    )
    ledger = cache.select(
        ["slide_id", "label", "record_num", "recorded_index", *COUNTS]
    ).to_pandas()
    predictions = pd.read_csv(
        run_dir / "validation_predictions.csv", float_precision="round_trip"
    )
    if len(ledger) != VAL_COUNT or len(predictions) != VAL_COUNT:
        raise ValueError(f"Expected {VAL_COUNT} cached and scored validation slides")
    ledger = ledger.merge(
        predictions[
            [
                "slide_id",
                "label",
                "recorded_index",
                "context_tiles",
                "cm5",
                "union",
                "separate",
            ]
        ],
        on=["slide_id", "label", "recorded_index", "context_tiles"],
        validate="one_to_one",
        how="left",
        sort=False,
    )
    if ledger[["cm5", "union", "separate"]].isna().any().any():
        raise ValueError("Saved validation predictions and cache rows disagree")
    if (
        not ledger.label.isin([0, 1]).all()
        or not np.isfinite(ledger.recorded_index).all()
        or not np.array_equal(ledger.label, ledger.recorded_index.ge(0))
        or (ledger.cm5_tiles <= 0).any()
        or (ledger.context_tiles < 0).any()
        or (ledger.tissue_tiles < ledger.cm5_tiles + ledger.context_tiles).any()
    ):
        raise ValueError("Malformed archived validation labels or counts")
    ledger["cache_row"] = np.arange(len(ledger))
    cm5, union, context = (_cached_vectors(cache[name]) for name in MEANS)
    has_context = ledger.context_tiles.to_numpy() > 0
    if (
        not np.isfinite(cm5).all()
        or not np.isfinite(union).all()
        or not np.isfinite(context[has_context]).all()
        or not np.isnan(context[~has_context]).all()
    ):
        raise ValueError(
            "Saved context vectors disagree with the recorded context counts"
        )
    with np.load(run_dir / "models.npz", allow_pickle=False) as archive:
        heads = {
            name: LinearScores.load(
                archive, name, WIDTH if name != "separate" else 2 * WIDTH
            )
            for name in ("cm5", "union", "separate")
        }
        neutral = archive["separate_missing_context"].astype(np.float64)
    if neutral.shape != (WIDTH,) or not np.isfinite(neutral).all():
        raise ValueError("Malformed training-mean context vector")
    separate = np.concatenate(
        [cm5, np.where(has_context[:, None], context, neutral)], axis=1
    )
    residuals = {}
    for name, vectors in (("cm5", cm5), ("union", union), ("separate", separate)):
        errors = abs(expit(heads[name].logit(vectors)) - ledger[name].to_numpy())
        residuals[name] = float(errors.max())
        if residuals[name] > PROBABILITY_ATOL:
            raise ValueError(
                f"{name} cache score mismatch (maximum absolute error {errors.max():.6g})"
            )
    return ledger, (cm5, union, context), heads, neutral, residuals


def read_selected_paths(mapping: Path, selected: pd.DataFrame) -> dict[str, Path]:
    entries = load_mapping(mapping, {"val": set(selected.slide_id)})
    for row in selected.itertuples(index=False):
        if ("val", row.record_num, row.label, row.recorded_index) != entries[
            row.slide_id
        ]:
            raise ValueError(
                f"Validation cache and label mapping disagree for {row.slide_id}"
            )
    paths = {}
    with mapping.open(newline="", encoding="utf-8-sig") as stream:
        for row in csv.DictReader(stream):
            path = Path(row["path"].strip())
            if row["split"].strip() == "val" and path.stem in entries:
                paths[path.stem] = path
    return paths


def score_slide(
    core: np.ndarray,
    context: np.ndarray,
    heads: dict[str, LinearScores],
    neutral: np.ndarray,
):
    width = len(neutral)
    core_logit = float(heads["cm5"].logit(core))
    sep_head = heads["separate"]
    neutral_logit = float(sep_head.logit(np.concatenate([core, neutral])))
    if len(context) == 0:
        separate_logit = neutral_logit
        influence = np.empty(0, dtype=np.float64)
    else:
        mean = context.mean(axis=0, dtype=np.float64)
        separate_logit = float(sep_head.logit(np.concatenate([core, mean])))
        effective_weight = sep_head.weight[width:] / sep_head.scale[width:]
        if len(context) == 1:
            influence = np.array([separate_logit - neutral_logit])
        else:
            influence = (context @ effective_weight - mean @ effective_weight) / (
                len(context) - 1
            )
    return (
        {
            "cm5_logit": core_logit,
            "separate_logit": separate_logit,
            "separate_neutral_logit": neutral_logit,
            "cm5_p_A": float(expit(core_logit)),
            "separate_p_A": float(expit(separate_logit)),
            "separate_neutral_p_A": float(expit(neutral_logit)),
            "delta_total_logit": separate_logit - core_logit,
            "delta_context_logit": separate_logit - neutral_logit,
            "delta_core_refit_logit": neutral_logit - core_logit,
        },
        influence,
    )


def pick_regions(context_xy: np.ndarray, core_xy: np.ndarray, effects: np.ndarray):
    """Use two crops per signed extreme, two near zero, and two core controls."""
    fields = []
    used: set[int] = set()
    for category, primary, eligible in (
        ("raises_P_A", -effects, effects > 0),
        ("lowers_P_A", effects, effects < 0),
        ("near_zero", abs(effects), np.ones(len(effects), dtype=bool)),
    ):
        order = np.lexsort((context_xy[:, 0], context_xy[:, 1], primary))
        take = [i for i in order if eligible[i] and i not in used][:2]
        used.update(take)
        fields.extend(
            (category, context_xy[i], effects[i], rank)
            for rank, i in enumerate(take, 1)
        )
    candidates = [
        coords
        for category, coords, _, rank in fields
        if category != "near_zero" and rank == 1
    ]
    controls: list[int] = []
    for xy in candidates:
        distances = np.linalg.norm(core_xy - xy, axis=1)
        order = np.lexsort((core_xy[:, 0], core_xy[:, 1], distances))
        controls.extend([int(i) for i in order if i not in controls][:1])
    for i in np.lexsort(
        (
            core_xy[:, 0],
            core_xy[:, 1],
            np.linalg.norm(core_xy - core_xy.mean(axis=0), axis=1),
        )
    ):
        if len(controls) == 2:
            break
        if i not in controls:
            controls.append(int(i))
    fields.extend(
        ("archived_cm5", core_xy[i], None, rank) for rank, i in enumerate(controls, 1)
    )
    return fields


def crop_panel(
    path: Path, panel: str, coordinates: np.ndarray, fields: list, dest: Path
):
    """Reproduce the original MPP-based level and relative-origin convention."""
    resolved = path.resolve()
    if (
        not any(resolved.is_relative_to(root.resolve()) for root in WSI_ROOTS)
        or not path.is_file()
    ):
        raise ValueError("WSI is unavailable on the read-only data mount")
    try:
        import openslide
    except ImportError as error:
        raise OSError("OpenSlide is unavailable in the worker") from error
    try:
        with openslide.OpenSlide(path) as slide:
            images, geometry = read_regions(slide, coordinates, fields)
    except openslide.OpenSlideError as error:
        raise OSError(f"OpenSlide could not read the archived WSI: {error}") from error
    columns = min(4, len(images))
    canvas = Image.new(
        "RGB",
        (columns * TILE, ((len(images) + columns - 1) // columns) * (TILE + 22)),
        "white",
    )
    draw = ImageDraw.Draw(canvas)
    for i, image in enumerate(images):
        x, y = (i % columns) * TILE, (i // columns) * (TILE + 22)
        draw.text((x + 5, y + 3), f"{panel}-{i + 1:02}", fill="black")
        canvas.paste(image, (x, y + 22))
    canvas.save(dest)
    return geometry


def read_regions(slide, coordinates: np.ndarray, fields: list):
    images = []
    native_mpp = np.array(
        [float(slide.properties[k]) for k in ("openslide.mpp-x", "openslide.mpp-y")]
    )
    factors = np.asarray(slide.level_downsamples)
    if (
        not np.isfinite(native_mpp).all()
        or (native_mpp <= 0).any()
        or not np.isfinite(factors).all()
    ):
        raise ValueError("Invalid OpenSlide pixel geometry")
    level = int(abs(factors - np.mean(MPP / native_mpp)).argmin())
    downsample = float(factors[level])
    width, height = slide.level_dimensions[level]
    if downsample <= 0 or (coordinates >= [width, height]).any():
        raise ValueError("Archived tile coordinates exceed the selected WSI level")
    for _, xy, _, _ in fields:
        origin = tuple(int(c * downsample) for c in xy)
        crop = slide.read_region(origin, level, (TILE, TILE)).convert("RGBA")
        if crop.getchannel("A").getextrema()[1] == 0:
            raise ValueError("OpenSlide returned an empty transparent region")
        images.append(
            Image.alpha_composite(Image.new("RGBA", crop.size, "white"), crop).convert(
                "RGB"
            )
        )
    return images, {
        "native_level": level,
        "downsample": downsample,
        "slide_width": width,
        "slide_height": height,
        "effective_mpp_x": float(native_mpp[0] * downsample),
        "effective_mpp_y": float(native_mpp[1] * downsample),
    }


def write_csv(path: Path, rows: list[dict]):
    pd.DataFrame(rows).to_csv(path, index=False)


def run(run_dir: Path, mapping: Path, output: Path, scratch: Path) -> None:
    if output.exists():
        raise FileExistsError(output)
    input_paths = {name: run_dir / name for name in INPUT_FILES} | {"mapping": mapping}
    digests = {key: file_digest(path) for key, path in input_paths.items()}
    config = json.loads((run_dir / "inputs.json").read_text())
    if (
        digests["mapping"] != config["mapping_sha256"]
        or config["context_radius_l3"] != RADIUS
        or config["reference_slide_counts"]["val"] != VAL_COUNT
    ):
        raise ValueError("Mapping digest or original L3 experiment settings disagree")
    ledger, cache_vectors, heads, neutral, parity = read_run(run_dir)
    selected = select_cases(ledger)
    paths = read_selected_paths(mapping, selected)
    sources = config["sources"]["val"]
    if set(sources) != {"cm5", "tissue"}:
        raise ValueError("Expected the two frozen L3 validation archives")
    archives = {}
    for variant, uri in sources.items():
        if uri.startswith("mlflow-artifacts:") and not uri.endswith("/embeddings_val"):
            raise ValueError("The context audit may read validation bags only")
        directory = _local_dir(uri)
        inventory = _list_files(uri, directory)
        if set(selected.slide_id) - inventory.keys():
            raise ValueError(f"Missing selected validation bags in {variant}")
        archives[variant] = (uri, directory, inventory)

    # Randomized IDs and fields break the association with error/control group and rank.
    rng = np.random.default_rng(SEED)
    selected = selected.iloc[rng.permutation(len(selected))]
    scores, keys, influences, observations = [], [], [], []
    output.parent.mkdir(parents=True, exist_ok=True)
    scratch.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(prefix=".context-audit-", dir=output.parent) as temp:
        stage = Path(temp) / "results"
        stage.mkdir(mode=0o700)
        blinded, private = stage / "blinded", stage / "key"
        blinded.mkdir(mode=0o700)
        private.mkdir(mode=0o700)
        for i, row in enumerate(selected.itertuples(index=False), 1):
            panel = f"A{i:03}"
            bags = {}
            for variant, (uri, directory, inventory) in archives.items():
                file = inventory[row.slide_id]
                with _staged_file(
                    uri, directory, file["name"], file["bytes"], scratch
                ) as source:
                    bags[variant] = load_bag(source)
            core_xy, core_features = bags["cm5"]
            tissue_xy, tissue_features = bags["tissue"]
            if (cKDTree(tissue_xy).query(core_xy)[0] != 0).any():
                raise ValueError(
                    f"The tissue bag omits original CM5 tiles for {row.slide_id}"
                )
            distances = cKDTree(core_xy).query(tissue_xy)[0]
            mask = (distances > 0) & (distances <= RADIUS)
            context_xy, context = tissue_xy[mask], tissue_features[mask]
            context_distances = distances[mask]
            counts = len(core_features), len(tissue_features), len(context)
            if counts != (row.cm5_tiles, row.tissue_tiles, row.context_tiles):
                raise ValueError(
                    f"Reconstructed tile counts disagree for {row.slide_id}"
                )
            core = core_features.mean(axis=0, dtype=np.float64)
            observed, effects = score_slide(core, context, heads, neutral)
            pooled = (
                core,
                (core * len(core_features) + context.sum(axis=0, dtype=np.float64))
                / (len(core_features) + len(context)),
            )
            if any(
                not np.allclose(v, saved[row.cache_row], rtol=0, atol=2e-6)
                for v, saved in zip(pooled, cache_vectors[:2], strict=True)
            ):
                raise ValueError(
                    f"Reconstructed pooled means disagree for {row.slide_id}"
                )
            if len(context) and not np.allclose(
                context.mean(axis=0, dtype=np.float64),
                cache_vectors[2][row.cache_row],
                rtol=0,
                atol=2e-6,
            ):
                raise ValueError(
                    f"Reconstructed context mean disagrees for {row.slide_id}"
                )
            if (
                abs(observed["cm5_p_A"] - row.cm5) > PROBABILITY_ATOL
                or abs(observed["separate_p_A"] - row.separate) > PROBABILITY_ATOL
            ):
                raise ValueError(f"Raw bag score mismatch for {row.slide_id}")
            fields = pick_regions(context_xy, core_xy, effects)
            fields = [fields[index] for index in rng.permutation(len(fields))]
            geometry = {}
            try:
                geometry = crop_panel(
                    paths[row.slide_id],
                    panel,
                    tissue_xy,
                    fields,
                    blinded / f"{panel}.png",
                )
                crop_status = "available"
            except (OSError, ValueError, KeyError) as error:
                crop_status = f"unavailable: {type(error).__name__}: {error}"
                (blinded / f"{panel}.png").unlink(missing_ok=True)
            scores.append(
                {
                    "panel": panel,
                    "slide_id": row.slide_id,
                    "record_num": row.record_num,
                    "label": row.label,
                    "recorded_index": row.recorded_index,
                    "role": row.role,
                    "match_case": row.match_case,
                    "match_cost": row.match_cost,
                    "index_gap": row.index_gap,
                    **dict(zip(COUNTS, counts, strict=True)),
                    **observed,
                    "neutral_prediction_correct": (
                        observed["separate_neutral_p_A"] >= 0.5
                    )
                    == row.label,
                    "delta_context_true_label_logit": (2 * row.label - 1)
                    * observed["delta_context_logit"],
                    "crop_status": crop_status,
                    **geometry,
                }
            )
            if crop_status == "available":
                observations.extend(
                    {
                        "panel": panel,
                        "field": f"{j:02}",
                        "morphology": "",
                        "quality": "",
                        "notes": "",
                    }
                    for j in range(1, len(fields) + 1)
                )
            for j, (category, xy, contribution, rank) in enumerate(fields, 1):
                keys.append(
                    {
                        "panel": panel,
                        "field": f"{j:02}",
                        "slide_id": row.slide_id,
                        "selection": category,
                        "selection_rank": rank,
                        "x_L3": int(xy[0]),
                        "y_L3": int(xy[1]),
                        "archived_CM5": category == "archived_cm5",
                        "LOO_delta_logit": contribution,
                        "crop_status": crop_status,
                    }
                )
            order = np.lexsort((context_xy[:, 0], context_xy[:, 1], -effects))
            for rank, idx in enumerate(order, 1):
                xy = context_xy[idx]
                effect = float(effects[idx])
                influences.append(
                    {
                        "panel": panel,
                        "slide_id": row.slide_id,
                        "x_L3": int(xy[0]),
                        "y_L3": int(xy[1]),
                        "distance_to_nearest_CM5_L3": float(context_distances[idx]),
                        "rank_descending_LOO": rank,
                        "LOO_delta_logit": effect,
                        "LOO_delta_true_label_logit": (2 * row.label - 1) * effect,
                        "LOO_delta_P_A": observed["separate_p_A"]
                        - float(expit(observed["separate_logit"] - effect)),
                    }
                )
            print(f"Audited {i}/{len(selected)} validation slides", flush=True)
        if any(file_digest(path) != digests[key] for key, path in input_paths.items()):
            raise ValueError("The frozen audit inputs changed during processing")
        write_csv(private / "slides.csv", scores)
        write_csv(private / "regions.csv", keys)
        write_csv(private / "context-loo.csv", influences)
        if observations:
            write_csv(blinded / "review-sheet.csv", observations)
        (blinded / "README.md").write_text(
            "# Blinded morphology review\n\nRecord visible tissue and quality features by panel and field. "
            "Keep the separate key closed during review. A field number gives no score or tissue selection information.\n"
        )
        cases = [row for row in scores if row["role"] == "regression"]
        controls = [row for row in scores if row["role"] == "control"]
        case_fixes = sum(row["neutral_prediction_correct"] for row in cases)
        control_losses = sum(not row["neutral_prediction_correct"] for row in controls)
        panels = sum(row["crop_status"] == "available" for row in scores)
        result = {
            "input_sha256": digests,
            "validation_embedding_uris": sources,
            "validation_cache_probability_max_abs_error": parity,
            "regressions": len(cases),
            "controls": len(controls),
            "regressions_without_context": sum(
                row["context_tiles"] == 0 for row in cases
            ),
            "context_neutralization_corrections": case_fixes,
            "context_neutralization_control_losses": control_losses,
            "context_tiles": len(influences),
            "panels_available": panels,
            "panels_unavailable": len(scores) - panels,
            "crops_available": len(observations),
            "matching_seed": SEED,
            "original_context_radius_L3": RADIUS,
            "tile_extent_L3": TILE,
            "stride_L3": STRIDE,
            "requested_mpp": MPP,
        }
        write_json(stage / "results.json", result)
        (stage / "report.md").write_text(
            "# L3 context-regression audit\n\n"
            f"On {len(cases)} high-index validation regressions, replacing observed context with the "
            f"training mean corrected {case_fixes}. On {len(controls)} matched controls, it introduced "
            f"{control_losses} errors. {result['regressions_without_context']} regression had zero context.\n\n"
            f"{panels}/{len(scores)} H&E panels and {len(observations)} fields are available. "
            "Morphology still requires blinded review. Reviewers receive only the `blinded` directory.\n\n"
            "Positive LOO means the full context logit exceeds the logit after removing that tile. "
            "Removal of the final context tile uses the original training-mean imputation. "
            "The core/refit residual is the difference between the neutral separate head and CM5 refit. "
            "CM5 membership identifies the archived gate selection. Individual QC or cancer-mask scores "
            "are outside this audit.\n"
        )
        stage.rename(output)
    print(json.dumps(result, indent=2), flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for option in ("run-dir", "mapping", "output", "scratch"):
        parser.add_argument(f"--{option}", type=Path, required=True)
    args = parser.parse_args()
    with threadpool_limits(2):
        run(args.run_dir, args.mapping, args.output, args.scratch)


if __name__ == "__main__":
    main()
