"""Test whether nucleus-level features add to the E563 slide-mean ridge (E662, CPU).

Reads the E662 shard outputs and scores six slide representations built from the
same level-0 fields:

- ``cls``, ``patch``: tile-level means. ``cls`` changes only the magnification
  and the number of tiles, so it is the control for the nucleus arms;
- ``nuclear``, ``background``: patch tokens on and off the segmented nuclei;
- ``morphometry``: size, shape, stain and crowding statistics, no encoder;
- ``nucleus_panther`` (primary): C=16 prototypes fitted on single nuclei, so a
  slide is described by how each nuclear phenotype deviates from its average.

Each arm joins the E563 kernel as ``(1 - w) K_E563 + w K_arm`` after both are
scaled to unit centered energy on the fit rows. ``w`` in {0, 0.25, 0.5} is chosen
by family-grouped inner folds, and 0 is the E563 baseline itself. Prototypes,
scaling and ``w`` never see an assessed slide. The test split is never read.
"""

from __future__ import annotations

import argparse
import hashlib
import io
import json
from pathlib import Path
from time import perf_counter

import numpy as np

from preprocessing.slide_statistics import file_digest, write_json
from scripts.ml import e595_ridge_core as core
from scripts.ml.e563_residual_core import (
    Development,
    compare,
    load_development,
    residual_correlation,
)
from scripts.ml.panther_core import (
    SAMPLE_PER_SLIDE,
    fit_prototype_models,
    panther_blocks,
)


EXPERIMENT = "E662"
SHARDS = 2
MEANS = ("cls", "patch", "nuclear", "background")
ARMS = (*MEANS, "morphometry", "nucleus_panther")
PRIMARY, CONTROL = "nucleus_panther", "cls"
PROTOTYPES = 16
WEIGHTS = (0.0, 0.25, 0.5)
QUANTILES = (0.1, 0.5, 0.9)
MIN_NUCLEI = 50
MAX_SPARSE_FRACTION = 0.05


# ------------------------------------------------------------------ inputs


def load_files(directory: Path, dev: Development) -> tuple[dict, dict]:
    """File and digest of every development slide from complete shard manifests."""
    files, receipts = {}, {}
    for shard in range(SHARDS):
        path = directory / f"shard{shard}.private.json"
        manifest = json.loads(path.read_bytes())
        if manifest["experiment"] != EXPERIMENT or manifest["shard"] != shard:
            raise ValueError("Unexpected nucleus shard manifest")
        if files.keys() & manifest["slides"].keys():
            raise ValueError("The nucleus shards overlap")
        files |= manifest["slides"]
        receipts[path.name] = {
            "sha256": file_digest(path),
            **{key: value for key, value in manifest.items() if key != "slides"},
        }
    if set(files) != set(dev.ids):
        raise ValueError("The nucleus shards do not match the development roster")
    return files, receipts


def read_slide(directory: Path, entry: dict) -> dict:
    raw = (directory / entry["file"]).read_bytes()
    if hashlib.sha256(raw).hexdigest() != entry["sha256"]:
        raise ValueError("A nucleus file differs from its shard manifest")
    with np.load(io.BytesIO(raw), allow_pickle=False) as data:
        return {key: data[key] for key in ("means", "nuclei", "morphometry", "fields")}


def morphology(rows: np.ndarray, fields: int) -> np.ndarray:
    """Nuclei per field, then mean, SD and quantiles of each measurement."""
    density = np.array([len(rows) / fields])
    if len(rows) < MIN_NUCLEI:
        return np.concatenate((density, np.full((2 + len(QUANTILES)) * rows.shape[1], np.nan)))  # fmt: skip
    rows = rows.astype(np.float64)
    return np.concatenate(
        (density, rows.mean(0), rows.std(0), np.quantile(rows, QUANTILES, axis=0).ravel())
    )  # fmt: skip


# ------------------------------------------------------------------ kernels


def scaled(gram: np.ndarray, fit: np.ndarray) -> np.ndarray:
    """Divide a kernel by its centered energy on the fit rows."""
    k = gram[np.ix_(fit, fit)]
    energy = float(k.diagonal().mean() - k.mean())
    if not np.isfinite(energy) or energy <= 0:
        raise ValueError("An arm has no centered energy on its fit rows")
    return gram / energy


def standardized(values: np.ndarray, fit: np.ndarray) -> np.ndarray:
    """Z-scores on the fit rows; slides without enough nuclei sit at the mean."""
    mean, sd = np.nanmean(values[fit], axis=0), np.nanstd(values[fit], axis=0)
    return np.nan_to_num((values - mean) / np.where(sd > 0, sd, 1.0), nan=0.0)


def linear(features: np.ndarray) -> np.ndarray:
    x = features.astype(np.float64)
    return x @ x.T


def blended_scores(
    base: np.ndarray,
    arm: np.ndarray,
    dev: Development,
    fit: np.ndarray,
    assess: np.ndarray,
) -> tuple[np.ndarray, np.ndarray, float]:
    """Blend scores with an inner-CV weight, the arm alone, and the weight."""
    base, arm = scaled(base, fit), scaled(arm, fit)
    inner = core.cross_validation(fit, dev.folds, dev.families, dev.target)
    errors = []
    for w in WEIGHTS:
        kernel = (1 - w) * base + w * arm
        errors.append(
            sum(
                np.square(
                    core.ridge_scores(kernel, dev.target, rows, held) - dev.target[held]
                ).sum()
                for _, rows, held in inner
            )
        )
    w = WEIGHTS[int(np.argmin(errors))]
    kernel = (1 - w) * base + w * arm
    return (
        core.ridge_scores(kernel, dev.target, fit, assess),
        core.ridge_scores(arm, dev.target, fit, assess),
        w,
    )


# ------------------------------------------------------------------ study


def partitions(dev: Development) -> list[tuple[str, np.ndarray, np.ndarray]]:
    """The five outer folds, then all training slides against validation."""
    folds = core.cross_validation(dev.train, dev.folds, dev.families, dev.target)
    fit = core.purged_indices(dev.families, dev.train, dev.val)
    return [
        *((core.COHORTS[0], fit_rows, held) for _, fit_rows, held in folds),
        (core.COHORTS[1], fit, dev.val),
    ]


def run(config: dict, output: Path) -> dict:
    started = perf_counter()
    if (output / "aggregate.json").exists():
        raise ValueError("This study already finished")
    dev = load_development(config)
    directory = Path(config["nuclei"]["directory"])
    files, receipts = load_files(directory, dev)
    parts = partitions(dev)
    means = {name: [] for name in MEANS}
    shapes, samples, counts = [], [], []
    for slide in dev.ids:
        data = read_slide(directory, files[slide])
        for name, vector in zip(MEANS, data["means"], strict=True):
            means[name].append(vector)
        shapes.append(morphology(data["morphometry"], int(data["fields"])))
        # The stored nuclei are a seeded draw in label order; thin them evenly.
        step = np.linspace(0, len(data["nuclei"]) - 1, SAMPLE_PER_SLIDE).astype(int)
        enough = len(data["morphometry"]) >= MIN_NUCLEI
        samples.append(data["nuclei"][np.unique(step)] if enough else None)
        counts.append(len(data["morphometry"]))
    counts = np.array(counts)
    sparse = float((counts < MIN_NUCLEI).mean())
    if sparse > MAX_SPARSE_FRACTION:
        raise ValueError(f"Nucleus segmentation failed on {sparse:.1%} of slides")

    models = [
        fit_prototype_models(
            np.concatenate([samples[i] for i in fit if samples[i] is not None]).astype(
                np.float32
            ),
            (PROTOTYPES,),
        )[PROTOTYPES]
        for _, fit, _ in parts
    ]
    width = means["cls"][0].shape[0]
    blocks = np.zeros(
        (len(parts), len(dev.ids), (1 + PROTOTYPES) * width), dtype=np.float32
    )
    for i, slide in enumerate(dev.ids):
        if samples[i] is None:
            continue  # filled with the fit mean below: no evidence, no deviation
        nuclei = read_slide(directory, files[slide])["nuclei"].astype(np.float32)
        for part, model in enumerate(models):
            blocks[part, i, :width] = nuclei.mean(0)
            blocks[part, i, width:] = panther_blocks(nuclei, model)["shift"]
    missing = np.array([sample is None for sample in samples])

    base = linear(dev.features)
    grams = {name: linear(np.stack(values)) for name, values in means.items()}
    shapes = np.stack(shapes)
    scores = {
        (kind, arm): {cohort: np.full(len(dev.ids), np.nan) for cohort in core.COHORTS}
        for kind in ("blend", "alone")
        for arm in ARMS
    }
    weights = {arm: [] for arm in ARMS}
    for part, (cohort, fit, assess) in enumerate(parts):
        known = fit[~missing[fit]]
        blocks[part, missing] = blocks[part, known].mean(axis=0)
        kernels = {
            **grams,
            "morphometry": linear(standardized(shapes, fit)),
            "nucleus_panther": linear(blocks[part]),
        }
        for arm in ARMS:
            blend, alone, w = blended_scores(base, kernels[arm], dev, fit, assess)
            scores["blend", arm][cohort][assess] = blend
            scores["alone", arm][cohort][assess] = alone
            weights[arm].append(w)

    result = {
        "experiment": EXPERIMENT,
        "inputs": receipts,
        "slides_below_min_nuclei": int((counts < MIN_NUCLEI).sum()),
        "nuclei_per_slide_quantiles": np.quantile(counts, (0.05, 0.5, 0.95)).tolist(),
        "blend_weights_folds_then_validation": weights,
        "baseline_replay": dev.replay,
        "cohorts": {},
        "test_inputs": [],
    }
    for cohort, rows in zip(core.COHORTS, (dev.train, dev.val), strict=True):
        target, families = dev.target[rows], dev.families[rows]
        baseline = dev.scores[cohort]
        blend = {arm: scores["blend", arm][cohort][rows] for arm in ARMS}
        alone = {arm: scores["alone", arm][cohort][rows] for arm in ARMS}
        result["cohorts"][cohort] = {
            "baseline": core.arm_metrics(target, baseline),
            "alone": {arm: core.arm_metrics(target, alone[arm]) for arm in ARMS},
            "blend_vs_e563": {
                arm: {
                    **compare(target, blend[arm], baseline, families),
                    "residual_correlation": residual_correlation(
                        target - baseline, blend[arm] - baseline, families
                    ),
                }
                for arm in ARMS
            },
            "primary_vs_magnification_control": compare(
                target, blend[PRIMARY], blend[CONTROL], families
            ),
        }
    output.mkdir(mode=0o700, parents=True, exist_ok=True)
    np.savez(
        output / "predictions.private.npz",
        ids=dev.ids,
        **{
            f"{kind}__{arm}__{cohort}": values
            for (kind, arm), cohorts in scores.items()
            for cohort, values in cohorts.items()
        },
    )
    result["seconds"] = perf_counter() - started
    write_json(output / "aggregate.json", result)
    return result


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    result = run(json.loads(args.config.read_bytes()), args.output)
    print(json.dumps(result, sort_keys=True))


if __name__ == "__main__":
    main()
