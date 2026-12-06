"""Search continuous mask thresholds and all effective radii on training folds."""

from __future__ import annotations

import argparse
import csv
import json
from concurrent.futures import ProcessPoolExecutor, ThreadPoolExecutor
from functools import partial
from hashlib import sha256
from multiprocessing import get_context
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np
import pyarrow.parquet as pq
from scipy.stats import qmc
from sklearn.gaussian_process import GaussianProcessRegressor
from sklearn.gaussian_process.kernels import Matern
from sklearn.metrics import roc_auc_score
from threadpoolctl import threadpool_limits

from ml.ridge_screening import ridge_path
from preprocessing.slide_statistics import digest, file_digest, write_json
from scripts.ml.fit_magnification_mask_screen import (
    auc_draws,
    stratified_record_draws,
    write_rows,
)
from scripts.ml.magnification_mask_policies import load_reference_roster
from scripts.ml.pool_magnification_masks import Archive, coordinates, load_scores
from scripts.ml.run_magnification_mask_gp import (
    best_alpha,
    load_cohort,
    parse_policy,
    pool_batch,
    stage_training,
)
from scripts.ml.run_magnification_mask_locked_validation import checked_file


GATES = ("and", "or")
FITS = 8
BLAS = 2
WARM_START_SD = 0.01
NOISE_FLOOR = 0.001


def key(policy: dict) -> tuple:
    return tuple(
        policy[field]
        for field in ("gate", "epithelium_threshold", "cancer_threshold", "radius_um")
    )


def proposal(
    gate: str, epithelial: float, cancer: float, radius: float, source: str
) -> dict:
    return {
        "id": f"{gate}_e{epithelial:.17g}_c{cancer:.17g}_r{radius:.17g}um",
        "gate": gate,
        "epithelium_threshold": epithelial,
        "cancer_threshold": cancer,
        "radius_um": radius,
        "proposal": source,
    }


def radius_cap(archive, cache, cohort, stride, mpp) -> float:
    def diagonal(slide):
        table = pq.ParquetFile(cache / archive.files[slide]["name"]).read(
            columns=["x", "y"]
        )
        xy = coordinates(table, stride, slide)
        if not len(xy):
            raise ValueError(f"Empty training tile coordinates: {slide}")
        return float(np.linalg.norm(np.ptp(xy, axis=0))) * mpp

    with ThreadPoolExecutor(max_workers=8) as executor:
        return max(executor.map(diagonal, cohort.slides))


def features(rows: list[dict], step: float, cap: float) -> np.ndarray:
    return np.array(
        [
            [
                e,
                c,
                np.log1p(r / step) / np.log1p(max(cap, step) / step),
                float(gate == "or"),
            ]
            for gate, e, c, r in map(key, rows)
        ]
    )


def proposals(
    history: list[dict], cap: float, step: float, seed: int, batch: int
) -> list[dict]:
    # One independent globally sampled point per gate, plus a fresh acquisition pool.
    rng = np.random.SeedSequence([seed, batch]).generate_state(3)
    explorer = qmc.Sobol(3, scramble=True, seed=int(rng[0])).random_base2(1)
    chosen = [
        proposal(gate, float(e), float(c), float(u * cap), "sobol")
        for gate, (e, c, u) in zip(GATES, explorer, strict=True)
    ]
    seen = {key(row) for row in history}
    if any(key(row) in seen for row in chosen):
        raise ValueError("An independently sampled continuous proposal was repeated")
    candidates = {}
    for gate, gate_seed in zip(GATES, rng[1:], strict=True):
        points = qmc.Sobol(3, scramble=True, seed=int(gate_seed)).random_base2(9)
        for number, (e, c, u) in enumerate(points):
            radius = (
                float(u * cap)
                if number % 2
                else float(step * np.expm1(u * np.log1p(cap / step)))
            )
            radii = [radius]
            if number % 4 == 0:
                radii.extend((0.0, cap))
            for value in radii:
                row = proposal(gate, float(e), float(c), value, "gp")
                candidates[key(row)] = row
        for e in (0.0, 1.0):
            for c in (0.0, 1.0):
                for radius in (0.0, cap):
                    row = proposal(gate, e, c, radius, "gp")
                    candidates[key(row)] = row
    rows = [
        row
        for k, row in candidates.items()
        if k not in seen and k not in {key(x) for x in chosen}
    ]
    x = features(rows, step, cap)
    scale = 0.02
    gp = GaussianProcessRegressor(
        kernel=Matern(length_scale=[0.25, 0.25, 0.25, 0.75], nu=2.5),
        optimizer=None,
        alpha=np.array(
            [(max(row["noise_sd"], NOISE_FLOOR) / scale) ** 2 for row in history]
        ),
    )
    with threadpool_limits(limits=4, user_api="blas"):
        gp.fit(
            features(history, step, cap),
            np.array([row["objective"] / scale for row in history]),
        )
        mean, uncertainty = gp.predict(x, return_std=True)
    merit = mean + 1.5 * uncertainty
    available = np.ones(len(rows), dtype=bool)
    for row in chosen:
        distance = np.linalg.norm(x - features([row], step, cap)[0], axis=1)
        merit -= 0.3 * np.exp(-0.5 * (distance / 0.15) ** 2)
    for _ in range(8):
        index = int(np.argmax(np.where(available, merit, -np.inf)))
        chosen.append(rows[index])
        available[index] = False
        distance = np.linalg.norm(x - x[index], axis=1)
        merit -= 0.3 * np.exp(-0.5 * (distance / 0.15) ** 2)
    return chosen


def warm_start(sources, cm5_mean, cap):
    history = {}
    for spec in sources:
        with checked_file(spec).open(newline="") as stream:
            for row in csv.DictReader(stream):
                policy = parse_policy(row["id"])
                delta = float(row["objective"])
                if (
                    not np.isfinite(delta)
                    or abs(float(row["train_cv_auroc"]) - cm5_mean - delta) > 1e-10
                ):
                    raise ValueError(
                        "Warm-start trial differs from the frozen baseline"
                    )
                if policy["radius_um"] > cap:
                    continue
                earlier = history.setdefault(
                    key(policy),
                    {**policy, "objective": delta, "noise_sd": WARM_START_SD},
                )
                if abs(earlier["objective"] - delta) > 1e-10:
                    raise ValueError("Repeated warm-start scores disagree")
    if not history:
        raise ValueError("Missing usable warm-start trials")
    return list(history.values())


def fold_predictions(vectors, cohort, alphas):
    vectors = vectors.astype(np.float64)
    labels = cohort.target >= 0
    aurocs, scores = [], []
    with threadpool_limits(limits=BLAS, user_api="blas"):
        for train, assess in cohort.folds:
            weights, intercept = ridge_path(
                vectors[train], cohort.target[train], alphas
            )
            pred = vectors[assess] @ weights + intercept
            scores.append(pred)
            aurocs.append([roc_auc_score(labels[assess], col) for col in pred.T])
    return np.asarray(aurocs), scores


def reference_features(spec, cohort):
    with np.load(checked_file(spec), allow_pickle=False) as data:
        slides = data["slide_ids"].astype(str)
        train = data["splits"].astype(str) == "train"
        indices = {slide: row for row, slide in enumerate(slides) if train[row]}
        if len(indices) != int(train.sum()) or set(indices) != set(cohort.slides):
            raise ValueError("Archived CM5 training roster differs from the lock")
        order = np.array([indices[slide] for slide in cohort.slides])
        if not np.array_equal(data["indices"][order], cohort.target):
            raise ValueError("Archived CM5 training targets differ from the lock")
        cm5 = list(data["policy_ids"]).index("cm5")
        if (data["counts"][cm5, order] <= 0).any():
            raise ValueError("Missing archived CM5 training embeddings")
        return data["features"][cm5, order]


def evaluate(
    work,
    *,
    cohort,
    alphas,
    draw_sets,
    reference_auc,
    reference_draws,
    total,
    small_tiles,
):
    policy, vectors, counts = work
    aurocs, scores = fold_predictions(vectors, cohort, alphas)
    alpha = best_alpha(aurocs, alphas)
    folds = aurocs[:, alpha]
    samples = np.stack(
        [
            auc_draws(labels, pred[:, alpha], draws)
            for (labels, draws), pred in zip(draw_sets, scores, strict=True)
        ]
    )
    delta_samples = (samples - reference_draws).mean(axis=0)
    delta = float(np.mean(folds - reference_auc))
    sd = float(delta_samples.std(ddof=1))
    row = {
        **policy,
        "alpha": alphas[alpha],
        "cv_auroc": float(folds.mean()),
        "objective": delta,
        "noise_sd": max(sd, NOISE_FLOOR),
        "bootstrap_sd": sd,
        "paired_p025": float(np.quantile(delta_samples, 0.025)),
        "paired_p975": float(np.quantile(delta_samples, 0.975)),
    }
    for label, selection in (("a", cohort.target >= 0), ("b", cohort.target < 0)):
        selected = counts[selection]
        row.update(
            {
                f"empty_{label}": int(np.count_nonzero(selected == 0)),
                f"small_{label}": int(np.count_nonzero(selected < small_tiles)),
                f"tiles_p10_{label}": float(np.quantile(selected, 0.1)),
                f"tiles_median_{label}": float(np.median(selected)),
                f"median_retention_{label}": float(
                    np.median(selected / total[selection])
                ),
            }
        )
    return row


def fit_distinct(executor, fit, policies, means, counts, previous):
    keys, pending = [], {}
    for policy, vectors, selected in zip(policies, means, counts, strict=True):
        digest_ = sha256(vectors)
        digest_.update(selected)
        signature = digest_.hexdigest()
        keys.append(signature)
        if signature not in previous:
            pending.setdefault(signature, (policy, vectors, selected))
    previous.update(zip(pending, executor.map(fit, pending.values()), strict=True))
    return [
        previous[signature]
        | policy
        | {
            "reused_fit_from": ""
            if previous[signature]["id"] == policy["id"]
            else previous[signature]["id"],
        }
        for policy, signature in zip(policies, keys, strict=True)
    ]


def run(config_path: Path, level: int, output: Path, scratch: Path) -> None:
    config = json.loads(config_path.read_text())
    settings = config["levels"][str(level)]
    search = config["search"]
    if output.exists():
        raise FileExistsError(output)
    scratch.mkdir(mode=0o700, parents=True, exist_ok=True)
    roster = load_reference_roster(config)
    if roster is None:
        raise ValueError("Expected the locked roster")
    cohort = load_cohort(config, roster, config["fit"]["cv_folds"])
    alphas = tuple(config["fit"]["alphas"])
    if len(cohort.slides) != search["training_slides"]:
        raise ValueError("Unexpected training slide count")
    archive = Archive.open(settings["tissue"]["train"])
    if digest(archive.files) != settings["training_inventory_sha256"]:
        raise ValueError("Training tissue inventory differs from the lock")
    if any(
        slide in archive.files for slide, row in roster.items() if row["split"] == "val"
    ):
        raise ValueError("Validation slides appear in the training archive")
    mpp, stride = settings["mpp"], settings["stride"]
    mode = settings["scores"]["mode"]
    if mode not in ("embedded", "scan"):
        raise ValueError("Unsupported score mode")
    ref_auc, ref_scores = fold_predictions(
        reference_features(settings["cm5_pool"], cohort), cohort, alphas
    )
    cm5_column = best_alpha(ref_auc, alphas)
    cm5_fold = ref_auc[:, cm5_column]
    if not np.allclose(cm5_fold, settings["cm5_fold_aurocs"], rtol=0, atol=1e-12):
        raise ValueError("Refit CM5 fold scores differ from the reference")
    draw_sets = []
    for fold, (_, assess) in enumerate(cohort.folds):
        labels = cohort.target[assess] >= 0
        records = np.array([roster[cohort.slides[i]]["record_num"] for i in assess])
        draw_sets.append(
            (
                labels,
                stratified_record_draws(
                    labels,
                    records,
                    search["bootstrap_replicates"],
                    search["seed"] + fold,
                ),
            )
        )
    reference_draws = np.stack(
        [
            auc_draws(labels, pred[:, cm5_column], draws)
            for (labels, draws), pred in zip(draw_sets, ref_scores, strict=True)
        ]
    )
    output.mkdir(mode=0o700, parents=True)
    ranking, previous = [], {}
    with (
        TemporaryDirectory(prefix="full-gp-", dir=scratch) as staged,
        ProcessPoolExecutor(
            max_workers=FITS, mp_context=get_context("spawn")
        ) as executor,
    ):
        cache = Path(staged) / "bags"
        staged_bytes = stage_training(archive, cohort.slides, scratch, cache, 4)
        scan = (
            load_scores(settings["scores"], set(cohort.slides), level, stride, scratch)
            if mode == "scan"
            else None
        )
        cap = radius_cap(archive, cache, cohort, stride, mpp)
        history = warm_start(settings["warm_start"], float(cm5_fold.mean()), cap)
        write_rows(output / "warm_start.csv", history)
        print(f"L{level}: full continuous radius domain 0 to {cap:.2f} µm", flush=True)
        for batch in range(1, search["batches"] + 1):
            batch_policies = proposals(
                history + ranking, cap, stride * mpp, search["seed"], batch
            )
            means, counts, total = pool_batch(
                archive,
                cache,
                cohort,
                batch_policies,
                scan,
                config["embedding_width"],
                mpp,
                stride,
                8,
            )
            fit = partial(
                evaluate,
                cohort=cohort,
                alphas=alphas,
                draw_sets=draw_sets,
                reference_auc=cm5_fold,
                reference_draws=reference_draws,
                total=total,
                small_tiles=search["small_tile_count"],
            )
            rows = fit_distinct(executor, fit, batch_policies, means, counts, previous)
            ranking.extend({**row, "batch": batch} for row in rows)
            temporary = output / "progress.partial.json"
            write_json(
                temporary,
                {"completed_batches": batch, "radius_cap_um": cap, "trials": ranking},
            )
            temporary.replace(output / "progress.json")
            print(
                f"L{level}: completed {batch}/{search['batches']} batches, {len(ranking)} policies",
                flush=True,
            )
    write_rows(
        output / "ranking.csv", sorted(ranking, key=lambda row: -row["objective"])
    )
    write_rows(
        output / "shortlist_by_lower_bound.csv",
        sorted(ranking, key=lambda row: -row["paired_p025"])[:10],
    )
    write_json(
        output / "manifest.json",
        {
            "config_sha256": file_digest(config_path),
            "level": level,
            "staged_training_bytes": staged_bytes,
            "training_slides": len(cohort.slides),
            "radius_cap_um": cap,
            "warm_trials": len(history),
            "new_policies": len(ranking),
            "unique_feature_fits": len(previous),
            "cm5_alpha": alphas[cm5_column],
            "cm5_cv_auroc": float(cm5_fold.mean()),
            "artifacts": {
                path.name: file_digest(path) for path in sorted(output.iterdir())
            },
        },
    )


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, required=True)
    parser.add_argument("--level", type=int, choices=(1, 2), required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--scratch", type=Path, required=True)
    args = parser.parse_args()
    run(args.config, args.level, args.output, args.scratch)


if __name__ == "__main__":
    main()
