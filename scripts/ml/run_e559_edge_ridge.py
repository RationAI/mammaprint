"""E559: test the E555-E558 edge fixes on the L2 CM5 mean ridge, CPU only.

The CM5-L2 attention model's attention is nearly uniform (MP-CM5-L2-ATTN-DIAGNOSIS),
so the historical alpha-100 ridge on mean L2 Virchow2 CM5 embeddings is the same
model family fitted in closed form. Before any bag is read, the ridge must replay
the sealed E492 raw L2 alpha-100 grouped OOF scores within 1e-10 on the sealed E87
clean means (the E521 data contract). One streamed pass over the original training
and archived validation bags then computes for every slide:

* the full-bag mean, whose tile count must equal the E87 count and whose values
  must match the E87 mean within ``MEAN_TOLERANCE``;
* the mean after each E555 drop policy and after each of its 10 count-matched
  random drops (the same random rows as E555);
* tile scores under the slide's held-out full-bag ridge, for clipped (bounded)
  pooling and exact per-tile leave-one-out (LOO) shares on the edge;
* a 256-tile sample per training slide for a LEACE eraser of the edge and
  residual-artifact concepts, and 64 tiles per validation slide for probes.

Arms are refitted ridges on the drop-policy means and on erased means (the
eraser is affine, so erasing tiles and then averaging equals erasing the mean),
plus clipped pooling of the full ridge's tile scores. Grouped OOF uses the five
original family-purged folds; archived validation uses all training slides minus
validation families. The test split is never read.
"""

from __future__ import annotations

import argparse
import csv
import hashlib
import json
import os
import shutil
import tempfile
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np
import pandas as pd
from threadpoolctl import threadpool_limits

from scripts.ml import run_e521_l2_dropout_expectation as e521
from scripts.ml import run_e555_edge_reliance as e555
from scripts.ml.fit_magnification_mask_screen import auc_draws, stratified_record_draws
from scripts.ml.fit_tiling_values_mask_pools import point_estimates
from scripts.ml.record_families import canonical_family
from scripts.ml.run_e492_nested_optimus_mitosis import DRAWS, SEED
from scripts.ml.run_l2_cm5_assay_weighting import fit_weighted


EDGE_UM = 200.0
PRIMARY = "edge200_outer"
POLICIES = e555.ABLATION_POLICIES
RANDOM_DRAWS = e555.RANDOM_DRAWS
BOUNDED_QUANTILE = e555.BOUNDED_QUANTILE
MEAN_TOLERANCE = 1e-4
SCORE_TOLERANCE = 1e-6
PROBE_EFFECTIVE = 0.60
MIN_AUROC_DELTA = e521.MIN_AUROC_DELTA
MAX_MAE_DELTA = e521.MAX_MAE_DELTA
# Register values for the same alpha-100 ridge on the archived validation split.
VAL_REFERENCE = {
    "unpurged": {"auroc": 0.8294314381270903, "index_mae": 0.18881688487899084},
    "family_purged": {"auroc": 0.8293880033010469, "index_mae": 0.18884841631181953},
}
SPLITS = ("train", "val")


# --------------------------------------------------------------------------- contract


def load_contract(config: dict) -> dict:
    """Pin the E521 inputs, replay E492 OOF and attach the archived validation rows."""
    inputs = e521.pin_inputs(config["e521_inputs"])
    e521.verify_manifests(inputs)
    ids, families, folds, target, clean, _, reference = e521.read_training(inputs)
    clean = clean.astype(np.float64)
    partitions, oof_delta = e521.replay_reference(
        ids, families, folds, target, clean, reference
    )
    with np.load(inputs["clean"], allow_pickle=False) as archive:
        count_of = dict(
            zip(archive["train_slide_ids"], archive["train_counts"], strict=True)
        )
        val_ids = archive["val_slide_ids"]
        val_means = archive["val_features"].astype(np.float64)
        val_counts = archive["val_counts"].astype(np.int64)
        val_target = archive["val_indices"].astype(np.float64)
    roster = {}
    with inputs["roster"].open(newline="", encoding="utf-8-sig") as stream:
        for row in csv.DictReader(stream):
            if row["split"].strip() == "val":
                roster[row["slide_id"].strip()] = row["record_num"].strip()
    expected = config["counts"]["val"]
    if (
        len(val_ids) != expected
        or len(set(val_ids)) != expected
        or set(roster) != set(val_ids)
        or val_means.shape != (expected, e555.WIDTH)
        or not np.isfinite(val_means).all()
        or not np.isfinite(val_target).all()
        or (val_counts <= 0).any()
    ):
        raise ValueError("E87 validation pool differs from the archived roster")
    val_families = np.array([canonical_family(roster[slide]) for slide in val_ids])
    val_fit = np.flatnonzero(~np.isin(families, val_families))
    contract = {
        "train": {
            "ids": ids,
            "families": families,
            "folds": folds,
            "target": target,
            "reference_means": clean,
            "counts": np.array([count_of[slide] for slide in ids], dtype=np.int64),
        },
        "val": {
            "ids": val_ids,
            "families": val_families,
            "target": val_target,
            "reference_means": val_means,
            "counts": val_counts,
        },
        "partitions": partitions,
        "val_fit": val_fit,
        "e492_oof_replay_max_abs_delta": oof_delta,
    }
    contract["label_mapping_check"] = check_labels(contract, config)
    return contract


def check_labels(contract: dict, config: dict) -> dict:
    """Report agreement of the sealed targets with the pinned label mapping."""
    mapping = config["inputs"]["mapping"]
    labels = e555.labeled_slides(
        e555.checked(Path(mapping["path"]), mapping["sha256"], "mapping")
    )
    report = {}
    for split in SPLITS:
        part = contract[split]
        known = np.array([labels.get(slide, np.nan) for slide in part["ids"]])
        delta = np.abs(known - part["target"])
        report[split] = {
            "missing": int(np.isnan(known).sum()),
            "differing_over_1e-6": int((delta > 1e-6).sum()),
            "max_abs_delta": float(np.nanmax(delta))
            if np.isfinite(delta).any()
            else None,
        }
    return report


def fit_ridge(x: np.ndarray, gram: np.ndarray, target: np.ndarray, rows: np.ndarray):
    return fit_weighted(
        x[rows], gram[np.ix_(rows, rows)], target[rows], np.ones(len(rows))
    )


def ridge_scores(
    train_x: np.ndarray, val_x: np.ndarray, contract: dict
) -> tuple[np.ndarray, np.ndarray]:
    """Grouped OOF scores on training slides and family-purged validation scores."""
    target = contract["train"]["target"]
    gram = train_x @ train_x.T
    oof = np.full(len(train_x), np.nan)
    for _, fit, held in contract["partitions"]:
        coef, bias = fit_ridge(train_x, gram, target, fit)
        oof[held] = train_x[held] @ coef + bias
    coef, bias = fit_ridge(train_x, gram, target, contract["val_fit"])
    val = val_x @ coef + bias
    if not (np.isfinite(oof).all() and np.isfinite(val).all()):
        raise ValueError("A ridge arm failed to score every slide")
    return oof, val


def scoring_heads(contract: dict) -> dict[str, list[tuple[np.ndarray, float]]]:
    """Full-bag ridge weights that score each slide out of sample, from E87 means."""
    train = contract["train"]
    x, target = train["reference_means"], train["target"]
    gram = x @ x.T
    heads = {"train": [None] * len(x), "val": []}
    for _, fit, held in contract["partitions"]:
        head = fit_ridge(x, gram, target, fit)
        for row in held:
            heads["train"][row] = head
    head = fit_ridge(x, gram, target, contract["val_fit"])
    heads["val"] = [head] * len(contract["val"]["ids"])
    if any(head is None for head in heads["train"]):
        raise ValueError("A training slide has no held-out fold")
    return heads


def val_reference_replay(contract: dict) -> dict:
    """Report how the E87 means reproduce the register's validation metrics."""
    train, val = contract["train"], contract["val"]
    x, target = train["reference_means"], train["target"]
    gram = x @ x.T
    result = {}
    for name, rows in (
        ("unpurged", np.arange(len(x))),
        ("family_purged", contract["val_fit"]),
    ):
        coef, bias = fit_ridge(x, gram, target, rows)
        observed = point_estimates(val["target"], val["reference_means"] @ coef + bias)
        result[name] = {
            "fit_slides": len(rows),
            "auroc": observed["auroc"],
            "index_mae": observed["index_mae"],
            "max_abs_delta_vs_register": max(
                abs(observed[key] - VAL_REFERENCE[name][key])
                for key in ("auroc", "index_mae")
            ),
        }
    return result


# --------------------------------------------------------------------------- slides


def stem_rng(purpose: str, stem: str) -> np.random.Generator:
    material = hashlib.sha256(f"{e555.BOOTSTRAP_SEED}:{purpose}:{stem}".encode())
    return np.random.default_rng(int.from_bytes(material.digest()[:16], "big"))


def concepts(features: np.ndarray) -> np.ndarray:
    return np.column_stack(
        (
            features[:, e555.FEATURE_COLUMNS.index("edge_outer_um")] <= EDGE_UM,
            features[:, e555.FEATURE_COLUMNS.index("residual")] <= e555.CLEAN_CUTOFF,
        )
    ).astype(np.float64)


def edge_effects(scores: np.ndarray, edge: np.ndarray, prefix: str) -> dict:
    """LOO shares for a mean of tile scores: removing tile i moves it by (s_i - mean)/(n-1)."""
    n = len(scores)
    loo = (scores - scores.mean()) / (n - 1) if n > 1 else np.zeros(n)
    return {
        f"{prefix}_{key}": value for key, value in e555.loo_summary(loo, edge).items()
    }


def slide_statistics(
    stem: str, x: np.ndarray, features: np.ndarray, head: tuple[np.ndarray, float]
) -> dict:
    """Policy means, count-matched random means, clipped pooling and edge LOO shares."""
    n = len(x)
    total = x.sum(axis=0, dtype=np.float64)
    mean = total / n
    stats = {
        "tiles": n,
        "mean": mean,
        "policy": {},
        "controls": {},
        "dropped": {},
    }
    for policy in POLICIES:
        drop = e555.drop_mask(policy, features)
        k = int(drop.sum())
        stats["dropped"][policy] = k
        if k == 0 or k == n:
            stats["policy"][policy] = mean
            stats["controls"][policy] = np.repeat(
                mean[None].astype(np.float32), RANDOM_DRAWS, axis=0
            )
            continue
        stats["policy"][policy] = (total - x[drop].sum(axis=0, dtype=np.float64)) / (
            n - k
        )
        stats["controls"][policy] = np.stack(
            [
                (
                    total
                    - x[e555.random_rows(stem, policy, draw, n, k)].sum(
                        axis=0, dtype=np.float64
                    )
                )
                / (n - k)
                for draw in range(RANDOM_DRAWS)
            ]
        ).astype(np.float32)
    coef, bias = head
    scores = x.astype(np.float64) @ coef + bias
    edge = e555.drop_mask(PRIMARY, features)
    low, high = np.quantile(scores, (BOUNDED_QUANTILE, 1 - BOUNDED_QUANTILE))
    clipped = np.clip(scores, low, high)
    stats["score_mean"] = float(scores.mean())
    stats["score_from_mean"] = float(mean @ coef + bias)
    stats["bounded"] = float(clipped.mean())
    stats |= edge_effects(scores, edge, "full")
    stats |= edge_effects(clipped, edge, "bounded")
    return stats


def stream_split(
    split: str,
    contract: dict,
    config: dict,
    scan: e555.ScanTable,
    heads: list,
    scratch: Path,
    workers: int,
    cache: Path | None,
) -> tuple[list[dict], np.ndarray, np.ndarray]:
    """Read every bag once; return per-slide statistics and the concept tile sample."""
    part = contract[split]
    uri = config["inputs"]["embeddings"][split]
    available = e555.list_bags(uri)
    missing = sorted(set(part["ids"]) - set(available))
    if missing:
        raise ValueError(f"{len(missing)} {split} slides are missing from the bags")
    per_slide = (
        e555.ERASER_TILES_PER_SLIDE if split == "train" else e555.PROBE_TILES_PER_SLIDE
    )

    def process(i: int):
        stem = str(part["ids"][i])
        with tempfile.TemporaryDirectory(dir=scratch) as temporary:
            path = e555.download(f"{uri}/{stem}.parquet", Path(temporary))
            xy, x = e555.read_bag(path)
        if len(x) != part["counts"][i]:
            raise ValueError(f"{stem}: {len(x)} tiles, E87 pooled {part['counts'][i]}")
        if not np.isfinite(x).all():
            raise ValueError(f"{stem}: nonfinite embeddings")
        features = scan.tile_features(stem, xy)
        stats = slide_statistics(stem, x, features, heads[i])
        deviation = float(np.max(np.abs(stats["mean"] - part["reference_means"][i])))
        if deviation > MEAN_TOLERANCE:
            raise ValueError(f"{stem}: bag mean differs from E87 by {deviation:.3g}")
        stats["mean_deviation"] = deviation
        pick = np.sort(
            stem_rng(f"sample-{split}", stem).choice(
                len(x), size=min(len(x), per_slide), replace=False
            )
        )
        sample = (np.array(x[pick], dtype=np.float32), concepts(features[pick]))
        if cache is not None:
            np.save(cache / f"{stem}.npy", x)
            np.save(cache / f"{stem}.features.npy", features)
        return stats, sample

    rows, xs, zs = [], [], []
    started = time.time()
    with ThreadPoolExecutor(max_workers=workers) as executor:
        for done, (stats, sample) in enumerate(
            executor.map(process, range(len(part["ids"]))), start=1
        ):
            rows.append(stats)
            xs.append(sample[0])
            zs.append(sample[1])
            if done % 100 == 0 or done == len(part["ids"]):
                print(
                    f"Read {done}/{len(part['ids'])} {split} bags "
                    f"({time.time() - started:.0f} s)",
                    flush=True,
                )
    return rows, np.concatenate(xs), np.concatenate(zs)


# --------------------------------------------------------------------------- erasure


def probe_auroc(
    x: np.ndarray, z: np.ndarray, group: np.ndarray, transform
) -> dict[str, float]:
    """Held-out standardized logistic probe AUROC, trained on even validation slides."""
    from sklearn.linear_model import LogisticRegression
    from sklearn.preprocessing import StandardScaler

    x = transform(x)
    scaler = StandardScaler().fit(x[group == 0])
    fit, held = scaler.transform(x[group == 0]), scaler.transform(x[group == 1])
    result = {}
    for j, name in enumerate(("edge", "residual_dirty")):
        probe = LogisticRegression(max_iter=2000, C=1.0)
        probe.fit(fit, z[group == 0, j])
        result[name] = e555.auroc(probe.decision_function(held), z[group == 1, j])
    return result


def erased_val_effects(
    contract: dict, cache: Path, eraser: e555.Eraser, head: tuple
) -> list[dict]:
    coef, bias = head
    rows = []
    for stem in contract["val"]["ids"]:
        x = np.load(cache / f"{stem}.npy")
        features = np.load(cache / f"{stem}.features.npy")
        scores = eraser(x).astype(np.float64) @ coef + bias
        rows.append(edge_effects(scores, e555.drop_mask(PRIMARY, features), "erased"))
    return rows


# --------------------------------------------------------------------------- compare


def interval(values) -> list[float]:
    return e521.interval(np.asarray(values, dtype=np.float64))


def compare(
    target: np.ndarray,
    candidate: np.ndarray,
    reference: np.ndarray,
    draws: list[np.ndarray],
) -> dict:
    """Paired family-bootstrap deltas (candidate minus reference)."""
    labels = target >= 0
    a, b = point_estimates(target, candidate), point_estimates(target, reference)
    mae = np.abs(target - candidate) - np.abs(target - reference)
    mse = np.square(target - candidate) - np.square(target - reference)
    auc = auc_draws(labels, candidate, draws) - auc_draws(labels, reference, draws)
    return {
        "delta_auroc": a["auroc"] - b["auroc"],
        "delta_auroc_ci95": interval(auc),
        "delta_index_mae": float(mae.mean()),
        "delta_index_mae_ci95": interval([mae[d].mean() for d in draws]),
        "delta_mse": float(mse.mean()),
        "delta_mse_ci95": interval([mse[d].mean() for d in draws]),
        "mean_abs_delta_score": float(np.abs(candidate - reference).mean()),
    }


def retained(delta: dict) -> bool:
    return (
        delta["delta_auroc_ci95"][0] >= MIN_AUROC_DELTA
        and delta["delta_index_mae_ci95"][1] <= MAX_MAE_DELTA
    )


def edge_direction(delta: dict) -> str:
    low, high = delta["delta_mse_ci95"]
    if high < 0:
        return "edge_tiles_hurt"
    if low > 0:
        return "edge_tiles_carry_signal"
    return "neutral"


def metrics_row(target: np.ndarray, score: np.ndarray) -> dict:
    return point_estimates(target, score) | {
        "mse": float(np.mean(np.square(target - score)))
    }


def summarize(contract: dict, scores: dict, slides: dict, probes: dict) -> dict:
    """Metrics, paired comparisons and preregistered gates for both scopes."""
    scopes = {"train_oof": "train", "archived_val": "val"}
    out = {"metrics": {}, "comparisons": {}, "edge_loo": {}}
    for scope, split in scopes.items():
        part = contract[split]
        target = part["target"]
        draws = stratified_record_draws(target >= 0, part["families"], DRAWS, SEED)
        arms = scores[split]
        out["metrics"][scope] = {arm: metrics_row(target, s) for arm, s in arms.items()}
        pairs = {
            "erased_vs_full": ("erased", "full"),
            "bounded_vs_unclipped": ("bounded", "unclipped"),
        }
        for policy in POLICIES:
            pairs[f"{policy}_vs_full"] = (policy, "full")
            pairs[f"{policy}_vs_random"] = (policy, f"{policy}_random")
            pairs[f"{policy}_random_vs_full"] = (f"{policy}_random", "full")
        out["comparisons"][scope] = {
            name: compare(target, arms[a], arms[b], draws)
            for name, (a, b) in pairs.items()
        }
        frame = slides[split]
        out["edge_loo"][scope] = {
            column: float(frame[column].median())
            for column in frame.columns
            if column.endswith(("edge_abs_loo_share", "edge_tile_share"))
            or "top1pct" in column
        }
    oof, val = out["comparisons"]["train_oof"], out["comparisons"]["archived_val"]
    loo = out["edge_loo"]
    erasure_effective = probes["after"]["edge"] <= PROBE_EFFECTIVE
    out["gates"] = {
        "edge_direction_train_oof": edge_direction(oof[f"{PRIMARY}_vs_random"]),
        "edge_direction_archived_val": edge_direction(val[f"{PRIMARY}_vs_random"]),
        "edge_gate_retained_train_oof": retained(oof[f"{PRIMARY}_vs_full"]),
        "bounded_retained_train_oof": retained(oof["bounded_vs_unclipped"]),
        "bounded_lowers_edge_share_train_oof": loo["train_oof"][
            "bounded_edge_abs_loo_share"
        ]
        < loo["train_oof"]["full_edge_abs_loo_share"],
        "erasure_effective": erasure_effective,
        "erased_retained_train_oof": retained(oof["erased_vs_full"]),
        "erased_lowers_edge_share_archived_val": loo["archived_val"][
            "erased_edge_abs_loo_share"
        ]
        < loo["archived_val"]["full_edge_abs_loo_share"],
    }
    gates = out["gates"]
    out["advance"] = {
        "edge_gate": gates["edge_gate_retained_train_oof"],
        "bounded": gates["bounded_retained_train_oof"]
        and gates["bounded_lowers_edge_share_train_oof"],
        "erased": gates["erasure_effective"]
        and gates["erased_retained_train_oof"]
        and gates["erased_lowers_edge_share_archived_val"],
    }
    return out


# --------------------------------------------------------------------------- run


def assemble(rows: list[dict], key: str) -> np.ndarray:
    return np.stack([row[key] for row in rows])


def arm_scores(
    contract: dict, rows: dict, eraser: e555.Eraser
) -> tuple[dict, dict, dict]:
    """Fit every ridge arm and collect per-slide predictions for both scopes."""
    means = {split: assemble(rows[split], "mean") for split in SPLITS}
    scores = {split: {} for split in SPLITS}

    def add(name: str, train_x: np.ndarray, val_x: np.ndarray) -> None:
        scores["train"][name], scores["val"][name] = ridge_scores(
            train_x, val_x, contract
        )

    add("full", means["train"], means["val"])
    for policy in POLICIES:
        add(
            policy,
            np.stack([row["policy"][policy] for row in rows["train"]]),
            np.stack([row["policy"][policy] for row in rows["val"]]),
        )
        controls = {split: [] for split in SPLITS}
        for draw in range(RANDOM_DRAWS):
            train_x = np.stack(
                [row["controls"][policy][draw] for row in rows["train"]]
            ).astype(np.float64)
            val_x = np.stack([row["controls"][policy][draw] for row in rows["val"]])
            oof, val = ridge_scores(train_x, val_x.astype(np.float64), contract)
            controls["train"].append(oof)
            controls["val"].append(val)
        for split in SPLITS:
            scores[split][f"{policy}_random"] = np.mean(controls[split], axis=0)
        print(f"Fitted {policy} and its {RANDOM_DRAWS} random controls", flush=True)
    erased = {split: eraser(means[split]).astype(np.float64) for split in SPLITS}
    add("erased", erased["train"], erased["val"])
    for split in SPLITS:
        scores[split]["bounded"] = np.array([row["bounded"] for row in rows[split]])
        scores[split]["unclipped"] = np.array(
            [row["score_mean"] for row in rows[split]]
        )
    gram = erased["train"] @ erased["train"].T
    head = fit_ridge(
        erased["train"], gram, contract["train"]["target"], contract["val_fit"]
    )
    return scores, means, {"erased_val_head": head}


def slide_frames(contract: dict, rows: dict, scores: dict) -> dict[str, pd.DataFrame]:
    frames = {}
    for split in SPLITS:
        part = contract[split]
        frame = pd.DataFrame(
            {
                "slide": part["ids"],
                "family": part["families"],
                "target": part["target"],
                "tiles": [row["tiles"] for row in rows[split]],
                "mean_deviation_vs_e87": [row["mean_deviation"] for row in rows[split]],
            }
        )
        if split == "train":
            frame.insert(2, "fold", part["folds"])
        for policy in POLICIES:
            frame[f"dropped_{policy}"] = [row["dropped"][policy] for row in rows[split]]
        for key in rows[split][0]:
            if key.startswith(("full_", "bounded_", "erased_")):
                frame[key] = [row[key] for row in rows[split]]
        for arm, values in scores[split].items():
            frame[f"score_{arm}"] = values
        frames[split] = frame
    return frames


def run(config: dict, scratch: Path, workers: int) -> dict:
    output = Path(config["output_root"])
    if os.path.lexists(output):
        raise ValueError(f"Refusing to overwrite {output}")
    scratch.mkdir(parents=True, exist_ok=True)
    with threadpool_limits(limits=workers, user_api="blas"):
        contract = load_contract(config)
        val_replay = val_reference_replay(contract)
        heads = scoring_heads(contract)
    print(
        "Contract pinned: E492 OOF replay max |delta| "
        f"{contract['e492_oof_replay_max_abs_delta']:.3g}; validation replay "
        f"{json.dumps(val_replay)}",
        flush=True,
    )
    stems = set(contract["train"]["ids"]) | set(contract["val"]["ids"])
    scan = e555.ScanTable.load(config["inputs"]["scores"], stems, scratch)
    cache = scratch / "val-cache"
    cache.mkdir(exist_ok=True)
    rows, samples = {}, {}
    with threadpool_limits(limits=1, user_api="blas"):
        for split in SPLITS:
            rows[split], *samples[split] = stream_split(
                split,
                contract,
                config,
                scan,
                heads[split],
                scratch,
                workers,
                cache if split == "val" else None,
            )
    for split in SPLITS:
        gap = max(abs(r["score_mean"] - r["score_from_mean"]) for r in rows[split])
        if gap > SCORE_TOLERANCE:
            raise ValueError(f"{split} tile-score means differ from mean scores")
    with threadpool_limits(limits=workers, user_api="blas"):
        eraser = e555.Eraser.fit(*samples["train"])
        x, z = samples["val"]
        sizes = [min(row["tiles"], e555.PROBE_TILES_PER_SLIDE) for row in rows["val"]]
        group = np.repeat(np.arange(len(sizes)) % 2, sizes)
        probes = {
            "before": probe_auroc(x, z, group, lambda v: v),
            "after": probe_auroc(x, z, group, eraser),
        }
        print(f"Concept probes: {probes}", flush=True)
        scores, means, extra = arm_scores(contract, rows, eraser)
        for row, effects in zip(
            rows["val"],
            erased_val_effects(contract, cache, eraser, extra["erased_val_head"]),
            strict=True,
        ):
            row |= effects
        frames = slide_frames(contract, rows, scores)
        summary = summarize(contract, scores, frames, probes)
    full_oof = scores["train"]["full"]
    summary = {
        "experiment": config["experiment"],
        "scope": "original_training_family_fold_oof_and_archived_validation",
        "training_slides": len(contract["train"]["ids"]),
        "validation_slides": len(contract["val"]["ids"]),
        "test_inputs": [],
        "alpha": 100.0,
        "edge_um": EDGE_UM,
        "random_draws": RANDOM_DRAWS,
        "bounded_quantile": BOUNDED_QUANTILE,
        "paired_family_bootstrap_draws": DRAWS,
        "paired_family_bootstrap_seed": SEED,
        "e492_oof_replay_on_e87_means_max_abs_delta": contract[
            "e492_oof_replay_max_abs_delta"
        ],
        "val_reference_replay_on_e87_means": val_replay,
        "label_mapping_check": contract["label_mapping_check"],
        "bag_mean_max_abs_delta_vs_e87": {
            split: float(max(row["mean_deviation"] for row in rows[split]))
            for split in SPLITS
        },
        "bag_mean_full_arm_vs_e87_oof_max_abs_delta": float(
            np.max(
                np.abs(
                    full_oof
                    - np.array([row["score_from_mean"] for row in rows["train"]])
                )
            )
        ),
        "val_family_purged_training_slides": len(contract["val_fit"]),
        "concept_probes_archived_val": probes,
        "policies_mean_dropped_fraction": {
            scope: {
                policy: float(
                    (frames[split][f"dropped_{policy}"] / frames[split]["tiles"]).mean()
                )
                for policy in POLICIES
            }
            for scope, split in (("train_oof", "train"), ("archived_val", "val"))
        },
    } | summary
    output.mkdir(parents=True)
    for split, frame in frames.items():
        frame.to_csv(output / f"slides_{split}.csv", index=False)
    arrays = {}
    for split in SPLITS:
        arrays[f"{split}_ids"] = contract[split]["ids"]
        arrays[f"{split}_full"] = means[split].astype(np.float32)
        arrays[f"{split}_{PRIMARY}"] = np.stack(
            [row["policy"][PRIMARY] for row in rows[split]]
        ).astype(np.float32)
        arrays[f"{split}_erased"] = eraser(means[split]).astype(np.float32)
    np.savez_compressed(output / "means.npz", **arrays)
    np.savez(
        output / "eraser.npz", mean=eraser.mean, left=eraser.left, right=eraser.right
    )
    text = json.dumps(summary, indent=2, sort_keys=True, allow_nan=True)
    (output / "summary.json").write_text(text + "\n", encoding="utf-8")
    print(text, flush=True)
    shutil.rmtree(cache, ignore_errors=True)
    return summary


def main() -> None:
    os.umask(0o077)
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--config", type=Path, required=True)
    parser.add_argument("--scratch", type=Path, required=True)
    parser.add_argument("--workers", type=int, default=8)
    args = parser.parse_args()
    run(json.loads(args.config.read_text(encoding="utf-8")), args.scratch, args.workers)


if __name__ == "__main__":
    main()
