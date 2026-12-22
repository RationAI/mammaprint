"""Refit the bounded L3 context correction on cross-fitted M3-S1 logits (MP-L3-CTX-BOUND-1).

MP-L3-CTX-BOUND used the logits of the frozen M3-S1 head on its own training
slides as the offset of the correction. Those logits are overconfident. This
worker refits the M3-S1 recipe on the other grouped folds and uses the held-out
logits as the training offset. Validation keeps the frozen logits. The correction
fit, its folds, penalties and bound, and the 0.5 cutoff are the original ones.

The in-sample arm is refitted first and must replay the published corrections.
Only the broad context pool is used. It does not depend on an epithelium score.
"""

import argparse
import json
import math
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np
import pandas as pd
import torch
from scipy.special import expit
from sklearn.metrics import roc_auc_score
from threadpoolctl import threadpool_limits
from torch.nn import functional

from preprocessing.slide_statistics import file_digest, write_json
from scripts.ml import screen_l3_bounded_context as screen
from scripts.ml.cm5_objective import _paired
from scripts.ml.record_families import canonical_family


EXPERIMENT = "MP-L3-CTX-BOUND-1"
ARM = "broad"
FOLDS = 5
# The resolved config of the M3-S1 run (15e5fca4193a4a779badb5c4656fe327).
SEED = 1
EPOCHS = 100
STOP_PATIENCE = 10
DROPOUT = 0.5
ADAM = {"lr": 1e-3, "weight_decay": 1e-3}
PLATEAU = {"mode": "min", "factor": 0.5, "patience": 3}
REPLAY_ATOL = 1e-4
# Below this the refitted recipe does not stand in for the frozen head.
MIN_RECIPE_CORRELATION = 0.95


def fit_m3_s1(x, y, fit, monitor):
    """Train the M3-S1 head: one slide per step, stopped on the ``monitor`` loss."""
    torch.set_num_threads(1)
    torch.manual_seed(SEED)
    features = torch.tensor(x, dtype=torch.float32)
    targets = torch.tensor(y, dtype=torch.float32)
    head = torch.nn.Linear(features.shape[1], 1)
    torch.nn.init.xavier_uniform_(head.weight)
    torch.nn.init.zeros_(head.bias)
    optimizer = torch.optim.Adam(head.parameters(), **ADAM)
    scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(optimizer, **PLATEAU)
    loss_fn = functional.binary_cross_entropy_with_logits
    best = {"monitor_loss": math.inf}
    for epoch in range(EPOCHS):
        for row in fit[torch.randperm(len(fit)).numpy()]:
            logit = head(functional.dropout(features[row], DROPOUT))
            optimizer.zero_grad()
            loss_fn(logit, targets[row : row + 1]).backward()
            optimizer.step()
        with torch.no_grad():
            loss = loss_fn(head(features[monitor])[:, 0], targets[monitor]).item()
        scheduler.step(loss)
        if loss < best["monitor_loss"]:
            best = {
                "monitor_loss": loss,
                "epoch": epoch,
                "weight": head.weight.detach().numpy()[0].astype(np.float64),
                "bias": head.bias.item(),
            }
        elif epoch - best["epoch"] >= STOP_PATIENCE:
            break
    return best


def fold_partitions(families, fold_ids):
    """Yield fit, monitor and held-out rows with no accession family in common.

    M3-S1 was stopped on the validation slides. Here the next training fold takes
    that role, so no validation or held-out label reaches the training offsets.
    """
    for fold in range(FOLDS):
        held = np.flatnonzero(fold_ids == fold)
        next_fold = (fold + 1) % FOLDS
        monitor = np.flatnonzero(
            (fold_ids == next_fold) & ~np.isin(families, families[held])
        )
        fit = np.flatnonzero(
            (fold_ids >= 0)
            & (fold_ids != fold)
            & (fold_ids != next_fold)
            & ~np.isin(families, families[np.r_[held, monitor]])
        )
        yield fit, monitor, held


def cross_fitted_logits(core, y, families, fold_ids):
    logits, heads = np.full(len(y), np.nan), []
    for fit, monitor, held in fold_partitions(families, fold_ids):
        head = fit_m3_s1(core, y, fit, monitor)
        logits[held] = core[held].astype(np.float64) @ head["weight"] + head["bias"]
        heads.append(head | {"fit_slides": len(fit), "monitor_slides": len(monitor)})
        print(f"Refitted the M3-S1 recipe for fold {len(heads)}/{FOLDS}", flush=True)
    return logits, heads


def fit_correction(vectors, counts, y, offset, fold_ids, val):
    """Run the original fit and return one correction per slide.

    Training rows get their out-of-fold correction, validation rows the refit.
    """
    losses, selected, out_of_fold, heads, delta_val = screen.train_comparison(
        vectors, counts, y, offset, fold_ids, val
    )
    delta = out_of_fold[ARM].copy()
    delta[val] = delta_val[ARM]
    return {
        "losses": losses,
        "selected_l2": selected,
        "head": heads[ARM],
        "delta": delta,
    }


def check_replay(model, validation, published, witness):
    """Require the published in-sample corrections and validation errors."""
    error = float(np.abs(model["delta"] - published).max())
    keys = ("A_to_B", "B_to_A", "fixed", "introduced")
    if (
        model["selected_l2"] != witness["selected_l2"]
        or error > REPLAY_ATOL
        or any(
            validation["all"][arm][key] != witness["validation"]["all"][arm][key]
            for arm in ("frozen", ARM)
            for key in keys
        )
    ):
        raise ValueError(f"The in-sample arm does not replay (error {error:.3g})")
    return error


def family_comparisons(y, families, probability):
    rows = {}
    for current, baseline in (
        ("cross_fitted", "frozen"),
        ("in_sample", "frozen"),
        ("cross_fitted", "in_sample"),
    ):
        row = _paired(
            y, families, probability[current] >= 0.5, probability[baseline] >= 0.5
        )
        row["family_bootstrap_95"] = row.pop("record_bootstrap_95")
        rows[f"{current}_minus_{baseline}"] = row
    return rows


def offset_summary(y, logit):
    return {
        "log_loss": float(np.mean(np.logaddexp(0.0, logit) - y * logit)),
        "AUROC": float(roc_auc_score(y, logit)),
        "logit_sd": float(logit.std()),
    }


def decide(checks, interval, correlation):
    if correlation < MIN_RECIPE_CORRELATION:
        return "inconclusive"
    return "promote" if all(checks.values()) and interval[0] > 0 else "hold"


def run(config, output):
    if output.exists():
        raise FileExistsError(output)
    dataset, original = Path(config["dataset"]), Path(config["original"])
    pinned = {dataset / "manifest.json": config["manifest_sha256"]}
    pinned |= {original / name: sha for name, sha in config["artifacts"].items()}
    for path, sha in pinned.items():
        if file_digest(path) != sha:
            raise ValueError(f"Input checksum mismatch: {path.name}")
    screen.ARMS = (ARM,)

    _, features, roster, _ = screen.load_dataset(dataset, Path(config["inputs"]))
    witness = json.loads((original / "results.json").read_text())
    published = (
        pd.read_csv(
            original / "predictions.csv",
            dtype={"slide_id": str},
            float_precision="round_trip",
        )
        .set_index("slide_id")
        .loc[roster.slide_id]
    )
    frozen = published.frozen_logit.to_numpy()
    fold_ids = published.fold.to_numpy(dtype=np.int64)
    ledger = pd.read_csv(dataset / "training_folds.csv").set_index("slide_id").fold
    if not np.array_equal(
        ledger.reindex(roster.slide_id).fillna(-1).to_numpy(), fold_ids
    ):
        raise ValueError("The published folds differ from the dataset")
    core = screen.feature_matrix(features, "cm5_mean", np.ones(len(roster), dtype=bool))
    with np.load(original / "heads.npz") as heads:
        computed = core.astype(np.float64) @ heads["frozen_weight"]
        computed += heads["frozen_bias"]
    if np.abs(computed - frozen).max() > screen.BASELINE_LOGIT_ATOL:
        raise ValueError("The frozen M3-S1 head does not reproduce its logits")
    counts = roster.context_tiles.to_numpy()[:, None]
    vectors = screen.feature_matrix(features, "context_mean", counts[:, 0] > 0)[:, None]
    y = roster.label.to_numpy(dtype=np.int64)
    families = roster.record_num.map(canonical_family).to_numpy(dtype=str)
    train, val = np.flatnonzero(fold_ids >= 0), np.flatnonzero(fold_ids < 0)

    with threadpool_limits(2):
        in_sample = fit_correction(vectors, counts, y, frozen, fold_ids, val)
        evaluated = {
            "in_sample": screen.evaluate(
                roster, y, val, frozen, {ARM: in_sample["delta"][val]}
            )
        }
        replay_error = check_replay(
            in_sample,
            evaluated["in_sample"][1],
            published[f"{ARM}_correction"].to_numpy(),
            witness,
        )
        print(f"Replayed the in-sample arm (error {replay_error:.3g})", flush=True)
        logits, m3_heads = cross_fitted_logits(core, y, families, fold_ids)
        offset = np.where(fold_ids >= 0, logits, frozen)
        cross_fitted = fit_correction(vectors, counts, y, offset, fold_ids, val)
    evaluated["cross_fitted"] = screen.evaluate(
        roster, y, val, frozen, {ARM: cross_fitted["delta"][val]}
    )
    # The unchanged recipe, with the original validation monitor, against the frozen head.
    recipe = fit_m3_s1(core, y, train, val)
    refit = core[val].astype(np.float64) @ recipe["weight"] + recipe["bias"]
    correlation = float(np.corrcoef(refit, frozen[val])[0, 1])

    arms = {"in_sample": in_sample, "cross_fitted": cross_fitted}
    probability = {"frozen": expit(frozen[val])}
    probability |= {arm: evaluated[arm][0][ARM] for arm in arms}
    comparisons = family_comparisons(y[val], families[val], probability)
    result = {
        "experiment": EXPERIMENT,
        "inputs": config,
        "slides": {"train": len(train), "val": len(val)},
        "in_sample_replay_max_error": replay_error,
        "recipe_check": {
            "validation_logit_correlation": correlation,
            "minimum": MIN_RECIPE_CORRELATION,
            "best_epoch": recipe["epoch"],
            "validation_loss": recipe["monitor_loss"],
        },
        "m3_s1_folds": [
            {key: row[key] for key in row if key not in ("weight", "bias")}
            for row in m3_heads
        ],
        "offsets": {
            "train_in_sample": offset_summary(y[train], frozen[train]),
            "train_cross_fitted": offset_summary(y[train], logits[train]),
            "validation_frozen": offset_summary(y[val], frozen[val]),
        },
        "arms": {
            arm: {
                "selected_l2": model["selected_l2"],
                "oof_balanced_log_loss": {
                    str(penalty): loss for penalty, loss in model["losses"].items()
                },
                "mean_absolute_validation_correction": float(
                    np.abs(model["delta"][val]).mean()
                ),
                "validation": evaluated[arm][1],
                "paired_validation_record_bootstrap": evaluated[arm][2],
                "promotion_checks": evaluated[arm][3][ARM],
            }
            for arm, model in arms.items()
        },
        "paired_validation_family_bootstrap": comparisons,
        "decision": decide(
            evaluated["cross_fitted"][3][ARM],
            comparisons["cross_fitted_minus_frozen"]["family_bootstrap_95"],
            correlation,
        ),
    }

    output.parent.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(prefix=f".{output.name}-", dir=output.parent) as temporary:
        stage = Path(temporary) / "results"
        stage.mkdir(mode=0o700)
        table = roster[
            ["slide_id", "split", "record_num", "label", "recorded_index"]
        ].assign(fold=fold_ids, frozen_logit=frozen, cross_fitted_logit=logits)
        for arm, model in arms.items():
            table[f"{arm}_correction"] = model["delta"]
        table.to_csv(stage / "predictions.csv", index=False)
        np.savez_compressed(
            stage / "heads.npz",
            m3_s1_weight=np.stack([row["weight"] for row in m3_heads]),
            m3_s1_bias=np.array([row["bias"] for row in m3_heads]),
            **{
                f"{arm}_{key}": value
                for arm, model in arms.items()
                for key, value in vars(model["head"]).items()
            },
        )
        write_json(stage / "results.json", result)
        stage.rename(output)
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    result = run(json.loads(args.config.read_text()), args.output)
    print(json.dumps(result, indent=2, sort_keys=True), flush=True)


if __name__ == "__main__":
    main()
