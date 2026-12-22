"""Compare the MP-JUL-PILOT-MIL-SWEEP-1 losses on validation from their checkpoints.

Runs in a CPU pod after the nine training Jobs. It replays the 27 best checkpoints on
the tissue-only validation bags, requires each replay to match the AUROC logged at the
best epoch, and bootstraps accession families for the paired AUROC differences between
BCE and the other two losses. The test split is never read.

Per-slide rows go only to ``predictions.private.csv`` (mode 0600). Stdout and
``summary.json`` carry aggregate values only.
"""

import argparse
import json
import os
import tempfile
from pathlib import Path

import numpy as np

from scripts.ml.export_h1_mil_validation import (
    EXPERIMENT_ID,
    PARITY_AUROC,
    canonical_family,
    family_draws,
    weighted_auroc,
    write_private,
)


EXPERIMENT = "MP-JUL-PILOT-MIL-SWEEP-1"
LEVELS = (3, 4, 5)
OBJECTIVES = ("bce", "joint", "regression")
SEEDS = (0, 1, 2)
LOGGED_AUROC = {
    "bce": "valid/auroc",
    "joint": "valid/joint_auroc",
    "regression": "valid/sign_auroc",
}
DATA_MAPPING = "/mnt/projects/mammaprint/data_mapping.csv"
DRAWS = 2000
BOOTSTRAP_SEED = 20261205


def batch_id(level, objective):
    return f"{EXPERIMENT.lower()}-l{level}-{objective}"


def find_run(client, level, objective, seed):
    batch = batch_id(level, objective)
    runs = client.search_runs(
        [EXPERIMENT_ID],
        f"tags.training_batch_id = '{batch}' and tags.training_run_id = 'seed-{seed}' "
        "and attributes.status = 'FINISHED'",
    )
    if len(runs) != 1:
        raise ValueError(
            f"{batch} seed {seed}: expected 1 finished run, not {len(runs)}"
        )
    return runs[0].info.run_id


def best_epoch(client, run_id, objective):
    """Return the step and AUROC logged at the first minimum validation loss."""
    loss = client.get_metric_history(run_id, "valid/loss")
    step = min(loss, key=lambda metric: (metric.value, metric.step)).step
    auroc = client.get_metric_history(run_id, LOGGED_AUROC[objective])
    return step, {metric.step: metric.value for metric in auroc}[step]


def check_checkpoint(global_step, best_step, label):
    # Before 16 November the logger kept only the first "best" checkpoint in MLflow.
    if global_step != best_step + 1:
        raise ValueError(
            f"{label}: checkpoint is from step {global_step}, best is {best_step + 1}"
        )


def load_module(client, run_id, best_step, label, scratch):
    import hydra
    import torch
    from omegaconf import OmegaConf

    work = tempfile.mkdtemp(dir=scratch)
    config = OmegaConf.load(
        client.download_artifacts(run_id, "configs/config-resolved.yaml", work)
    )
    state = torch.load(
        client.download_artifacts(run_id, "checkpoints/best/checkpoint.ckpt", work),
        map_location="cpu",
        weights_only=False,
    )
    check_checkpoint(state["global_step"], best_step, label)
    module = hydra.utils.instantiate(config.ml)
    module.load_state_dict(state["state_dict"], strict=True)
    return module.eval()


def score_level(client, level, bags, scratch):
    """Score every validation slide of one level with its nine checkpoints."""
    import torch

    from ml.data import SingleScaleDataset

    dataset = SingleScaleDataset(
        split="val",
        levels={level: {"uris": {"val": str(bags)}}},
        data_mapping=DATA_MAPPING,
        label_mode="both",
    )
    fits = {}
    for objective in OBJECTIVES:
        for seed in SEEDS:
            run_id = find_run(client, level, objective, seed)
            step, logged = best_epoch(client, run_id, objective)
            label = f"L{level} {objective} seed {seed}"
            module = load_module(client, run_id, step, label, scratch)
            fits[objective, seed] = {
                "run_id": run_id,
                "logged": logged,
                "module": module,
            }

    rows = []
    with torch.no_grad():
        for index in range(len(dataset)):
            bag, (kind, target), metadata = dataset[index]
            if bool(kind) != bool(target >= 0):
                raise ValueError("The type label differs from the sign of the index")
            family = canonical_family(str(dataset.slides.iloc[index]["record_num"]))
            rows += [
                {
                    "level": level,
                    "objective": objective,
                    "seed": seed,
                    "run_id": fit["run_id"],
                    "slide_id": metadata["slide_id"],
                    "family": family,
                    "index": float(target),
                    # Column 0 is the class logit of BCE and joint, or the index.
                    "score": float(fit["module"](bag)[0][0]),
                }
                for (objective, seed), fit in fits.items()
            ]
    for (objective, seed), fit in fits.items():
        own = [r for r in rows if (r["objective"], r["seed"]) == (objective, seed)]
        replayed = weighted_auroc(
            np.array([r["index"] for r in own]) >= 0,
            np.array([r["score"] for r in own]),
            np.ones(len(own)),
        )
        if not abs(replayed - fit["logged"]) <= PARITY_AUROC:
            raise ValueError(
                f"L{level} {objective} seed {seed}: replayed AUROC {replayed:.4f} "
                f"differs from the logged {fit['logged']:.4f}"
            )
    return rows


def f1_at_zero(labels, score):
    called = score >= 0
    return float(2 * (called & labels).sum() / (called.sum() + labels.sum()))


def compare(rows, draws=DRAWS):
    """Average AUROC over paired seeds, then bootstrap families for BCE minus the rest."""
    slides = {}
    scores = {}
    for row in rows:
        slides[row["slide_id"]] = (row["index"], row["family"])
        fit = scores.setdefault((row["level"], row["objective"], row["seed"]), {})
        fit[row["slide_id"]] = row["score"]
    roster = sorted(slides)
    expected = {(lv, ob, s) for lv in LEVELS for ob in OBJECTIVES for s in SEEDS}
    if set(scores) != expected or any(
        set(fit) != set(roster) for fit in scores.values()
    ):
        raise ValueError("Every fit must score the same validation slides")
    labels = np.array([slides[slide][0] for slide in roster]) >= 0
    families = np.array([slides[slide][1] for slide in roster])
    scores = {
        key: np.array([fit[slide] for slide in roster]) for key, fit in scores.items()
    }

    # The first row holds the observed sample, the others the family resamples.
    weights = np.ones((draws + 1, len(roster)))
    for row, draw in enumerate(
        family_draws(labels, families, draws, BOOTSTRAP_SEED), 1
    ):
        weights[row] = np.bincount(draw, minlength=len(roster))
    auroc = {
        key: np.array([weighted_auroc(labels, score, weight) for weight in weights])
        for key, score in scores.items()
    }

    contrasts = []
    for comparator in OBJECTIVES[1:]:
        for scope in (LEVELS, *((level,) for level in LEVELS)):
            paired = {
                (level, seed): auroc[level, "bce", seed]
                - auroc[level, comparator, seed]
                for level in scope
                for seed in SEEDS
            }
            delta = np.mean(list(paired.values()), axis=0)
            low, high = np.quantile(delta[1:], (0.025, 0.975))
            contrasts.append(
                {
                    "comparator": comparator,
                    "levels": list(scope),
                    "delta_auroc_bce_minus_comparator": float(delta[0]),
                    "ci_low": float(low),
                    "ci_high": float(high),
                    "paired_seed_deltas": {
                        f"l{level}-s{seed}": float(value[0])
                        for (level, seed), value in paired.items()
                    },
                }
            )
    primary = [c for c in contrasts if c["levels"] == list(LEVELS)]
    return {
        "experiment": EXPERIMENT,
        "slides": len(roster),
        "families": len(set(families)),
        "bootstrap": {"draws": draws, "seed": BOOTSTRAP_SEED, "unit": "family"},
        "fits": [
            {
                "level": level,
                "objective": objective,
                "seed": seed,
                "auroc": float(auroc[level, objective, seed][0]),
                "f1": f1_at_zero(labels, scores[level, objective, seed]),
            }
            for level, objective, seed in sorted(scores)
        ],
        "contrasts": contrasts,
        "stop_pure_bce_supported": all(c["ci_high"] < 0 for c in primary),
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    os.umask(0o077)
    args.output.mkdir(parents=True)

    import yaml
    from mlflow.tracking import MlflowClient

    from ml.data.datasets._sources import download_artifacts_with_retries

    client = MlflowClient()
    rows = []
    with tempfile.TemporaryDirectory() as scratch:
        for level in LEVELS:
            card = Path(f"configs/data/embedded/tissue_only/l{level}.yaml")
            uri = yaml.safe_load(card.read_text(encoding="utf-8"))["uris"]["val"]
            bags = download_artifacts_with_retries(uri)
            rows += score_level(client, level, bags, scratch)
    write_private(args.output / "predictions.private.csv", rows)
    summary = compare(rows)
    (args.output / "summary.json").write_text(json.dumps(summary, indent=2) + "\n")
    print(json.dumps(summary), flush=True)


if __name__ == "__main__":
    main()
