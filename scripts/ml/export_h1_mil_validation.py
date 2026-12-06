"""Replay the nine frozen H-optimus-1 L1 MIL checkpoints on validation.

Export their per-slide predictions and compare them paired with the E90 ridge on the
archived validation roster.

Runs in a cluster pod at the published training commit (``ml.*`` from e7b1827) with
the project volume mounted. For each MLflow run it downloads the resolved config and
the best checkpoint, replays the checkpoint on its card's validation split (each split
is downloaded once), and refuses to continue unless the replay reproduces the logged
best-step validation AUROC and MAE. Then it joins the per-slide scores to the E90 ridge
validation predictions, groups slides by normalized accession family, and reports
paired family-stratified bootstrap intervals and strong sign errors.

Per-slide rows go only to ``predictions.private.csv`` (mode 0600). Stdout, parity.json
and paired.csv carry aggregate values only.
"""

from __future__ import annotations

import argparse
import csv
import json
import math
import os
import re
import tempfile
from pathlib import Path
from typing import Any

import numpy as np


EXPERIMENT_ID = "3"
RUNS = {
    "cm5_attention": (
        "cm5",
        [
            "8ce5b5f3660244c58211bb2ef680f67a",
            "6ecc691e0b284e668cc396002c224932",
            "fc3dc5782f2949c89210f8656dd93a0f",
        ],
    ),
    "cm5_mean": (
        "cm5",
        [
            "7c670140f3b64d518302cbcae90984e6",
            "826b3c7887f74a468ae52cdd2082e03f",
            "83dd1f846c91406b9c24c15c2898db2e",
        ],
    ),
    "tissue_attention": (
        "tissue",
        [
            "a2fbb254814e4da8b43f0430481bfd11",
            "89ba181fdfbc4087b29aa594edd8a5c3",
            "e78d52ad8e4b438eb81ba477331610fd",
        ],
    ),
}
RIDGE_PREDICTIONS = Path(
    "/mnt/projects/mammaprint/magnification-mask-screen/"
    "20261206-e90-l1-optimus-ridge-fit/predictions.private.csv"
)
RIDGE_EXPECTED_AUROC = {"cm5": 0.8514094601051123, "tissue": 0.8401164053337968}
ROSTER_SIZE = 304
STRONG = 0.30
DRAWS = 2000
SEED = 20261206
PARITY_AUROC = 2e-4
PARITY_MAE = 2e-4


# ---------------------------------------------------------------- statistics


def canonical_family(record: str) -> str:
    """Normalized accession family (same rule as scripts/ml/record_families.py)."""
    family = re.sub(r"-\d+$", "", record)
    year, delimiter, number = family.partition("/")
    if delimiter and year.isdigit() and number.isdigit():
        return f"{int(year)}/{int(number)}"
    return family


def family_draws(
    labels: np.ndarray, families: np.ndarray, iterations: int, seed: int
) -> list[np.ndarray]:
    """Resample whole families, stratified by the label pattern inside a family."""
    patterns: dict[tuple, list[np.ndarray]] = {}
    for family in np.unique(families):
        rows = np.flatnonzero(families == family)
        patterns.setdefault(tuple(np.unique(labels[rows])), []).append(rows)
    rng = np.random.default_rng(seed)
    return [
        np.concatenate(
            [
                group[i]
                for group in patterns.values()
                for i in rng.integers(len(group), size=len(group))
            ]
        )
        for _ in range(iterations)
    ]


def weighted_auroc(
    labels: np.ndarray, scores: np.ndarray, weights: np.ndarray
) -> float:
    order = np.argsort(scores, kind="stable")
    ties = np.r_[True, np.diff(scores[order]) != 0].cumsum() - 1
    w = weights[order]
    positive = labels[order]
    pos = np.bincount(ties, weights=w * positive)
    neg = np.bincount(ties, weights=w * ~positive)
    return float(pos @ (np.cumsum(neg) - 0.5 * neg) / (pos.sum() * neg.sum()))


def point(target: np.ndarray, score: np.ndarray) -> dict[str, float | int]:
    labels = target >= 0
    wrong = labels != (score >= 0)
    strong = np.abs(target) >= STRONG
    return {
        "auroc": weighted_auroc(labels, score, np.ones(len(score))),
        "mae": float(np.abs(score - target).mean()),
        "wrong_signs": int(wrong.sum()),
        # MammaPrint index < 0 is high risk; a strong high-risk miss is called low risk.
        "strong_high_risk_missed": int((wrong & strong & (target < 0)).sum()),
        "strong_low_risk_flagged": int((wrong & strong & (target > 0)).sum()),
    }


def paired(
    target: np.ndarray,
    candidate: np.ndarray,
    baseline: np.ndarray,
    draws: list[np.ndarray],
) -> dict[str, Any]:
    labels = target >= 0
    n = len(target)
    d_auc, d_mae = np.empty(len(draws)), np.empty(len(draws))
    for i, draw in enumerate(draws):
        w = np.bincount(draw, minlength=n).astype(float)
        d_auc[i] = weighted_auroc(labels, candidate, w) - weighted_auroc(
            labels, baseline, w
        )
        d_mae[i] = (w @ np.abs(candidate - target) - w @ np.abs(baseline - target)) / (
            w.sum()
        )
    c, b = point(target, candidate), point(target, baseline)
    return {
        **{f"candidate_{k}": v for k, v in c.items()},
        **{f"baseline_{k}": v for k, v in b.items()},
        "delta_auroc": c["auroc"] - b["auroc"],
        "delta_auroc_ci_low": float(np.quantile(d_auc, 0.025)),
        "delta_auroc_ci_high": float(np.quantile(d_auc, 0.975)),
        "share_delta_auroc_le_0": float((d_auc <= 0).mean()),
        "delta_mae": c["mae"] - b["mae"],
        "delta_mae_ci_low": float(np.quantile(d_mae, 0.025)),
        "delta_mae_ci_high": float(np.quantile(d_mae, 0.975)),
        "candidate_only_strong_high_risk_missed": int(
            ((target <= -STRONG) & (candidate >= 0) & (baseline < 0)).sum()
        ),
        "baseline_only_strong_high_risk_missed": int(
            ((target <= -STRONG) & (baseline >= 0) & (candidate < 0)).sum()
        ),
    }


# ---------------------------------------------------------------- replay


def best_step_metrics(client, run_id: str) -> dict[str, float]:
    loss = client.get_metric_history(run_id, "valid/loss")
    best = min(loss, key=lambda m: (m.value, m.step)).step
    out = {"step": best}
    for key in ("valid/sign_auroc", "valid/mae", "valid/mse"):
        values = {m.step: m.value for m in client.get_metric_history(run_id, key)}
        out[key] = values[best]
    return out


def replay(output: Path) -> list[dict[str, Any]]:
    import hydra
    import torch
    from mlflow.artifacts import download_artifacts
    from mlflow.tracking import MlflowClient
    from omegaconf import OmegaConf

    torch.set_grad_enabled(False)
    client = MlflowClient()
    cache = Path(tempfile.mkdtemp(prefix="val-", dir=os.environ.get("TMPDIR")))
    local_val: dict[str, Path] = {}
    rows, parity = [], []
    for arm, (mask, run_ids) in RUNS.items():
        for seed, run_id in enumerate(run_ids):
            run = client.get_run(run_id)
            if run.info.experiment_id != EXPERIMENT_ID or run.info.status != "FINISHED":
                raise ValueError(f"{arm} seed {seed}: unexpected run state")
            work = Path(tempfile.mkdtemp(prefix=f"{arm}-{seed}-", dir=cache))
            config = OmegaConf.load(
                client.download_artifacts(
                    run_id, "configs/config-resolved.yaml", str(work)
                )
            )
            ckpt = client.download_artifacts(
                run_id, "checkpoints/best/checkpoint.ckpt", str(work)
            )
            level = next(iter(config.dataset.levels))
            uri = str(config.dataset.levels[level].uris.val)
            if uri not in local_val:
                local_val[uri] = Path(
                    download_artifacts(
                        artifact_uri=uri, dst_path=str(cache / f"val-{len(local_val)}")
                    )
                )
            node = OmegaConf.to_container(config.datamodule.val, resolve=True)
            node["levels"][level]["uris"]["val"] = str(local_val[uri])
            dataset = hydra.utils.instantiate(node)

            module = hydra.utils.instantiate(config.ml)
            state = torch.load(ckpt, map_location="cpu", weights_only=False)
            module.load_state_dict(state["state_dict"], strict=True)
            module.eval()

            ids, targets, scores = [], [], []
            for idx in range(len(dataset)):
                bag, label, metadata = dataset[idx]
                prediction, _ = module(bag)
                ids.append(metadata["slide_id"])
                targets.append(float(label))
                scores.append(float(prediction.reshape(-1)[0]))
            target, score = np.asarray(targets), np.asarray(scores)
            replayed = point(target, score)
            logged = best_step_metrics(client, run_id)
            check = {
                "arm": arm,
                "seed": seed,
                "run_id": run_id,
                "slides": len(ids),
                "best_step": logged["step"],
                "logged_auroc": logged["valid/sign_auroc"],
                "replay_auroc": replayed["auroc"],
                "logged_mae": logged["valid/mae"],
                "replay_mae": replayed["mae"],
                "replay_mse": float(((score - target) ** 2).mean()),
                "logged_mse": logged["valid/mse"],
            }
            parity.append(check)
            print(json.dumps(check), flush=True)
            if (
                abs(check["logged_auroc"] - check["replay_auroc"]) > PARITY_AUROC
                or abs(check["logged_mae"] - check["replay_mae"]) > PARITY_MAE
            ):
                (output / "parity.json").write_text(json.dumps(parity, indent=2))
                raise ValueError(f"{arm} seed {seed}: replay does not match the log")
            rows += [
                {
                    "arm": arm,
                    "mask": mask,
                    "seed": seed,
                    "run_id": run_id,
                    "slide_id": s,
                    "index": t,
                    "score": p,
                }
                for s, t, p in zip(ids, targets, scores, strict=True)
            ]
    (output / "parity.json").write_text(json.dumps(parity, indent=2))
    return rows


# ---------------------------------------------------------------- analysis


def load_ridge(path: Path) -> dict[str, dict[str, tuple[str, float, float]]]:
    ridge: dict[str, dict[str, tuple[str, float, float]]] = {"cm5": {}, "tissue": {}}
    with path.open(newline="") as handle:
        for row in csv.DictReader(handle):
            if (
                row["scope"] == "val"
                and row["encoder"] == "h_optimus_1"
                and row["method"] == "nested"
                and row["group"] in ridge
            ):
                ridge[row["group"]][row["slide_id"]] = (
                    row["record_num"],
                    float(row["index"]),
                    float(row["score"]),
                )
    for group, values in ridge.items():
        if len(values) != ROSTER_SIZE:
            raise ValueError(f"Ridge {group}: expected {ROSTER_SIZE} validation rows")
        target = np.array([v[1] for v in values.values()])
        score = np.array([v[2] for v in values.values()])
        if not math.isclose(
            point(target, score)["auroc"], RIDGE_EXPECTED_AUROC[group], abs_tol=1e-9
        ):
            raise ValueError(f"Ridge {group}: does not reproduce the E90 AUROC")
    return ridge


def analyse(rows: list[dict[str, Any]], ridge, output: Path) -> list[dict[str, Any]]:
    roster = sorted(ridge["cm5"])
    if set(roster) != set(ridge["tissue"]):
        raise ValueError("CM5 and tissue ridge rosters differ")
    record = {s: ridge["cm5"][s][0] for s in roster}
    target = np.array([ridge["cm5"][s][1] for s in roster])
    families = np.array([canonical_family(record[s]) for s in roster])
    draws = family_draws(target >= 0, families, DRAWS, SEED)

    scores: dict[str, np.ndarray] = {}
    for group in ("cm5", "tissue"):
        scores[f"ridge_{group}"] = np.array([ridge[group][s][2] for s in roster])
    coverage = {}
    for arm in RUNS:
        per_seed = []
        for seed in range(3):
            got = {
                r["slide_id"]: (r["index"], r["score"])
                for r in rows
                if r["arm"] == arm and r["seed"] == seed
            }
            missing = set(roster) - set(got)
            if missing:
                raise ValueError(
                    f"{arm} seed {seed}: {len(missing)} roster slides missing"
                )
            if not np.allclose([got[s][0] for s in roster], target, atol=1e-6):
                raise ValueError(
                    f"{arm} seed {seed}: targets differ from the ridge roster"
                )
            coverage[f"{arm}_seed{seed}"] = {
                "slides": len(got),
                "outside_roster": len(set(got) - set(roster)),
            }
            per_seed.append(np.array([got[s][1] for s in roster]))
            scores[f"{arm}_seed{seed}"] = per_seed[-1]
        scores[f"{arm}_ensemble"] = np.mean(per_seed, axis=0)

    plan = []
    for arm, (mask, _) in RUNS.items():
        for name in [f"{arm}_seed{s}" for s in range(3)] + [f"{arm}_ensemble"]:
            plan.append((name, f"ridge_{mask}"))
            if mask == "tissue":
                plan.append((name, "ridge_cm5"))
    plan += [
        ("cm5_attention_ensemble", "cm5_mean_ensemble"),
        ("tissue_attention_ensemble", "cm5_attention_ensemble"),
        ("ridge_tissue", "ridge_cm5"),
    ]
    results = []
    for candidate, baseline in plan:
        result = {
            "candidate": candidate,
            "baseline": baseline,
            "slides": len(roster),
            "families": len(np.unique(families)),
            **paired(target, scores[candidate], scores[baseline], draws),
        }
        results.append(result)
        print(
            f"{candidate:>28} vs {baseline:<24} "
            f"AUROC {result['candidate_auroc']:.4f} vs {result['baseline_auroc']:.4f} "
            f"d {result['delta_auroc']:+.4f} [{result['delta_auroc_ci_low']:+.4f}, "
            f"{result['delta_auroc_ci_high']:+.4f}]  MAE d {result['delta_mae']:+.4f}  "
            f"strong high-risk missed {result['candidate_strong_high_risk_missed']} vs "
            f"{result['baseline_strong_high_risk_missed']}",
            flush=True,
        )
    with (output / "paired.csv").open("w", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(results[0]))
        writer.writeheader()
        writer.writerows(results)
    (output / "coverage.json").write_text(json.dumps(coverage, indent=2))
    return results


def write_private(path: Path, rows: list[dict[str, Any]]) -> None:
    fd = os.open(path, os.O_WRONLY | os.O_CREAT | os.O_EXCL, 0o600)
    with os.fdopen(fd, "w", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--ridge-predictions", type=Path, default=RIDGE_PREDICTIONS)
    args = parser.parse_args()
    if args.output.exists():
        raise SystemExit("The output directory already exists; choose a new one")
    os.umask(0o077)
    args.output.mkdir(parents=True)
    ridge = load_ridge(args.ridge_predictions)
    rows = replay(args.output)
    write_private(args.output / "predictions.private.csv", rows)
    analyse(rows, ridge, args.output)
    print(json.dumps({"status": "complete", "output": str(args.output)}), flush=True)


if __name__ == "__main__":
    main()
