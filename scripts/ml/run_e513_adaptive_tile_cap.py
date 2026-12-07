"""Compare fit-calibrated H1 L1 tile escalation on original training OOF only."""

import argparse
import hashlib
import json
import os
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np

from scripts.ml import run_h1_l1_cap_ridge as cap
from scripts.ml.export_h1_mil_validation import STRONG, point


CAP_RECEIPT = (
    "outputs/experiment-overview/evidence/h1-l1-cm5-tile-cap-result-20261207.json"
)
CAP_RECEIPT_SHA256 = "2d07d1d6f603f8c6ae934ae90438d0c853c542badc755e2253bc65982543ae15"
BUDGET_DENOMINATOR = 5
HASH_SALT = "mammaprint:E513:20261207"
CONTRASTS = (
    ("threshold", "cap_1000"),
    ("threshold", "threshold_hash"),
    ("threshold", "cap_3000"),
    ("offline_rank", "cap_1000"),
    ("offline_rank", "offline_rank_hash"),
    ("offline_rank", "threshold"),
)


def load_cap_reference() -> dict:
    receipt = Path(__file__).resolve().parents[2] / CAP_RECEIPT
    raw = receipt.read_bytes()
    if hashlib.sha256(raw).hexdigest() != CAP_RECEIPT_SHA256:
        raise ValueError("The published cap receipt checksum changed")
    return json.loads(raw)["aggregate"]


def load_training(config, scratch, expected):
    for key, receipt_key in (
        ("reference_roster", "roster_sha256"),
        ("data_mapping", "mapping_sha256"),
    ):
        if config[key]["sha256"] != expected[receipt_key]:
            raise ValueError(f"{key} does not match the published cap input lock")
    if expected["archive_inventory_sha256"] != cap.TRAIN_INVENTORY_SHA256:
        raise ValueError("The train inventory does not match the published cap lock")
    roster = cap.load_reference_roster(config)
    slides = sorted(slide for slide, row in roster.items() if row["split"] == "train")
    folds = np.array([roster[slide]["fold"] for slide in slides])
    families = np.array(
        [cap.canonical_family(roster[slide]["record_num"]) for slide in slides]
    )
    if (
        len(slides) != cap.TRAIN_SLIDES
        or len(set(families)) != cap.TRAIN_FAMILIES
        or set(folds) != set(range(1, 6))
    ):
        raise ValueError("The original training folds changed")
    mapping = Path(config["data_mapping"]["path"])
    if cap.file_digest(mapping) != expected["mapping_sha256"]:
        raise ValueError("The pinned mapping changed")
    target = cap.training_targets(mapping, roster, slides)
    archive = cap.Archive.open(cap.TRAIN_ARCHIVE)
    cap.verify_archive(archive, slides)
    capped, full = (
        np.empty((len(slides), cap.WIDTH), dtype=np.float32) for _ in range(2)
    )
    counts = np.empty(len(slides), dtype=np.int64)
    for row, slide in enumerate(slides):
        entry = archive.files[slide]
        try:
            with cap._staged_file(
                archive.uri, archive.directory, entry["name"], entry["bytes"], scratch
            ) as staged:
                capped[row], full[row], counts[row] = cap.bag_means(staged, slide)
        except (OSError, ValueError, TypeError, RuntimeError) as error:
            raise RuntimeError(
                f"Training bag {row + 1} could not be pooled ({type(error).__name__})"
            ) from None
    if counts.sum() != cap.TRAIN_TILES:
        raise ValueError("The pinned H1 training tile count changed")
    return slides, folds, families, target, capped, full, counts


def verify_cap_parity(expected, observed):
    for key, reference in expected.items():
        value = observed[key]
        matches = (
            np.isfinite(value) and abs(value - reference) <= 1e-10
            if isinstance(reference, float)
            else type(value) is type(reference) and value == reference
        )
        if not matches:
            raise ValueError(f"Published tile-cap parity failed for {key}")
    auc, mae, wrong = cap.E90_BASELINES[0]
    if (
        abs(observed["baseline_auroc"] - auc) > 1e-10
        or abs(observed["baseline_mae"] - mae) > 1e-10
        or observed["baseline_wrong_signs"] != wrong
    ):
        raise ValueError("The 3,000-tile arm failed E90 parity")


def fit_threshold(scores, extra):
    """Use a strict cutoff so an entire tied fit-side margin is included or excluded."""
    eligible = extra > 0
    margins, groups = np.unique(np.abs(scores[eligible]), return_inverse=True)
    if not margins.size:
        return 0.0
    cost = np.zeros(margins.size, dtype=np.int64)
    np.add.at(cost, groups, extra[eligible])
    budget = int(extra.sum()) // BUDGET_DENOMINATOR
    first_excluded = np.searchsorted(cost.cumsum(), budget, side="right")
    return float(margins[first_excluded])


def rank_at_budget(margins, extra, slides):
    """Take the lowest-margin held prefix within the offline tile budget."""
    eligible = np.flatnonzero(extra > 0)
    order = eligible[np.lexsort((slides[eligible], margins[eligible]))]
    budget = int(extra.sum()) // BUDGET_DENOMINATOR
    stop = np.searchsorted(extra[order].cumsum(), budget, side="right")
    selected = np.zeros(len(extra), dtype=bool)
    selected[order[:stop]] = True
    return selected


def matched_hash(extra, selected, slides):
    """Match each fold's exact additional tile count and number of escalations."""
    order = sorted(
        np.flatnonzero(extra > 0),
        key=lambda i: (
            hashlib.sha256(f"{HASH_SALT}:{slides[i]}".encode()).digest(),
            slides[i],
        ),
    )
    remaining = dict(zip(*np.unique(extra[selected], return_counts=True), strict=True))
    control = np.zeros(len(extra), dtype=bool)
    for i in order:
        if remaining.get(extra[i], 0) > 0:
            control[i] = True
            remaining[extra[i]] -= 1
    return control


def cost(counts, selected):
    extra = np.maximum(counts - cap.CAP, 0)
    first_pass = int(np.minimum(counts, cap.CAP).sum())
    additional = int(extra[selected].sum())
    available = int(extra.sum())
    return {
        "slides_escalated": int(selected.sum()),
        "additional_tiles": additional,
        "total_tiles": first_pass + additional,
        "share_of_available_additional_tiles": additional / available
        if available
        else 0.0,
    }


def directional(target, candidate, baseline):
    high = target <= -STRONG
    low = target >= STRONG
    return {
        "candidate_only_strong_high_risk_missed": int(
            (high & (candidate >= 0) & (baseline < 0)).sum()
        ),
        "baseline_only_strong_high_risk_missed": int(
            (high & (baseline >= 0) & (candidate < 0)).sum()
        ),
        "candidate_only_strong_low_risk_flagged": int(
            (low & (candidate < 0) & (baseline >= 0)).sum()
        ),
        "baseline_only_strong_low_risk_flagged": int(
            (low & (baseline < 0) & (candidate >= 0)).sum()
        ),
    }


def fold_contrast(target, candidate, baseline):
    c, b = point(target, candidate), point(target, baseline)
    return {
        **{f"candidate_{key}": value for key, value in c.items()},
        **{f"baseline_{key}": value for key, value in b.items()},
        "delta_auroc": c["auroc"] - b["auroc"],
        "delta_mae": c["mae"] - b["mae"],
        **directional(target, candidate, baseline),
    }


def evaluate(config, scratch, expected):
    slides, folds, families, target, capped, full, counts = load_training(
        config, scratch, expected
    )
    extra = np.maximum(counts - cap.CAP, 0)
    p1000 = cap.grouped_scores(capped, target, folds, families)
    p3000 = cap.grouped_scores(full, target, folds, families)
    draws = cap.family_draws(target >= 0, families, 2000, 20261207)
    parity = {
        "scope": "original_training_oof",
        "training_slides": len(slides),
        "normalized_families": len(set(families)),
        "candidate_cap": cap.CAP,
        "baseline_cap": cap.MAX_TILES,
        "candidate_tiles": int(np.minimum(counts, cap.CAP).sum()),
        "baseline_tiles": int(counts.sum()),
        "affected_bags": int((extra > 0).sum()),
        "normalized_ridge_alpha": float(cap.ALPHA[0]),
        "sampling_seed": cap.SAMPLE_SEED,
        "paired_bootstrap_draws": len(draws),
        "archive_inventory_sha256": cap.TRAIN_INVENTORY_SHA256,
        "roster_sha256": config["reference_roster"]["sha256"],
        "mapping_sha256": config["data_mapping"]["sha256"],
        "test_access": False,
        **cap.paired(target, p1000, p3000, draws),
    }
    verify_cap_parity(expected, parity)

    # Each outer threshold uses predictions produced wholly inside its fit side.
    features = capped.astype(np.float64)
    gram = features @ features.T
    fold_reports = {}
    arms = ("threshold", "threshold_hash", "offline_rank", "offline_rank_hash")
    selected = {name: np.zeros(len(slides), dtype=bool) for name in arms}
    slide_keys = np.array(slides)
    for fold, fit, held in cap.cross_validation(
        np.arange(len(slides)), folds, families, target
    ):
        inner_scores = np.full(len(slides), np.nan)
        for _, inner_fit, inner_held in cap.cross_validation(
            fit, folds, families, target
        ):
            inner_scores[inner_held] = cap.dual_predictions(
                gram, target, inner_fit, inner_held, cap.ALPHA
            )[0][:, 0]
        if not np.isfinite(inner_scores[fit]).all():
            raise ValueError("A fit-side OOF calibration omitted rows")
        threshold = fit_threshold(inner_scores[fit], extra[fit])
        fit_selected = (extra[fit] > 0) & (np.abs(inner_scores[fit]) < threshold)
        margins = np.abs(p1000[held])
        held_extra = extra[held]
        threshold_selected = (held_extra > 0) & (margins < threshold)
        rank_selected = rank_at_budget(margins, held_extra, slide_keys[held])
        routes = {
            "threshold": threshold_selected,
            "threshold_hash": matched_hash(
                held_extra, threshold_selected, slide_keys[held]
            ),
            "offline_rank": rank_selected,
            "offline_rank_hash": matched_hash(
                held_extra, rank_selected, slide_keys[held]
            ),
        }
        for name, mask in routes.items():
            selected[name][held] = mask
        fold_reports[fold] = {
            "threshold": threshold,
            "fit_slides": len(fit),
            "held_slides": len(held),
            "fit_budget_tiles": int(extra[fit].sum()) // BUDGET_DENOMINATOR,
            "fit_escalation_cost": cost(counts[fit], fit_selected),
            "held_budget_tiles": int(held_extra.sum()) // BUDGET_DENOMINATOR,
            "held_routes": {
                name: cost(counts[held], mask) for name, mask in routes.items()
            },
            "held_route_overlap": {
                "threshold_and_offline_rank": int(
                    (threshold_selected & rank_selected).sum()
                ),
                "threshold_and_hash": int(
                    (threshold_selected & routes["threshold_hash"]).sum()
                ),
                "offline_rank_and_hash": int(
                    (rank_selected & routes["offline_rank_hash"]).sum()
                ),
            },
        }

    selected["cap_1000"] = np.zeros(len(slides), dtype=bool)
    selected["cap_3000"] = extra > 0
    scores = {name: np.where(mask, p3000, p1000) for name, mask in selected.items()}
    # Even bags with <=1,000 tiles can have different scores under the two heads.
    scores["cap_3000"] = p3000
    contrasts = {}
    for candidate, baseline in CONTRASTS:
        cand, base = scores[candidate], scores[baseline]
        name = f"{candidate}_vs_{baseline}"
        contrasts[name] = cap.paired(target, cand, base, draws) | directional(
            target, cand, base
        )
        for fold, report in fold_reports.items():
            held = folds == fold
            report.setdefault("contrasts", {})[name] = fold_contrast(
                target[held], cand[held], base[held]
            )
    return {
        "experiment": "E513",
        "scope": "original_training_oof",
        "published_cap_receipt_sha256": CAP_RECEIPT_SHA256,
        "published_cap_parity": parity,
        "fit_budget_share_of_available_additional_tiles": 1 / BUDGET_DENOMINATOR,
        "matched_hash_salt": HASH_SALT,
        "offline_train_archive_listed_bytes": cap.TRAIN_LISTED_BYTES,
        "arms": {
            name: point(target, scores[name]) | cost(counts, mask)
            for name, mask in selected.items()
        },
        "folds": fold_reports,
        "contrasts": contrasts,
    }


def run(config: dict, output: Path, scratch: Path) -> dict:
    if output.exists() or not output.parent.is_dir() or not scratch.is_dir():
        raise ValueError(
            "Use a new output directory and existing output parent and scratch"
        )
    result = evaluate(config, scratch, load_cap_reference())
    with TemporaryDirectory(prefix=".e513-", dir=output.parent) as temp:
        bundle = Path(temp) / "bundle"
        bundle.mkdir(mode=0o700)
        cap.write_json(bundle / "metrics.json", result)
        bundle.rename(output)
    return result


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--scratch", type=Path, required=True)
    args = parser.parse_args()
    os.umask(0o077)
    result = run(json.loads(args.config.read_bytes()), args.output, args.scratch)
    print(json.dumps(result, allow_nan=False))


if __name__ == "__main__":
    main()
