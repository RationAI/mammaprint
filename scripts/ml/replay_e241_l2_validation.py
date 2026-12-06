"""Replay the three frozen E235 seed-0 fits on a strictly staged validation bundle."""

import argparse
import csv
import hashlib
import json
import math
import re
import tempfile
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import pandas as pd
import torch
import yaml

from ml.data.datasets.regional_scale import RegionalScaleDataset
from ml.data.datasets.single_scale import SingleScaleDataset
from ml.metrics.regression import IndexSignAUROC
from ml.models.aggregators.attention import AttentionMIL
from ml.models.encoders.identity import IdentityEncoder
from ml.models.heads.linear import LinearHead
from ml.models.module import MammaprintModule
from scripts.ml.fit_magnification_mask_screen import auc_draws, stratified_record_draws


COHORT = "archived_val_304"
EXPECTED_ROWS = 304
EMBEDDING_WIDTH = 2560
ATTENTION_WIDTH = 512
SOURCE_URI = (
    "mlflow-artifacts:/3/d47d498ad0524ad2b14a140779a66e4f"
    "/artifacts/l2_cancer_mask_5_embed_val"
)
ARCHIVE_INVENTORY_SHA256 = (
    "b0053149942a378bf6a6c1ad57f74722cb8643d82b3ee4d72b788393ff168500"
)
STAGED_RECIPE_URI = "/training-scratch/shared-embeddings/val"
SOURCE_COMMIT = "e7b1827ce5c8b2e52173baacdd161ba0c72ad6ba"
SOURCE_OVERLAY_SHA256 = (
    "a15c1b596f76f73be4d8c27956b0774eda9cfd973a45b2dda834a708381f087c"
)
SHA256 = re.compile(r"[a-f0-9]{64}")
SLIDE_ID = re.compile(r"[A-Za-z0-9_-][A-Za-z0-9_.-]*")
BOOTSTRAP_DRAWS = 2000
BOOTSTRAP_SEED = 241
PARITY_ATOL = 2e-6


@dataclass(frozen=True)
class Arm:
    fit: str
    run_id: str
    step: int
    region_mode: str | None
    logged_auroc: float
    logged_mae: float
    logged_mse: float


ARMS = {
    "baseline": Arm(
        "l2-baseline-s0",
        "09ebab6fb92549d38f56901b7f624800",
        37127,
        None,
        0.8371628522872925,
        0.1875184178352356,
        0.05403236299753189,
    ),
    "bare_real": Arm(
        "l2-bare-neighbors-s0",
        "3666208dda3f447681032d5186ce1115",
        62831,
        "neighbors",
        0.8350345492362976,
        0.18878160417079926,
        0.05409291386604309,
    ),
    "bare_shuffled": Arm(
        "l2-bare-shuffled-s0",
        "79ff17d5a40e4d559e1184b18889a1d9",
        79967,
        "shuffled",
        0.8366416096687317,
        0.1859389692544937,
        0.053413040935993195,
    ),
}


def require(condition, message):
    if not condition:
        raise ValueError(message)


def keys(value, expected, label):
    require(isinstance(value, dict) and set(value) == set(expected), f"Invalid {label}")


def local_path(root, value, *, directory=False):
    require(isinstance(value, str) and value, "Expected a bundle-relative path")
    relative = Path(value)
    require(
        not relative.is_absolute() and ".." not in relative.parts,
        "Path leaves the local bundle",
    )
    path = root / relative
    require(path.resolve() == path, "Symlinks are outside the replay contract")
    require(
        path.is_dir() if directory else path.is_file(), "Missing local bundle input"
    )
    return path


def verify_digest(handle, expected):
    require(
        isinstance(expected, str) and SHA256.fullmatch(expected), "Invalid SHA-256 pin"
    )
    require(
        hashlib.file_digest(handle, "sha256").hexdigest() == expected,
        "Input digest mismatch",
    )
    handle.seek(0)


def pinned_file(root, spec):
    keys(spec, ("path", "sha256"), "file pin")
    path = local_path(root, spec["path"])
    with path.open("rb") as handle:
        verify_digest(handle, spec["sha256"])
    return path


def unique_ids(value, label):
    require(
        isinstance(value, list)
        and all(isinstance(s, str) and SLIDE_ID.fullmatch(s) for s in value),
        f"Invalid {label} slide IDs",
    )
    require(len(value) == len(set(value)), f"Duplicated {label} slide IDs")
    return set(value)


def load_roster(path):
    # These are reviewed, normalized accession families from a separate val-only join.
    expected = ["slide_id", "normalized_family", "target", "split", "bag_sha256"]
    with path.open(newline="") as handle:
        reader = csv.DictReader(handle)
        require(
            reader.fieldnames == expected, "Unexpected fields in the archived roster"
        )
        rows = list(reader)
    require(
        len(rows) == EXPECTED_ROWS,
        "Expected exactly the locked archived validation roster",
    )
    ids = unique_ids([r["slide_id"] for r in rows], "roster")
    require(
        all(
            set(r) == set(expected) and all(v is not None for v in r.values())
            for r in rows
        ),
        "Malformed roster row",
    )
    require(
        all(r["split"] == "val" for r in rows), "Roster contains a non-validation row"
    )
    require(
        all(SLIDE_ID.fullmatch(r["normalized_family"]) for r in rows),
        "Invalid normalized family",
    )
    require(all(SHA256.fullmatch(r["bag_sha256"]) for r in rows), "Unpinned bag")
    for row in rows:
        row["target"] = float(row["target"])
    targets = np.asarray([r["target"] for r in rows], dtype=np.float32)
    require(
        np.isfinite(targets).all() and (targets >= 0).any() and (targets < 0).any(),
        "Roster needs finite float32 targets on both sides of zero",
    )
    return sorted(rows, key=lambda row: row["slide_id"]), ids


def check_membership(path, staged_ids):
    evidence = json.loads(path.read_bytes())
    keys(
        evidence,
        (
            "source_uri",
            "listed_slide_ids",
            "historical_eligible_slide_ids",
            "archive_listing_sha256",
            "historical_filter_receipt_sha256",
        ),
        "membership receipt",
    )
    require(evidence["source_uri"] == SOURCE_URI, "Wrong archived source")
    require(
        evidence["archive_listing_sha256"] == ARCHIVE_INVENTORY_SHA256,
        "Published archive inventory digest differs from the verified listing",
    )
    historical_receipt = evidence["historical_filter_receipt_sha256"]
    require(
        isinstance(historical_receipt, str) and SHA256.fullmatch(historical_receipt),
        "Missing historical filter provenance",
    )
    listed = unique_ids(evidence["listed_slide_ids"], "listed")
    historical = unique_ids(evidence["historical_eligible_slide_ids"], "historical")
    require(
        len(listed) == EXPECTED_ROWS + 1 and staged_ids < listed,
        "Published val inventory must reconcile the one extra Parquet",
    )
    require(
        historical and historical <= listed,
        "Historical membership contains unrelated IDs",
    )
    return historical == staged_ids, len(historical)


def check_bag_stage(directory, ids):
    names = {path.name for path in directory.iterdir()}
    require(
        names == {f"{slide}.parquet" for slide in ids},
        "Bag stage differs from the exact roster; the extra archive member must stay outside",
    )
    return {slide: local_path(directory, f"{slide}.parquet") for slide in ids}


def read_recipe(path, arm):
    # Only inspect YAML. Instantiate the known constructors below, not recipe targets.
    config = yaml.safe_load(path.read_text())
    require(
        config.get("mode") == "fit"
        and config.get("test_after_fit") is False
        and config["seed"] == 0
        and config["label_mode"] == "index",
        "Wrong original fit mode or seed",
    )
    tags = config["logger"]["tags"]
    require(
        tags["training_run_id"] == arm.fit
        and tags["embedding_source_val"] == SOURCE_URI,
        "Recipe and run provenance differ",
    )
    require(
        tags["training_source_commit"] == SOURCE_COMMIT
        and tags["training_overlay_sha256"] == SOURCE_OVERLAY_SHA256,
        "Wrong training source provenance",
    )
    require(
        config["logger"]["run_name"].endswith("-" + arm.fit), "Wrong MLflow run name"
    )
    val = config["datamodule"]["val"]  # Do not resolve the recipe's train/test fields.
    require(
        val.get("split") == "val" and val.get("label_mode") == "index",
        "Recipe is not index validation",
    )
    require(set(val["levels"]) == {"2"}, "Wrong validation level")
    level = val["levels"]["2"]
    require(
        all(
            level[k] == v
            for k, v in {
                "level": 2,
                "stride": 112,
                "mpp": 0.97,
                "tile_extent": 224,
                "name": "l2_cancer_mask_5_embed",
            }.items()
        ),
        "Wrong validation tiling",
    )
    require(
        level["uris"]["val"] in (STAGED_RECIPE_URI, SOURCE_URI),
        "Wrong historical val source",
    )
    width = EMBEDDING_WIDTH
    if arm.region_mode is None:
        require(
            val["_target_"] == "ml.data.SingleScaleDataset",
            "Unexpected single-tile dataset",
        )
        require(
            set(val) == {"_target_", "split", "levels", "data_mapping", "label_mode"},
            "Unexpected single-tile validation options",
        )
    else:
        require(
            val["_target_"] == "ml.data.datasets.regional_scale.RegionalScaleDataset"
            and val.get("region_mode") == arm.region_mode
            and val.get("shuffle_seed") == 0
            and val.get("include_presence_flags") is False,
            "Unexpected bare 2x2 packing or shuffle settings",
        )
        require(
            set(val)
            == {
                "_target_",
                "split",
                "levels",
                "data_mapping",
                "label_mode",
                "region_mode",
                "shuffle_seed",
                "include_presence_flags",
            },
            "Unexpected regional validation options",
        )
        width *= 4
    model = config["ml"]
    require(
        model["_target_"] == "ml.models.MammaprintModule"
        and config["feature_dim"] == width,
        "Wrong MIL module or width",
    )
    require(
        model["encoder"]
        == {"_target_": "ml.models.encoders.IdentityEncoder", "out_dim": width},
        "Unexpected encoder",
    )
    require(
        model["aggregator"]
        == {
            "_target_": "ml.models.aggregators.AttentionMIL",
            "feature_dim": width,
            "attention_dim": ATTENTION_WIDTH,
        },
        "Unexpected gated-attention recipe",
    )
    require(
        model["head"]
        == {
            "_target_": "ml.models.heads.LinearHead",
            "in_dim": width,
            "out_dim": 1,
            "dropout": 0.5,
        },
        "Unexpected regression head",
    )
    require(
        model["output_activation"] == {"_target_": "torch.nn.Identity"}
        and model["loss"] == {"_target_": "torch.nn.MSELoss"},
        "Unexpected output or loss",
    )
    return width


def frozen_model(checkpoint_path, width, arm):
    ckpt = torch.load(checkpoint_path, map_location="cpu", weights_only=True)
    require(
        ckpt["global_step"] - 1 == arm.step,
        "Checkpoint step differs from the logged best step",
    )
    losses = {
        float(item["best_model_score"])
        for item in ckpt.get("callbacks", {}).values()
        if item.get("monitor") == "valid/loss"
        and item.get("best_model_score") is not None
    }
    require(
        len(losses) == 1
        and math.isclose(
            next(iter(losses)), arm.logged_mse, rel_tol=1e-6, abs_tol=1e-8
        ),
        "Checkpoint best loss differs from the logged best validation loss",
    )
    model = MammaprintModule(
        IdentityEncoder(out_dim=width),
        AttentionMIL(feature_dim=width, attention_dim=ATTENTION_WIDTH),
        LinearHead(in_dim=width, out_dim=1, dropout=0.5),
        torch.nn.Identity(),
        torch.nn.MSELoss(),
    )
    model.load_state_dict(ckpt["state_dict"], strict=True)
    require(
        all(torch.isfinite(p).all() for p in model.parameters()), "Nonfinite checkpoint"
    )
    return model.eval().requires_grad_(False)


def val_datasets(directory, mapping, ids):
    levels = {"2": {"level": 2, "stride": 112, "uris": {"val": str(directory)}}}
    common = {
        "split": "val",
        "levels": levels,
        "data_mapping": mapping,
        "label_mode": "index",
        "validate_index_split": True,
    }
    datasets = {}
    for name, arm in ARMS.items():
        if arm.region_mode is None:
            dataset = SingleScaleDataset(**common)
        else:
            dataset = RegionalScaleDataset(
                **common,
                region_mode=arm.region_mode,
                shuffle_seed=0,
                include_presence_flags=False,
            )
        require(
            set(dataset.slides["name"]) == ids and len(dataset) == len(ids),
            "Eligible validation loader disagrees with the frozen roster",
        )
        datasets[name] = dataset
    return datasets


@torch.inference_mode()
def predict_rows(rows, paths, datasets, models):
    scores = {name: [] for name in ARMS}
    for row in rows:
        slide = row["slide_id"]
        with paths[slide].open("rb") as handle:
            verify_digest(handle, row["bag_sha256"])
            frame = pd.read_parquet(handle, columns=["embedding", "x", "y"])
        require(not frame.empty, "An archived validation bag is empty")
        # Use the original bag construction with the frozen slide ID, reading each bag once.
        for name in ARMS:
            bag = datasets[name]._make_bag(frame, slide)
            require(
                bag.shape[1] == models[name].aggregator.out_dim
                and torch.isfinite(bag).all(),
                "Invalid tile features",
            )
            value, _ = models[name](bag)
            require(
                value.shape == (1,) and torch.isfinite(value).all(),
                "Expected one finite raw score",
            )
            scores[name].append(float(value.item()))
    return scores


def summarize(rows, scores, historical_matches):
    target = torch.tensor([r["target"] for r in rows], dtype=torch.float32)
    signs = target.numpy() >= 0
    families = np.asarray([r["normalized_family"] for r in rows])
    draws = stratified_record_draws(signs, families, BOOTSTRAP_DRAWS, BOOTSTRAP_SEED)
    weights = np.array([np.bincount(draw, minlength=len(rows)) for draw in draws])
    output = {"arms": {}, "contrasts": {}, "family_count": len(set(families))}
    boot = {}
    for name, arm in ARMS.items():
        pred = torch.tensor(scores[name], dtype=torch.float32)
        require(
            pred.shape == target.shape and torch.isfinite(pred).all(), "Unpaired scores"
        )
        metrics = {
            "auroc": float(IndexSignAUROC()(pred, target)),
            "mae": float((pred - target).abs().mean()),
            "mse": float(torch.nn.functional.mse_loss(pred, target)),
        }
        historical = dict(
            zip(
                metrics, (arm.logged_auroc, arm.logged_mae, arm.logged_mse), strict=True
            )
        )
        if historical_matches:
            require(
                all(abs(metrics[k] - historical[k]) <= PARITY_ATOL for k in metrics),
                f"{name} fails original validation metric parity",
            )
        output["arms"][name] = {
            "metrics_on_locked_roster": metrics,
            "historical_logged_metrics": historical,
            "historical_metric_parity_status": "passed"
            if historical_matches
            else "different_row_set",
        }
        boot[name] = {
            "auroc": auc_draws(signs, pred.numpy(), draws),
            "mae": weights
            @ np.abs(pred.numpy().astype("float64") - target.numpy())
            / weights.sum(axis=1),
        }
    for control in ("baseline", "bare_shuffled"):
        comparison = {}
        for metric in ("auroc", "mae"):
            candidate = output["arms"]["bare_real"]["metrics_on_locked_roster"][metric]
            reference = output["arms"][control]["metrics_on_locked_roster"][metric]
            comparison[metric] = {
                "difference": candidate - reference,
                "percentile_95": np.quantile(
                    boot["bare_real"][metric] - boot[control][metric], [0.025, 0.975]
                ).tolist(),
            }
        output["contrasts"][f"bare_real_minus_{control}"] = comparison
    return output


def replay(bundle_path, bundle_sha256, output, *, dry_run=False):
    bundle_path = bundle_path.resolve(strict=True)
    root = bundle_path.parent
    with bundle_path.open("rb") as handle:
        verify_digest(handle, bundle_sha256)
        bundle = json.load(handle)
    keys(
        bundle,
        ("schema_version", "cohort", "val_bags", "roster", "membership", "arms"),
        "bundle",
    )
    require(
        bundle["schema_version"] == 1 and bundle["cohort"] == COHORT,
        "Bundle is outside E241 scope",
    )
    rows, ids = load_roster(pinned_file(root, bundle["roster"]))
    historical_matches, historical_count = check_membership(
        pinned_file(root, bundle["membership"]), ids
    )
    staged_val = local_path(root, bundle["val_bags"], directory=True)
    paths = check_bag_stage(staged_val, ids)
    keys(bundle["arms"], ARMS, "fit roster")
    models = {}
    arm_pins = {}
    for name, arm in ARMS.items():
        item = bundle["arms"][name]
        keys(item, ("run_id", "recipe", "checkpoint"), "arm")
        require(item["run_id"] == arm.run_id, "Run ID differs from the E235 plan")
        width = read_recipe(pinned_file(root, item["recipe"]), arm)
        models[name] = frozen_model(pinned_file(root, item["checkpoint"]), width, arm)
        arm_pins[name] = {
            "run_id": arm.run_id,
            "logged_step": arm.step,
            "recipe_sha256": item["recipe"]["sha256"],
            "checkpoint_sha256": item["checkpoint"]["sha256"],
        }
    widths = {model.aggregator.out_dim for model in models.values()}
    require(
        widths == {EMBEDDING_WIDTH, EMBEDDING_WIDTH * 4}, "Unexpected checkpoint widths"
    )
    with tempfile.TemporaryDirectory(prefix="e241-val-mapping-") as tmp:
        mapping = Path(tmp) / "val-only.csv"
        with mapping.open("x", newline="") as handle:
            writer = csv.writer(handle)
            writer.writerow(("path", "mammaprint_index", "split"))
            writer.writerows(
                (f"{row['slide_id']}.svs", row["target"], "val") for row in rows
            )
        datasets = val_datasets(staged_val, mapping, ids)
        for dataset in datasets.values():
            observed = dict(
                zip(
                    dataset.slides["name"],
                    dataset.regression_targets().tolist(),
                    strict=True,
                )
            )
            require(
                all(observed[r["slide_id"]] == np.float32(r["target"]) for r in rows),
                "Loader target differs from the frozen mapping",
            )
        scores = None if dry_run else predict_rows(rows, paths, datasets, models)
    result = {
        "cohort": COHORT,
        "local_bundle_sha256": bundle_sha256,
        "locked_validation_rows": len(rows),
        "historical_eligible_rows": historical_count,
        "historical_matches_locked_roster": historical_matches,
        "checkpoint_pins": arm_pins,
        "dry_run_metadata_and_checkpoint_checks_only": dry_run,
        "dataset_split_opened": "val",
        "scored_slide_forwards": 0 if dry_run else len(rows) * len(ARMS),
    }
    if scores is not None:
        result.update(summarize(rows, scores, historical_matches))
        result.update(
            bootstrap_family_draws=BOOTSTRAP_DRAWS, bootstrap_seed=BOOTSTRAP_SEED
        )
    output.mkdir(mode=0o700, parents=False, exist_ok=False)
    if scores is not None:
        predictions_path = output / "validation-predictions.private.csv"
        with predictions_path.open("x", newline="") as handle:
            writer = csv.writer(handle)
            writer.writerow(("slide_id", "normalized_family", "target_float32", *ARMS))
            for idx, row in enumerate(rows):
                writer.writerow(
                    (
                        row["slide_id"],
                        row["normalized_family"],
                        float(np.float32(row["target"])),
                        *(scores[name][idx] for name in ARMS),
                    )
                )
        predictions_path.chmod(0o600)
    with (output / "receipt.json").open("x") as handle:
        json.dump(result, handle, indent=2, allow_nan=False, sort_keys=True)
        handle.write("\n")
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--bundle", type=Path, required=True)
    parser.add_argument("--bundle-sha256", required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument(
        "--dry-run",
        action="store_true",
        help="Verify pins and exact val setup without scoring any bag",
    )
    parser.add_argument("--threads", type=int, default=4)
    args = parser.parse_args()
    require(args.threads > 0, "Threads must be positive")
    torch.set_num_threads(args.threads)
    replay(args.bundle, args.bundle_sha256, args.output, dry_run=args.dry_run)


if __name__ == "__main__":
    main()
