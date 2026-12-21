"""Score the sealed E508 cache against the frozen E503 OOF reference."""

import argparse
import json
import os
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np
from threadpoolctl import threadpool_limits

from preprocessing.slide_statistics import file_digest
from scripts.ml.e147_cluster_feature_contract import compile_partitions, sealed
from scripts.ml.fit_e147_cluster_conditional_ridge import (
    CLUSTERS,
    compare,
    get_cluster_gram,
    nested_fit,
    read_training_target_slice,
    ridge_predictions,
    write_json,
)
from scripts.ml.pool_e150_cluster_feature_cache import (
    ensure_private_directory,
    publish_lock,
)
from scripts.ml.pool_e508_h1_cluster_features import (
    TRAIN,
    load_training,
    partition_contents,
)


FIXED = "e503_mean_only_normalized_alpha1"
ALPHAS = (0.01, 0.1, 1.0, 10.0, 100.0)
TRAIN_TILES = 4_156_719
TARGET_SHA256 = "23dbb66c51af9acc84bb934fb3474958cf3b6bfe251fedaaf7b0b24dad2a7d88"
POOL_SHA256 = "d7590898e865635d6031d0f670cb04cc354d9373b8e46edc51bff7159b80cfb2"
POOL_MANIFEST_SHA256 = "69eb995e91a028ed125b11e2e3b73c094da67d1fa73b0b41b2ca0d2ebeffbc0d"
ROSTER_SHA256 = "04c81a814fb184efc20cfd995f8b88739e7d4bd14c09e9fb0f17e7bc14258a54"


def prepare_reference(source, expected_sha, output):
    ensure_private_directory(source)
    ensure_private_directory(output.parent)
    manifest = json.loads(sealed(source / "manifest.json", expected_sha).read_bytes())
    identity = {
        "experiment": "E503",
        "normalized_ridge_alpha": 1.0,
        "deployment_fit_slides": TRAIN,
        "training_tiles": TRAIN_TILES,
        "test_rows_opened": 0,
        "pool_source_sha256": POOL_SHA256,
        "pool_receipt_sha256": POOL_MANIFEST_SHA256,
        "roster_sha256": ROSTER_SHA256,
    }
    if any(manifest.get(key) != value for key, value in identity.items()):
        raise ValueError("The reference is outside the frozen E503 scope")
    predictions = source / "predictions.private.npz"
    with np.load(
        sealed(predictions, manifest["artifacts"][predictions.name]), allow_pickle=False
    ) as data:
        train = data["splits"] == "train"
        witness = {key: data[key][train] for key in ("ids", "folds", "scores")}
    if train.sum() != TRAIN or not np.isfinite(witness["scores"]).all():
        raise ValueError("The frozen training OOF witness is incomplete")
    with TemporaryDirectory(prefix=".e503-oof-", dir=output.parent) as temp:
        draft = Path(temp) / "oof.npz"
        np.savez(draft, **witness, e503_manifest_sha256=expected_sha)
        os.link(draft, output)


def fit_energy(gram, fit):
    train = gram[np.ix_(fit, fit)]
    energy = float(train.diagonal().mean() - train.mean(axis=0).mean())
    if not np.isfinite(energy) or energy <= 0:
        raise ValueError("A fit-side feature block has no usable centered energy")
    return energy


def normalized_predictions(base, cluster, fit, held, target, alphas):
    base = base / fit_energy(base, fit)
    if cluster is not None:
        base = 0.5 * (base + cluster / fit_energy(cluster, fit))
    return ridge_predictions(base, None, fit, held, target, alphas)


def run(config, output):
    ensure_private_directory(output.parent)
    pins = json.loads(config.read_bytes())
    for key, expected in (
        ("reference_roster", ROSTER_SHA256),
        ("pool", POOL_SHA256),
        ("pool_manifest", POOL_MANIFEST_SHA256),
        ("targets", TARGET_SHA256),
    ):
        if pins[key]["sha256"] != expected:
            raise ValueError("Original H1 reference or training outcome pin differs")
    data = load_training(pins)
    if data.counts.sum() != TRAIN_TILES:
        raise ValueError("The original E508 training tile count differs")
    parts = compile_partitions(data)
    plan = partition_contents(data, pins)
    targets = pins["targets"]
    target = read_training_target_slice(Path(targets["path"]), targets["sha256"], data)

    cache_pin = pins["cache_manifest"]
    cache = sealed(Path(cache_pin["path"]), cache_pin["sha256"])
    ensure_private_directory(cache.parent)
    manifest = json.loads(cache.read_bytes())
    if (
        manifest.get("experiment") != "E508"
        or manifest.get("assay_fit_run") is not False
        or any(manifest.get(key) != value for key, value in plan.items() if key != "dictionaries")
        or set(manifest["dictionaries"]) != set(parts)
        or any(
            manifest["dictionaries"][name]["file"] != f"{name}.npz"
            or manifest["dictionaries"][name]["allowed_families_sha256"]
            != rule["allowed_families_sha256"]
            for name, rule in plan["dictionaries"].items()
        )
    ):
        raise ValueError("The E508 cache differs from the original family partitions")

    witness = pins["reference_witness"]
    with np.load(sealed(Path(witness["path"]), witness["sha256"]), allow_pickle=False) as ref:
        if (
            str(ref["e503_manifest_sha256"]) != pins["e503_manifest_sha256"]
            or not np.array_equal(ref["ids"], data.slide_ids)
            or not np.array_equal(ref["folds"], data.folds)
        ):
            raise ValueError("The training OOF witness does not match the E503 roster")
        reference = ref["scores"]

    def gram_for(name):
        return get_cluster_gram(cache.parent, manifest, name, data, with_centers=True)

    with publish_lock(output), threadpool_limits(4, user_api="blas"):
        mean = data.mean.astype(np.float64)
        base = mean @ mean.T
        fixed = np.empty(TRAIN)
        for part in parts.values():
            if len(part.held_folds) == 1:
                fixed[part.held] = normalized_predictions(
                    base, None, part.fit, part.held, target, (1.0,)
                )[0][:, 0]
        if reference.shape != fixed.shape:
            raise ValueError("The frozen training OOF witness has the wrong length")
        parity = float(np.max(np.abs(fixed - reference)))
        if not np.isfinite(parity) or parity > 1e-10:
            raise ValueError("Rowwise training OOF scores differ from the frozen E503 reference")
        scores, folds = nested_fit(
            data, target, parts, base, gram_for, alphas=ALPHAS, predict=normalized_predictions
        )
        scores[FIXED] = fixed
        result = {
            "experiment": "E508",
            "scope": "training_grouped_oof_only",
            "training_slides": TRAIN,
            "training_tiles": TRAIN_TILES,
            "test_rows_opened": 0,
            "feature_manifest_sha256": cache_pin["sha256"],
            "e503_manifest_sha256": pins["e503_manifest_sha256"],
            "e503_oof_max_absolute_score_difference": parity,
            "alphas": ALPHAS,
            "folds": folds,
            "primary_vs_e503": compare(
                target,
                data.families,
                {FIXED: fixed, CLUSTERS: scores[CLUSTERS]},
                baseline=FIXED,
            ),
            "secondary_vs_tuned_mean": compare(target, data.families, scores),
        }
        with TemporaryDirectory(prefix=".e508-fit-", dir=output.parent) as temp:
            staged = Path(temp) / "result"
            staged.mkdir(mode=0o700)
            np.savez(staged / "predictions.private.npz", ids=data.slide_ids, **scores)
            result["private_predictions_sha256"] = file_digest(staged / "predictions.private.npz")
            write_json(staged / "aggregate.json", result)
            staged.rename(output)
    return file_digest(output / "aggregate.json")


def main():
    os.umask(0o077)
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest="action", required=True)
    prepare = commands.add_parser("prepare-reference")
    prepare.add_argument("--e503", type=Path, required=True)
    prepare.add_argument("--manifest-sha256", required=True)
    prepare.add_argument("--output", type=Path, required=True)
    fit = commands.add_parser("fit")
    fit.add_argument("--config", type=Path, required=True)
    fit.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    if args.action == "prepare-reference":
        prepare_reference(args.e503, args.manifest_sha256, args.output)
        print(file_digest(args.output))
    else:
        print(json.dumps({
            "status": "e508_training_oof_complete",
            "aggregate_sha256": run(args.config, args.output),
        }))


if __name__ == "__main__":
    main()
