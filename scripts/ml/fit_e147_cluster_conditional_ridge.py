"""Evaluate E145 nested cluster-conditioned ridge on sealed development training only."""

import argparse
import csv
import hashlib
import json
from pathlib import Path
from zipfile import ZIP_STORED, ZipFile

import numpy as np
from scipy.linalg import cho_factor, cho_solve
from threadpoolctl import threadpool_limits

from preprocessing.slide_statistics import file_digest
from scripts.ml.e147_cluster_feature_contract import (
    CACHE_SHA,
    DEVELOPMENT,
    FOLDS,
    ROSTER_SHA,
    TRAIN,
    canonical_sha,
    check_feature_manifest,
    compile_partitions,
    lock_contents,
    read_training,
    sealed,
)
from scripts.ml.e147_cluster_feature_contract import (
    Training as Training,
)
from scripts.ml.e153_training_attestation import (
    BOUND as ATTESTED_BOUND,
)
from scripts.ml.e153_training_attestation import compile_proof, verify_proof
from scripts.ml.fit_magnification_mask_screen import (
    directional_signs,
    stratified_record_draws,
    validation_bootstrap,
    validation_metrics,
)


E130_AGG_SHA = "8af478410aa1f689b96dd46e30de94948c55e733eb734342d5882d247aa1ebe8"
E130_SCORE_SHA = "61e4c974acd12ecb153456d902d5512b82b1988f1c26f07e21618161542afc14"
MAPPING_SHA = "90cfde842a21ff21db9e1664295ce21fab1784c4afabb84f60337b07f8d7a286"
E153_ATTESTATION_SHA = (
    "00c56b66991bc590ef979f126a5effa4c40bcc333481cca4c1e6d044d4d23208"
)
ALPHAS = (10.0, 30.0, 100.0, 300.0, 1000.0)
K = 8
TOL = 1e-10
BASELINE = "mean_only_tuned"
CLUSTERS = "mean_plus_cluster_deviations_tuned"
REFERENCE = "mean_only_alpha100"
FEATURE_KEYS = {"slide_ids", "counts", "mean", "occupancy", "residuals"}


def training_targets(path, training_roster, data):
    labels = {}
    with sealed(path, MAPPING_SHA).open(newline="", encoding="utf-8-sig") as stream:
        for row in csv.DictReader(stream):
            if row["split"] != "train":
                continue
            slide = Path(row["path"]).stem
            if slide not in training_roster:
                continue
            if (
                slide in labels
                or row["record_num"].strip() != training_roster[slide]["record_num"]
            ):
                raise ValueError(
                    "Canonical training label does not match the locked roster"
                )
            labels[slide] = float(row["mammaprint_index"])
    if set(labels) != set(training_roster):
        raise ValueError("A sealed development training label is missing")
    target = np.array([labels[slide] for slide in data.slide_ids])
    if not np.isfinite(target).all() or len(set(target >= 0)) != 2:
        raise ValueError("Invalid continuous training labels")
    return target


def read_training_target_slice(path, checksum, data):
    """Read an owner-staged target vector in the sealed training order."""
    with sealed(path, checksum).open("rb") as stream:
        target = np.lib.format.read_array(stream, allow_pickle=False)
        if stream.read(1):
            raise ValueError("Unexpected trailing data after the training vector")
    if (
        target.shape != (len(data.slide_ids),)
        or target.dtype != np.dtype("<f8")
        or not np.isfinite(target).all()
        or len(set(target >= 0)) != 2
    ):
        raise ValueError("Invalid training-only target vector")
    return target


def e130_training_member(archive, key, shape, dtype=None):
    spec = archive.getinfo(f"{key}.npy")
    if spec.compress_type != ZIP_STORED:
        raise ValueError("E130 fixture is no longer an uncompressed array")
    with archive.open(spec) as stream:
        if np.lib.format.read_magic(stream) != (1, 0):
            raise ValueError("Unexpected E130 NPY encoding")
        actual, fortran, kind = np.lib.format.read_array_header_1_0(stream)
        if (
            actual != shape
            or fortran
            or kind.hasobject
            or (dtype is not None and kind != dtype)
        ):
            raise ValueError("Unexpected E130 member shape or dtype")
        need = int(np.prod((TRAIN, *shape[1:]))) * kind.itemsize
        payload = stream.read(need)
        if len(payload) != need:
            raise ValueError("Incomplete training prefix in E130 reference")
        return np.frombuffer(payload, dtype=kind).reshape((TRAIN, *shape[1:]))


def load_e130_reference(folder, data, target):
    receipt = json.loads(sealed(folder / "aggregate.json", E130_AGG_SHA).read_bytes())
    if (
        receipt["private_scores_sha256"] != E130_SCORE_SHA
        or receipt["embedding_cache_sha256"] != CACHE_SHA
        or receipt["development_roster_sha256"] != ROSTER_SHA
        or receipt["embedding_ridge_alpha"] != 100
    ):
        raise ValueError("E130 baseline lineage differs")
    with ZipFile(sealed(folder / "scores.private.npz", E130_SCORE_SHA)) as archive:
        for name, expected in (
            ("labels", target),
            ("families", data.families),
            ("folds", data.folds),
        ):
            member = e130_training_member(archive, name, (DEVELOPMENT,))
            if not np.array_equal(member, expected):
                raise ValueError("E130 training ordering or values differ")
        expected = e130_training_member(
            archive, "scores", (DEVELOPMENT, 3), np.dtype("float64")
        )[:, 0]
    return expected


def verify_reference(folder, data, target, fixed):
    return check_rowwise(fixed, load_e130_reference(folder, data, target))


def check_rowwise(fixed, expected):
    delta = float(np.max(np.abs(fixed - expected)))
    if not np.isfinite(delta) or delta > TOL:
        raise ValueError("Normalized-family-purged E130 fixed baseline parity failed")
    return delta


def attestation_source(plan):
    return {
        "e130_report_sha256": E130_AGG_SHA,
        "e130_private_scores_sha256": E130_SCORE_SHA,
        "development_roster_sha256": ROSTER_SHA,
        "l2_pool_sha256": CACHE_SHA,
        "outcome_mapping_sha256": MAPPING_SHA,
        "canonical_slide_order_sha256": plan["canonical_slide_order_sha256"],
        "partition_plan_sha256": canonical_sha(plan),
    }


def verify_attestation(path, plan, fixed):
    if ATTESTED_BOUND > TOL:
        raise ValueError("Attestation exceeds the original E130 rowwise bound")
    proof = json.loads(sealed(path, E153_ATTESTATION_SHA).read_bytes())
    verify_proof(proof, fixed, attestation_source(plan))
    return {
        "e153_attestation_sha256": E153_ATTESTATION_SHA,
        "certified_strict_rowwise_abs_upper_bound": ATTESTED_BOUND,
    }


def get_cluster_gram(folder, manifest, name, data, *, with_centers=False):
    entry = manifest["dictionaries"][name]
    with np.load(
        sealed(folder / entry["file"], entry["sha256"]), allow_pickle=False
    ) as f:
        expected_keys = FEATURE_KEYS | ({"centers"} if with_centers else set())
        if set(f.files) != expected_keys:
            raise ValueError("Unexpected cluster feature fields")
        if with_centers:
            centers = f["centers"]
            if centers.shape != (K, data.mean.shape[1]) or not np.isfinite(centers).all():
                raise ValueError("Invalid cluster center array")
        if not (
            np.array_equal(f["slide_ids"], data.slide_ids)
            and f["counts"].dtype == np.dtype("int64")
            and np.array_equal(f["counts"], data.counts)
            and f["mean"].dtype == np.dtype("float32")
            and np.array_equal(f["mean"], data.mean)
        ):
            raise ValueError(
                "Cluster cache must preserve the exact slide order, CM5 counts and mean"
            )
        occupancy = f["occupancy"]
        residual = f["residuals"]
    n, width = data.mean.shape
    if (
        occupancy.shape != (n, K)
        or residual.shape != (n, K, width)
        or occupancy.dtype != np.dtype("float64")
        or residual.dtype != np.dtype("float64")
        or not np.isfinite(occupancy).all()
        or not np.isfinite(residual).all()
        or (occupancy < 0).any()
        or (occupancy > 1).any()
        or not np.allclose(occupancy.sum(axis=1), 1, atol=1e-12, rtol=0)
        or not np.allclose(
            occupancy * data.counts[:, None],
            np.rint(occupancy * data.counts[:, None]),
            atol=1e-9,
            rtol=0,
        )
        or np.any(residual[occupancy == 0] != 0)
        or np.max(np.abs(residual.sum(axis=1))) > TOL
    ):
        raise ValueError(
            "Cluster counts or population-weighted deviation mass are invalid"
        )
    flat = residual.reshape(n, -1)
    return flat @ flat.T


def block(gram, fit, held):
    train = gram[np.ix_(fit, fit)]
    mean = train.mean(axis=0)
    mean_self = float(mean.mean())
    train = train - mean[:, None] - mean[None, :] + mean_self
    cross = gram[np.ix_(held, fit)]
    cross = cross - cross.mean(axis=1, keepdims=True) - mean + mean_self
    return train, cross, float(train.diagonal().mean())


def ridge_predictions(base, cluster, fit, held, target, alphas):
    train, cross, base_energy = block(base, fit, held)
    if base_energy <= 0:
        raise ValueError("The fit mean block has zero training energy")
    scale = None
    if cluster is not None:
        other, held_other, energy = block(cluster, fit, held)
        if energy <= 0:
            raise ValueError("The cluster block has zero fit-side energy")
        scale = base_energy / energy
        train += scale * other
        cross += scale * held_other
    y = target[fit]
    bias = float(y.mean())
    centered = y - bias
    predictions = np.empty((len(held), len(alphas)))
    signatures = []
    for pos, alpha in enumerate(alphas):
        current = train.copy()
        current.flat[:: len(train) + 1] += alpha
        dual = cho_solve(
            cho_factor(current, lower=True, overwrite_a=True, check_finite=False),
            centered,
            check_finite=False,
        )
        predictions[:, pos] = cross @ dual + bias
        certificate = [alpha, bias, scale, hashlib.sha256(dual.tobytes()).hexdigest()]
        signatures.append(canonical_sha(certificate))
    return predictions, signatures


def fixed_baseline(base, partitions, target):
    fixed = np.empty(len(target))
    for part in partitions.values():
        if len(part.held_folds) == 1:
            scores, _ = ridge_predictions(
                base, None, part.fit, part.held, target, (100.0,)
            )
            fixed[part.held] = scores[:, 0]
    return fixed


def choose_alpha(errors, alphas=ALPHAS):
    return min(zip(errors, alphas, strict=True), key=lambda x: (x[0], -x[1]))[1]


def nested_fit(
    data, target, partitions, base, cluster_gram, *, alphas=ALPHAS, predict=ridge_predictions
):
    by_outer = {
        f: {arm: np.zeros(len(alphas)) for arm in (BASELINE, CLUSTERS)} for f in FOLDS
    }
    counts = dict.fromkeys(FOLDS, 0)
    for name, part in partitions.items():
        if len(part.held_folds) == 1:
            continue
        new = cluster_gram(name)
        fit = part.fit
        arm_scores = {
            arm: predict(base, gram, fit, part.held, target, alphas)[0]
            for arm, gram in ((BASELINE, None), (CLUSTERS, new))
        }
        for outer, inner in (part.held_folds, part.held_folds[::-1]):
            out_part = partitions[f"o{outer}"]
            valid = (data.folds[part.held] == inner) & np.isin(part.held, out_part.fit)
            kept = part.held[valid]
            if (
                not len(kept)
                or np.isin(data.families[kept], data.families[out_part.held]).any()
            ):
                raise ValueError("An inner selection row shares an outer held family")
            counts[outer] += len(kept)
            for arm, pred in arm_scores.items():
                by_outer[outer][arm] += np.abs(pred[valid] - target[kept, None]).sum(
                    axis=0
                )
    scores = {arm: np.empty(len(target)) for arm in (BASELINE, CLUSTERS)}
    details = {}
    for fold in FOLDS:
        name = f"o{fold}"
        part = partitions[name]
        if counts[fold] != len(part.fit):
            raise ValueError(
                "The inner selection rows do not exactly cover the outer fit roster"
            )
        new = cluster_gram(name)
        details[fold] = {
            "fit_rows": len(part.fit),
            "held_rows": len(part.held),
            "inner_held_rows": counts[fold],
            "arms": {},
        }
        for arm, gram in ((BASELINE, None), (CLUSTERS, new)):
            mae = by_outer[fold][arm] / counts[fold]
            alpha = choose_alpha(mae, alphas)
            values, signature = predict(
                base, gram, part.fit, part.held, target, (alpha,)
            )
            scores[arm][part.held] = values[:, 0]
            details[fold]["arms"][arm] = {
                "alpha": alpha,
                "inner_mae_path": mae.tolist(),
                "fit_signature": signature[0],
            }
    if any(not np.isfinite(values).all() for values in scores.values()):
        raise ValueError("Missing nested predictions")
    return scores, details


def compare(target, families, scores, *, baseline=BASELINE):
    old, new = scores[baseline], scores[CLUSTERS]
    draws = stratified_record_draws(target >= 0, families, 2000, 147)
    weights = np.array([np.bincount(draw, minlength=len(target)) for draw in draws])
    boot_old, boot_new = (
        validation_bootstrap(target, values, weights, draws) for values in (old, new)
    )
    metric = {arm: validation_metrics(target, value) for arm, value in scores.items()}
    paired = {}
    for key in ("auroc", "index_mae", "balanced_accuracy"):
        paired[key] = {
            "candidate_minus_baseline": metric[CLUSTERS][f"val_{key}"]
            - metric[baseline][f"val_{key}"],
            "paired_percentile_95": np.quantile(
                boot_new[key] - boot_old[key], [0.025, 0.975]
            ).tolist(),
        }
    return {
        "metrics": metric,
        "paired": paired,
        "signs": directional_signs(target, old, new),
    }


def write_json(path, result):
    with path.open("x", encoding="utf-8") as handle:
        json.dump(result, handle, indent=2, sort_keys=True, allow_nan=False)
        handle.write("\n")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "stage", choices=("partition-lock", "baseline-parity", "fit", "attest-e130")
    )
    for key in ("roster", "pool", "output"):
        parser.add_argument(f"--{key}", type=Path, required=True)
    for key in ("feature-manifest", "partition-lock"):
        parser.add_argument(f"--{key}", type=Path)
    labels = parser.add_mutually_exclusive_group()
    labels.add_argument("--mapping", type=Path)
    labels.add_argument("--training-targets", type=Path)
    parser.add_argument("--training-targets-sha256")
    reference = parser.add_mutually_exclusive_group()
    reference.add_argument("--e130", type=Path)
    reference.add_argument("--e130-attestation", type=Path)
    parser.add_argument("--feature-manifest-sha256")
    parser.add_argument("--threads", type=int, default=2)
    args = parser.parse_args()
    if args.threads < 1:
        parser.error("--threads must be positive")
    if args.stage != "partition-lock":
        if args.mapping is None and args.training_targets is None:
            parser.error("this stage requires --mapping or --training-targets")
        if args.e130 is None and args.e130_attestation is None:
            parser.error("this stage requires one explicit E130 reference")
    if (args.training_targets is None) != (args.training_targets_sha256 is None):
        parser.error(
            "--training-targets and --training-targets-sha256 are required together"
        )
    if args.stage == "attest-e130" and (args.e130 is None or args.mapping is None):
        parser.error("attest-e130 requires the original --mapping and --e130 sources")
    if args.stage == "fit" and any(
        v is None
        for v in (
            args.feature_manifest,
            args.feature_manifest_sha256,
            args.partition_lock,
        )
    ):
        parser.error(
            "fit requires a sealed feature manifest and the compiled partition lock"
        )
    data, roster = read_training(args.roster, args.pool)
    parts = compile_partitions(data)
    plan = lock_contents(data, parts)
    if args.stage == "partition-lock":
        write_json(args.output, plan)
        return
    target = (
        training_targets(args.mapping, roster, data)
        if args.mapping is not None
        else read_training_target_slice(
            args.training_targets, args.training_targets_sha256, data
        )
    )
    with threadpool_limits(args.threads, user_api="blas"):
        mean = data.mean.astype(np.float64)
        base = mean @ mean.T
        fixed = fixed_baseline(base, parts, target)
        if args.stage == "attest-e130":
            expected = load_e130_reference(args.e130, data, target)
            check_rowwise(fixed, expected)
            proof = compile_proof(expected, attestation_source(plan))
            verify_proof(proof, fixed, attestation_source(plan))
            write_json(args.output, proof)
            return
        parity = (
            {
                "max_abs_score_difference": verify_reference(
                    args.e130, data, target, fixed
                )
            }
            if args.e130 is not None
            else verify_attestation(args.e130_attestation, plan, fixed)
        )
        result = {
            "scope": "training_grouped_oof_only",
            "worker_sha256": file_digest(Path(__file__)),
            "training_slides": len(target),
            "normalized_families": len(set(data.families)),
            "outer_purged_rows": {
                f: len(target) - len(parts[f"o{f}"].held) - len(parts[f"o{f}"].fit)
                for f in FOLDS
            },
            "reference": {
                "e130_score_sha256": E130_SCORE_SHA,
                "fixed_alpha100_metrics": validation_metrics(target, fixed),
            }
            | parity,
            "cluster_fit_ran": args.stage == "fit",
        }
        if args.stage == "fit":
            if json.loads(args.partition_lock.read_bytes()) != plan:
                raise ValueError(
                    "Supplied partition lock differs from the roster and reference pool"
                )
            lock_sha = file_digest(args.partition_lock)
            manifest = check_feature_manifest(
                args.feature_manifest, args.feature_manifest_sha256, plan, lock_sha
            )

            def gram_for(name):
                return get_cluster_gram(
                    args.feature_manifest.parent, manifest, name, data
                )

            scores, folds = nested_fit(data, target, parts, base, gram_for)
            scores[REFERENCE] = fixed
            result.update(
                alphas=ALPHAS,
                folds=folds,
                partition_lock_sha256=lock_sha,
                feature_manifest_sha256=args.feature_manifest_sha256,
                **compare(target, data.families, scores),
            )
    write_json(args.output, result)


if __name__ == "__main__":
    main()
