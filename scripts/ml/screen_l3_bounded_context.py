"""Compare three L3 context pools with a bounded residual on frozen M3-S1 logits."""

from __future__ import annotations

import argparse
import json
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np
import pandas as pd
import pyarrow as pa
import pyarrow.parquet as pq
from scipy.optimize import minimize
from scipy.special import expit
from sklearn.preprocessing import StandardScaler
from threadpoolctl import threadpool_limits

from preprocessing.slide_statistics import (
    _matrix,
    _staged_file,
    file_digest,
    write_json,
)
from scripts.ml.build_l3_context_dataset import Archive, load_cohort
from scripts.ml.cm5_objective import _paired
from scripts.ml.screen_l3_context import (
    RADIUS,
    SPLITS,
    STRIDE,
    WIDTH,
    load_coordinates,
    load_reference,
    metrics,
)


ARMS = ("broad", "epithelial_low", "epithelial_high")
EPITHELIUM_CUTOFF = 0.25
LOGIT_CAP = 0.5
L2_PENALTIES = (0.01, 0.1, 1.0)
RECALL_TOLERANCE = 0.02
BASELINE_LOGIT_ATOL = 4e-5
TILE_COLUMNS = ["slide_id", "split", "tissue_row", "x", "y", "epithelium_overlap"]


def load_dataset(dataset: Path, inputs_path: Path):
    manifest_path = dataset / "manifest.json"
    manifest = json.loads(manifest_path.read_text())
    expected_artifacts = {
        "context_tiles.parquet",
        "slide_features.parquet",
        "training_folds.csv",
        "score_coverage.json",
    }
    if (
        manifest["schema_version"] != 1
        or manifest["additional_mask_filter"] is not None
        or manifest["stride_l3"] != STRIDE
        or manifest["context_rule"]
        != {"minimum_exclusive_l3": 0, "maximum_inclusive_l3": RADIUS}
        or set(manifest["outputs_sha256"]) != expected_artifacts
    ):
        raise ValueError("Expected the published broad L3 context dataset")
    for name, digest in manifest["outputs_sha256"].items():
        if file_digest(dataset / name) != digest:
            raise ValueError(f"Broad context dataset checksum mismatch: {name}")
    if file_digest(inputs_path) != manifest["frozen_input_sha256"]["inputs.json"]:
        raise ValueError("The historical inputs do not match the broad context dataset")
    if (
        manifest["outputs_sha256"]["training_folds.csv"]
        != manifest["frozen_input_sha256"]["training_folds.csv"]
    ):
        raise ValueError(
            "The record-grouped training folds changed during dataset creation"
        )
    inputs, features, roster = load_cohort(
        dataset, inputs_path=inputs_path, features_file="slide_features.parquet"
    )
    if manifest["embedding_sources"] != inputs["sources"]:
        raise ValueError("Broad context and historical embedding sources differ")
    tiles = pd.read_parquet(dataset / "context_tiles.parquet", columns=TILE_COLUMNS)
    keys = ["split", "slide_id"]
    counts = tiles.groupby(keys).size()
    expected = roster.set_index(keys).context_tiles
    if (
        tiles.isna().any().any()
        or not pd.api.types.is_integer_dtype(tiles.tissue_row)
        or tiles.tissue_row.lt(0).any()
        or not tiles.epithelium_overlap.between(0, 1).all()
        or tiles.duplicated([*keys, "tissue_row"]).any()
        or tiles.duplicated([*keys, "x", "y"]).any()
        or not counts.index.isin(expected.index).all()
        or not np.array_equal(counts.reindex(expected.index, fill_value=0), expected)
    ):
        raise ValueError("Context manifest tiles do not match the frozen slide counts")
    return inputs, features, roster, tiles


def feature_matrix(features: pa.Table, column: str, available: np.ndarray):
    arrays = features[column].combine_chunks()
    if not pa.types.is_fixed_size_list(arrays.type) or arrays.type.list_size != WIDTH:
        raise ValueError(f"Wrong vector width in {column}")
    vectors = arrays.values.to_numpy(zero_copy_only=False).reshape(len(arrays), WIDTH)
    if (
        arrays.null_count
        or not np.isfinite(vectors[available]).all()
        or not np.isnan(vectors[~available]).all()
    ):
        raise ValueError(f"Invalid vectors or empty context in {column}")
    return vectors


def frozen_baseline(inputs, head, features, roster, scratch, reference_dir=None):
    if head["checkpoint_sha256"] != inputs["checkpoint_sha256"]:
        raise ValueError("The frozen M3-S1 head belongs to a different checkpoint")
    config = {**inputs, "reference_head": head}
    if reference_dir is not None:
        config["reference_uri"] = str(reference_dir)
    train_ids, reference, weight, bias = load_reference(config, scratch)
    train = roster.split.eq("train").to_numpy()
    val = ~train
    if train_ids != set(roster.slide_id[train]) or set(reference) != set(
        roster.slide_id[val]
    ):
        raise ValueError("The frozen M3-S1 roster does not match the dataset")
    archived_label, archived_logit = map(
        np.asarray,
        zip(*(reference[slide] for slide in roster.slide_id[val]), strict=True),
    )
    core = feature_matrix(features, "cm5_mean", np.ones(len(roster), dtype=bool))
    computed = core.astype(np.float64) @ weight + bias
    max_error = float(np.max(np.abs(computed[val] - archived_logit)))
    if (
        not np.array_equal(archived_label, roster.label[val])
        or max_error > BASELINE_LOGIT_ATOL
    ):
        raise ValueError(
            f"Frozen M3-S1 validation replay failed (logit error {max_error:.6g})"
        )
    # The archived logits give exactly the same validation baseline and empty-bag fallback.
    computed[val] = archived_logit
    return computed, weight, bias, max_error


def pool_slide(path, tiles, tissue_count, expected_mean):
    table = pq.ParquetFile(path).read(
        columns=["x", "y", "embedding"], use_threads=False
    )
    xy = load_coordinates(table, path.name)
    rows = tiles.tissue_row.to_numpy(dtype=np.int64)
    if (
        len(xy) != tissue_count
        or rows.max() >= len(xy)
        or not np.array_equal(xy[rows], tiles[["x", "y"]])
    ):
        raise ValueError(f"Frozen tissue row coordinates disagree in {path.name}")
    embeddings = _matrix(table["embedding"].combine_chunks(), WIDTH)
    context = embeddings[rows]
    np.testing.assert_allclose(
        context.mean(axis=0, dtype=np.float64),
        expected_mean,
        rtol=2e-6,
        atol=2e-7,
        err_msg=path.name,
    )
    low = tiles.epithelium_overlap.le(EPITHELIUM_CUTOFF).to_numpy()
    return tuple(
        context[use].mean(axis=0, dtype=np.float64).astype(np.float32)
        if use.any()
        else np.full(WIDTH, np.nan, dtype=np.float32)
        for use in (low, ~low)
    )


def assemble_means(inputs, features, roster, tiles, scratch, workers):
    counts = np.zeros((len(roster), len(ARMS)), dtype=np.int64)
    counts[:, 0] = roster.context_tiles
    vectors = np.full((len(roster), len(ARMS), WIDTH), np.nan, dtype=np.float32)
    vectors[:, 0] = feature_matrix(features, "context_mean", counts[:, 0] > 0)
    archives = {
        split: Archive.open(inputs["sources"][split]["tissue"]) for split in SPLITS
    }
    for split, archive in archives.items():
        expected = set(roster.loc[roster.split.eq(split), "slide_id"])
        if (
            archive.directory is None
            and not archive.uri.endswith(f"/embeddings_{split}")
        ) or expected - archive.files.keys():
            raise ValueError(
                f"Missing or incorrect frozen {split} tissue embedding archive"
            )
    groups = tiles.groupby(["split", "slide_id"], sort=False).indices

    def pool_one(row):
        if row.context_tiles == 0:
            return row.Index, None, 0
        selected = tiles.iloc[groups[row.split, row.slide_id]]
        low_count = int(selected.epithelium_overlap.le(EPITHELIUM_CUTOFF).sum())
        archive = archives[row.split]
        entry = archive.files[row.slide_id]
        with _staged_file(
            archive.uri, archive.directory, entry["name"], entry["bytes"], scratch
        ) as source:
            pooled = pool_slide(
                source, selected, row.tissue_tiles, vectors[row.Index, 0]
            )
        return row.Index, pooled, low_count

    with ThreadPoolExecutor(max_workers=workers) as pool:
        for i, (row, pooled, low_count) in enumerate(
            pool.map(pool_one, roster.itertuples()), 1
        ):
            if pooled is not None:
                vectors[row, 1:] = pooled
                counts[row, 1] = low_count
                counts[row, 2] = counts[row, 0] - low_count
            if i % 100 == 0 or i == len(roster):
                print(f"Verified and pooled {i}/{len(roster)} tissue bags", flush=True)
    return vectors, counts


@dataclass(frozen=True)
class ResidualHead:
    center: np.ndarray
    scale: np.ndarray
    weight: np.ndarray
    bias: float

    def correction(self, x, available):
        delta = np.zeros(len(x), dtype=np.float64)
        normalized = (x[available] - self.center) / self.scale
        delta[available] = LOGIT_CAP * np.tanh(normalized @ self.weight + self.bias)
        return delta


def balanced_weights(y):
    counts = np.bincount(y, minlength=2)
    if not counts.all():
        raise ValueError("Both classes are required for balanced binary cross entropy")
    return 0.5 / counts[y]


def fit_head(x, available, y, frozen_logit, penalty):
    if not available.any():
        raise ValueError("No context is available in this training fold")
    w = balanced_weights(y)[available]
    scaler = StandardScaler().fit(x[available])
    normalized = (x[available] - scaler.mean_) / scaler.scale_
    targets, offset = y[available], frozen_logit[available]

    def objective(params):
        squashed = np.tanh(normalized @ params[:-1] + params[-1])
        z = offset + LOGIT_CAP * squashed
        loss = w @ (np.logaddexp(0.0, z) - targets * z) + 0.5 * penalty * (
            params @ params
        )
        slope = w * (expit(z) - targets) * LOGIT_CAP * (1 - squashed**2)
        grad = np.r_[normalized.T @ slope, slope.sum()] + penalty * params
        return loss, grad

    result = minimize(
        objective,
        np.zeros(x.shape[1] + 1),
        jac=True,
        method="L-BFGS-B",
        options={"maxiter": 2000, "gtol": 3e-6, "ftol": 1e-9},
    )
    if not result.success or not np.isfinite(result.x).all():
        raise ValueError(
            f"Bounded residual optimizer failed at L2={penalty}: {result.message}"
        )
    return ResidualHead(scaler.mean_, scaler.scale_, result.x[:-1], float(result.x[-1]))


def train_comparison(vectors, counts, y, frozen, fold_ids, val):
    train = np.flatnonzero(fold_ids >= 0)
    folds = tuple(
        (train[fold_ids[train] != k], train[fold_ids[train] == k]) for k in range(5)
    )
    available = counts > 0

    def fit(arm, indices, penalty):
        return fit_head(
            vectors[indices, arm],
            available[indices, arm],
            y[indices],
            frozen[indices],
            penalty,
        )

    def oof(arm, penalty):
        delta = np.full(len(y), np.nan)
        for train_fold, holdout in folds:
            head = fit(arm, train_fold, penalty)
            delta[holdout] = head.correction(
                vectors[holdout, arm], available[holdout, arm]
            )
        if not np.isfinite(delta[train]).all() or not np.isnan(delta[val]).all():
            raise ValueError("OOF predictions do not match the original training folds")
        return delta

    weights = balanced_weights(y[train])
    broad = {penalty: oof(0, penalty) for penalty in L2_PENALTIES}
    losses = {}
    for penalty, delta in broad.items():
        logit = frozen[train] + delta[train]
        losses[penalty] = float(weights @ (np.logaddexp(0.0, logit) - y[train] * logit))
    selected = min(losses, key=lambda penalty: (losses[penalty], -penalty))
    out_of_fold = {ARMS[0]: broad[selected]}
    out_of_fold.update({arm: oof(i, selected) for i, arm in enumerate(ARMS[1:], 1)})
    heads = {arm: fit(i, train, selected) for i, arm in enumerate(ARMS)}
    delta_val = {
        arm: heads[arm].correction(vectors[val, i], available[val, i])
        for i, arm in enumerate(ARMS)
    }
    return losses, selected, out_of_fold, heads, delta_val


def evaluate(roster, y, val, frozen, delta_val):
    index = roster.recorded_index.to_numpy()[val]
    records = roster.record_num.to_numpy()[val]
    probability = {
        "frozen": expit(frozen[val]),
        **{arm: expit(frozen[val] + delta) for arm, delta in delta_val.items()},
    }
    margin = abs(index)
    strata = {
        "all": np.ones(len(val), dtype=bool),
        "below_0.15": margin < 0.15,
        "0.15_to_0.30": (margin >= 0.15) & (margin < 0.30),
        "at_least_0.30": margin >= 0.30,
    }
    comparisons = [(arm, "frozen") for arm in ARMS] + [
        (arm, "broad") for arm in ARMS[1:]
    ]
    validation, paired = {}, {}
    for stratum, keep in strata.items():
        labels = y[val][keep]
        validation[stratum] = {
            arm: metrics(labels, prob[keep], probability["frozen"][keep])
            for arm, prob in probability.items()
        }
        paired[stratum] = {
            f"{arm}_minus_{base}": _paired(
                labels,
                records[keep],
                probability[arm][keep] >= 0.5,
                probability[base][keep] >= 0.5,
            )
            for arm, base in comparisons
        }
    eligible = {}
    base = validation["all"]["frozen"]
    for arm in ARMS:
        score = validation["all"][arm]
        high = paired["at_least_0.30"][f"{arm}_minus_frozen"]
        eligible[arm] = {
            "balanced_accuracy_up": score["balanced_accuracy"]
            > base["balanced_accuracy"],
            "recall_within_tolerance": min(
                score[f"{label}_recall"] - base[f"{label}_recall"]
                for label in ("A", "B")
            )
            >= -RECALL_TOLERANCE,
            "no_net_increase_in_high_index_errors": high["fixed"] >= high["introduced"],
        }
    return probability, validation, paired, eligible


def write_report(path, result):
    lines = [
        "# Bounded L3 context correction",
        "",
        f"Shared logit bound ±{LOGIT_CAP:g}, selected L2 {result['selected_l2']:g}, and cutoff 0.5.",
        "",
        "| Model | Balanced accuracy | A recall | B recall | AUROC | Brier |",
        "| --- | ---: | ---: | ---: | ---: | ---: |",
    ]
    for arm, row in result["validation"]["all"].items():
        lines.append(
            f"| {arm} | {row['balanced_accuracy']:.2%} | {row['A_recall']:.2%} | {row['B_recall']:.2%} | {row['AUROC']:.4f} | {row['Brier']:.4f} |"
        )
    lines.extend(
        ("", "Paired validation comparisons with 95% record-bootstrap intervals.", "")
    )
    for label, row in result["paired_validation"]["all"].items():
        lo, hi = row["record_bootstrap_95"]
        lines.append(
            f"- {label}: {100 * row['balanced_accuracy_delta']:+.2f} pp ({100 * lo:+.2f} to {100 * hi:+.2f} pp), {row['fixed']} fixed and {row['introduced']} introduced."
        )
    lines.extend(
        ("", "High-index errors, using absolute recorded index at least 0.30.", "")
    )
    for arm in ARMS:
        row = result["paired_validation"]["at_least_0.30"][f"{arm}_minus_frozen"]
        status = "pass" if all(result["promotion_checks"][arm].values()) else "hold"
        lines.append(
            f"- {arm}: {row['fixed']} fixed and {row['introduced']} introduced. Promotion checks: {status}."
        )
    path.write_text("\n".join(lines) + "\n")


def run(args):
    if args.output.exists():
        raise FileExistsError(args.output)
    args.scratch.mkdir(parents=True, exist_ok=True)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    inputs, features, roster, tiles = load_dataset(
        args.dataset, args.run_dir / "inputs.json"
    )
    head = json.loads(args.reference_head.read_text())
    frozen, frozen_weight, frozen_bias, parity = frozen_baseline(
        inputs, head, features, roster, args.scratch, args.reference_dir
    )
    print(
        f"Verified frozen M3-S1 validation logits (max error {parity:.6g})", flush=True
    )
    ledger = pd.read_csv(args.dataset / "training_folds.csv").set_index("slide_id")
    fold_ids = ledger.fold.reindex(roster.slide_id).fillna(-1).to_numpy(dtype=np.int64)
    val = np.flatnonzero(roster.split.eq("val"))
    train = np.flatnonzero(roster.split.eq("train"))
    y = roster.label.to_numpy(dtype=np.int64)
    if not np.array_equal(np.flatnonzero(fold_ids < 0), val):
        raise ValueError("Training folds disagree with the original splits")
    with threadpool_limits(2):
        vectors, counts = assemble_means(
            inputs, features, roster, tiles, args.scratch, args.workers
        )
        print("Fitting bounded correction heads", flush=True)
        losses, selected, out_of_fold, heads, delta_val = train_comparison(
            vectors, counts, y, frozen, fold_ids, val
        )
    prob, validation, paired, eligible = evaluate(roster, y, val, frozen, delta_val)
    result = {
        "context_manifest_sha256": file_digest(args.dataset / "manifest.json"),
        "frozen_checkpoint_sha256": head["checkpoint_sha256"],
        "frozen_validation_max_logit_error": parity,
        "epithelium_cutoff": EPITHELIUM_CUTOFF,
        "logit_cap": LOGIT_CAP,
        "decision_cutoff": 0.5,
        "context_rule": {
            "broad": "published context",
            "epithelial_low": "epithelium_overlap <= 0.25",
            "epithelial_high": "epithelium_overlap > 0.25",
        },
        "l2_selection": "Lowest balanced OOF log loss in broad context; exact ties favor stronger L2",
        "broad_oof_balanced_log_loss": losses,
        "selected_l2": selected,
        "fits": 5 * (len(L2_PENALTIES) + len(ARMS) - 1) + len(ARMS),
        "cohort": {
            split: {
                "slides": len(ids),
                "tiles": dict(zip(ARMS, counts[ids].sum(axis=0).tolist(), strict=True)),
                "without_context": dict(
                    zip(ARMS, (counts[ids] == 0).sum(axis=0).tolist(), strict=True)
                ),
            }
            for split, ids in (("train", train), ("val", val))
        },
        "validation": validation,
        "paired_validation": paired,
        "promotion_checks": eligible,
    }
    with TemporaryDirectory(
        prefix=".l3-bounded-context-", dir=args.output.parent
    ) as temp:
        stage = Path(temp) / "results"
        stage.mkdir(mode=0o700)
        output = roster.loc[
            :, ["slide_id", "split", "record_num", "label", "recorded_index"]
        ].copy()
        output["fold"] = fold_ids
        output["frozen_logit"] = frozen
        output["frozen_p_A"] = expit(frozen)
        for i, arm in enumerate(ARMS):
            output[f"{arm}_tiles"] = counts[:, i]
            delta = out_of_fold[arm].copy()
            delta[val] = delta_val[arm]
            output[f"{arm}_correction"] = delta
            output[f"{arm}_p_A"] = expit(frozen + delta)
            np.testing.assert_array_equal(output.loc[val, f"{arm}_p_A"], prob[arm])
            assert (abs(delta) <= LOGIT_CAP).all() and (
                delta[counts[:, i] == 0] == 0
            ).all()
        output.to_csv(stage / "predictions.csv", index=False)
        columns = {"slide_id": roster.slide_id, "split": roster.split}
        for i, arm in enumerate(ARMS):
            columns[f"{arm}_tiles"] = counts[:, i]
            columns[f"{arm}_mean"] = pa.FixedSizeListArray.from_arrays(
                pa.array(vectors[:, i].ravel()), WIDTH
            )
        pq.write_table(
            pa.table(columns), stage / "context_means.parquet", compression="zstd"
        )
        arrays = {
            f"{arm}_{key}": value
            for arm, model in heads.items()
            for key, value in vars(model).items()
        }
        np.savez_compressed(
            stage / "heads.npz",
            **arrays,
            frozen_weight=frozen_weight,
            frozen_bias=frozen_bias,
            logit_cap=LOGIT_CAP,
            selected_l2=selected,
            epithelium_cutoff=EPITHELIUM_CUTOFF,
        )
        write_json(stage / "results.json", result)
        write_report(stage / "report.md", result)
        stage.rename(args.output)
    print(f"Completed {result['fits']} fits and wrote {args.output}", flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for option in ("run-dir", "dataset", "reference-head", "scratch", "output"):
        parser.add_argument(f"--{option}", type=Path, required=True)
    parser.add_argument("--reference-dir", type=Path)
    parser.add_argument("--workers", type=int, default=4)
    args = parser.parse_args()
    if args.workers < 1:
        parser.error("--workers must be at least one")
    run(args)


if __name__ == "__main__":
    main()
