"""Compare three linear classifiers on the archived L3 development embeddings."""

from __future__ import annotations

import argparse
import csv
import json
from pathlib import Path

import numpy as np
import pyarrow as pa
import pyarrow.parquet as pq
from scipy.spatial import cKDTree
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import balanced_accuracy_score, brier_score_loss, roc_auc_score
from sklearn.model_selection import StratifiedGroupKFold
from sklearn.preprocessing import StandardScaler
from threadpoolctl import threadpool_limits

from preprocessing.slide_statistics import (
    _list_files,
    _local_dir,
    _matrix,
    _staged_file,
    file_digest,
    write_json,
)


WIDTH = 2560
RADIUS = 224
STRIDE = 112
SPLITS = ("train", "val")
ARMS = ("cm5", "union", "separate")
PENALTIES = (0.01, 0.1, 1.0, 10.0)
SEED = 1


def load_coordinates(table: pa.Table, source: str) -> np.ndarray:
    coords = [table[column].combine_chunks() for column in ("x", "y")]
    if any(
        column.null_count or not pa.types.is_integer(column.type) for column in coords
    ):
        raise ValueError(f"Expected integer tile coordinates in {source}")
    xy = np.column_stack([column.to_numpy().astype(np.int64) for column in coords])
    if len(xy) == 0 or np.unique(xy, axis=0).shape[0] != len(xy) or (xy < 0).any():
        raise ValueError(f"Empty bag or invalid tile grid in {source}")
    if ((xy - xy[0]) % STRIDE).any():
        raise ValueError(f"Tile coordinates are off the L3 stride in {source}")
    return xy


def load_bag(path: Path) -> tuple[np.ndarray, np.ndarray]:
    table = pq.read_table(path, columns=["x", "y", "embedding"])
    return load_coordinates(table, path.name), _matrix(
        table["embedding"].combine_chunks(), WIDTH
    )


def context_tiles(cm5_xy: np.ndarray, tissue_xy: np.ndarray):
    if (cKDTree(tissue_xy).query(cm5_xy)[0] != 0).any():
        raise ValueError("The tissue archive is missing original CM5 coordinates")
    distances = cKDTree(cm5_xy).query(tissue_xy)[0]
    return np.flatnonzero((distances > 0) & (distances <= RADIUS)), distances


def pool(cm5: tuple[np.ndarray, np.ndarray], tissue: tuple[np.ndarray, np.ndarray]):
    cm5_xy, cm5_features = cm5
    tissue_xy, tissue_features = tissue
    rows, _ = context_tiles(cm5_xy, tissue_xy)
    context = tissue_features[rows]
    core_sum = cm5_features.sum(axis=0, dtype=np.float64)
    context_sum = context.sum(axis=0, dtype=np.float64)
    core = core_sum / len(cm5_features)
    union = (core_sum + context_sum) / (len(cm5_features) + len(context))
    context_mean = (
        context_sum / len(context) if len(context) else np.full(WIDTH, np.nan)
    )
    return (core, union, context_mean), (
        len(cm5_features),
        len(tissue_features),
        len(context),
    )


def load_mapping(path: Path, expected: dict[str, set[str]]):
    all_groups: dict[str, str] = {}
    entries = {}
    seen = set()
    required = {"path", "split", "record_num", "type", "mammaprint_index"}
    with path.open(newline="", encoding="utf-8-sig") as stream:
        reader = csv.DictReader(stream)
        if required - set(reader.fieldnames or ()):
            raise ValueError("The MammaPrint mapping is missing required columns")
        for row in reader:
            if not row["path"] or not row["path"].strip():
                continue
            sid = Path(row["path"]).stem
            split = row["split"].strip()
            record = row["record_num"].strip()
            if sid in seen or split not in (*SPLITS, "test") or not record:
                raise ValueError(f"Invalid or duplicate mapping row for {sid}")
            seen.add(sid)
            if all_groups.setdefault(record, split) != split:
                raise ValueError(f"A record spans multiple dataset splits ({record})")
            if split not in expected or sid not in expected[split]:
                continue
            raw = row["type"].strip().lower()
            value = float(row["mammaprint_index"])
            if raw not in ("a luminal", "b luminal") or not np.isfinite(value):
                raise ValueError(
                    f"Missing or invalid historical development label for {sid}"
                )
            label = int(raw == "a luminal")
            if label != int(value >= 0):
                raise ValueError(
                    f"Historical class and recorded index sign disagree for {sid}"
                )
            entries[sid] = (split, record, label, value)
    for split, ids in expected.items():
        if missing := ids - {sid for sid, row in entries.items() if row[0] == split}:
            raise ValueError(f"{split} mapping is missing {len(missing)} frozen slides")
    return entries


def load_reference(config: dict, scratch: Path):
    uri = config["reference_uri"]
    directory = _local_dir(uri)
    files = {}
    for name in ("manifest.json", "slide_outputs.parquet"):
        with _staged_file(uri, directory, name, None, scratch) as source:
            if file_digest(source) != config["reference_sha256"][name]:
                raise ValueError(f"Digest mismatch for reference {name}")
            files[name] = source.read_bytes()
    manifest = json.loads(files["manifest.json"])
    head = config["reference_head"]
    if (
        manifest["split"] != "val"
        or manifest["checkpoint_sha256"] != head["checkpoint_sha256"]
    ):
        raise ValueError("Reference predictions and frozen checkpoint disagree")
    w = np.asarray(head["weight"], dtype=np.float64)
    b = float(head["bias"])
    if w.shape != (WIDTH,) or not np.isfinite(w).all() or not np.isfinite(b):
        raise ValueError("Malformed archived linear head")
    table = pq.read_table(
        pa.BufferReader(files["slide_outputs.parquet"]),
        columns=["slide_id", "target", "label", "original_raw"],
    )
    rows = table.to_pylist()
    predictions = {r["slide_id"]: (r["label"], r["original_raw"]) for r in rows}
    if len(predictions) != len(rows) or any(
        row["target"] != "luminal_a_probability" for row in rows
    ):
        raise ValueError(
            "Expected one frozen Luminal A prediction per validation slide"
        )
    if not all(
        label in (0, 1) and np.isfinite(logit) for label, logit in predictions.values()
    ):
        raise ValueError("Malformed frozen validation prediction")
    return set(manifest["corpus"]["slides"]), predictions, w, b


def design(arm: str, features: np.ndarray, fit: np.ndarray, evaluate: np.ndarray):
    if arm != "separate":
        index = 0 if arm == "cm5" else 1
        return features[fit, index], features[evaluate, index]
    context = features[:, 2]
    available = ~np.isnan(context[:, 0])
    known = context[fit[available[fit]]]
    if len(known) == 0:
        raise ValueError("A training fold has no slides with context")
    center = known.mean(axis=0)

    def combine(indices):
        joined = np.where(available[indices, None], context[indices], center)
        return np.concatenate([features[indices, 0], joined], axis=1)

    return combine(fit), combine(evaluate)


def fit_model(x, y, penalty):
    scaler = StandardScaler().fit(x)
    model = LogisticRegression(C=penalty, solver="lbfgs", max_iter=1500).fit(
        scaler.transform(x), y
    )
    if model.n_iter_.max() >= model.max_iter:
        raise ValueError(f"Logistic regression did not converge (C={penalty})")
    return scaler, model


def evaluate(features, labels, splits, records):
    train, val = (np.flatnonzero(splits == split) for split in SPLITS)
    cv = StratifiedGroupKFold(n_splits=5, shuffle=True, random_state=SEED)
    folds = [
        (train[a], train[b])
        for a, b in cv.split(train, labels[train], groups=records[train])
    ]
    for fit, holdout in folds:
        if (
            len(np.unique(labels[fit])) != 2
            or len(np.unique(labels[holdout])) != 2
            or set(records[fit]) & set(records[holdout])
        ):
            raise ValueError(
                "A grouped training fold is missing a class or leaks records"
            )
    scores, models, cv_rows = {}, {}, []
    ledger = np.full(len(labels), -1)
    for i, (_, holdout) in enumerate(folds):
        ledger[holdout] = i
    if (ledger[train] < 0).any():
        raise ValueError("Grouped training folds did not cover all training slides")
    for arm in ARMS:
        means = []
        for penalty in PENALTIES:
            fold_scores = []
            for i, (fit, holdout) in enumerate(folds):
                x, z = design(arm, features, fit, holdout)
                scaler, model = fit_model(x, labels[fit], penalty)
                score = balanced_accuracy_score(
                    labels[holdout], model.predict(scaler.transform(z))
                )
                cv_rows.append((arm, penalty, i, float(score)))
                fold_scores.append(score)
            means.append(np.mean(fold_scores))
        best = PENALTIES[int(np.argmax(means))]
        x, z = design(arm, features, train, val)
        scaler, model = fit_model(x, labels[train], best)
        scores[arm] = model.predict_proba(scaler.transform(z))[:, 1]
        models[arm] = (best, scaler, model)
    return val, scores, models, cv_rows, ledger


def metrics(y, p, reference=None):
    pred = p >= 0.5
    a, b = y == 1, y == 0
    row = {
        "slides": len(y),
        "A_recall": float(pred[a].mean()) if a.any() else None,
        "B_recall": float((~pred[b]).mean()) if b.any() else None,
        "balanced_accuracy": float(balanced_accuracy_score(y, pred))
        if a.any() and b.any()
        else None,
        "AUROC": float(roc_auc_score(y, p)) if a.any() and b.any() else None,
        "Brier": float(brier_score_loss(y, p)) if len(y) else None,
        "A_to_B": int((a & ~pred).sum()),
        "B_to_A": int((b & pred).sum()),
    }
    if reference is not None:
        old = reference >= 0.5
        row["fixed"] = int(((old != y) & (pred == y)).sum())
        row["introduced"] = int(((old == y) & (pred != y)).sum())
    return row


def write_csv(path, columns, rows):
    with path.open("w", newline="", encoding="utf-8") as stream:
        writer = csv.writer(stream)
        writer.writerow(columns)
        writer.writerows(rows)


def summarize(scores, y, index):
    strata = {
        "all": np.ones(len(y), dtype=bool),
        "below_0.15": np.abs(index) < 0.15,
        "0.15_to_0.30": (np.abs(index) >= 0.15) & (np.abs(index) < 0.30),
        "at_least_0.30": np.abs(index) >= 0.30,
    }
    return {
        bucket: {
            arm: metrics(y[use], p[use], scores["cm5"][use])
            for arm, p in scores.items()
        }
        for bucket, use in strata.items()
    }


def compare(scores, y, records):
    groups = [np.flatnonzero(records == record) for record in np.unique(records)]
    rng = np.random.default_rng(SEED)
    draws = []
    for _ in range(2000):
        rows = np.concatenate(
            [groups[i] for i in rng.integers(len(groups), size=len(groups))]
        )
        if np.unique(y[rows]).size == 2:
            draws.append(rows)
    output = {}
    correct = {arm: (p >= 0.5) == y for arm, p in scores.items()}

    def balanced_delta(delta, rows):
        return (delta[rows][y[rows] == 0].mean() + delta[rows][y[rows] == 1].mean()) / 2

    for arm, base in (("union", "cm5"), ("separate", "cm5"), ("separate", "union")):
        delta = correct[arm].astype(float) - correct[base]
        interval = np.quantile(
            [balanced_delta(delta, rows) for rows in draws], (0.025, 0.975)
        )
        output[f"{arm}_minus_{base}"] = {
            "balanced_accuracy_delta": float(balanced_delta(delta, np.arange(len(y)))),
            "record_bootstrap_95": interval.tolist(),
            "fixed": int((delta > 0).sum()),
            "introduced": int((delta < 0).sum()),
        }
    return output


def run(config_path: Path, mapping: Path, output: Path, scratch: Path) -> None:
    config = json.loads(config_path.read_text())
    output.mkdir(mode=0o700, parents=True, exist_ok=False)
    checksum = file_digest(mapping)
    train_ids, reference, w, b = load_reference(config, scratch)
    expected = {"train": train_ids, "val": set(reference)}
    entries = load_mapping(mapping, expected)
    if train_ids & set(reference):
        raise ValueError("Frozen training and validation overlap")
    feature_rows, count_rows = [], []
    ids = sorted(entries, key=lambda slide: (entries[slide][0] != "val", slide))
    archives = {}
    inventory_notes = {}
    for split in SPLITS:
        for variant in ("cm5", "tissue"):
            uri = config["sources"][split][variant]
            local = _local_dir(uri)
            inventory = _list_files(uri, local)
            if expected[split] - set(inventory):
                raise ValueError(
                    f"A {split}/{variant} archive is missing frozen slides"
                )
            archives[(split, variant)] = uri, local, inventory
            key = f"{split}/{variant}"
            inventory_notes[key] = {
                "files": len(inventory),
                "bytes": sum((entry["bytes"] or 0) for entry in inventory.values()),
                "outside_frozen_roster": sorted(set(inventory) - expected[split]),
            }
        if set(archives[(split, "cm5")][2]) != set(archives[(split, "tissue")][2]):
            raise ValueError(
                f"The two {split} embedding archives have different slide inventories"
            )
    write_json(
        output / "inputs.json",
        {
            "mapping_sha256": checksum,
            "archives": inventory_notes,
            "sources": config["sources"],
            "reference_uri": config["reference_uri"],
            "reference_sha256": config["reference_sha256"],
            "checkpoint_sha256": config["reference_head"]["checkpoint_sha256"],
            "reference_slide_counts": {
                split: len(roster) for split, roster in expected.items()
            },
            "context_radius_l3": RADIUS,
        },
    )
    print(
        "Frozen development cohort",
        {split: len(roster) for split, roster in expected.items()},
        flush=True,
    )
    worst_z = 0.0
    for i, sid in enumerate(ids, 1):
        split, _, label, _ = entries[sid]
        bags = []
        for variant in ("cm5", "tissue"):
            uri, directory, inventory = archives[(split, variant)]
            info = inventory[sid]
            with _staged_file(
                uri, directory, info["name"], info["bytes"], scratch
            ) as local:
                bags.append(load_bag(local))
        try:
            vectors, counts = pool(*bags)
        except ValueError as exc:
            raise ValueError(f"{sid}: {exc}") from exc
        if split == "val":
            expected_label, z = reference[sid]
            delta = abs(float(vectors[0] @ w + b) - z)
            if label != expected_label or delta > 4e-5:
                raise ValueError(
                    f"{sid}: archived validation label or frozen logit failed parity (error {delta:.8g})"
                )
            worst_z = max(worst_z, delta)
        feature_rows.append(vectors)
        count_rows.append(counts)
        if i % 100 == 0 or i == len(ids):
            print(f"Pooled {i}/{len(ids)} slides", flush=True)
    if file_digest(mapping) != checksum:
        raise ValueError("The label mapping changed during preparation")
    features = np.asarray(feature_rows, dtype=np.float32)
    split, records, labels, index = map(
        np.asarray, zip(*(entries[sid] for sid in ids), strict=True)
    )
    counts = np.asarray(count_rows)
    columns = {
        "slide_id": ids,
        "split": split,
        "record_num": records,
        "label": labels,
        "recorded_index": index,
        "cm5_tiles": counts[:, 0],
        "tissue_tiles": counts[:, 1],
        "context_tiles": counts[:, 2],
    }
    for i, key in enumerate(("cm5_mean", "union_mean", "context_mean")):
        columns[key] = pa.FixedSizeListArray.from_arrays(
            pa.array(features[:, i].ravel()), WIDTH
        )
    pq.write_table(pa.table(columns), output / "features.parquet", compression="zstd")
    print(
        f"Frozen validation parity passed (max logit difference {worst_z:.3g}). Fitting three arms.",
        flush=True,
    )
    with threadpool_limits(4):
        validation, scores, models, cv_rows, ledger = evaluate(
            features, labels, split, records
        )
    write_csv(
        output / "training_cv.csv", ["arm", "C", "fold", "balanced_accuracy"], cv_rows
    )
    write_csv(
        output / "training_folds.csv",
        ["slide_id", "record_num", "fold"],
        (
            (sid, record, fold)
            for sid, record, fold in zip(ids, records, ledger, strict=True)
            if fold >= 0
        ),
    )
    write_csv(
        output / "validation_predictions.csv",
        ["slide_id", "label", "recorded_index", "context_tiles", *ARMS],
        (
            (
                ids[i],
                labels[i],
                index[i],
                counts[i, 2],
                *(scores[arm][j] for arm in ARMS),
            )
            for j, i in enumerate(validation)
        ),
    )
    arrays = {}
    for arm, (_, scaler, model) in models.items():
        arrays |= {
            f"{arm}_scale": scaler.scale_,
            f"{arm}_center": scaler.mean_,
            f"{arm}_weight": model.coef_[0],
            f"{arm}_bias": model.intercept_[0],
        }
    context_train = features[split == "train", 2]
    arrays["separate_missing_context"] = context_train[
        ~np.isnan(context_train[:, 0])
    ].mean(axis=0)
    np.savez_compressed(output / "models.npz", **arrays)
    result = {
        "counts": {name: int((split == name).sum()) for name in SPLITS},
        "empty_context": {
            name: int(((counts[:, 2] == 0) & (split == name)).sum()) for name in SPLITS
        },
        "checkpoint_validation_max_logit_error": worst_z,
        "chosen_C": {arm: model[0] for arm, model in models.items()},
        "validation": summarize(scores, labels[validation], index[validation]),
        "paired_validation": compare(scores, labels[validation], records[validation]),
    }
    write_json(output / "results.json", result)
    lines = [
        "# L3 context development comparison",
        "",
        "All arms use the same validation slides and a threshold of P(A) = 0.5.",
        "",
        "| Arm | Balanced accuracy | A recall | B recall | AUROC | Brier |",
        "| --- | ---: | ---: | ---: | ---: | ---: |",
    ]
    for name, row in result["validation"]["all"].items():
        lines.append(
            f"| {name} | {row['balanced_accuracy']:.2%} | {row['A_recall']:.2%} | {row['B_recall']:.2%} | {row['AUROC']:.4f} | {row['Brier']:.4f} |"
        )
    lines.extend(
        [
            "",
            "Paired changes in balanced accuracy with record-bootstrap 95% intervals.",
            "",
        ]
    )
    for name, row in result["paired_validation"].items():
        lo, hi = row["record_bootstrap_95"]
        lines.append(
            f"- {name.replace('_', ' ')} {row['balanced_accuracy_delta']:+.2%} ({lo:+.2%} to {hi:+.2%}), {row['fixed']} fixed and {row['introduced']} introduced."
        )
    lines.extend(
        [
            "",
            "The recorded-index strata and per-slide predictions are in `results.json` and `validation_predictions.csv`.",
        ]
    )
    (output / "report.md").write_text("\n".join(lines) + "\n")
    print(json.dumps(result["validation"]["all"], indent=2), flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, required=True)
    parser.add_argument("--mapping", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--scratch", type=Path, required=True)
    args = parser.parse_args()
    run(args.config, args.mapping, args.output, args.scratch)


if __name__ == "__main__":
    main()
