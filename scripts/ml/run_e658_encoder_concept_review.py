"""Fit historical K16 semi-NMF and review a matched mean-pooled ridge."""

import argparse
import json
import os
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np
import pandas as pd
import pyarrow as pa
import pyarrow.parquet as pq
from sklearn.metrics import roc_auc_score
from threadpoolctl import threadpool_limits

from preprocessing.slide_statistics import file_digest, write_json
from scripts.ml.e595_ridge_core import arm_metrics, purged_indices
from scripts.ml.panther_core import load_dev_cohort
from scripts.ml.run_e613_h1_concept_contributions import (
    dictionary_slides,
    partition_heads,
    sample_rows,
)
from scripts.ml.run_e613_h1_concept_review_packet import CM5_SELECTION_DIGEST
from scripts.ml.run_e628_h1_panther_epithelial_fcos import RESIDUAL_COORDINATES
from scripts.ml.run_e642_e636_test_inference import mark
from scripts.ml.run_e647_h1_concept_naming import (
    EXAMPLES,
    K,
    effects,
    fit_dictionary,
    naming_html,
    representative_images,
)
from scripts.ml.run_e655_encoder_prototype_review import (
    FIT_SLIDES,
    THREADS,
    open_sources,
    verified_bags,
)


EXPERIMENT = "E658"
REPLAY_TOLERANCE = {"auroc": 1e-10, "index_mae": 1e-7}


def fit_on_training(protocol, bags, fit_slides, features, positions):
    """Pool all training bags and hold only the seeded dictionary sample in RAM."""
    sample_slides = set(dictionary_slides(fit_slides))
    sample = {}
    for slide, vectors, xy in bags:
        features[positions[slide]] = vectors.mean(axis=0, dtype=np.float64)
        if slide in sample_slides:
            rows = sample_rows(slide, xy)
            sample[slide] = (xy[rows], vectors[rows], None)
    # E647's deterministic sampler returns all rows of these already capped bags,
    # in the same coordinate order. Pop each sample as the historical worker reads it.
    return fit_dictionary(protocol, sample.pop, fit_slides)


def encode_validation(bags, dictionary, features, positions):
    keys, codes = [], []
    for slide, vectors, xy in bags:
        features[positions[slide]] = vectors.mean(axis=0, dtype=np.float64)
        code = dictionary.encode(vectors)
        if not np.isfinite(code).all() or np.any(code < 0):
            raise ValueError("Validation coefficients must be finite and nonnegative")
        keys.append(pd.DataFrame({"slide_id": slide, "x": xy[:, 0], "y": xy[:, 1]}))
        codes.append(code)
    return pd.concat(keys, ignore_index=True), codes


def replay_benchmark(features, cohort, witness):
    train, val = cohort.train_idx, cohort.val_idx
    heads, _, scores, deltas = partition_heads(
        features, cohort.target, cohort.families, cohort.folds, train, val
    )
    metrics = {}
    for name, rows in (("grouped_oof_1428", train), ("validation_304", val)):
        actual = arm_metrics(cohort.target[rows], scores[name])
        if any(
            not np.isfinite(actual[key])
            or abs(actual[key] - witness[name][key]) > tolerance
            for key, tolerance in REPLAY_TOLERANCE.items()
        ):
            raise ValueError(f"Normalized ridge did not replay the {name} benchmark")
        metrics[name] = actual
    return heads[-1], scores["validation_304"], metrics, deltas


def reconstruction_fidelity(dictionary, head, codes, original, target):
    reconstructed = np.array(
        [
            head.score(dictionary.decode(code.mean(axis=0, dtype=np.float64)))
            for code in codes
        ]
    )
    error = original - reconstructed
    return {
        "index_mae": float(np.abs(error).mean()),
        "index_rmse": float(np.sqrt(np.mean(error**2))),
        "sign_agreement": float(np.mean((original >= 0) == (reconstructed >= 0))),
        "p95_absolute_error": float(np.quantile(np.abs(error), 0.95)),
        "original_sign_auroc": float(roc_auc_score(target >= 0, original)),
        "reconstructed_sign_auroc": float(roc_auc_score(target >= 0, reconstructed)),
    }


def publish(
    output,
    packet,
    protocol,
    summary,
    dictionary,
    head,
    keys,
    codes,
    selected,
    pictures,
    scales,
):
    with TemporaryDirectory(prefix=".e658-", dir=output.parent) as temp:
        stage = Path(temp) / "result"
        stage.mkdir(mode=0o700)
        np.savez(
            stage / "dictionary.npz", atoms=dictionary.dictionary, center=dictionary.mu
        )
        np.savez(
            stage / "ridge-head.private.npz",
            weights=head.weights,
            center=head.center,
            intercept=head.intercept,
        )
        table = pa.Table.from_pandas(keys, preserve_index=False).append_column(
            "coefficients",
            pa.FixedSizeListArray.from_arrays(pa.array(codes.ravel()), K),
        )
        pq.write_table(table, stage / "validation-coefficients.private.parquet")
        selected.rename_axis("report_row").to_parquet(
            stage / "representative-tiles.private.parquet"
        )
        write_json(stage / "tile-scales.json", scales)
        write_json(stage / "aggregate.json", summary)
        # Reuse the pinned review form without changing the historical E647 worker.
        html = naming_html(protocol, selected, pictures, summary)
        html = html.replace("H-optimus-1 concept naming", f"{packet} concept naming")
        html = html.replace("reconstructed E563 score", "reconstructed ridge score")
        html = html.replace('"source_run_id": "E563"', f'"source_run_id": "{packet}"')
        (stage / "naming_k16.html").write_text(html, encoding="utf-8")
        manifest = {
            "experiment": EXPERIMENT,
            "packet_code": packet,
            "dictionary_id": summary["dictionary_id"],
            "cm5_selection_digest": CM5_SELECTION_DIGEST,
            "files": {p.name: file_digest(p) for p in sorted(stage.iterdir())},
        }
        write_json(stage / "manifest.json", manifest)
        if output.exists() or output.is_symlink():
            raise FileExistsError("The protected review output already exists")
        stage.rename(output)
    return summary | {
        "manifest_sha256": file_digest(output / "manifest.json"),
        "files": manifest["files"],
    }


def run(config, output, scratch):
    import e647_concept_protocol as protocol

    if output.exists() or output.is_symlink():
        raise FileExistsError("Use a new protected output directory")
    mark(scratch, "open-development-archives")
    cohort = load_dev_cohort(config)
    train, val = cohort.train_idx, cohort.val_idx
    fit = purged_indices(cohort.families, train, val)
    if len(fit) != FIT_SLIDES:
        raise ValueError("The family-purged fit roster differs from the E649 reference")
    spec = config["archive"]
    sources = open_sources(spec, cohort.roster, scratch)
    features = np.empty((len(cohort.ids), spec["width"]), dtype=np.float32)
    positions = {slide: i for i, slide in enumerate(cohort.ids)}

    mark(scratch, "fit-training-semi-nmf")
    train_bags = verified_bags(cohort.ids[train], sources, spec, "train", scratch)
    dictionary, summary = fit_on_training(
        protocol, train_bags, cohort.ids[fit].tolist(), features, positions
    )

    mark(scratch, "encode-validation")
    validation_bags = verified_bags(cohort.ids[val], sources, spec, "val", scratch)
    keys, codes = encode_validation(validation_bags, dictionary, features, positions)

    mark(scratch, "verify-ridge-benchmark")
    head, scores, metrics, deltas = replay_benchmark(
        features, cohort, config["benchmark"]
    )
    packet = f"{EXPERIMENT}-{config['packet_code']}"
    summary.update(
        experiment=EXPERIMENT,
        packet_code=packet,
        encoder=config["encoder"],
        protocol_sha=config["protocol_sha"],
        test_inputs=[],
        fit_roster_slides=len(fit),
        review_split="val",
        validation_slides=len(val),
        validation_tiles=len(keys),
        residual90_coordinate_sha256=RESIDUAL_COORDINATES,
        mean_ridge=metrics,
        affine_replay_max_abs_delta=deltas,
        fidelity=reconstruction_fidelity(
            dictionary, head, codes, scores, cohort.target[val]
        ),
        effects=effects(protocol, codes, dictionary, head),
    )
    all_codes = np.concatenate(codes)
    selected = protocol.select_tiles(all_codes, keys, n_tiles=EXAMPLES)
    selected = selected.loc[selected["share"] > 0].reset_index(drop=True)
    if selected.empty:
        raise ValueError("No validation tiles are eligible for the naming page")

    mark(scratch, "render-review-images")
    pictures, scales = {}, {}
    for index, pair, scale in representative_images(selected, scratch):
        pictures[index], scales[int(index)] = pair, scale
    if set(pictures) != set(selected.index):
        raise ValueError("Missing representative images")
    summary["examples_per_concept"] = [
        int((selected.concept == k).sum()) for k in range(K)
    ]
    mark(scratch, "publish-review")
    return publish(
        output,
        packet,
        protocol,
        summary,
        dictionary,
        head,
        keys,
        all_codes,
        selected,
        pictures,
        scales,
    )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--scratch", type=Path, required=True)
    args = parser.parse_args()
    os.umask(0o077)
    args.scratch.mkdir(parents=True, exist_ok=True)
    with threadpool_limits(limits=THREADS):
        report = run(json.loads(args.config.read_bytes()), args.output, args.scratch)
    print(json.dumps(report, allow_nan=False))


if __name__ == "__main__":
    main()
