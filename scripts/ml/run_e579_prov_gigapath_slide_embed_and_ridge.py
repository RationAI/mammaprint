"""Run frozen Prov-GigaPath LongNet slide inference and ridge evaluation (E579 / I12).

Order of work:
1. Custody & E563 replay: verify E563 manifest/artifacts and replay E563 grouped OOF
   and descriptive validation scores to 1e-10.
2. Verify all 4 E573 Prov-GigaPath tile-embedding shard manifests, per-slide SHA-256
   digests, 1,536-dim float32 schemas, per-slide tile counts against E563, and
   per-split coordinate digests against the E562 residual90 witness.
3. Run frozen ``gigapath_slide_enc12l768d`` (pinned HF SHA
   ``64f9e26c15019f2d4f6d9113c6822f88bb16b01b``) over each development slide's
   Prov-GigaPath tile bag and rescaled 256-px coordinates (``all_layer_embed=True``),
   recording ``layer_5_cls`` (768), ``layer_11_cls`` (768), ``layer_5_11_cls`` (1,536),
   and exact float64-accumulated ``tile_mean`` (1,536) in one pass.
4. Publish ``slide_embeddings/slide_embeddings.parquet`` and ``metadata/manifest.json``
   to MLflow experiment 3 for the E579 derived dataset card.
5. Score all prespecified E579 arms under the exact E563 normalized alpha-1 ridge
   and paired 2,000-draw family bootstrap (seed 20261205):
   - Primary 1: ``gigapath_layer11_cls`` vs ``e563`` (and within-GigaPath vs ``gigapath_tile_mean``)
   - Primary 2: ``h1_plus_gigapath_layer11_cls`` vs ``e563``
   - Secondary: ``gigapath_layer5_11_cls`` vs ``e563`` (and vs ``gigapath_tile_mean``),
     plus ``h1_plus_gigapath_layer5_11_cls`` vs ``e563``.

Test split is never opened. Printed aggregate holds no slide identifiers.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import os
from pathlib import Path
from tempfile import TemporaryDirectory
from time import perf_counter
from typing import Any

import numpy as np
import pyarrow as pa
import pyarrow.parquet as pq
import torch
from threadpoolctl import threadpool_limits

from preprocessing.slide_statistics import (
    _local_dir,
    _matrix,
    _staged_file,
    file_digest,
    write_json,
)
from scripts.ml.fit_magnification_mask_screen import stratified_record_draws
from scripts.ml.pool_magnification_masks import Archive, coordinates
from scripts.ml.prov_gigapath_longnet import (
    GIGAPATH_CODE_COMMIT,
    GIGAPATH_EMBED_DIM,
    GIGAPATH_HF_REVISION,
    GIGAPATH_MODEL_ARCH,
    build_prov_gigapath_slide_encoder,
    rescale_coords_to_gigapath,
)
from scripts.ml.run_e563_h1_residual90_ridge import (
    COHORTS,
    DRAWS,
    ROSTER_SHA256,
    SEED,
    SPLIT_COUNTS,
    STRIDE,
    arm_metrics,
    check_embedding_schema,
    draw_digest,
    paired_contrast,
    score_cohorts,
)
from scripts.ml.run_e573_prov_gigapath_ridge import (
    WIDTH as TILE_WIDTH,
    check_manifest as check_e573_manifest,
    coordinate_digests,
    refuse_unpublished,
)
from scripts.ml.run_e586_h1_fold_ensemble import (
    agreement,
    check_alignment,
    check_witnesses,
    development,
    load_e563,
    miss_transitions,
    replay,
)


EXPERIMENT = "E579"
EXPERIMENT_ID = "3"
WORKFLOW = "e579-l1-cm5-residual90-prov-gigapath-slide-cls"
MIN_DELTA_AUROC = 0.005
THREADS = 4

BASELINE = "e563"
TILE_MEAN = "gigapath_tile_mean"
LAYER11 = "gigapath_layer11_cls"
LAYER5_11 = "gigapath_layer5_11_cls"
H1_PLUS_L11 = "h1_plus_gigapath_layer11_cls"
H1_PLUS_L5_11 = "h1_plus_gigapath_layer5_11_cls"

CONTRASTS = {
    COHORTS[0]: (
        (LAYER11, BASELINE, "primary_slide_cls_vs_e563"),
        (LAYER11, TILE_MEAN, "primary_within_gigapath_slide_vs_tile_mean"),
        (H1_PLUS_L11, BASELINE, "primary_h1_concat_slide_cls_vs_e563"),
        (LAYER5_11, BASELINE, "secondary_layer5_11_vs_e563"),
        (LAYER5_11, TILE_MEAN, "secondary_layer5_11_vs_tile_mean"),
        (H1_PLUS_L5_11, BASELINE, "secondary_h1_concat_layer5_11_vs_e563"),
    ),
    COHORTS[1]: (
        (LAYER11, BASELINE, "descriptive_slide_cls_vs_e563"),
        (LAYER11, TILE_MEAN, "descriptive_within_gigapath_slide_vs_tile_mean"),
        (H1_PLUS_L11, BASELINE, "descriptive_h1_concat_slide_cls_vs_e563"),
        (LAYER5_11, BASELINE, "descriptive_layer5_11_vs_e563"),
        (H1_PLUS_L5_11, BASELINE, "descriptive_h1_concat_layer5_11_vs_e563"),
    ),
}


def _extract_layer_cls(outputs: Any, layer_idx: int) -> np.ndarray:
    if not isinstance(outputs, (list, tuple)) or len(outputs) <= layer_idx:
        raise ValueError(
            f"Expected all_layer_embed list of length > {layer_idx}, got {type(outputs)}"
        )
    vec = outputs[layer_idx]
    if vec.ndim == 3:
        vec = vec[:, 0, :]
    vec = vec.squeeze(0).detach().float().cpu().numpy()
    if vec.ndim != 1 or not np.isfinite(vec).all():
        raise ValueError(f"Nonfinite or malformed layer-{layer_idx} CLS embedding")
    return vec.astype(np.float32)


def verify_and_index_shards(shards: dict, roster: dict, scratch: Path):
    """Verify all E573 shard manifests and return per-slide archive ownership."""
    owners: dict[str, tuple[Archive, dict]] = {}
    receipts: dict[str, dict] = {}
    for shard, base in sorted(shards.items(), key=lambda item: int(item[0])):
        meta = f"{base}/metadata"
        with _staged_file(
            meta, _local_dir(meta), "shard_manifest.json", None, scratch
        ) as path:
            manifest = json.loads(path.read_bytes())
            manifest_sha = file_digest(path)
        check_e573_manifest(manifest, shard, len(shards))
        archive = Archive.open(f"{base}/embeddings")
        rows = {row["slide_id"]: row for row in manifest["slides"]}
        if set(archive.files) != set(rows) or any(
            archive.files[s]["bytes"] != rows[s]["bytes"] for s in rows
        ):
            raise ValueError("An E573 shard listing differs from its manifest")
        for slide, row in rows.items():
            if (
                slide in owners
                or slide not in roster
                or row["split"] != roster[slide]["split"]
            ):
                raise ValueError(
                    "E573 shard slides overlap or leave the development roster"
                )
            owners[slide] = (archive, row)
        receipts[shard] = {
            "slides": len(rows),
            "tiles": sum(row["tiles"] for row in rows.values()),
            "bytes": sum(row["bytes"] for row in rows.values()),
            "shard_manifest_sha256": manifest_sha,
        }
    if set(owners) != set(roster):
        raise ValueError("E573 shards do not cover the development roster")
    return owners, receipts


@torch.inference_mode()
def extract_slide_embeddings(
    model: torch.nn.Module,
    embed_dim: int,
    ids: np.ndarray,
    owners: dict[str, tuple[Archive, dict]],
    scratch: Path,
    *,
    device: torch.device,
    use_amp: bool,
):
    """Run frozen LongNet over every development slide bag in roster order."""
    model.eval()
    n = len(ids)
    layer11 = np.empty((n, embed_dim), dtype=np.float32)
    layer5 = np.empty((n, embed_dim), dtype=np.float32)
    tile_means = np.empty((n, TILE_WIDTH), dtype=np.float32)
    counts = np.empty(n, dtype=np.int64)
    xy_by_slide: dict[str, np.ndarray] = {}
    coord_hashes: list[str] = []

    for pos, raw_id in enumerate(ids):
        slide = str(raw_id)
        archive, row = owners[slide]
        info = archive.files[slide]
        with _staged_file(
            archive.uri, archive.directory, info["name"], info["bytes"], scratch
        ) as path:
            if file_digest(path) != row["sha256"]:
                raise ValueError("An E573 bag differs from its shard manifest")
            table = pq.read_table(path, columns=["x", "y", "embedding"])
            check_embedding_schema(table.schema, TILE_WIDTH)
            xy = coordinates(table, STRIDE, "E573 bag")
            if len(xy) != row["tiles"] or not len(xy):
                raise ValueError("An E573 bag tile count differs from its manifest")
            vectors = _matrix(table["embedding"].combine_chunks(), TILE_WIDTH)
            if not np.isfinite(vectors).all():
                raise ValueError("Nonfinite E573 tile features")

        sorted_xy = xy[np.lexsort((xy[:, 1], xy[:, 0]))]
        xy_by_slide[slide] = sorted_xy
        counts[pos] = len(xy)
        coord_hashes.append(
            hashlib.sha256(sorted_xy.astype("<i8", copy=False).tobytes()).hexdigest()
        )
        tile_means[pos] = (vectors.sum(axis=0, dtype=np.float64) / len(xy)).astype(
            np.float32
        )

        rescaled_xy = rescale_coords_to_gigapath(xy)
        x_t = (
            torch.from_numpy(np.array(vectors, dtype=np.float32, copy=True))
            .unsqueeze(0)
            .to(device, non_blocking=(device.type == "cuda"))
        )
        c_t = (
            torch.from_numpy(np.array(rescaled_xy, dtype=np.float32, copy=True))
            .unsqueeze(0)
            .to(device, non_blocking=(device.type == "cuda"))
        )
        with torch.amp.autocast(
            device_type=device.type,
            dtype=torch.float16,
            enabled=use_amp and device.type == "cuda",
        ):
            all_outs = model(x_t, c_t, all_layer_embed=True)
        layer5[pos] = _extract_layer_cls(all_outs, 5)
        layer11[pos] = _extract_layer_cls(all_outs, 11)

        if (pos + 1) % 100 == 0 or pos + 1 == n:
            print(f"Encoded {pos + 1}/{n} slides with frozen LongNet.", flush=True)

    return layer11, layer5, tile_means, counts, xy_by_slide, coord_hashes


def slide_embeddings_table(
    ids: np.ndarray,
    splits: np.ndarray,
    counts: np.ndarray,
    coord_hashes: list[str],
    layer11: np.ndarray,
    layer5: np.ndarray,
    tile_means: np.ndarray,
) -> pa.Table:
    dim = layer11.shape[1]
    l5_11 = np.concatenate([layer5, layer11], axis=1)
    schema = pa.schema(
        [
            ("slide_id", pa.string()),
            ("split", pa.string()),
            ("tile_count", pa.int64()),
            ("coordinates_sha256", pa.string()),
            ("layer_11_cls", pa.list_(pa.float32(), dim)),
            ("layer_5_cls", pa.list_(pa.float32(), dim)),
            ("layer_5_11_cls", pa.list_(pa.float32(), 2 * dim)),
            ("tile_mean", pa.list_(pa.float32(), TILE_WIDTH)),
        ]
    )
    return pa.table(
        {
            "slide_id": [str(s) for s in ids],
            "split": [str(sp) for sp in splits],
            "tile_count": counts,
            "coordinates_sha256": coord_hashes,
            "layer_11_cls": pa.FixedSizeListArray.from_arrays(
                pa.array(layer11.ravel()), dim
            ),
            "layer_5_cls": pa.FixedSizeListArray.from_arrays(
                pa.array(layer5.ravel()), dim
            ),
            "layer_5_11_cls": pa.FixedSizeListArray.from_arrays(
                pa.array(l5_11.ravel()), 2 * dim
            ),
            "tile_mean": pa.FixedSizeListArray.from_arrays(
                pa.array(tile_means.ravel()), TILE_WIDTH
            ),
        },
        schema=schema,
    )


def decision(contrast: dict) -> dict:
    gain = (
        contrast["delta_auroc"] >= MIN_DELTA_AUROC and contrast["delta_auroc_ci"][0] > 0
    )
    mae_not_worse = contrast["delta_index_mae_ci"][1] <= 0
    no_miss_rise = contrast["delta_strong_high_risk_misses"] <= 0
    return {
        "min_delta_auroc": MIN_DELTA_AUROC,
        "auroc_gain_with_ci_above_zero": bool(gain),
        "index_mae_upper_bound_not_above_zero": bool(mae_not_worse),
        "no_strong_high_risk_miss_increase": bool(no_miss_rise),
        "go": bool(gain and mae_not_worse and no_miss_rise),
    }


def report(cohort, target, families, scores, expected_draws):
    draws = stratified_record_draws(target >= 0, families, DRAWS, SEED)
    if draw_digest(draws) != expected_draws:
        raise ValueError(f"The {cohort} bootstrap draws differ from E563")
    contrasts = {}
    for candidate, baseline, role in CONTRASTS[cohort]:
        contrasts[f"{candidate}_minus_{baseline}"] = (
            {"role": role}
            | paired_contrast(target, scores[candidate], scores[baseline], draws)
            | miss_transitions(target, scores[candidate], scores[baseline])
            | {"score_agreement": agreement(scores[candidate], scores[baseline])}
        )
    return {
        "cohort": cohort,
        "slides": len(target),
        "families": len(set(families)),
        "bootstrap_draw_sha256": expected_draws,
        "arm_metrics": {arm: arm_metrics(target, s) for arm, s in scores.items()},
        "contrasts": contrasts,
    }


def publish_mlflow_embeddings(
    client,
    parquet_path: Path,
    manifest_payload: dict,
    work: Path,
) -> str:
    tags = {
        "workflow": WORKFLOW,
        "experiment": EXPERIMENT,
        "model_id": "prov-gigapath/prov-gigapath",
        "encoder_revision": GIGAPATH_HF_REVISION,
        "code_commit": GIGAPATH_CODE_COMMIT,
        "architecture": GIGAPATH_MODEL_ARCH,
        "roster_sha256": ROSTER_SHA256,
    }
    run = client.create_run(
        EXPERIMENT_ID,
        tags=tags,
        run_name="E579 frozen Prov-GigaPath LongNet slide embeddings (L1 CM5 residual90)",
    )
    run_id = run.info.run_id
    try:
        client.log_artifact(run_id, str(parquet_path), artifact_path="slide_embeddings")
        manifest_path = work / "slide_embeddings_manifest.json"
        write_json(manifest_path, manifest_payload)
        client.log_artifact(run_id, str(manifest_path), artifact_path="metadata")
        client.set_terminated(run_id, status="FINISHED")
    except Exception:
        client.set_terminated(run_id, status="FAILED")
        raise
    return run_id


def run(
    config: dict,
    output: Path,
    scratch: Path,
    *,
    weights_path: Path | None = None,
    device: str = "cuda:0",
    use_amp: bool = True,
    client=None,
    encoder_factory=None,
) -> dict:
    if output.exists() or not output.parent.is_dir() or not scratch.is_dir():
        raise ValueError(
            "Use a new output and an existing parent and scratch directory"
        )
    refuse_unpublished(config["embeddings"]["shards"])
    started = perf_counter()
    target_device = torch.device(device)
    if target_device.type == "cuda" and not torch.cuda.is_available():
        raise ValueError("CUDA is unavailable in this allocation")
    if client is None:
        from mlflow import MlflowClient

        client = MlflowClient()

    ids, target, folds, families, train, val = development(config)
    pooled, predictions, saved, receipts = load_e563(
        config["e563"], config["data_mapping"]["sha256"]
    )
    witnesses = config["witnesses"]
    check_witnesses(saved, witnesses, config["e563"]["head_sha256"])
    check_alignment(ids, train, val, pooled, predictions)

    slides = [str(s) for s in ids]
    splits = np.full(len(ids), "train", dtype=object)
    splits[val] = "val"
    roster = {s: {"split": sp} for s, sp in zip(slides, splits, strict=True)}

    owners, shard_receipts = verify_and_index_shards(
        config["embeddings"]["shards"], roster, scratch
    )

    if encoder_factory is not None:
        model, embed_dim = encoder_factory(target_device)
    else:
        model, embed_dim = build_prov_gigapath_slide_encoder(
            model_name=GIGAPATH_MODEL_ARCH,
            in_chans=TILE_WIDTH,
            drop_path_rate=0.0,
            dropout=0.0,
            weights_path=weights_path,
        )
        model = model.to(target_device)

    layer11, layer5, tile_means, counts, xy_by_slide, coord_hashes = (
        extract_slide_embeddings(
            model,
            embed_dim,
            ids,
            owners,
            scratch,
            device=target_device,
            use_amp=use_amp,
        )
    )
    del model
    if target_device.type == "cuda":
        torch.cuda.empty_cache()

    if not np.array_equal(counts, pooled["counts"]):
        raise ValueError("E579 per-slide tile counts differ from E563")
    witness = coordinate_digests(slides, splits, xy_by_slide)
    if witness != config["coordinates"]:
        raise ValueError("E579 coordinates differ from the residual90 witness")

    layer5_11 = np.concatenate([layer5, layer11], axis=1)
    h1_plus_l11 = np.concatenate([pooled["features"], layer11], axis=1)
    h1_plus_l5_11 = np.concatenate([pooled["features"], layer5_11], axis=1)

    with threadpool_limits(limits=THREADS, user_api="blas"):
        baseline, replayed = replay(
            pooled["features"],
            target,
            families,
            folds,
            train,
            val,
            predictions,
            witnesses,
        )
        cohorts = {cohort: {BASELINE: baseline[cohort]} for cohort in COHORTS}
        for arm, matrix in (
            (TILE_MEAN, tile_means),
            (LAYER11, layer11),
            (LAYER5_11, layer5_11),
            (H1_PLUS_L11, h1_plus_l11),
            (H1_PLUS_L5_11, h1_plus_l5_11),
        ):
            for cohort, scores in score_cohorts(
                matrix, target, families, folds, train, val
            ).items():
                cohorts[cohort][arm] = scores

    results = {}
    for cohort, rows in zip(COHORTS, (train, val), strict=True):
        results[cohort] = report(
            cohort,
            target[rows],
            families[rows],
            cohorts[cohort],
            witnesses[cohort]["bootstrap_draw_sha256"],
        )
    primary = results[COHORTS[0]]
    primary["decisions"] = {
        "slide_cls_alone": decision(primary["contrasts"][f"{LAYER11}_minus_{BASELINE}"]),
        "h1_concat_slide_cls": decision(
            primary["contrasts"][f"{H1_PLUS_L11}_minus_{BASELINE}"]
        ),
    }

    with TemporaryDirectory(prefix=".e579-", dir=output.parent) as temp:
        stage = Path(temp) / "result"
        stage.mkdir(mode=0o700)
        parquet_path = stage / "slide_embeddings.private.parquet"
        pq.write_table(
            slide_embeddings_table(
                ids, splits, counts, coord_hashes, layer11, layer5, tile_means
            ),
            parquet_path,
        )
        parquet_sha = file_digest(parquet_path)
        mlflow_run_id = publish_mlflow_embeddings(
            client,
            parquet_path,
            {
                "experiment": EXPERIMENT,
                "workflow": WORKFLOW,
                "model_id": "prov-gigapath/prov-gigapath",
                "encoder_revision": GIGAPATH_HF_REVISION,
                "code_commit": GIGAPATH_CODE_COMMIT,
                "architecture": GIGAPATH_MODEL_ARCH,
                "coord_rescaling": "round(xy_224 * 256 / 224)",
                "embed_dim": embed_dim,
                "slides": {
                    "train": int(SPLIT_COUNTS["train"]),
                    "val": int(SPLIT_COUNTS["val"]),
                },
                "residual90_coordinates": witness,
                "tile_card_sha256": config["embeddings"]["card_sha256"],
                "slide_embeddings_parquet_sha256": parquet_sha,
            },
            stage,
        )

        aggregate = {
            "experiment": EXPERIMENT,
            "recipe": "frozen gigapath_slide_enc12l768d CLS + normalized ridge alpha 1",
            "baseline": "E563 h1_residual90 (H-optimus-1 CLS, 1,536 values)",
            "encoder_revision": GIGAPATH_HF_REVISION,
            "code_commit": GIGAPATH_CODE_COMMIT,
            "architecture": GIGAPATH_MODEL_ARCH,
            "embed_dim": embed_dim,
            "mlflow_run_id": mlflow_run_id,
            "mlflow_slide_embeddings_uri": (
                f"mlflow-artifacts:/{EXPERIMENT_ID}/{mlflow_run_id}/artifacts/slide_embeddings"
            ),
            "paired_family_bootstrap_draws": DRAWS,
            "paired_family_bootstrap_seed": SEED,
            "e563_inputs": receipts,
            "embedding_shards": shard_receipts,
            "test_inputs": [],
            "e563_replay": replayed,
            "residual90_coordinates": witness,
            "primary_cohort": COHORTS[0],
            "cohorts": results,
            "elapsed_seconds": perf_counter() - started,
        }
        np.savez_compressed(
            stage / "predictions.private.npz",
            train_ids=ids[train],
            val_ids=ids[val],
            **{
                f"{arm}__{cohort}": scores
                for cohort, per in cohorts.items()
                for arm, scores in per.items()
            },
        )
        write_json(stage / "aggregate.json", aggregate)
        write_json(
            stage / "manifest.json",
            {
                "experiment": EXPERIMENT,
                "mlflow_run_id": mlflow_run_id,
                "roster_sha256": ROSTER_SHA256,
                "mapping_sha256": config["data_mapping"]["sha256"],
                "embedding_card_sha256": config["embeddings"]["card_sha256"],
                "artifacts": {p.name: file_digest(p) for p in sorted(stage.iterdir())},
            },
        )
        aggregate["manifest_sha256"] = file_digest(stage / "manifest.json")
        stage.rename(output)
    return aggregate


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--scratch", type=Path, required=True)
    parser.add_argument("--weights-path", type=Path, default=None)
    parser.add_argument("--device", default="cuda:0")
    args = parser.parse_args()
    os.umask(0o077)
    aggregate = run(
        json.loads(args.config.read_bytes()),
        args.output,
        args.scratch,
        weights_path=args.weights_path,
        device=args.device,
    )
    print(json.dumps(aggregate, allow_nan=False, sort_keys=True), flush=True)


if __name__ == "__main__":
    main()
