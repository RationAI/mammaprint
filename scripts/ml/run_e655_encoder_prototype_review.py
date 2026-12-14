"""Fit C16 PANTHER dictionaries and render blinded validation exemplars."""

import argparse
import hashlib
import json
import os
from concurrent.futures import ThreadPoolExecutor
from itertools import batched
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np
import pyarrow as pa
import pyarrow.parquet as pq
from threadpoolctl import threadpool_limits

from preprocessing.slide_statistics import (
    _local_dir,
    _matrix,
    _staged_file,
    digest,
    file_digest,
    write_json,
)
from scripts.ml.e595_ridge_core import (
    ROSTER_SHA256,
    SPLIT_COUNTS,
    STRIDE,
    check_embedding_schema,
    open_archives,
    refuse_unpublished,
)
from scripts.ml.magnification_mask_policies import load_reference_roster
from scripts.ml.panther_core import fit_prototype_models
from scripts.ml.pool_magnification_masks import Archive, coordinates
from scripts.ml.record_families import canonical_family
from scripts.ml.run_e573_prov_gigapath_ridge import check_manifest
from scripts.ml.run_e573_prov_gigapath_ridge import (
    refuse_unpublished as check_shard_uris,
)
from scripts.ml.run_e628_h1_panther_epithelial_fcos import (
    RESIDUAL_COORDINATES,
    RESIDUAL_TILES,
    subsample_tiles,
)
from scripts.ml.run_e642_e636_test_inference import mark
from scripts.ml.run_e647_h1_concept_naming import representative_images
from scripts.ml.run_e648_e636_prototype_naming import naming_html, select_examples


EXPERIMENT = "E655"
COMPONENTS = 16
THREADS = 4
FIT_SLIDES = 1427


def open_sources(spec, roster, scratch):
    """Resolve exactly one verified embedding source for every development slide."""
    if "shards" not in spec:
        if set(spec["uris"]) != set(SPLIT_COUNTS):
            raise ValueError("Exactly the train and validation archives are required")
        refuse_unpublished({"review": spec})
        archives, inventories = open_archives(spec, roster)
        if inventories != spec["inventory"]:
            raise ValueError("Development archive inventory changed")
        return {s: (archives[row["split"]], None) for s, row in roster.items()}

    shards = spec["shards"]
    check_shard_uris({shard: entry["uri"] for shard, entry in shards.items()})
    sources = {}
    for shard, entry in sorted(shards.items()):
        meta = f"{entry['uri']}/metadata"
        with _staged_file(
            meta, _local_dir(meta), "shard_manifest.json", None, scratch
        ) as path:
            if file_digest(path) != entry["sha256"]:
                raise ValueError("Prov-GigaPath shard manifest changed")
            manifest = json.loads(path.read_bytes())
        check_manifest(manifest, shard, len(shards))
        archive = Archive.open(f"{entry['uri']}/embeddings")
        rows = {row["slide_id"]: row for row in manifest["slides"]}
        if len(rows) != len(manifest["slides"]) or set(rows) != set(archive.files):
            raise ValueError("Prov-GigaPath shard membership changed")
        for slide, row in rows.items():
            if (
                slide in sources
                or slide not in roster
                or row["split"] != roster[slide]["split"]
                or row["bytes"] != archive.files[slide]["bytes"]
            ):
                raise ValueError("Unexpected or duplicate Prov-GigaPath bag")
            sources[slide] = archive, row["sha256"]
    if set(sources) != set(roster):
        raise ValueError("Prov-GigaPath shards do not cover the development roster")
    return sources


def clean_bag(table, width):
    """Apply Residual90 to parent bags and give every encoder the same tile order."""
    check_embedding_schema(table.schema, width)
    xy = coordinates(table, STRIDE, "prototype review bag")
    kept = np.arange(len(xy))
    if "residual_overlap" in table.column_names:
        residual = table["residual_overlap"].combine_chunks()
        if residual.type != pa.float64() or residual.null_count:
            raise ValueError("Expected non-null float64 residual_overlap")
        values = residual.to_numpy()
        if not np.isfinite(values).all() or ((values < 0) | (values > 1)).any():
            raise ValueError("Invalid residual overlap")
        kept = kept[values > 0.90]
    if not len(kept):
        raise ValueError("The review bag has no Residual90 tiles")
    clean_xy = xy[kept]
    ordered = kept[np.lexsort((clean_xy[:, 1], clean_xy[:, 0]))]
    return _matrix(table["embedding"].combine_chunks(), width)[ordered], xy[ordered]


def verified_bags(slides, sources, spec, split, scratch):
    columns = ["x", "y", "embedding"]
    if spec["filter_parent"]:
        columns.append("residual_overlap")

    def read(slide):
        archive, expected_sha = sources[slide]
        member = archive.files[slide]
        with _staged_file(
            archive.uri, archive.directory, member["name"], member["bytes"], scratch
        ) as path:
            if expected_sha is not None and file_digest(path) != expected_sha:
                raise ValueError("Prov-GigaPath bag checksum changed")
            with pq.ParquetFile(path) as source:
                table = source.read(columns=columns, use_threads=False)
        return clean_bag(table, spec["width"])

    witness = hashlib.sha256()
    tiles = 0
    with ThreadPoolExecutor(max_workers=THREADS) as pool:
        for batch in batched(slides, THREADS):
            for slide, (vectors, xy) in zip(batch, pool.map(read, batch), strict=True):
                tiles += len(xy)
                witness.update(np.asarray((len(xy),), dtype="<i8").tobytes())
                witness.update(xy.astype("<i8", copy=False).tobytes())
                yield slide, vectors, xy
    if (
        tiles != RESIDUAL_TILES[split]
        or witness.hexdigest() != RESIDUAL_COORDINATES[split]
    ):
        raise ValueError(
            f"{split} tile coordinates differ from the E649 Residual90 pool"
        )


def run(config, output, scratch):
    if output.exists() or output.is_symlink():
        raise FileExistsError("Use a new protected output directory")
    mark(scratch, "open-development-archives")
    roster = load_reference_roster(config)
    if roster is None or config["reference_roster"]["sha256"] != ROSTER_SHA256:
        raise ValueError("Use the pinned E649 development roster")
    splits = {
        split: [s for s in sorted(roster) if roster[s]["split"] == split]
        for split in SPLIT_COUNTS
    }
    if {split: len(slides) for split, slides in splits.items()} != SPLIT_COUNTS:
        raise ValueError("Unexpected review cohort sizes")
    families = {s: canonical_family(row["record_num"]) for s, row in roster.items()}
    val_families = {families[s] for s in splits["val"]}
    fit = {s for s in splits["train"] if families[s] not in val_families}
    if len(fit) != FIT_SLIDES:
        raise ValueError("The family-purged fit roster differs from E649")
    spec = config["archive"]
    sources = open_sources(spec, roster, scratch)

    mark(scratch, "fit-training-prototypes")
    sampled = [
        subsample_tiles(vectors, slide)
        for slide, vectors, _ in verified_bags(
            splits["train"], sources, spec, "train", scratch
        )
        if slide in fit
    ]
    model = fit_prototype_models(np.concatenate(sampled), (COMPONENTS,))[COMPONENTS]
    del sampled

    mark(scratch, "select-validation-exemplars")
    selected = select_examples(
        model,
        (
            (slide, families[slide], vectors, xy)
            for slide, vectors, xy in verified_bags(
                splits["val"], sources, spec, "val", scratch
            )
        ),
    )
    if selected.empty:
        raise ValueError("No representative tiles found")

    mark(scratch, "render-review-images")
    pictures, scales = {}, {}
    for index, pair, scale in representative_images(selected, scratch):
        pictures[index], scales[int(index)] = pair, scale
    if set(pictures) != set(selected.index):
        raise ValueError("Missing representative images")

    mark(scratch, "publish-review")
    with TemporaryDirectory(prefix=".e655-", dir=output.parent) as temp:
        stage = Path(temp) / "result"
        stage.mkdir(mode=0o700)
        dictionary = stage / "prototypes.private.npz"
        np.savez_compressed(
            dictionary,
            pca_mean=model.pca.mean_,
            pca_components=model.pca.components_,
            pca_explained_variance=model.pca.explained_variance_,
            gmm_weights=model.gmm.weights_,
            gmm_means=model.gmm.means_,
            gmm_covariances=model.gmm.covariances_,
            gmm_precisions_cholesky=model.gmm.precisions_cholesky_,
        )
        key = selected.to_dict(orient="records")
        packet_id = digest(
            {
                "dictionary": file_digest(dictionary),
                "selection": key,
                "encoder": config["encoder"],
            }
        )
        packet_name = f"{EXPERIMENT}-{config['packet_code']}"
        page = naming_html(
            selected, pictures, packet_id, components=COMPONENTS, experiment=packet_name
        )
        # Use the archived form without changing the historical E648/E649 payloads.
        page = page.replace(
            "E636 C16 prototype review", f"{packet_name} C16 prototype review"
        )
        (stage / "naming_c16.html").write_text(page, encoding="utf-8")
        write_json(
            stage / "representatives.private.json", {"rows": key, "tile_scales": scales}
        )
        report = {
            "experiment": EXPERIMENT,
            "encoder": config["encoder"],
            "packet_id": packet_id,
            "packet_code": config["packet_code"],
            "fit_slides": len(fit),
            "gmm_converged": bool(model.gmm.converged_),
            "gmm_iterations": int(model.gmm.n_iter_),
            "review_split": "val",
            "review_slides": len(splits["val"]),
            "examples_per_prototype": [
                int((selected.prototype == c).sum()) for c in range(COMPONENTS)
            ],
            "residual90_coordinate_sha256": RESIDUAL_COORDINATES,
            "test_inputs": [],
            "artifacts": {p.name: file_digest(p) for p in sorted(stage.iterdir())},
        }
        write_json(stage / "aggregate.json", report)
        if output.exists() or output.is_symlink():
            raise FileExistsError("The protected review output already exists")
        stage.rename(output)
    return report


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
