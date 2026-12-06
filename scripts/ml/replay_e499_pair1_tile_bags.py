"""Verify local E499 provisional pair 1 bags and stage coordinate ranks privately."""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import stat
import struct
from contextlib import contextmanager
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace

import numpy as np
import pyarrow as pa
import pyarrow.parquet as pq
from threadpoolctl import threadpool_limits

from preprocessing.slide_statistics import _matrix, file_digest
from scripts.ml import audit_e499_l1_tile_attribution as attribution
from scripts.ml import select_e499_blinded_he_pairs as pairing
from scripts.ml.assemble_e492_train_inputs import BindingError, binding_stage
from scripts.ml.pool_magnification_masks import coordinates
from scripts.ml.pool_optimus_matched import BLOCK_ROWS, COLUMNS, DIMENSIONS, STRIDE
from scripts.ml.replay_e499_l1_fold_heads import TRANCHE_SHA, owner_stat


HEADS_SHA = "caac7924b6cc67064d0fab61ee614156fcd9c8563cd6795dbd70e096d027ddc0"
LAYOUT_SHA = "c350c0716e5c89f3b33aadf67eb9f548cae912f3927092e52f5745a4937d8549"
SUPPORT_SHA = "244849d7f821e97b5d6acf2c0a8eb87819838926332306d78a1fc10b04f52c40"
GEOMETRY_SHA = "d3dbcf732221f4ea109bf9bab6c3a20bfd815f0d9740a266c8784781f5101e80"
PAIR1_BYTES = 101_057_640
PRIVATE_NAME = "coordinate-ranks.private.npz"
KEYS = {(slot, encoder) for slot in (1, 2) for encoder in attribution.ENCODERS}


def read_proof(path, digest):
    return json.loads(pairing.read_owner(path, digest))


def bind(sources, stage_sha):
    tranche = read_proof(sources["tranche"], TRANCHE_SHA)
    geometry = read_proof(sources["native_geometry"], GEOMETRY_SHA)
    layout = read_proof(sources["layout"], LAYOUT_SHA)
    support = read_proof(sources["support"], SUPPORT_SHA)
    staged = read_proof(sources["staged"], stage_sha)
    pair = tranche["records"][0]
    if (
        tranche["experiment"] != "E499"
        or geometry["experiment"] != "E499"
        or staged["experiment"] != "E499"
        or any(
            p["scope_sha256"] != TRANCHE_SHA
            for p in (geometry, layout, support, staged)
        )
        or layout["native_geometry_sha256"] != GEOMETRY_SHA
        or support["layout_proof_sha256"] != LAYOUT_SHA
        or staged["layout_sha256"] != LAYOUT_SHA
        or pair["provisional_pair"] != 1
        or staged["provisional_pair"] != 1
        or [member["role"] for member in pair["files"]] != list(pairing.ROLES)
    ):
        raise ValueError("The original provisional pair or source proofs changed")
    layouts = {(row["slot"], row["role"]): row for row in layout["layouts"]}
    offered = {(row["slot"], row["encoder"]): row for row in staged["objects"]}
    if (
        set(offered) != KEYS
        or len(staged["objects"]) != len(KEYS)
        or sum(obj["bytes"] for obj in offered.values()) != PAIR1_BYTES
    ):
        raise ValueError("Exactly four fixed pair 1 input objects are required")
    paths = [Path(row["path"]) for row in offered.values()]
    if len(set(paths)) != len(KEYS) or not all(path.is_absolute() for path in paths):
        raise ValueError("Each staged object must have a distinct absolute local path")
    for (slot, encoder), obj in offered.items():
        expected = layouts[slot, encoder]
        source = pair["files"][slot - 1]["exact_E90_embedding_objects"][encoder]
        if (
            obj["bytes"] != source["exact_listed_bytes"]
            or obj["bytes"] != expected["listed_bytes"]
            or obj["revision"] != expected["revision"]
            or obj["source_path_sha256"]
            != pairing.sha(source["xopat_exact_raw_path"].encode())
        ):
            raise ValueError(
                "A staged bag does not match the fixed source, bytes or revision"
            )
    return (
        pair["files"],
        geometry["provisional_slots"][:2],
        support["anonymous_geometry_counts"][:2],
        layouts,
        offered,
    )


@contextmanager
def sealed_stream(path, digest, size=None):
    with os.fdopen(
        os.open(path, os.O_RDONLY | os.O_NOFOLLOW | os.O_NONBLOCK), "rb"
    ) as stream:
        info = os.fstat(stream.fileno())
        if (
            not stat.S_ISREG(info.st_mode)
            or info.st_uid != os.getuid()
            or stat.S_IMODE(info.st_mode) != 0o600
            or (size is not None and info.st_size != size)
            or hashlib.file_digest(stream, "sha256").hexdigest() != digest
        ):
            raise ValueError(
                "An owner-only numeric source differs from its fixed body proof"
            )
        stream.seek(0)
        yield stream


def read_bag(obj, layout, width):
    chunks = []
    vectors = []
    with sealed_stream(Path(obj["path"]), obj["sha256"], obj["bytes"]) as stream:
        if stream.read(4) != b"PAR1":
            raise ValueError("Invalid E90 Parquet file signature")
        stream.seek(-8, os.SEEK_END)
        footer_size, magic = struct.unpack("<I4s", stream.read(8))
        if (
            magic != b"PAR1"
            or not 0 < footer_size <= obj["bytes"] - 12
            or footer_size + 8 != layout["footer_and_trailer_bytes"]
        ):
            raise ValueError("The E90 Parquet footer has a different frame")
        stream.seek(-footer_size - 8, os.SEEK_END)
        if pairing.sha(stream.read(footer_size + 8)) != layout["footer_sha256"]:
            raise ValueError(
                "The E90 Parquet footer differs from the earlier exact range"
            )
        stream.seek(0)
        with pq.ParquetFile(stream) as bag:
            schema = bag.schema_arrow
            columns = ("x", "y", "tissue_overlap")
            if (
                bag.metadata.num_rows != layout["rows"]
                or bag.metadata.num_row_groups != layout["row_groups"]
                or any(
                    schema.names.count(key) != 1 for key in (*COLUMNS, "tissue_overlap")
                )
                or {
                    key: bag.schema.column(bag.schema.names.index(key)).physical_type
                    for key in columns
                }
                != layout["projected_physical_types"]
            ):
                raise ValueError(
                    "Unexpected E90 Parquet row count, row groups or column structure"
                )
            value_type = schema.field("embedding").type
            if (
                not (
                    pa.types.is_list(value_type)
                    or pa.types.is_large_list(value_type)
                    or pa.types.is_fixed_size_list(value_type)
                )
                or value_type.value_type != pa.float32()
                or (
                    pa.types.is_fixed_size_list(value_type)
                    and value_type.list_size != width
                )
            ):
                raise ValueError(
                    "Expected the original width and Float32 embedding elements"
                )
            for batch in bag.iter_batches(
                batch_size=BLOCK_ROWS, columns=COLUMNS, use_threads=False
            ):
                vectors.append(_matrix(batch["embedding"], width))
                chunks.append(batch.select(["x", "y"]))
            xy = coordinates(pa.Table.from_batches(chunks), STRIDE, "E499 bag")
            projection = bag.read(columns=list(columns), use_threads=False)
    projection_xy = coordinates(
        projection.select(["x", "y"]), STRIDE, "E499 support projection"
    )
    column = projection["tissue_overlap"].combine_chunks()
    tissue = column.to_numpy().astype(np.float64)
    if (
        len(xy) != layout["rows"]
        or not np.array_equal(xy, projection_xy)
        or column.null_count
        or not (np.isfinite(tissue) & (tissue >= 0) & (tissue <= 1)).all()
    ):
        raise ValueError(
            "The original bag and center-tissue projection failed row parity"
        )
    return attribution.TileBag(xy, vectors), tissue[np.lexsort((xy[:, 1], xy[:, 0]))]


def check_projection(slot, xy, tissue, member, native, expected):
    stored = member["fcos_original_L1_geometry"]
    geometry = native["geometry"]
    limit = np.asarray([stored["extent_x"], stored["extent_y"]], dtype=np.int64)
    origin = np.asarray(
        [stored["grid_origin_x"], stored["grid_origin_y"]], dtype=np.int64
    )
    if (
        native["provisional_slot"] != slot
        or not geometry["original_grid_extent_pitch_verified"]
        or geometry["original_origin_orientation_and_field_registration_verified"]
        or geometry["native_l1_downsample"] != 2
        or not np.array_equal(limit, geometry["native_l1_extent_px"])
        or ((xy - origin) % STRIDE).any()
    ):
        raise ValueError("Provisional slot or original coordinate phase changed")
    limit = np.minimum(limit, np.asarray(geometry["native_l0_extent_px"]) // 2)
    core = (xy + STRIDE <= limit).all(axis=1)
    context = ((xy >= STRIDE // 2) & (xy + STRIDE + STRIDE // 2 <= limit)).all(axis=1)
    usable = xy[context]
    h1, v2 = attribution.ENCODERS
    observed = {
        "slot": slot,
        "verified_common_coordinates": len(xy),
        "exact_equal_center_tissue_scores": int(
            np.count_nonzero(tissue[h1] == tissue[v2])
        ),
        "bounded_L1_core_224_tiles": int(core.sum()),
        "bounded_L1_context_448_tiles": int(context.sum()),
        "two_disjoint_in_bounds_contexts_geometrically_possible": bool(
            len(usable) > 1 and (np.ptp(usable, axis=0) >= 2 * STRIDE).any()
        ),
        "origin_orientation_registration_verified": False,
        "full_core_or_context_tissue_support_verified": False,
        "candidate_field_eligibility": None,
    }
    if observed != expected:
        raise ValueError(
            "The prior independent coordinate and center-tissue projection differs"
        )
    return observed, context


def head_inputs(archive, slot, fold):
    heads = {}
    pooled = {}
    for encoder in attribution.ENCODERS:
        weights = archive[f"fold_{fold}_{encoder}_weights"]
        intercept = archive[f"fold_{fold}_{encoder}_intercept"]
        means = archive[f"selected_{encoder}_means"]
        width = DIMENSIONS[encoder]
        if (
            weights.shape != (width,)
            or weights.dtype != np.float64
            or not np.isfinite(weights).all()
            or intercept.shape != ()
            or intercept.dtype != np.float64
            or not np.isfinite(intercept)
            or means.shape != (4, width)
            or means.dtype != np.float32
            or not np.isfinite(means).all()
        ):
            raise ValueError("Unexpected sealed fold head or provisional mean layout")
        heads[encoder] = SimpleNamespace(weights=weights, intercept=float(intercept))
        pooled[encoder] = means[slot - 1]
    return heads, pooled


def run(sources, stage_sha, output):
    with binding_stage("pair1_provenance"):
        owner_stat(output.parent, 0o700, stat.S_ISDIR)
        if output.exists() or output.is_symlink():
            raise ValueError("Use a new owner-only output")
        members, native, support, layouts, offered = bind(sources, stage_sha)
    private = {}
    observations = []
    max_error = 0.0
    with (
        binding_stage("pair1_bag_parity"),
        sealed_stream(sources["heads"], HEADS_SHA) as stream,
        np.load(stream, allow_pickle=False) as archive,
        threadpool_limits(limits=4, user_api="blas"),
    ):
        for slot, member in enumerate(members, start=1):
            row = member["owner_candidate"]
            if (
                member["status"] != "provisional_probe_only"
                or member["eligible_to_view"] is not None
            ):
                raise ValueError(
                    "The E499 role is no longer the frozen provisional scope"
                )
            heads, means = head_inputs(archive, slot, row["fold"])
            expected = {
                key: float(pairing.number(row[key])) for key in attribution.ENCODERS
            }
            bags, tissue = {}, {}
            for key in attribution.ENCODERS:
                bags[key], tissue[key] = read_bag(
                    offered[slot, key], layouts[slot, key], DIMENSIONS[key]
                )
            result = attribution.matched_tile_differential(
                bags, heads, means, expected, row["fcos_manifest_tile_count"]
            )
            observed, context = check_projection(
                slot,
                result.coordinates,
                tissue,
                member,
                native[slot - 1],
                support[slot - 1],
            )
            observations.append(observed)
            for key, contribution in result.encoders.items():
                max_error = max(
                    max_error,
                    abs(contribution.pooled_prediction - expected[key]),
                    abs(contribution.reconstructed_prediction - expected[key]),
                )
            private[f"slot_{slot}_xy"] = result.coordinates
            private[f"slot_{slot}_low_to_high"] = np.argsort(
                result.differential, kind="stable"
            )
            private[f"slot_{slot}_context_448_in_bounds"] = context
            del bags, tissue
    with (
        binding_stage("pair1_publish"),
        TemporaryDirectory(prefix=".e499-pair1-", dir=output.parent) as temp,
    ):
        stage = Path(temp) / "result"
        stage.mkdir(mode=0o700)
        with os.fdopen(
            os.open(stage / PRIVATE_NAME, os.O_WRONLY | os.O_CREAT | os.O_EXCL, 0o600),
            "wb",
        ) as stream:
            np.savez(stream, **private)
        receipt = {
            "experiment": "E499",
            "status": "provisional_pair1_whole_bag_parity_verified",
            "provisional_pairs_replayed": 1,
            "provisional_slides_replayed": len(observations),
            "complete_bags_replayed_and_means_bitwise_verified": len(KEYS),
            "verified_whole_bag_bytes": PAIR1_BYTES,
            "maximum_absolute_held_prediction_error": max_error,
            "held_prediction_sign_parity": True,
            "verified_common_tile_coordinates": sum(
                x["verified_common_coordinates"] for x in observations
            ),
            "exact_equal_center_tissue_scores": sum(
                x["exact_equal_center_tissue_scores"] for x in observations
            ),
            "bounded_L1_context_448_tiles": sum(
                x["bounded_L1_context_448_tiles"] for x in observations
            ),
            "origin_orientation_registration_verified": False,
            "full_core_or_context_tissue_support_verified": False,
            "candidate_fields_selected_for_viewing": 0,
            "score_values_written": False,
            "owner_stage_proof_sha256": stage_sha,
            "source_proof_sha256": {
                "provisional_scope": TRANCHE_SHA,
                "native_geometry": GEOMETRY_SHA,
                "parquet_layout": LAYOUT_SHA,
                "coordinate_projection": SUPPORT_SHA,
                "held_fold_heads": HEADS_SHA,
            },
            "owner_ranks_sha256": file_digest(stage / PRIVATE_NAME),
            "entrypoint_sha256": file_digest(Path(__file__)),
        }
        pairing.write_owner(stage / "receipt.json", receipt)
        if output.exists() or output.is_symlink():
            raise FileExistsError("Output appeared during owner-only staging")
        stage.rename(output)
    return receipt


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    names = ("tranche", "heads", "layout", "support", "native_geometry", "staged")
    for name in (*names, "output"):
        parser.add_argument(f"--{name.replace('_', '-')}", required=True, type=Path)
    parser.add_argument("--staged-sha256", required=True)
    args = parser.parse_args()
    os.umask(0o077)
    try:
        receipt = run(
            {name: getattr(args, name) for name in names},
            args.staged_sha256,
            args.output,
        )
    except BindingError as err:
        parser.exit(2, f"E499 pair 1 replay stopped at {err.args[0]}.\n")
    print(pairing.encode(receipt).decode(), end="")


if __name__ == "__main__":
    main()
