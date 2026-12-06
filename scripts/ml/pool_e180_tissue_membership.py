"""Export original and four fixed tissue-membership means in one training-bag decode."""

import argparse
import os
import re
import shutil
from contextlib import contextmanager, nullcontext
from functools import partial
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np

from preprocessing.slide_statistics import _staged_file, file_digest
from scripts.ml.e147_cluster_feature_contract import (
    canonical_sha,
    compile_partitions,
    lock_contents,
    read_training,
)
from scripts.ml.e180_tissue_membership_contract import (
    ARMS,
    LOCK_SHA,
    block_index,
    coordinate_digest,
    native_keys,
    unpack_keepers,
)
from scripts.ml.pool_e105_l2_conditional_evidence import (
    BATCH_ROWS,
    load_lock,
    verified_archives,
)
from scripts.ml.pool_e145_cluster_conditional import read_bag
from scripts.ml.pool_e150_cluster_feature_cache import (
    PARTITION_LOCK_SHA,
    SOURCE_LOCK_SHA,
    checked_json,
    ensure_private_directory,
    initialize_stage,
    publish_lock,
    save_json,
    stage_identity,
    validate_recorded_source,
    verified_stage,
)


def load_packet(root, sha, data):
    ensure_private_directory(root)
    receipt = checked_json(root / "manifest.json", sha)
    file = root / "membership.npz"
    if (
        receipt["lock_sha256"] != LOCK_SHA
        or receipt["scope"] != "train_only"
        or receipt["arms"] != list(ARMS)
        or receipt["training_bags"] != len(data.slide_ids)
        or receipt["canonical_slide_order_sha256"]
        != canonical_sha(data.slide_ids.tolist())
        or receipt["original_training_rows"] != int(data.counts.sum())
        or file.is_symlink()
        or file.stat().st_mode & 0o077
        or file.stat().st_size != receipt["membership_bytes"]
        or file_digest(file) != receipt["membership_sha256"]
    ):
        raise ValueError(
            "Exact source membership packet or protected ordinal order changed"
        )
    with np.load(file, allow_pickle=False) as arrays:
        if set(arrays.files) != {
            "original_counts",
            "retained_counts",
            "coordinate_sha256",
            "packed",
            "offsets",
        }:
            raise ValueError("Unexpected packed original membership packet keys")
        packet = {key: arrays[key] for key in arrays.files}
    sizes = packet["original_counts"]
    kept = packet["retained_counts"]
    offsets = packet["offsets"]
    hashes = packet["coordinate_sha256"]
    if (
        not np.array_equal(sizes, data.counts)
        or sizes.dtype != np.int64
        or kept.shape != sizes.shape
        or kept.dtype != np.int64
        or np.any((kept <= 0) | (kept > sizes))
        or int(kept.sum()) != receipt["restricted_training_rows_per_arm"]
        or not np.array_equal(
            offsets, np.concatenate(([0], np.cumsum((sizes + 7) // 8, dtype=np.int64)))
        )
        or hashes.shape != sizes.shape
        or hashes.dtype != np.dtype("S64")
        or any(re.fullmatch(rb"[0-9a-f]{64}", s) is None for s in hashes)
        or packet["packed"].shape != (len(ARMS) - 1, offsets[-1])
        or packet["packed"].dtype != np.uint8
    ):
        raise ValueError(
            "Packed original membership lengths, hashes or denominators changed"
        )
    return packet


def pool_bag(bag, packed, bound_coord, kept):
    xy = bag.xy[bag.order]
    keys = native_keys(xy)
    if coordinate_digest(keys) != bound_coord:
        raise ValueError("Embedding and original raw tiling keys differ")
    take = unpack_keepers(packed, len(xy))
    count = take.sum(axis=1, dtype=np.int64)
    if not np.all(count == kept):
        raise ValueError("Strict/sham arms changed their exact bag sizes")
    groups = block_index(keys)
    block_counts = np.stack(
        [np.bincount(groups[k], minlength=groups.max() + 1) for k in take]
    )
    if not np.all(block_counts == block_counts[0]):
        raise ValueError("Strict/sham arms changed their exact within-block sizes")
    sums = np.zeros((len(ARMS) - 1, bag.raw.shape[1]), dtype=np.float64)
    for start in range(0, len(xy), BATCH_ROWS):
        end = min(start + BATCH_ROWS, len(xy))
        raw = bag.raw[bag.order[start:end]]
        for arm, selected in enumerate(take[:, start:end]):
            sums[arm] += raw[selected].sum(axis=0, dtype=np.float64)
    arrays = np.concatenate(
        (bag.mean[None], (sums / count[:, None]).astype(np.float32))
    )
    if not np.isfinite(arrays).all():
        raise ValueError("Invalid restricted float32 embedding mean")
    return arrays


@contextmanager
def live_source(archive, slide, scratch):
    entry = archive.files[slide]
    with _staged_file(
        archive.uri, archive.directory, entry["name"], entry["bytes"], scratch
    ) as source:
        if archive.directory is None and not source.resolve().is_relative_to(
            scratch.resolve()
        ):
            raise ValueError("Original training file left designated scratch")
        yield source, None, entry["bytes"]


def partial_bag(path, data, ordinal, retained, coordinates):
    ensure_private_directory(path)
    signed = checked_json(path / "receipt.json")
    artifact = path / "means.npy"
    if (
        signed["ordinal"] != ordinal
        or signed["binding_coordinate_sha256"] != coordinates
        or signed["original_rows"] != int(data.counts[ordinal])
        or signed["retained_rows_in_each_arm"] != int(retained)
        or re.fullmatch(r"[a-f0-9]{64}", signed["source_object_sha256"]) is None
        or signed["source_compressed_bytes"] <= 0
        or artifact.is_symlink()
        or artifact.stat().st_mode & 0o077
        or file_digest(artifact) != signed["means_sha256"]
    ):
        raise ValueError(
            "Protected ordinal checkpoint changed source, parity or payload"
        )
    means = np.load(artifact, allow_pickle=False)
    if (
        means.shape != (len(ARMS), data.mean.shape[1])
        or means.dtype != np.float32
        or not np.array_equal(means[0], data.mean[ordinal])
        or not np.isfinite(means).all()
    ):
        raise ValueError(
            "Previously cached ordinal means differ from original float32 baseline"
        )
    return means, signed


def publish(
    data,
    packet,
    identity,
    output,
    source_for,
    *,
    batch_rows=BATCH_ROWS,
    regenerate=None,
):
    partial = output.parent / f".{output.name}.partial"
    with publish_lock(output):
        initialize_stage(partial, identity)
        checkpoints = partial / "objects"
        expected = {f"{i:04d}" for i in range(len(data.slide_ids))}
        if any(p.name not in expected for p in checkpoints.iterdir()):
            raise ValueError("Unexpected protected ordinal checkpoint")
        result = np.empty((len(ARMS), *data.mean.shape), dtype=np.float32)
        sources = []
        staged_sizes = []
        for ordinal in range(len(data.slide_ids)):
            path = checkpoints / f"{ordinal:04d}"
            coord = packet["coordinate_sha256"][ordinal].decode("ascii")
            retained = int(packet["retained_counts"][ordinal])
            if not path.exists():
                with TemporaryDirectory(
                    prefix=f".object-{ordinal:04d}-", dir=checkpoints
                ) as temp:
                    work = Path(temp) / "ready"
                    work.mkdir(mode=0o700)
                    try:
                        with source_for(ordinal) as (
                            source,
                            expected_sha,
                            expected_bytes,
                        ):
                            if source.stat().st_size != expected_bytes:
                                raise ValueError("Original listed source size differs")
                            bag = read_bag(
                                source,
                                expected_sha,
                                int(data.counts[ordinal]),
                                data.mean[ordinal],
                                width=data.mean.shape[1],
                                batch_rows=batch_rows,
                            )
                            lo, hi = packet["offsets"][ordinal : ordinal + 2]
                            packed = packet["packed"][:, lo:hi]
                            if regenerate is not None:
                                packed = regenerate(bag, packed, ordinal)
                            means = pool_bag(bag, packed, coord, retained)
                    except (ValueError, OSError, RuntimeError):
                        raise RuntimeError(
                            f"Original embedded-training ordinal {ordinal:04d} failed source or parity checks"
                        ) from None
                    file = work / "means.npy"
                    np.save(file, means, allow_pickle=False)
                    save_json(
                        work / "receipt.json",
                        {
                            "ordinal": ordinal,
                            "binding_coordinate_sha256": coord,
                            "original_rows": int(data.counts[ordinal]),
                            "retained_rows_in_each_arm": retained,
                            "source_object_sha256": bag.source_sha256,
                            "source_compressed_bytes": expected_bytes,
                            "means_sha256": file_digest(file),
                        },
                    )
                    del bag
                    work.rename(path)
            result[:, ordinal], protected = partial_bag(
                path, data, ordinal, retained, coord
            )
            sources.append(protected["source_object_sha256"])
            staged_sizes.append(protected["source_compressed_bytes"])
        if int(sum(staged_sizes)) != identity["source"][
            "compressed_admitted_bytes"
        ] or not np.array_equal(result[0], data.mean):
            raise ValueError("Published original complete bag coverage failed")
        with TemporaryDirectory(
            prefix=f".{output.name}-aggregate-", dir=output.parent
        ) as temp:
            ready = Path(temp) / "ready"
            ready.mkdir(mode=0o700)
            archive = ready / "pooled.npz"
            np.savez(
                archive,
                mean=result,
                original_counts=data.counts,
                retained_counts=packet["retained_counts"],
                arms=ARMS,
            )
            save_json(
                ready / "manifest.json",
                identity
                | {
                    "status": "complete",
                    "arms": ARMS,
                    "pooled_sha256": file_digest(archive),
                    "pooled_bytes": archive.stat().st_size,
                    "original_CM5_mean_bitwise_equal": True,
                    "ordered_source_file_checksums_sha256": canonical_sha(sources),
                    "native_coordinate_digests_and_block_counts_verified": True,
                },
            )
            ready.rename(output)
        shutil.rmtree(partial)
    return file_digest(output / "manifest.json")


def run(args, *, packet_loader=load_packet, regenerate=None):
    lock = checked_json(args.lock, LOCK_SHA)
    p = lock["pins"]
    if (
        p["e105_original_source_lock_sha256"] != SOURCE_LOCK_SHA
        or p["partition_lock_sha256"] != PARTITION_LOCK_SHA
        or lock["membership"]["arms"] != list(ARMS)
    ):
        raise ValueError("Sealed E180/E150 training scope differs")
    data, roster = read_training(args.roster, args.reference_pool)
    plan = lock_contents(data, compile_partitions(data))
    if checked_json(args.partition_lock, PARTITION_LOCK_SHA) != plan:
        raise ValueError("Original exact training partition differs")
    packet = packet_loader(args.membership, args.membership_sha256, data)
    source = load_lock(args.source_lock, SOURCE_LOCK_SHA)["train"]
    if args.completed_stage is None:
        if args.completed_stage_sha256 is not None:
            raise ValueError("Stage checksum requires a completed stage path")
        ensure_private_directory(args.scratch)
        os.environ["MLFLOW_ENABLE_ARTIFACTS_PROGRESS_BAR"] = "false"
        try:
            archive, found = verified_archives({"train": source}, roster)
        except Exception:
            raise ValueError(
                "Exact verified training-only archive inventory could not be resolved"
            ) from None
        recorded = found["train"]

        def source_for(i):
            return live_source(archive["train"], data.slide_ids[i], args.scratch)
    else:
        if args.completed_stage_sha256 is None:
            raise ValueError("Completed protected stage requires its exact checksum")
        prior = checked_json(
            args.completed_stage / "manifest.json", args.completed_stage_sha256
        )
        recorded = prior["source"]
        validate_recorded_source(recorded, source, len(data.slide_ids))
        identity = stage_identity(plan, PARTITION_LOCK_SHA, recorded, SOURCE_LOCK_SHA)
        bags = verified_stage(
            args.completed_stage, identity, args.completed_stage_sha256, data
        )

        def source_for(i):
            record = bags[i]
            return nullcontext(
                (
                    args.completed_stage / record["file"],
                    record["sha256"],
                    record["bytes"],
                )
            )

    identity = stage_identity(plan, PARTITION_LOCK_SHA, recorded, SOURCE_LOCK_SHA) | {
        "analysis_lock_sha256": LOCK_SHA,
        "membership_manifest_sha256": args.membership_sha256,
        "training_scope_only": True,
        "source_stage_manifest_sha256": args.completed_stage_sha256,
        "policy_arms": list(ARMS),
    }
    if "transport_sha256" in packet:
        identity["membership_transport_sha256"] = packet["transport_sha256"]
    actual_regenerator = (
        partial(regenerate, packet=packet) if regenerate is not None else None
    )
    print(
        publish(
            data,
            packet,
            identity,
            args.output,
            source_for,
            regenerate=actual_regenerator,
        )
    )


def argument_parser():
    parser = argparse.ArgumentParser(description=__doc__)
    for key in (
        "lock",
        "source-lock",
        "roster",
        "reference-pool",
        "partition-lock",
        "membership",
        "scratch",
        "output",
    ):
        parser.add_argument(f"--{key}", type=Path, required=True)
    parser.add_argument("--membership-sha256", required=True)
    parser.add_argument("--completed-stage", type=Path)
    parser.add_argument("--completed-stage-sha256")
    return parser


if __name__ == "__main__":
    os.umask(0o077)
    run(argument_parser().parse_args())
