"""Verify the E145 sampler and dictionary pooling on synthetic and cached pilot bags."""

from __future__ import annotations

import argparse
import json
import os
import resource
import sys
import tempfile
from pathlib import Path
from time import perf_counter
from zipfile import ZipFile

import numpy as np
import pyarrow as pa
import pyarrow.parquet as pq
from threadpoolctl import threadpool_limits

from preprocessing.slide_statistics import _matrix, file_digest
from scripts.ml.pool_e145_cluster_conditional import (
    FOLDS,
    N_CLUSTERS,
    TILES_PER_FAMILY,
    WIDTH,
    allowed_families_sha256,
    array_sha256,
    fit_dictionaries,
    pool_bag,
    read_bag,
    unit_vectors,
    update_family_sample,
)
from scripts.ml.run_e138_pre2025_mask_ridge import selected_rows
from scripts.ml.run_l2_cm5_mutils_surrogate import canonical_family


E104_SHA = "743d80a88a9b70ddddbdb88cf63b66b1688a74777eb95aaad4091602ce940adc"
E37_SHA = "ceb0aba4b58a9653e31e8ce36e7d7ef41b9a0b8a810445019d83e805fdcf8f79"
POOL_SHA = "c31671815c2c1367b75be3a7fb581c323504ef7e6d527021f621d9a17884a387"
BAGS = 7
TILES = 62290
BYTES = 642359054


def checked_json(path, sha):
    if path.is_symlink() or file_digest(path) != sha:
        raise ValueError(f"Pilot metadata checksum differs: {path.name}")
    return json.loads(path.read_bytes())


def save_json(path, result):
    with path.open("x") as stream:
        json.dump(result, stream, indent=2, sort_keys=True, allow_nan=False)
        stream.write("\n")


def prepare(args):
    """Bind the seven E104 archive objects without decoding any assay data."""
    pilot = checked_json(args.e104_receipt, E104_SHA)
    acquisition = checked_json(args.e37_receipt, E37_SHA)
    if file_digest(args.original_pool) != POOL_SHA:
        raise ValueError("Original L2 development pool checksum changed")
    candidates = {
        row["sha256"]: row for row in acquisition["records"] if row["level"] == "2"
    }
    roster = pilot["bags"]
    if (
        len(roster) != BAGS
        or len({r["bag_sha256"] for r in roster}) != BAGS
        or sum(r["tile_count"] for r in roster) != TILES
    ):
        raise ValueError("E104 pilot roster differs from its fixed scope")
    (missing,) = [r for r in roster if r["bag_sha256"] not in candidates]
    extra_bytes = BYTES - sum(
        candidates[r["bag_sha256"]]["bytes"]
        for r in roster
        if r["bag_sha256"] in candidates
    )
    # Inspect sizes only for the other local E10 files. Open the single E104 object.
    (extra,) = [
        p for p in args.e10_dir.glob("*.parquet") if p.stat().st_size == extra_bytes
    ]
    candidates[missing["bag_sha256"]] = {"path": str(extra), "bytes": extra_bytes}
    with (
        np.load(args.original_pool, allow_pickle=False) as pool,
        ZipFile(args.original_pool) as archive,
    ):
        ids = pool["slide_ids"]
        records = pool["records"]
        splits = pool["splits"]
        policies = pool["policy_ids"].tolist()
        cm5 = policies.index("cm5")
        counts = pool["counts"][cm5]
        archived = splits == "val"
        rows = []
        for source in roster:
            count = source["tile_count"]
            sha = source["bag_sha256"]
            parquet = Path(candidates[sha]["path"])
            size = candidates[sha]["bytes"]
            if (
                parquet.is_symlink()
                or parquet.stat().st_size != size
                or file_digest(parquet) != sha
            ):
                raise ValueError(
                    "A local E104 object differs from its original coverage receipt"
                )
            matched = np.flatnonzero(archived & (counts == count))
            means = selected_rows(
                archive,
                "features",
                cm5,
                matched,
                (len(policies), len(ids), WIDTH),
                "float32",
            )
            if len(matched) > 1:
                # The single count collision is disambiguated by intact numeric
                # pooling, using only the already verified pilot object.
                with pq.ParquetFile(parquet) as file:
                    total = np.zeros(WIDTH, dtype=np.float64)
                    rows_read = 0
                    for chunk in file.iter_batches(
                        batch_size=1024, columns=["embedding"], use_threads=False
                    ):
                        v = _matrix(chunk.column(0), WIDTH)
                        total += v.sum(axis=0, dtype=np.float64)
                        rows_read += len(v)
                if rows_read != count:
                    raise ValueError(
                        "Cached bag size changed during count collision resolution"
                    )
                (choose,) = np.flatnonzero(
                    np.all(means == (total / count).astype(np.float32), axis=1)
                )
            else:
                choose = 0
            idx = matched[choose]
            rows.append(
                {
                    "slide_id": str(ids[idx]),
                    "family": canonical_family(str(records[idx])),
                    "path": str(parquet),
                    "sha256": sha,
                    "bytes": size,
                    "count": count,
                    "mean_reference": means[choose].tolist(),
                }
            )
    if (
        len({r["family"] for r in rows}) != BAGS
        or len({r["slide_id"] for r in rows}) != BAGS
    ):
        raise ValueError("The fixed E104 bags must remain distinct archived families")
    for i, row in enumerate(sorted(rows, key=lambda x: x["sha256"])):
        row["pseudo_fold"] = FOLDS[i % len(FOLDS)]
    save_json(
        args.manifest,
        {
            "scope": "exact_e104_archive_cached_bags_unsupervised_pseudo_folds",
            "e104_receipt_sha256": E104_SHA,
            "e37_receipt_sha256": E37_SHA,
            "pooled_mean_sha256": POOL_SHA,
            "sources": rows,
            "count_collision_resolved_by_original_mean": 1,
        },
    )
    print(file_digest(args.manifest))


def benchmark(args):
    manifest = checked_json(args.manifest, args.manifest_sha256)
    bag_specs = manifest["sources"]
    if (
        manifest["scope"] != "exact_e104_archive_cached_bags_unsupervised_pseudo_folds"
        or manifest["e104_receipt_sha256"] != E104_SHA
        or manifest["pooled_mean_sha256"] != POOL_SHA
        or len(bag_specs) != BAGS
        or len({row["slide_id"] for row in bag_specs}) != BAGS
        or len({row["family"] for row in bag_specs}) != BAGS
        or sum(row["bytes"] for row in bag_specs) != BYTES
        or sum(row["count"] for row in bag_specs) != TILES
        or {row["pseudo_fold"] for row in bag_specs} != set(FOLDS)
    ):
        raise ValueError("Benchmark requires the seven exact E104 pseudofold bags")
    with threadpool_limits(limits=args.threads, user_api="blas"):
        all_start = perf_counter()
        samples, family_folds = {}, {}
        start = perf_counter()
        for row in bag_specs:
            bag = verified_read(row, args.parquet_batch_rows)
            family = row["family"]
            samples[family] = update_family_sample(None, row["slide_id"], bag)
            family_folds[family] = {row["pseudo_fold"]}
        sample_seconds = perf_counter() - start
        start = perf_counter()
        dictionaries = fit_dictionaries(samples, family_folds)
        dictionary_seconds = perf_counter() - start
        assignment_started = perf_counter()
        decode_time, assign_time = 0.0, 0.0
        checks, empties = [], 0
        empty_bag_dicts = 0
        distances = []
        exact_fingerprint = []
        raw_zero_rows = 0
        pseudo_held_applied = 0
        for row in reversed(bag_specs):
            start = perf_counter()
            bag = verified_read(row, args.parquet_batch_rows)
            raw_zero_rows += int((~np.any(bag.raw, axis=1)).sum())
            decode_time += perf_counter() - start
            start = perf_counter()
            features = pool_bag(bag, dictionaries)
            assign_time += perf_counter() - start
            for key, feature in features.items():
                dictionary = dictionaries[key]
                if row["pseudo_fold"] in dictionary.excluded_folds:
                    pseudo_held_applied += 1
                checks.append(feature.max_absolute_residual_mass)
                empty = int((feature.counts == 0).sum())
                empties += empty
                empty_bag_dicts += bool(empty)
                distances.append(
                    [feature.mean_squared_distance, feature.maximum_squared_distance]
                )
                exact_fingerprint.append(
                    [
                        key,
                        array_sha256(feature.mean),
                        array_sha256(feature.occupancy),
                        array_sha256(feature.residuals),
                    ]
                )
        second_pass_seconds = perf_counter() - assignment_started
        result = {
            "experiment": "E147",
            "scope": manifest["scope"],
            "private_pilot_manifest_sha256": args.manifest_sha256,
            "original_pooled_mean_sha256": POOL_SHA,
            "source_receipt_sha256": E104_SHA,
            "source_bags": BAGS,
            "source_compressed_bytes": BYTES,
            "raw_tiles": TILES,
            "size_of_largest_pilot_bag": max(row["count"] for row in bag_specs),
            "zero_vector_tiles": raw_zero_rows,
            "pseudo_folds": len(FOLDS),
            "fit_tile_samples_min_max": [
                min(d.fit_tiles for d in dictionaries.values()),
                max(d.fit_tiles for d in dictionaries.values()),
            ],
            "weighted_kmeans_iterations_min_max": [
                min(d.iterations for d in dictionaries.values()),
                max(d.iterations for d in dictionaries.values()),
            ],
            "dictionaries": len(dictionaries),
            "intact_bag_dictionary_feature_rows": len(checks),
            "applying_dictionaries_to_explicitly_pseudo_held_bags": pseudo_held_applied,
            "preserved_exact_float32_means": True,
            "all_counts_and_masses_verified": True,
            "empty_cluster_blocks": empties,
            "bag_dictionary_pairs_with_empty_cluster": empty_bag_dicts,
            "max_residual_mass_absolute": max(checks),
            "max_normalized_embedding_squared_distance": max(d[1] for d in distances),
            "mean_squared_distance_range": [
                min(d[0] for d in distances),
                max(d[0] for d in distances),
            ],
            "dictionary_centers_fingerprint": allowed_families_sha256(
                [d.centers_sha256 for d in dictionaries.values()]
            ),
            "features_fingerprint": allowed_families_sha256(
                [json.dumps(p) for p in exact_fingerprint]
            ),
            "threads_blas": args.threads,
            "threads_kmeans_openmp": 1,
            "parquet_batch_rows": args.parquet_batch_rows,
            "timing_seconds": {
                "policy_sample_pass_decode_validate_and_hash": sample_seconds,
                "fit_all_pseudofold_dictionaries": dictionary_seconds,
                "same_bytes_apply_pass": second_pass_seconds,
                "apply_pass_decode_hash_and_count": decode_time,
                "apply_pass_normalize_assign_and_pool": assign_time,
                "entire_benchmarked_worker": perf_counter() - all_start,
            },
            "peak_rss_bytes": resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
            * (1 if sys.platform == "darwin" else 1024),
            "assay_targets_or_head_objects_opened": False,
            "new_assay_models_fitted": 0,
            "network_requests": 0,
            "cluster_submissions": 0,
        }
    save_json(args.output, result)


def verified_read(spec, rows):
    return read_bag(
        Path(spec["path"]),
        spec["sha256"],
        spec["count"],
        np.array(spec["mean_reference"], dtype=np.float32),
        batch_rows=rows,
    )


def synthetic(args):
    rng = np.random.default_rng(147)
    width = 32
    family_folds = {}
    fixtures = []
    with tempfile.TemporaryDirectory() as area:
        root = Path(area)
        for i in range(10):
            # Two occurrences of family zero lie on distinct folds.
            family = "family-0" if i in (0, 1) else f"family-{i}"
            family_folds.setdefault(family, set()).add(FOLDS[i % len(FOLDS)])
            n = 111 if i % 2 else 31
            xy = np.column_stack((np.arange(n) % 12, np.arange(n) // 12)) * 112 + 7
            raw = rng.standard_normal((n, width), dtype=np.float32)
            if i == 2:
                raw[0] = 0
            mean = raw.mean(axis=0, dtype=np.float64).astype(np.float32)
            row = (f"slide-{i}", family, xy, raw, mean)
            fixtures.append(row)
        samples = []
        banks = []
        features = []
        with threadpool_limits(limits=args.threads, user_api="blas"):
            for mode in range(2):
                collected = {}
                inputs = fixtures if mode == 0 else list(reversed(fixtures))
                for i, (slide, family, xy, raw, mean) in enumerate(inputs):
                    permutation = (
                        np.arange(len(raw)) if mode == 0 else rng.permutation(len(raw))
                    )
                    path = root / f"{mode}-{i}.parquet"
                    pack = pa.FixedSizeListArray.from_arrays(
                        pa.array(raw[permutation].ravel()), width
                    )
                    table = pa.table(
                        {
                            "x": xy[permutation, 0],
                            "y": xy[permutation, 1],
                            "embedding": pack,
                        }
                    )
                    pq.write_table(table, path, row_group_size=17 if mode == 0 else 29)
                    bag = read_bag(
                        path,
                        file_digest(path),
                        len(raw),
                        mean,
                        width=width,
                        batch_rows=13 if mode == 0 else 47,
                    )
                    collected[family] = update_family_sample(
                        collected.get(family), slide, bag
                    )
                    if slide == "slide-2":
                        probe = bag
                samples.append(collected)
                banks.append(fit_dictionaries(collected, family_folds))
                features.append(pool_bag(probe, banks[-1]))
        for family in samples[0]:
            assert samples[0][family].keys == samples[1][family].keys
            np.testing.assert_array_equal(
                samples[0][family].raw, samples[1][family].raw
            )
        # Full candidate enumeration is independent of the incremental merge.
        expected_rows = [r for r in fixtures if r[1] == "family-0"]
        from scripts.ml.pool_e145_cluster_conditional import candidate_keys

        expected = sorted(
            key
            for slide, _, xy, _, _ in expected_rows
            for key, _ in candidate_keys(slide, xy)
        )[:TILES_PER_FAMILY]
        assert list(samples[0]["family-0"].keys) == expected
        for key in banks[0]:
            a, b = banks[0][key], banks[1][key]
            assert (
                a.sample_sha256 == b.sample_sha256
                and a.centers_sha256 == b.centers_sha256
            )
            expected_scope = [
                family
                for family, memberships in family_folds.items()
                if not set(a.excluded_folds) & memberships
            ]
            assert a.allowed_families_sha256 == allowed_families_sha256(expected_scope)
            np.testing.assert_array_equal(
                features[0][key].residuals, features[1][key].residuals
            )
            np.testing.assert_array_equal(
                features[0][key].occupancy, features[1][key].occupancy
            )
        # A family whose slides cross folds is excluded from all relevant dictionaries.
        original = samples[0]["family-0"]
        from dataclasses import replace

        from scripts.ml.pool_e145_cluster_conditional import fit_dictionary

        changed = dict(samples[0])
        changed["family-0"] = replace(original, raw=original.raw + 13)
        for name in ("o1", "o2", "o1_i2"):
            previous = banks[0][name]
            isolated = fit_dictionary(changed, family_folds, previous.excluded_folds)
            assert previous.centers_sha256 == isolated.centers_sha256
            assert previous.sample_sha256 == isolated.sample_sha256
        example = banks[0]["o1"]
        x = probe.raw.astype(np.float64)
        unit = unit_vectors(x).astype(np.float64)
        centers = example.centers.astype(np.float64)
        brute = np.square(unit[:, None, :] - centers[None, :, :]).sum(axis=2)
        labels = brute.argmin(axis=1)
        n = len(x)
        expected = np.zeros((N_CLUSTERS, width))
        for index in range(N_CLUSTERS):
            expected[index] = (x[labels == index] - x.mean(axis=0)).sum(axis=0) / n
        error = float(np.max(np.abs(expected - features[1]["o1"].residuals)))
        assert error < 1e-14
        assert np.array_equal(unit_vectors(probe.raw), unit_vectors(probe.raw * 8))
        np.testing.assert_allclose(
            unit_vectors(probe.raw), unit_vectors(probe.raw * 1.7), atol=5e-8, rtol=0
        )
        save_json(
            args.output,
            {
                "experiment": "E147",
                "status": "synthetic_verified",
                "families": len(family_folds),
                "bags": len(fixtures),
                "pseudo_dictionaries": len(banks[0]),
                "non_power_of_two_normalization_tolerance": 5e-8,
                "held_family_input_mutation_leaves_dictionaries_exact": 3,
                "vectors_varied_between_bags": True,
                "sample_order_and_partition_fingerprints_exact_after_row_and_batch_changes": True,
                "intact_means_and_residual_features_exact_after_row_and_batch_changes": True,
                "independent_direct_residual_max_abs_error": error,
            },
        )


def main():
    os.umask(0o077)
    parser = argparse.ArgumentParser(description=__doc__)
    modes = parser.add_subparsers(dest="mode", required=True)
    pack = modes.add_parser("prepare")
    for name in ("e104-receipt", "e37-receipt", "e10-dir", "original-pool", "manifest"):
        pack.add_argument(f"--{name}", type=Path, required=True)
    for name in ("synthetic", "benchmark"):
        mode = modes.add_parser(name)
        mode.add_argument("--output", type=Path, required=True)
        mode.add_argument("--threads", type=int, default=4)
        if name == "benchmark":
            mode.add_argument("--manifest", type=Path, required=True)
            mode.add_argument("--manifest-sha256", required=True)
            mode.add_argument("--parquet-batch-rows", type=int, default=1024)
    args = parser.parse_args()
    {"prepare": prepare, "synthetic": synthetic, "benchmark": benchmark}[args.mode](
        args
    )


if __name__ == "__main__":
    main()
