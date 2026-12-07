"""Run the locked E509 P1 screen and nested efficacy fit on original training bags."""

import argparse
import hashlib
import io
import json
import os
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np
from threadpoolctl import threadpool_limits

from preprocessing.slide_statistics import _matrix, file_digest
from scripts.ml import p1_region_statistics as p1
from scripts.ml.audit_e509_p1_pairing import SOURCES, verify_inventory
from scripts.ml.e147_cluster_feature_contract import CACHE_SHA, ROSTER_SHA, read_training, sealed
from scripts.ml.fit_e147_cluster_conditional_ridge import MAPPING_SHA, training_targets
from scripts.ml.magnification_mask_policies import load_reference_roster
from scripts.ml.pool_e150_cluster_feature_cache import ensure_private_directory, publish_lock, save_json
from scripts.ml.pool_magnification_masks import Archive, coordinates

import e509_spatial_model as model


AUDIT_SHA = "490c5b8c5c42d6784ec040e02dc3091a507170d85222a33a4ca61319c1fb6608"
E492_SHA = "69d01ad0e2eaee5adce89f0586f08262a7e0ac3a2c1a954ecbddf671b80a4db8"
TARGET_SHA = "23dbb66c51af9acc84bb934fb3474958cf3b6bfe251fedaaf7b0b24dad2a7d88"
ARCHIVE_BYTES = 273_307_649_690
EXPECTED_LOCK = {
    "scope": "train_only",
    "fit_protocol_version": 1,
    "audit_sha256": AUDIT_SHA,
    "roster_sha256": ROSTER_SHA,
    "reference_pool_sha256": CACHE_SHA,
    "mapping_sha256": MAPPING_SHA,
    "targets_sha256": TARGET_SHA,
    "e492_manifest_sha256": E492_SHA,
}
BASELINE = "raw_l2_cm5_alpha100"
SHUFFLE_SEED = 5090412
TILES_PER_FAMILY = 32
CONTEXT_PER_SCALE = 16


def verify_audit(path):
    audit = json.loads(sealed(path, AUDIT_SHA).read_bytes())
    if (
        audit["scope"] != "train_only" or audit["slide_pairs"] != 1428
        or audit["pairs_with_gaps"] != 0 or audit["listed_body_bytes"] != ARCHIVE_BYTES
        or audit["assay_fit_run"] is not False or audit["eligible_for_spatial_screen"] is not True
        or set(audit["scales"]) != {str(step) for step in p1.WINDOW_STEPS}
        or any(entry["cm5_regions_without_tissue_context"] for entry in audit["scales"].values())
    ):
        raise ValueError("The completed E509 coordinate audit does not admit this fit")
    return audit


def read_original(inputs):
    data, roster = read_training(inputs / "roster.csv", inputs / "pooled.npz")
    y = training_targets(inputs / "data_mapping.csv", roster, data)
    label_stream = io.BytesIO()
    np.lib.format.write_array(label_stream, np.asarray(y, dtype="<f8"), version=(1, 0), allow_pickle=False)
    if hashlib.sha256(label_stream.getvalue()).hexdigest() != TARGET_SHA:
        raise ValueError("The exact E130 training-only target vector changed")
    receipt = json.loads(sealed(inputs / "e492-manifest.json", E492_SHA).read_bytes())
    if (
        receipt["experiment"] != "E492" or receipt["scope"] != "train_oof"
        or receipt["train_rows"] != 1428 or receipt["test_inputs"] or receipt["archive_inputs"]
    ):
        raise ValueError("E492 proof must match the original training-only folds")
    digest = receipt["artifacts"]["predictions.private.npz"]
    with np.load(sealed(inputs / "e492-predictions.private.npz", digest), allow_pickle=False) as scores:
        if not (
            np.array_equal(scores["ids"], data.slide_ids)
            and np.array_equal(scores["folds"], data.folds)
        ):
            raise ValueError("E492 scores are out of order or use other folds")
        baseline = scores[BASELINE]
    if baseline.shape != y.shape or not np.isfinite(baseline).all():
        raise ValueError("The E492 baseline must cover every original training row")
    return data, y, baseline


def load_bag(archive, slide, scratch):
    table = archive.table(slide, scratch, ["x", "y", "embedding"])
    xy = coordinates(table, p1.STRIDE_PIXELS, "original E509 L2 training archive")
    column = table["embedding"].combine_chunks()
    if str(column.type.value_type) != "float":
        raise ValueError("E509 expects the original float32 tile vectors")
    values = _matrix(column, 2560)
    return p1.TileBag(slide, (0, 0), p1.STRIDE_PIXELS, xy, values)


def pack_slide(path, prepared):
    arrays = {"tiles": prepared.cm5_tiles}
    for scale in prepared.scales:
        prefix = str(scale.steps)
        arrays[prefix + "_match"] = scale.tissue_for_cm5
        for tag, region in (("cm5", scale.cm5), ("tissue", scale.tissue)):
            stem = prefix + "_" + tag
            arrays[stem + "_cells"] = region.cells
            arrays[stem + "_counts"] = region.counts
            arrays[stem + "_means"] = region.means
    with path.open("xb") as stream:
        np.savez(stream, **arrays)


def unpack_slide(path, slide):
    with np.load(path, allow_pickle=False) as arrays:
        scales = []
        for steps in p1.WINDOW_STEPS:
            regions = []
            for tag in ("cm5", "tissue"):
                prefix = f"{steps}_{tag}_"
                regions.append(p1.Regions(*(arrays[prefix + k] for k in ("cells", "counts", "means"))))
            scales.append(p1.PairedScale(steps, *regions, arrays[f"{steps}_match"]))
        tiles = arrays["tiles"]
    return p1.SlideRegions(slide, tiles, len(tiles), tuple(scales))


def fixed_sample(values, count, seed):
    if len(values) <= count:
        return values.astype(np.float32)
    rows = np.random.default_rng(seed).choice(len(values), size=count, replace=False)
    return values[np.sort(rows)].astype(np.float32)


def cache_slides(inputs, data, audit, scratch):
    roster = load_reference_roster({"reference_roster": {"path": str(inputs / "roster.csv"), "sha256": ROSTER_SHA}})
    archives = {name: Archive.open(spec["uri"]) for name, spec in SOURCES.items()}
    for name, archive in archives.items():
        verify_inventory(archive, SOURCES[name], roster)
    admitted = sum(archive.files[slide]["bytes"] for slide in data.slide_ids for archive in archives.values())
    if admitted != ARCHIVE_BYTES:
        raise ValueError("The reviewed one-pass source input envelope changed")
    tallies = {str(steps): [0, 0] for steps in p1.WINDOW_STEPS}
    largest_delta = 0.0
    paths, tile_samples, tissue_samples = [], [], []
    for row, slide in enumerate(data.slide_ids):
        try:
            prepared = p1.prepare_slide(*(load_bag(archives[name], slide, scratch) for name in ("cm5", "tissue")))
            if prepared.shared_tile_coordinates != len(prepared.cm5_tiles) or len(prepared.cm5_tiles) != data.counts[row]:
                raise ValueError("CM5 subset or parent tile count changed")
            raw_mean = prepared.cm5_tiles.mean(axis=0, dtype=np.float64).astype(np.float32)
            gap = float(np.max(np.abs(raw_mean - data.mean[row])))
            if gap > 2e-6:
                raise ValueError("CM5 parent embedding mean parity failed")
            largest_delta = max(largest_delta, gap)
            tile_samples.append(fixed_sample(prepared.cm5_tiles, TILES_PER_FAMILY, model.SEED + row))
            tissue_samples.append(np.concatenate([
                fixed_sample(scale.tissue.means, CONTEXT_PER_SCALE, model.SEED + row * 31 + scale.steps)
                for scale in prepared.scales
            ]))
            for scale in prepared.scales:
                counts = tallies[str(scale.steps)]
                counts[0] += len(scale.cm5.cells)
                counts[1] += len(scale.tissue.cells)
            path = scratch / f"bag-{row:04d}.npz"
            pack_slide(path, prepared)
            paths.append(path)
        except Exception as exc:
            # Keep patient keys and original file URLs out of pod output.
            reason = str(exc) if type(exc) is ValueError and str(exc) in (
                "CM5 subset or parent tile count changed",
                "CM5 parent embedding mean parity failed",
            ) else type(exc).__name__
            raise ValueError(f"E509 source row {row + 1} failed ({reason})") from None
        if (row + 1) % 100 == 0:
            print(f"Cached {row + 1} original training slide pairs", flush=True)
    for size, counts in tallies.items():
        expected = audit["scales"][size]
        if counts != [expected["cm5_regions"], expected["tissue_regions"]]:
            raise ValueError(f"Full decoded archive disagrees with the {size}-step audit totals")
    return paths, tile_samples, tissue_samples, largest_delta


def family_samples(samples, fit, families):
    _, first = np.unique(families[fit], return_index=True)
    selected = fit[first]
    values = np.concatenate([samples[row] for row in selected])
    keys = np.repeat(families[selected], [len(samples[row]) for row in selected])
    return p1.FitRows(values, keys)


def partition_blocks(data, cached, fit, held, assignment):
    paths, tiles, tissue = cached
    dictionary = p1.fit_dictionaries(
        family_samples(tiles, fit, data.families),
        family_samples(tissue, fit, data.families),
        fit_families=data.families[fit], held_families=data.families[held], seed=model.SEED,
    )
    feature_sets = []
    for rows in (fit, held):
        store = {name: [] for name in model.ARMS}
        for row in rows:
            slide = unpack_slide(paths[row], data.slide_ids[row])
            weights, intercept = assignment[int(row)]
            actual = p1.feature_blocks(slide, dictionary, weights, intercept)
            shuffled = p1.feature_blocks(slide, dictionary, weights, intercept, spatial_null_seed=SHUFFLE_SEED)
            for name in model.BLOCKS:
                store[name].append(getattr(actual, name).ravel())
                store[name + "_shuffle"].append(getattr(shuffled, name).ravel())
            store["within_scale"].append(actual.within_scale)
        feature_sets.append({arm: np.stack(values) for arm, values in store.items()})
    return feature_sets


def run(lock, inputs, output, scratch):
    if json.loads(lock.read_bytes()) != EXPECTED_LOCK:
        raise ValueError("E509 fit input lock differs from the verified training sources")
    audit = verify_audit(inputs / "coordinate-audit.json")
    data, y, reference = read_original(inputs)
    parts = model.splits(data.folds, data.families)
    heads = model.Heads(data.mean.astype(np.float64), y, data.folds, data.families)
    baseline = np.full(len(y), np.nan)
    for fold in model.FOLDS:
        fit, held = parts[(fold,)]
        weights, intercept = heads.get(fit)
        baseline[held] = heads.x[held] @ weights + intercept
    parity = float(np.max(np.abs(baseline - reference)))
    if not np.isfinite(parity) or parity > 1e-10:
        raise ValueError("The original raw L2 alpha-100 baseline failed E492 rowwise parity")
    ensure_private_directory(output.parent)
    with (
        publish_lock(output),
        TemporaryDirectory(prefix="e509-cache-", dir=scratch) as area,
        TemporaryDirectory(prefix=".e509-publish-", dir=output.parent) as temp,
    ):
        paths, tiles, tissue, pooled_gap = cache_slides(inputs, data, audit, Path(area))
        def evaluate(group, fit, held):
            result = model.evaluate_partition(
                heads,
                lambda f, h, assignment: partition_blocks(data, (paths, tiles, tissue), f, h, assignment),
                fit, held,
            )
            print("Finished partition " + "-".join(map(str, group)), flush=True)
            return result
        choices = model.fit_outer_choices(parts, y, data.folds, evaluate)
        selected = sum(choice["selected"] is not None for choice in choices.values())
        report = {
            "experiment": "E509",
            "scope": "train_only",
            "stage": "nested_p1_spatial_fit",
            "input_lock_sha256": file_digest(lock),
            "coordinate_audit_sha256": AUDIT_SHA,
            "original_rows": len(y),
            "original_families": len(set(data.families)),
            "train_tiles": int(data.counts.sum()),
            "listed_source_bytes": ARCHIVE_BYTES,
            "scratch_cache_bytes": sum(path.stat().st_size for path in paths),
            "e492_baseline_parity_max_abs": parity,
            "decoded_parent_mean_parity_max_abs": pooled_gap,
            "fit_protocol_version": EXPECTED_LOCK["fit_protocol_version"],
            "shuffle_seed": SHUFFLE_SEED,
            "screen_pass_folds": selected,
            "outer_folds": choices,
            "efficacy_fit_run": bool(selected),
        }
        if selected:
            matched = ("screen_selected", "screen_selected_shuffle", "screen_selected_within_scale")
            scores = {name: np.full(len(y), np.nan) for name in (*model.ARMS, *matched)}
            for fold in model.FOLDS:
                fit, held = parts[(fold,)]
                base, corrections = evaluate((fold,), fit, held)
                np.testing.assert_allclose(base, baseline[held], rtol=0, atol=1e-10)
                policy = choices[fold]
                for arm in model.ARMS:
                    index = policy["models"][arm]["alpha_index"]
                    scores[arm][held] = base + corrections[arm][:, index]
                chosen = policy["selected"]
                for name, control in zip(matched, (chosen, f"{chosen}_shuffle", "within_scale"), strict=True):
                    scores[name][held] = scores[control][held] if chosen else base
            if any(not np.isfinite(scoreset).all() for scoreset in scores.values()):
                raise ValueError("Outer efficacy predictions do not cover the original training rows")
            report.update(model.make_report(y, data.families, {BASELINE: baseline, **scores}))
        else:
            report["screen_outcome"] = "stop" if all(c["screen"] == "stop" for c in choices.values()) else "inconclusive"
            report["passes_development_gate"] = False
        ready = Path(temp) / "result"
        ready.mkdir(mode=0o700)
        save_json(ready / "aggregate.json", report)
        ready.rename(output)
    print(f"E509 aggregate published. Efficacy fit ran: {bool(selected)}", flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for key in ("lock", "inputs", "output", "scratch"):
        parser.add_argument(f"--{key}", type=Path, required=True)
    args = parser.parse_args()
    os.umask(0o077)
    with threadpool_limits(limits=8):
        run(args.lock, args.inputs, args.output, args.scratch)


if __name__ == "__main__":
    main()
