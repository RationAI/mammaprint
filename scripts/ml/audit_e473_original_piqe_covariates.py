"""Verify exact original CM5 membership and aggregate existing PIQE QC values."""

import argparse
import csv
import json
import os
import time
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np
import pyarrow.dataset as ds
import pyarrow.parquet as pq

from scripts.ml import audit_e459_fresh_visibility_scope as e459
from scripts.ml import audit_e465_outcome_neutral_visibility as e465
from scripts.ml.e180_tissue_membership_contract import coordinate_digest, native_keys


SCOPE = e459.PUBLIC / 'e473-original-cm5-piqe-protocol.md'
SCOPE_SHA = 'ebb670afed0d75ba67e5e193edd9376476265cd4e593df47ced763aabf734331'
TRAIN, EXPECTED_FAMILIES = 1428, 1413
QC = ['blur_overlap', 'folding_overlap', 'residual_overlap']
GATES = {'blur_overlap': 0.5, 'folding_overlap': 0.1, 'residual_overlap': 0.5}
require, native = e459.require, e459.native


def load_scope():
    native.pinned(SCOPE, SCOPE_SHA)
    paths = {k: Path(v) for k, v in json.loads(e465.E322_PATH.read_bytes()).items()}
    pins = e465.match.read(e459.PUBLIC / 'e322-negative-oof-joint-matching-lock.json', e465.E322_LOCK_SHA)['pins']
    witness = json.loads(native.pinned(paths['e291_receipt'], pins['e291_receipt']).read_bytes())['source_sha256']
    roster, sha, private = e459.PINS['e14']
    with np.load(native.pinned(roster, sha, private=private), allow_pickle=False) as g:
        slides, folds, families = (g[k] for k in ('slides', 'folds', 'families'))
    require(len(slides) == len(set(slides)) == TRAIN and len(set(families)) == EXPECTED_FAMILIES
            and set(folds) == {1, 2, 3, 4, 5}, 'Original training-only roster does not reconcile')
    with np.load(native.pinned(paths['e180_coordinates'], witness['sealed_original_training_coordinate_digests'], private=True), allow_pickle=False) as g:
        canonical_counts, canonical_hashes = (g[k] for k in ('original_counts', 'coordinate_sha256'))
    require(len(canonical_counts) == len(canonical_hashes) == len(slides), 'Original E180 owner-coordinate witness changed')
    return paths, witness, slides, folds, families, canonical_counts, canonical_hashes


def lookup_source(manifest, witness, roster):
    slides = native.pinned(manifest / 'slides.parquet', witness)
    keys = ('id', 'path', 'level', 'stride_x', 'stride_y', 'tile_extent_x', 'tile_extent_y')
    selected = defaultdict(list)
    for r in pq.read_table(slides, columns=list(keys)).to_pylist():
        path = Path(r['path'])
        if path.stem not in roster:
            continue
        require([r[k] for k in keys[2:]] == [2, 112, 112, 224, 224], 'Historical CM5 native grid changed')
        selected[path.stem].append((r['id'], path.suffix.lower()))
    require(set(selected) == set(roster) and all(len(v) == 1 for v in selected.values()),
            'Historical native source samples do not uniquely identify the roster')
    return {slide: rows[0] for slide, rows in selected.items()}


def aggregate_original(tiles, lookup):
    accum = defaultdict(list)
    chosen = {v[0]: k for k, v in lookup.items()}
    require(len(chosen) == TRAIN, 'Original CM5 training slide keys overlap')
    scan = ds.dataset(tiles).scanner(columns=['slide_id', 'x', 'y', *QC],
                                    filter=ds.field('slide_id').isin(sorted(chosen)), use_threads=False, batch_size=131_072)
    for batch in scan.to_batches():
        ids = batch['slide_id'].to_numpy(zero_copy_only=False)
        if len(ids) == 0:
            continue
        require(ids.dtype.kind in {'O', 'U', 'S'}, 'Invalid original source slide key dtype')
        order = np.argsort(ids, kind='stable')
        uid, offsets = np.unique(ids[order], return_index=True)
        xy = np.column_stack([batch[k].to_numpy(zero_copy_only=False) for k in ('x', 'y')])
        val = np.column_stack([batch[q].to_numpy(zero_copy_only=False).astype(np.float64, copy=False) for q in QC])
        grid = native_keys(xy)
        for k, a, b in zip(uid, offsets, [*offsets[1:], len(order)], strict=True):
            idx = order[a:b]
            accum[chosen[k]].append((grid[idx], val[idx]))
    require(set(accum) <= set(lookup), 'Out-of-scope CM5 coordinates returned')
    return accum


def primary_stats(col):
    return float(col.mean(dtype=np.float64)), float(np.quantile(col, 0.1, method='linear')), float(np.count_nonzero(col < 0.60)) / len(col)


def safe_quantile(values):
    return {str(k): float(np.quantile(values, k, method='linear')) for k in (0, 0.1, 0.5, 0.9, 1)}


def original(out, paths, witness, slides, folds, family, expected_counts, expected_hash):
    p = paths['original_tiling']
    tiles = native.pinned(p / 'tiles.parquet', witness['original_tiling_tiles'])
    lookup = lookup_source(p, witness['original_tiling_slides'], set(slides))
    accum = aggregate_original(tiles, lookup)
    primary, adjunct, gaps = [], [], []
    formats, train_fold = defaultdict(list), defaultdict(list)
    below_gate, nonconstant, nonunit = Counter(), Counter(), Counter()
    all_values = {k: {'min': 1.0, 'max': 0.0, 'nonunit_rows': 0, 'num_rows': 0} for k in QC}
    for i, (slide, fold, family_key) in enumerate(zip(slides, folds, family, strict=True)):
        fragments = accum.pop(slide, [])
        if not fragments:
            gaps.append((slide, 'no_matching_original_coord_rows'))
            continue
        coords = np.concatenate([g for g, _ in fragments])
        v = np.concatenate([q for _, q in fragments])
        require(len(coords) == len(v) == expected_counts[i]
                and coordinate_digest(np.sort(coords)) == expected_hash[i].decode(), 'Original CM5 tile membership differs from E180')
        if not np.all(np.isfinite(v) & (v > np.array(list(GATES.values()))) & (v <= 1)):
            gaps.append((slide, 'nonfinite_or_outside_known_historical_quality_gate'))
            continue
        keys = (str(slide), str(family_key), int(fold), len(coords))
        blur = primary_stats(v[:, 0])
        primary.append((*keys, *blur))
        adjunct.append((*keys, *(x for q in range(1, 3) for x in primary_stats(v[:, q])[:2])))
        suffix = lookup[slide][1]
        formats[suffix].append((family_key, len(coords), blur))
        train_fold[int(fold)].append(family_key)
        for col, array in zip(QC, v.T, strict=True):
            summary = all_values[col]
            lo, hi = float(np.min(array)), float(np.max(array))
            summary['min'] = min(summary['min'], lo)
            summary['max'] = max(summary['max'], hi)
            summary['nonunit_rows'] += int(np.count_nonzero(array != 1.0))
            summary['num_rows'] += len(array)
            nonunit[col] += lo < 1
            nonconstant[col] += lo < hi
            below_gate[col] += int(np.count_nonzero(array <= GATES[col]))
    require(not accum and len(primary) + len(gaps) == TRAIN, 'Unexpected unassigned original cases')
    piqe = out / 'piqe-retained-cm5.training.private.csv'
    others = out / 'folding-residual-retained-cm5.training.private.csv'
    keys = ['slide_id', 'normalized_family', 'held_fold', 'n_original_retained_cm5_tiles']
    with piqe.open('x') as stream:
        w = csv.writer(stream, lineterminator='\n')
        w.writerow([*keys, 'piqe_clean_mean', 'piqe_clean_p10_linear', 'piqe_clean_fraction_lt_0_60'])
        w.writerows(primary)
    with others.open('x') as stream:
        w = csv.writer(stream, lineterminator='\n')
        w.writerow([*keys, 'folding_clean_mean', 'folding_clean_p10_linear', 'residual_clean_mean', 'residual_clean_p10_linear'])
        w.writerows(adjunct)
    native.write(out / 'missingness.private.json', {'omissions': gaps})
    features = np.array([x[-3:] for x in primary], dtype=np.float64)
    fmt = {s: {'slides': len(rows), 'families': len(set(x[0] for x in rows)), 'original_tiles': sum(x[1] for x in rows),
               'median_piqe_mean': float(np.median([x[2][0] for x in rows])),
               'slides_some_below_0_60': sum(bool(x[2][2] > 0) for x in rows)} for s, rows in sorted(formats.items())}
    summary = {
        'experiment': 'E473', 'stage': 'original_QC_retained_CM5', 'protocol_sha256': SCOPE_SHA,
        'original_training_slide_count': TRAIN, 'original_training_family_count': EXPECTED_FAMILIES,
        'training_slides_with_exact_valid_QC': len(primary), 'training_families_with_exact_valid_QC': len({x[1] for x in primary}),
        'distinct_oof_folds_verified': len(train_fold), 'retained_cm5_tile_rows': sum(row[3] for row in primary),
        'original_tile_source_bytes': tiles.stat().st_size, 'original_tile_source_sha256': witness['original_tiling_tiles'],
        'by_training_original_source_format': fmt,
        'by_original_held_fold': {str(f): {'slides': len(rows), 'families': len(set(rows))} for f, rows in sorted(train_fold.items())},
        'piqe_retained_tile_scores': all_values['blur_overlap'], 'optional_folding_and_residual_tile_scores': {k: all_values[k] for k in QC[1:]},
        'slides_with_any_value_below_one': dict(nonunit), 'slides_with_within_bag_nonconstant_values': dict(nonconstant),
        'historical_gate_violations_in_eligible_tiles': dict(below_gate),
        'number_with_any_original_tile_below_0_60': int(np.count_nonzero(features[:, 2])),
        'across_slide_covariate_quantiles': {name: safe_quantile(features[:, j]) for j, name in enumerate(('mean_clean', 'p10_clean', 'fraction_lt_0_60'))},
        'missing_cases': len(gaps), 'private_original_piqe_table_sha256': native.sha(piqe),
        'private_folding_and_residual_table_sha256': native.sha(others), 'pixel_bodies_or_prediction_arrays_opened': 0,
    }
    native.write(out / 'original.deidentified.json', summary)
    return summary


def wider(out, paths, witness, slides):
    source = paths['production_scan']
    tiles = native.pinned(source / 'tiles.parquet', witness['original_production_scan_tiles'])
    lookup = lookup_source(source, witness['original_production_scan_slides'], set(slides))
    rev = {v[0]: k for k, v in lookup.items()}
    cols = ['slide_id', 'tissue_overlap', *QC]
    scanner = ds.dataset(tiles).scanner(columns=cols, filter=ds.field('slide_id').isin(sorted(rev)), use_threads=False, batch_size=131_072)
    seen, totals = Counter(), Counter()
    lo, hi = 1.0, 0.0
    for batch in scanner.to_batches():
        if not len(batch):
            continue
        ids = batch['slide_id'].to_numpy(zero_copy_only=False)
        uid, counts = np.unique(ids, return_counts=True)
        seen.update({rev[k]: int(n) for k, n in zip(uid, counts, strict=True)})
        gate = {'tissue_overlap': 0.25, **GATES}
        for q, lower in gate.items():
            value = batch[q].to_numpy(zero_copy_only=False)
            require(np.all(np.isfinite(value) & (value > lower) & (value <= 1)), 'Cached wider tile thresholds differ from written provenance')
            if q == 'blur_overlap':
                lo, hi = min(lo, float(value.min())), max(hi, float(value.max()))
                totals['retained_piqe_rows_below_0_60'] += int(np.count_nonzero(value < 0.60))
    require(len(seen) == TRAIN, 'Wider cached tile mask exposure is incomplete for original training OOF roster')
    result = {'experiment': 'E473', 'stage': 'wider_L2_cached_threshold_scan_coverage', 'training_slide_count': len(seen),
              'blur_overlap_min_max': [lo, hi], 'train_QC_retained_rows': sum(seen.values()), 'tile_source_bytes': tiles.stat().st_size,
              'tile_source_sha256': witness['original_production_scan_tiles'], **dict(totals),
              'stored_values_pass_original_tissue_and_three_QC_gates': True, 'whole_slide_or_rejected_tiles_available': False}
    native.write(out / 'wider.deidentified.json', result)
    return result


def main():
    os.umask(0o077)
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument('--mode', choices=['original', 'wider'], required=True)
    cli.add_argument('--out', type=Path, required=True)
    args = cli.parse_args()
    native.owner(args.out, directory=True)
    start = time.monotonic()
    paths, witness, slides, *rest = load_scope()
    result = original(args.out, paths, witness, slides, *rest) if args.mode == 'original' else wider(args.out, paths, witness, slides)
    print(native.encoded(result).decode(), end='')
    print(f'E473 {args.mode} elapsed_seconds {time.monotonic() - start:.3f}')


if __name__ == '__main__':
    main()
