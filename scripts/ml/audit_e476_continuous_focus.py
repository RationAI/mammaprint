"""Verify contrast-normalized focus indicators on fixed native human and BIFOCAL support."""

import argparse
import itertools
import json
import math
import os
import time
from collections import Counter, defaultdict
from fractions import Fraction
from pathlib import Path

import numpy as np
import tifffile
from scipy import ndimage

from scripts.ml import audit_e462_optical_gaussian_focus_range as optical
from scripts.ml import audit_e471_fresh_focus as human
from scripts.ml import acquire_e420_project_native_he as io
from scripts.ml import restore_e440_project_beetle_context as bounds


ROOT = Path('outputs/mask-error-driven-loop-20261205')
PROTOCOL_SHA = '43a35fa364b248de3394757ffb323e1fdf9de6a91f4bb3c26ea624b47c4e2bb0'
E462_REPORT_SHA = 'c8a8a53f895fd1c81fff97eb1d2ea378200fd0679fc993b2909c697110eb7db6'
E462_WORKER_SHA = '810a4bd7960302f17bd82be2e579a0d2429a7fee94909a4b615924e5d77731b4'
E469_CLOSURE_SHA = '5d8d0f19cf2f1a1e7a2ea1ff0b4a5a3318bd7ab331fcc5cf49940cadcd204ede'
E469_PREP_SHA = '8eec141c832c50518e4a59c44c2d54c19e02d9fa2012a23da62e4e27ffbb5c39'
PITCH = (0.242797397769517,) * 2
SIDE, HALO, MIN_SUPPORT, TOL = 896, 32, 0.40, 1e-12
SIGMA = 0.50
OPTICAL_Z = (-5.0, -2.0, 0.0, 2.0, 5.0)
METRICS = ('absolute_energy', 'normalized_high_frequency')
require = io.require


def read(path, digest, *, private=True):
    if private:
        return json.loads(io.read_private(path, digest, limit=500_000))
    require(not path.is_symlink() and bounds.sha_file(path) == digest, 'Frozen scientific source differs')
    return json.loads(path.read_bytes())


def write(path, data):
    io.write_private(path, io.encoded(data))


def blur(gray, mpp, sigma):
    return ndimage.gaussian_filter(gray, tuple(sigma / value for value in reversed(mpp)), truncate=4, mode='reflect')


def energy(gray, mpp):
    score = optical.previous.gradient_energy(gray, mpp)
    independent = optical.independent_energy(gray, mpp)
    require(np.max(np.abs(score - independent)) <= TOL, 'Direct calibrated Sobel stencil disagrees')
    return score


def ratio(before, after):
    return None if before <= TOL else 1 - after / before


def evaluate(gray, mpp, mask):
    measure = lambda im: float(np.mean(energy(im, mpp)[mask], dtype=np.float64))
    before, after = measure(gray), measure(blur(gray, mpp, SIGMA))
    return {'absolute_energy': before, 'normalized_high_frequency': ratio(before, after)}


def compare(a, b):
    if abs(a - b) <= TOL:
        return 'tie'
    return 'higher' if a > b else 'lower'


def fixtures():
    mpp = (0.23, 0.27)
    mask = np.zeros((128, 128), dtype=bool)
    mask[20:-20, 20:-20] = True
    flat = evaluate(np.full(mask.shape, 0.5), mpp, mask)
    require(flat == {'absolute_energy': 0.0, 'normalized_high_frequency': None}, 'Flat normalized focus should be missing')
    y, x = np.indices(mask.shape)
    gray = 0.5 + 0.12 * np.sin(x / 2) + 0.09 * np.cos((x + y) / 7)
    base, affine = evaluate(gray, mpp, mask), evaluate(0.8 * gray + 0.1, mpp, mask)
    soft, softer = [evaluate(blur(gray, mpp, s), mpp, mask) for s in (0.5, 1.0)]
    require(abs(affine[METRICS[0]] / base[METRICS[0]] - 0.64) <= TOL
            and abs(affine[METRICS[1]] - base[METRICS[1]]) <= TOL,
            'Independent synthetic contrast control failed')
    require(all(base[k] > soft[k] > softer[k] for k in METRICS), 'Fixed multiscale Gaussian control failed')
    return {'flat_has_zero_energy_and_missing_ratio': True, 'test_texture_has_both_monotone_blur_responses': True,
            'affine_control_energy_scales_and_ratio_is_invariant': True, 'calibrated_sobel_matches_independent_stencil': True}


def human_panel(root):
    public = read(root / 'receipt.deidentified.json', human.E468_PUBLIC_SHA)
    private = read(root / 'receipt.private.json', human.E468_PRIVATE_SHA)
    require(public['status'] == 'verified_exact_native_contexts' and not public['scope_was_synthetic_fixture']
            and public['protected_receipt_sha256'] == human.E468_PRIVATE_SHA and public['verified_zero_phase_checks'] == 80
            and len({f['frame_id'] for f in private['frames']}) == len(private['frames']) == 16, 'Complete verified human native geometry required')
    out = []
    center = (slice(HALO, HALO + SIDE),) * 2
    for frame in private['frames']:
        f = frame['footprint_native_xyxy']
        c = frame['context_native_xyxy']
        require(bounds.image_shape(f) == (SIDE, SIDE) and all(f[i] - c[i] == 475 for i in (0, 1))
                and all(v['native_phase_xy'] == [0, 0] for v in frame['registration_complete_and_four_chunks']),
                'Exact original 896px human footprint moved')
        rgb = human.array_at(root, frame, 'native', 1846)
        expanded = (f[0] - HALO, f[1] - HALO, f[2] + HALO, f[3] + HALO)
        layer = rgb[bounds.relative_slice(expanded, c)]
        require(layer.shape == (SIDE + 2 * HALO, SIDE + 2 * HALO, 3), 'Original registered convolution halo unavailable')
        source_tissue = (layer.min(axis=-1) < 220) & (np.ptp(layer, axis=-1) >= 12)
        eroded = ndimage.binary_erosion(source_tissue, structure=np.ones((3, 3), dtype=bool))
        mask = np.zeros_like(eroded)
        mask[center] = eroded[center]
        count = int(mask.sum())
        record = {k: frame[k] for k in ('frame_id', 'source_slot', 'field_slot', 'native_rgb_sha256')}
        record |= {'fixed_native_tissue_pixels': count, 'tissue_fraction': count / SIDE**2, 'whole_footprint_native_pixels': SIDE**2}
        if count / SIDE**2 < MIN_SUPPORT:
            record['arms'] = None
        else:
            gray = optical.optics.luma(layer)
            fields = {'native': gray, 'affine_only': 0.8 * gray + 0.1, 'gaussian_0_5': blur(gray, PITCH, 0.50), 'gaussian_1_0': blur(gray, PITCH, 1.0)}
            record['arms'] = {name: evaluate(image, PITCH, mask) for name, image in fields.items()}
            original, affine = (record['arms'][k] for k in ('native', 'affine_only'))
            require(abs(affine[METRICS[0]] - 0.64 * original[METRICS[0]]) <= TOL
                    and ((original[METRICS[1]] is None and affine[METRICS[1]] is None)
                         or (original[METRICS[1]] is not None and affine[METRICS[1]] is not None
                             and abs(affine[METRICS[1]] - original[METRICS[1]]) <= TOL)), 'Human affine parity does not verify')
        out.append(record)
    return out


def optical_reference(manifest, geometry_path):
    require(bounds.sha_file(optical.__file__) == E462_WORKER_SHA
            and bounds.sha_file(optical.previous.__file__) == optical.REUSED_WORKER_SHA, 'Frozen BIFOCAL operator changed')
    require(bounds.sha_file(manifest) == optical.SOURCE_SHA, 'Exact paired optical source manifest changed')
    expected = read(ROOT / 'e462-optical-gaussian-focus-range-result.json', E462_REPORT_SHA, private=False)
    original = read(ROOT / 'e129-bifocal-local-focus-sensitivity.json', optical.PREVIOUS_SHA, private=False)
    saved = read(geometry_path, optical.GEOMETRY_SHA)
    prepared, geometry = optical.previous.supports(manifest, ROOT / 'e127-bifocal-cross-scanner-registration.json',
                                                  original['geometry']['protocol_sha256'])
    require(geometry == saved and len(geometry['eligible_squares']) == 16 and len(prepared) == 2, 'Exact E129 optical geometry changed')
    data = {}
    max_error = 0.0
    for scanner, (path, spec, mpp, context, regions, _) in prepared.items():
        reference = geometry['native_support_by_scanner'][scanner]
        out = {k: {} for k in geometry['eligible_squares']}
        expected_planes = expected['optical_and_gaussian_by_square'][scanner]
        with tifffile.TiffFile(path, _multifile=False, _useframes=False) as stack:
            for z in OPTICAL_Z:
                idx = optical.optics.Z_OFFSETS.index(z)
                gray = optical.optics.luma(optical.optics.read_roi(stack, idx, spec, context))
                observed = energy(gray, mpp)
                residual = energy(blur(gray, mpp, SIGMA), mpp)
                for name, (box, w, _) in regions.items():
                    if name not in out:
                        continue
                    absolute = optical.previous.weighted(observed, box, context, w)
                    after = optical.previous.weighted(residual, box, context, w)
                    norm_abs = absolute / reference[name]['z0_energy_per_um2']
                    mismatch = abs(norm_abs - expected_planes[name]['optical'][str(z)])
                    require(mismatch <= TOL, 'E462 absolute Sobel energy parity failed')
                    max_error = max(max_error, mismatch)
                    out[name][str(z)] = {'absolute_energy': absolute, 'normalized_high_frequency': ratio(absolute, after), 'E462_absolute_ratio': norm_abs}
        data[scanner] = out
    return data, max_error


def distributions(values):
    vv = [x for x in values if x is not None]
    return {str(k): float(np.quantile(vv, k)) for k in (0, 0.1, 0.5, 0.9, 1)} if vv else None


def human_aggregate(records):
    eligible = [r for r in records if r['arms'] is not None]
    comparisons = defaultdict(dict)
    for key in METRICS:
        for control in ('affine_only', 'gaussian_0_5', 'gaussian_1_0'):
            c = Counter()
            for row in eligible:
                a, b = [row['arms'][name][key] for name in ('native', control)]
                c['unavailable' if a is None or b is None else compare(a, b)] += 1
            comparisons[key][control] = dict(c)
    return {'original_fields': len(records), 'eligible_fields': len(eligible), 'insufficient_fixed_tissue_support': len(records) - len(eligible),
            'original_tissue_fraction_quantiles': distributions([v['tissue_fraction'] for v in records]),
            'native_metric_quantiles': {key: distributions([r['arms']['native'][key] for r in eligible]) for key in METRICS},
            'native_vs_perturbation_counts': dict(comparisons)}


def optical_aggregate(scans):
    summary = {}
    for name, polygons in scans.items():
        sides = {}
        for distance in (2, 5):
            q = {}
            for metric in METRICS:
                c = Counter()
                for row in polygons.values():
                    here, left, right = [row[str(v)][metric] for v in (0.0, -float(distance), float(distance))]
                    if here is None or left is None or right is None:
                        c['unavailable'] += 1
                        continue
                    against = [compare(here, x) for x in (left, right)]
                    c[['z0_higher_than_neither', 'z0_higher_than_one', 'z0_higher_than_both'][against.count('higher')]] += 1
                    c['polygon_with_any_tie'] += 'tie' in against
                    c['tied_individual_directions'] += against.count('tie')
                q[metric] = dict(c)
            sides[str(distance)] = q
        summary[name] = sides
    return summary


def phase_numeric(args):
    checks = fixtures()
    tissue = human_panel(args.native)
    scans, error = optical_reference(args.manifest, args.geometry)
    raw = {'experiment': 'E476', 'protocol_sha256': PROTOCOL_SHA, 'human_E468_receipt_sha256': human.E468_PRIVATE_SHA,
           'outcomes_roles_or_reader_returns_opened': False, 'human': tissue, 'physical_BIFOCAL': scans}
    write(args.output, raw)
    summary = {'experiment': 'E476', 'stage': 'numeric_before_role_release', 'protocol_sha256': PROTOCOL_SHA,
               'fixture_controls': checks, 'human_native': human_aggregate(tissue), 'physical_BIFOCAL': optical_aggregate(scans),
               'historical_E462_overlapping_ratios_checked': 160, 'max_absolute_E462_ratio_error': error,
               'private_measurements_sha256': bounds.sha_file(args.output)}
    write(args.aggregate, summary)


def phase_join(args):
    a, b = [io.read_private(path, args.numeric_sha, limit=500_000) for path in (args.first, args.repeat)]
    require(a == b, 'Both unpublished numeric files must reproduce exactly before grade custody')
    raw = json.loads(a)
    require(raw['experiment'] == 'E476' and raw['protocol_sha256'] == PROTOCOL_SHA and not raw['outcomes_roles_or_reader_returns_opened'],
            'Missing verified role-blind numeric provenance')
    i = {r['frame_id']: r for r in raw['human']}
    root = args.e469
    stage = read(root / 'preparation.json', E469_PREP_SHA)
    proof = read(root / 'closure/closure.private.json', E469_CLOSURE_SHA)
    require(proof['experiment'] == 'E469' and proof['two_neutral_closures_byte_identical']
            and proof['preparation_receipt_sha256'] == E469_PREP_SHA
            and proof['neutral_packet_seal_sha256'] == stage['neutral_packet_seal_sha256'], 'Pinned reviewed E469 seal differs')
    matrix_sha = proof['artifacts']['matrix.private.json']
    copies = [io.read_private(root / 'closure' / run / 'matrix.private.json', matrix_sha, limit=200_000) for run in ('first', 'repeat')]
    require(copies[0] == copies[1], 'Two E469 reader matrices differ')
    graded = {r['member_alias']: r for r in json.loads(copies[0])}
    require(len(graded) == 32, 'Exact E469 reviewed member assignments changed')
    custody = read(root / 'packets/custody/role-map.private.json', stage['owner_role_map_sha256'])
    require(custody['experiment'] == 'E469' and custody['e468_protected_receipt_sha256'] == raw['human_E468_receipt_sha256']
            and custody['neutral_packet_seal_sha256'] == proof['neutral_packet_seal_sha256'] and len(custody['routes_by_packet_alias']) == 2,
            'Protected E469 alias link does not bind to original numeric fields')
    calls = defaultdict(list)
    for packet, visits in sorted(custody['routes_by_packet_alias'].items()):
        require({r['source_member_private'] for r in visits} == set(i) and len(visits) == 16, 'Each original neutral reader must cover all 16 exact fields')
        for visit in visits:
            key = visit['source_member_private']
            alias = visit['member_alias']
            grade = graded[alias]
            require(all(visit[k] == i[key][k] for k in ('native_rgb_sha256', 'source_slot', 'field_slot'))
                    and grade['packet_alias'] == packet and grade['gradability'] in ('gradable', 'limited', 'ungradable'), 'Reader slot or exact grade lineage differs')
            calls[key].append(grade['gradability'])
    groups = defaultdict(list)
    neutral_counts = Counter()
    for key, grades in calls.items():
        require(len(grades) == 2, 'Expected exactly two original calls per numeric row')
        name = grades[0] if grades[0] == grades[1] else 'discordant'
        groups[name].append(i[key])
        neutral_counts[' + '.join(sorted(grades))] += 1
    compare_by_metric = {}
    for metric in METRICS:
        rows = {group: [row['arms']['native'][metric] if row['arms'] else None for row in values] for group, values in groups.items()}
        good, bad = ([x for x in rows.get(label, []) if x is not None] for label in ('gradable', 'limited'))
        win = Counter(compare(x, y) for x, y in itertools.product(good, bad))
        n = len(good) * len(bad)
        compare_by_metric[metric] = {'each_grade_group_total': {k: len(v) for k, v in rows.items()},
                                     'each_grade_group_with_a_score': {k: sum(x is not None for x in v) for k, v in rows.items()},
                                     'scores_by_consensus_group': {k: distributions(v) for k, v in rows.items()},
                                     'consensus_gradable_limited_pairs': n,
                                     'gradable_above_limited': win['higher'], 'gradable_below_limited': win['lower'], 'ties': win['tie'],
                                     'tie_half_concordance': str(Fraction(2 * win['higher'] + win['tie'], 2 * n)) if n else None}
    write(args.output, {'experiment': 'E476', 'protocol_sha256': PROTOCOL_SHA, 'exact_pre_grade_numeric_sha256': args.numeric_sha,
                        'E469_closure_sha256': E469_CLOSURE_SHA, 'grade_patterns_all_16': dict(neutral_counts),
                        'consensus_visibility_comparison': compare_by_metric, 'assay_outcomes_scores_or_ridge_fits_read': False})


def main():
    os.umask(0o077)
    protocol = ROOT / 'e476-continuous-native-focus-protocol.md'
    require(bounds.sha_file(protocol) == PROTOCOL_SHA, 'Frozen E476 before-read protocol differs')
    p = argparse.ArgumentParser(description=__doc__)
    sub = p.add_subparsers(dest='phase', required=True)
    numeric = sub.add_parser('numeric')
    for n in ('native', 'manifest', 'geometry', 'output', 'aggregate'):
        numeric.add_argument('--' + n, type=Path, required=True)
    join = sub.add_parser('join')
    for n in ('first', 'repeat', 'e469', 'output'):
        join.add_argument('--' + n, type=Path, required=True)
    join.add_argument('--numeric-sha', required=True)
    args = p.parse_args()
    io.private_directory(args.output.parent)
    start = time.monotonic()
    if args.phase == 'numeric':
        phase_numeric(args)
    else:
        phase_join(args)
    print(f'E476 {args.phase} completed in {time.monotonic() - start:.3f}s')


if __name__ == '__main__':
    main()
