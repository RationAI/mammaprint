"""Freeze an owner-only E459 visibility scope from cached coordinate metadata."""

import argparse
import csv
import json
import os
import re
from collections import Counter, defaultdict
from fractions import Fraction
from pathlib import Path

import numpy as np

from scripts.ml import prepare_e426_blinded_he_reader_packets as native
from scripts.ml.prepare_e453_blinded_negative_review import CONTEXT, FOOTPRINT, PITCH


TMP = Path('/private/tmp')
PUBLIC = Path('outputs/mask-error-driven-loop-20261205')
PINS = {
    'e14': (TMP / 'e296-matched-oof-controls.YhOC1Jf2/e14-training-reference.private.npz', '649e662d975c5d3637479135e33bc816186b6befdc8c332494f974c403c3b33e', True),
    'e295': (TMP / 'e295-grouped-oof-control.z0PdfYlX/selection.private.json', 'f24c9ce9d7df61ff0ea4849e9d91be43641486f893fd442271f453e36fb6ed1e', True),
    'e420': (PUBLIC / 'e420-project-native-he-complete.json', '3f1c5c6f2beb0f0b1a72ca60245991319d007c19e8f76361e3fb97116c599ad2', False),
    'e426': (PUBLIC / 'e426-blinded-native-he-reader-preparation.json', '4f9f4796a3072fd400598316240169e6a97d292209e56c1ccb12cb386a31beaa', False),
    'e429': (TMP / 'e429-native-feasibility-final.fqj0ecvs/first/primary-pair-routing.private.json', 'a893481b15610c604bfa4ff8b55463b56872098ae098f08da6a8145b791ece4b', True),
    'e443': (TMP / 'e443-blank-qa.4dsZva5N/first.private.json', 'a831b610d91f6d3f9702fa44c3376ed2633e6c2183b4a09629c235f843f48e51', True),
    'e444': (PUBLIC / 'e444-negative-native-input-readiness.json', 'ba6f44f100f2b3763799f5d96c73fde2b0e61f82f047398b38a489eca9280016', False),
    'e445': (TMP / 'e445-negative-localized.UEgXeKqb/first.private.json', 'd20ea7a2b75a03fa4d8f0d62dbbf68a79559d4001c14e063d86af52331c81bf3', True),
    'e453': (TMP / 'e453-he.bdC9Z727/packets/custody/pair-role-routing.private.json', '98a147f464ef2ac4cf6ce174f75093c35221b68fa78a55f9c618054552497a72', True),
    'e456': (PUBLIC / 'e456-crossed-blinded-he-review-paired.json', 'cda6105b36d0161988663b2165c28956390d3295ceebb1a1202f8ff96e44df96', False),
    'e334-request': (TMP / 'e331-negative-fields.dDn9JiPW/acquisition.private.json', '921c27ad480c6184737f4a7d1976ae46d626282fe116f7180988cd0d22bc4ea9', True),
    'e334-pixels': (TMP / 'e334-negative-miss-registration.X8CvpE6Q/pixels/receipt.json', '6b29ae86901a0fabafed65fb1badbd1116339ee6ef8cca2bcb36424f62583907', True),
    'e334-geometry': (TMP / 'e334-negative-miss-registration.X8CvpE6Q/metadata/crop-plan.private.json', '6505c3ff9992caae558df1acf97f259e1c8d2bb2bcd194073478859ee88ccf3b', True),
    'e82': (TMP / 'e82-e48-oof-evidence.WYzI66ZO/slides-fields.private.json', 'e63c5fbe330f9b4ac6c7ac639441dbd274f29f8c3ebdd219e03dc8e7d11c122a', True),
    'e110': (TMP / 'e110-project-mitosis-plan/locked-native-batch/verified-source-crops.private.json', '9bad1f9b2771cf195815efc6af50a26792cfe533e4631445c754466e37f7e9d5', True),
    'e255': (TMP / 'e255-blind-e249-fields.1kueh4ny/packet-seal.json', '4806bc7c1f71ddc2a60f117f72ecdbe08247b1ab3ba78fa2533017900e0d5265', True),
}
ROSTER_SHA = '04c81a814fb184efc20cfd995f8b88739e7d4bd14c09e9fb0f17e7bc14258a54'
E421_SCOPE_SHA = '748d517c9a754b1fa1ca3af145994481a12266387661d2498df87a9c39f48ff5'
E420_ROOT = TMP / 'e420-project-native.LZgZtz7C'
GEO_ROOT = TMP / 'e421-tilseg-project-fields'
FIELDS = {'miss': ('control-A', 'control-B'), 'correct': ('low_epithelial_target', 'high_epithelial_comparator')}
MARGIN = (CONTEXT - FOOTPRINT) // 2
require = native.require


def document(key):
    path, checksum, private = PINS[key]
    return json.loads(native.pinned(path, checksum, private=private).read_bytes())


def within(inner, outer):
    return all(outer[i] <= inner[i] < inner[i + 2] <= outer[i + 2] for i in (0, 1))


def overlaps(a, b):
    return all(max(a[i], b[i]) < min(a[i + 2], b[i + 2]) for i in (0, 1))


def footprint(x, y):
    return (x, y, x + FOOTPRINT, y + FOOTPRINT)


def frame(tile):
    return tuple(value + offset for value, offset in zip(tile, (-MARGIN, -MARGIN, MARGIN, MARGIN), strict=True))


def oof_rows():
    path, digest, private = PINS['e14']
    roster = Path((TMP / 'e316-roster-path.private').read_text().strip())
    with native.pinned(roster, ROSTER_SHA, private=True).open() as fh:
        saved = {row['slide_id']: row for row in csv.DictReader(fh) if row['split'] == 'train'}
    with np.load(native.pinned(path, digest, private=private), allow_pickle=False) as data:
        slides, family, fold = (data[key].reshape(-1).tolist() for key in ('slides', 'families', 'folds'))
        target, pred = (data[key].reshape(-1) for key in ('target', 'pred_100'))
    require(len(set(slides)) == len(saved) == 1428 and np.isfinite(target).all() and np.isfinite(pred).all(), 'Fixed OOF roster changed')
    rows = {}
    for slide, fam, split_fold, y, score in zip(slides, family, fold, target, pred, strict=True):
        require(saved[slide]['split'] == 'train' and int(saved[slide]['fold']) == split_fold, 'Original split or fold mismatch')
        rows[slide] = {'family': fam, 'fold': split_fold, 'strong': bool(abs(y) >= 0.30),
                       'side': 'positive' if y >= 0 else 'negative', 'outcome': 'correct' if (y >= 0) == (score >= 0) else 'miss'}
    return rows


def excluded_families(rows):
    document('e456')
    e453 = document('e453')
    e445 = document('e445')
    a = {Path(record['source_locator_owner_only']).stem for packet in e453['routes_by_packet_alias'].values() for record in packet if record['primary']}
    b = {Path(r['private_original_wsi_locator']).stem for r in e445['primary_pairs']}
    families = {rows[slide]['family'] for slide in a}
    require(a == b and len(a) == len(families) == 4, 'Original four E456 families do not reconcile')
    return families


def matched_cases(rows, excluded):
    chosen = {}
    doc = document('e295')
    for src, audit in zip(doc['requests'], doc['selection_audit'], strict=True):
        match = src['anchor']
        miss = src['anchor_private']
        correct = src['control_private']
        require(audit['anchor'] == match and all(audit[k] for k in ('same_format', 'same_assay_year', 'same_original_fold'))
                and miss['fold'] == correct['fold'] and miss['year'] == correct['year']
                and miss['format'] == correct['format'] and not audit['format_or_year_relaxed'], 'Original same-fold/year/format selection changed')
        for case, source, role in [(match, miss, 'miss'), ('E305-control-for-' + match, correct, 'correct')]:
            info = rows[source['slide_id']]
            require(info['side'] == 'positive' and info['outcome'] == role and info['strong']
                    and info['family'] == source['family'] and info['fold'] == source['fold'], 'Original training record failed its exact sign/family gate')
            chosen[case] = dict(info, original_case=case, matched_pair=match, slide_id=source['slide_id'])
    families = {r['family'] for r in chosen.values()}
    require(len(chosen) == len(families) == 4 and families.isdisjoint(excluded), 'Positive set has an overlap or missing family')
    return chosen


def history(pairs):
    prior = defaultdict(list)
    by_rgb = {source['canonical_rgb_sha256']: source for _, source in pairs}
    for row in document('e429'):
        prior[row['case_private']].extend([row['target_native_xyxy_private'], row['comparator_native_xyxy_private']])
    for row in document('e443')['cases']:
        canonical = row['original_canonical_source']
        source = by_rgb[canonical['canonical_rgb_sha256']]
        require(all(source[key] == value for key, value in canonical.items()), 'E443 exact source mismatch')
        prior[source['case']].extend(tile['context'] for tile in row['selected']['tiles'].values())
    e426 = document('e426')
    require(e426['unavailable_details'] == 0 and e426['native_detail_side_px'] == native.DETAIL_SIDE, 'E426 exact detail provenance changed')
    for spec, source in pairs:
        bounds = source['canonical_l0_xyxy']
        local = [value - bounds[i % 2] for i, value in enumerate(spec['historical_l0_anchor_xyxy'])]
        detail, _ = native.detail_box(bounds[2] - bounds[0], bounds[3] - bounds[1], local)
        require(detail is not None, 'Expected historical E426 native detail')
        prior[spec['case']].extend([spec['historical_l0_anchor_xyxy'], [value + bounds[i % 2] for i, value in enumerate(detail)]])
    require(sorted(map(len, prior.values())) == [8, 8, 18, 18], 'Unexpected original high-resolution exclusion count')
    return prior


def choose_field(spec, source, coords, prior, scope_root):
    array_path = Path(source['canonical_rgb_npy_path'])
    native.owner(array_path)
    h, w, channels = source['canonical_rgb_shape_yx3']
    require(channels == 3 and array_path.stat().st_size == h * w * 3 + 128
            and re.fullmatch('[a-f0-9]{64}', source['canonical_rgb_sha256'])
            and source['canonical_l0_xyxy'] == coords['l0_xyxy']
            and source['original_mask_geometry_sha256'] == coords['e418_original_mask_geometry_sha256']
            and Path(source['source_locator']).stem == Path(coords['e418_private_source_locator']).stem
            and source['source_metadata_sha256'] == coords['e418_source_metadata_sha256']
            and spec['native_pitch_um_xy'] == [PITCH, PITCH]
            and source['registration']['max_abs_shift_l2_pixels'] == 0, 'RGB custody, footprint provenance, pitch or registration changed')
    xy_path = native.pinned(scope_root / coords['e421_field_file'], coords['e421_field_sha256'], private=True)
    with np.load(xy_path, allow_pickle=False) as data:
        xy = data['xy_l0']
    n = coords['original_complete_footprints']
    require(xy.shape == (n, 2) and xy.dtype == np.int64 and len(set(map(tuple, xy.tolist()))) == n, 'Invalid original coordinate membership')
    original = list(map(lambda x: Fraction(str(x)), spec['original_continuous_l2_xyxy']))
    cx, cy = [(original[i] + original[i + 2]) * 2 for i in range(2)]
    counts = {'original_cm5_footprints': n, 'full_1846_context_within_registered_source': 0, 'full_1846_context_disjoint_from_prior_native_views': 0}
    candidates = []
    for x, y in xy.tolist():
        tile = footprint(x, y)
        outer = frame(tile)
        require(within(tile, coords['l0_xyxy']), 'Original footprint is incomplete')
        if not within(outer, coords['l0_xyxy']):
            continue
        counts['full_1846_context_within_registered_source'] += 1
        if any(overlaps(outer, old) for old in prior):
            continue
        counts['full_1846_context_disjoint_from_prior_native_views'] += 1
        d2 = (x + FOOTPRINT // 2 - cx) ** 2 + (y + FOOTPRINT // 2 - cy) ** 2
        candidates.append((d2, x, y))
    require(bool(candidates), 'At least one fixed field lacks admissible fresh native support')
    _, x, y = min(candidates)
    tile = footprint(x, y)
    return counts, {
        'original_field': spec['field'], 'member_id': source['field_id'],
        'canonical_rgb_npy_path': source['canonical_rgb_npy_path'], 'canonical_rgb_sha256': source['canonical_rgb_sha256'],
        'canonical_rgb_shape_yx3': source['canonical_rgb_shape_yx3'], 'canonical_l0_xyxy': source['canonical_l0_xyxy'],
        'source_locator': source['source_locator'], 'source_metadata_sha256': source['source_metadata_sha256'],
        'footprint_native_xyxy': list(tile), 'context_native_xyxy': list(frame(tile)),
        'coordinate_archive_sha256': coords['e421_field_sha256'],
        'prior_exact_native_regions_xyxy': prior,
    }


def other_sources(rows, excluded, chosen):
    receipt = document('e334-pixels')
    document('e444')
    root = PINS['e334-pixels'][0].parent / 'registered-cache.private'
    request = document('e334-request')['matched_control_requests'][0]
    path = request['private_original_wsi_locator']
    neg = rows[Path(path).stem]
    require(neg['side'] == 'negative' and neg['outcome'] == 'miss' and neg['strong'] and neg['family'] not in excluded
            and neg['family'] not in {r['family'] for r in chosen.values()}, 'E334 changed frozen OOF or family eligibility')
    geometry = document('e334-geometry')
    require(native.sha(PINS['e334-geometry'][0]) == receipt['metadata_plan_sha256'], 'E334 registered geometry digest mismatch')
    stored = []
    for row, geom in zip(receipt['fields'], geometry['fixed_fields'], strict=True):
        files = {}
        for stem, size, digest in [('crop', 'crop_bytes', 'native_crop_sha256'), ('anchor', 'anchor_bytes', 'anchor_sha256')]:
            raster = root / (row['alias'] + '-' + stem + '.png')
            native.owner(raster)
            require(raster.stat().st_size == row[size], 'E334 archived raster size changed')
            files[stem] = {'owner_path': str(raster), 'previously_verified_sha256': row[digest]}
        stored.append({'geometry': geom, 'images': files})
    e82 = document('e82')
    strong = Counter()
    e82_cached = sum(Path(v['reader_image']).is_file() and all(Path(p).is_file() for p in v['native_roi_paths'].values()) for v in e82['fields'].values())
    for row in e82['slides'].values():
        ref = rows[row['slide_id']]
        require(ref['outcome'] == 'miss' and ref['family'] not in excluded, 'E82 frozen OOF eligibility changed')
        strong[ref['side'] + ('_strong' if ref['strong'] else '_below_strong')] += 1
    archive = document('e110')
    e110_cached = sum(1 for _ in PINS['e110'][0].parent.glob('locked-*.png'))
    e255 = document('e255')
    e255_cached = sum(1 for _ in PINS['e255'][0].parent.rglob('*.png'))
    require(e82_cached == 12 and len(stored) == 2 and e110_cached == 11 and e255_cached == 12, 'Archived inventory counts changed')
    return {
        'E334': {'strong_negative_misses': 1, 'eligible_matched_correct_controls': 0, 'registered_2060px_l2_fields': len(stored), 'registered_512px_l0_anchors': len(stored)},
        'E82': {'cached_registered_field_sets': e82_cached, **dict(strong), 'correct_controls': 0, 'historical_score_selection': True},
        'E110': {'prior_verified_native_crops': len(archive['ordered_verified_sources']), 'remaining_batch_native_crops_found': e110_cached, 'split': 'archived_validation'},
        'E255': {'prior_verified_display_crops': e255['reader_fields'], 'cached_display_crops_found': e255_cached, 'split': 'archived_validation'},
    }, {'source_locator': path, 'oo_frozen': neg, 'fields': stored}


def audit(scope_root):
    complete = document('e420')
    pairs = native.source_geometry(E420_ROOT, complete)
    scope = json.loads(native.pinned(scope_root / 'scope.private.json', E421_SCOPE_SHA, private=True).read_bytes())
    specs = {(v['case'], v['field']): v for v in scope['fields']}
    require(len(specs) == 12 and scope['approved_e420_request_plan_sha256'] == complete['hashes']['plan'], 'E421 original geometry archives changed')
    by_key = {(v['case'], v['field']): (s, v) for s, v in pairs}
    prior = history(pairs)
    rows = oof_rows()
    distinct = excluded_families(rows)
    cases = matched_cases(rows, distinct)
    output, counts = [], []
    for pair_index, match in enumerate(('E280', 'E285'), start=1):
        for role, case in [('miss', match), ('correct', 'E305-control-for-' + match)]:
            prev = None
            for slot, fld in enumerate(FIELDS[role], start=1):
                key = (case, fld)
                spec, source = by_key[key]
                require(Path(source['source_locator']).stem == cases[case]['slide_id'], 'Case/registered source does not match frozen OOF')
                col, row = choose_field(spec, source, specs[key], prior[case], scope_root)
                require(prev is None or not overlaps(prev, row['context_native_xyxy']), 'Selected contexts overlap within a slide')
                prev = row['context_native_xyxy']
                row['custody'] = cases[case]
                output.append(row)
                counts.append({'matched_pair': pair_index, 'outcome_role': role, 'field_slot': slot, **col})
    others, negative_private = other_sources(rows, distinct, cases)
    require(len({v['member_id'] for v in output}) == len(output) == 8, 'Eight exact distinct original contexts required')
    pins = {k: v[1] for k, v in PINS.items()} | {'E14_roster': ROSTER_SHA, 'E421_scope': E421_SCOPE_SHA} | {f'E420_{k}': h for k, h in complete['hashes'].items()}
    public = {
        'experiment': 'E459', 'status': 'frozen_metadata_only', 'training_oof_rows': len(rows),
        'original_positive_pair_count': 2, 'distinct_eligible_positive_families': len(cases),
        'excluded_prior_e456_families': len(distinct), 'selected_overlap_with_e456_families': 0,
        'complete_native_e420_source_fields': len(pairs), 'selected_native_fields': len(output),
        'candidate_counts': counts, 'other_archives': others, 'native_pitch_um_per_px': PITCH,
        'footprint_px': [FOOTPRINT, FOOTPRINT], 'context_px': [CONTEXT, CONTEXT], 'pins': pins,
        'opened_rgb_bodies': 0, 'opened_mask_or_tile_score_arrays': 0,
        'selection': 'nearest original field center, then minimum native x then y, after original membership, full support and native-view exclusion',
    }
    private = {'experiment': 'E459', 'members': output, 'native_pitch_um_per_px': PITCH,
               'excluded_family_keys': sorted(distinct), 'unmatched_negative_e334': negative_private, 'pins': pins}
    return public, private


def main():
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument('--scope', choices=['first', 'repeat'], required=True)
    cli.add_argument('--out', type=Path, required=True)
    args = cli.parse_args()
    os.umask(0o077)
    native.owner(args.out, directory=True)
    public, private = audit(GEO_ROOT / ('stage-receiptbound-' + args.scope))
    path = args.out / 'route.private.json'
    native.write(path, private)
    native.write(args.out / 'audit.deidentified.json', public | {'owner_route_sha256': native.sha(path)})


if __name__ == '__main__':
    main()
