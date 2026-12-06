"""Nominate fresh exact OOF pairs and verify original coordinate custody offline."""

import argparse
import csv
import itertools
import json
import os
import re
from collections import Counter, defaultdict
from decimal import Decimal
from hashlib import sha256
from pathlib import Path

import numpy as np
import pyarrow.parquet as pq
from threadpoolctl import threadpool_limits

from scripts.ml import audit_e322_negative_oof_joint_matching as match
from scripts.ml import audit_e459_fresh_visibility_scope as old
from scripts.ml.e180_tissue_membership_contract import coordinate_digest, native_keys
from scripts.ml.record_families import canonical_family


NATIVE_PITCH = Decimal('0.242797397769517')
PREFIX = 'E465 outcome-neutral CM5 v1'
PITCH_TOLERANCE = Decimal('1e-12')
ROOT = Path('/private/tmp')
PRIOR_ROUTE = ROOT / 'e459-visibility.OWpj5DtR/first/route.private.json'
PRIOR_ROUTE_SHA = 'f88752f4a4a62524a62ecec41b9d312d6d5f634799bbbf575fc12d9467d05613'
LOCK = old.PUBLIC / 'e465-outcome-neutral-visibility-lock.json'
LOCK_SHA = 'ecfe5c55f37a3b74d06862bffad202604e6fb3bcf862bea64d4dccc8a1e859a2'
E322_PATH = ROOT / 'e322-negative-joint.qJTlJi6p/paths.json'
E322_LOCK_SHA = '6220778b6ae2d2bb3b863c82a2e3ed5f4a23f7f881e3bbbd40e140c7702917cc'
METADATA_CAP = 16_000
require, native = old.require, old.native


def training(paths, pins, counts):
    frozen = old.oof_rows()
    binary = old.PINS['e14']
    with np.load(native.pinned(binary[0], binary[1], private=True), allow_pickle=False) as archive:
        anchor = {k: archive[k].reshape(-1) for k in ('slides', 'target')}
    ordinal = {key: i for i, key in enumerate(anchor['slides'])}
    form = match.read(paths['e09_manifest'], pins['e09_manifest'])
    require(form['artifacts']['predictions.private.csv'] == pins['e09_rows'], 'E09 ledger manifest changed')
    with native.pinned(paths['e09_rows'], pins['e09_rows'], private=True).open(newline='', encoding='utf-8-sig') as source:
        rows = [r for r in csv.DictReader(source) if r['scope'] == 'train_oof']
    slides = []
    for r in rows:
        key = r['slide_id']
        raw = frozen[key]
        j = ordinal[key]
        value = Decimal(r['target'])
        require(float(value) == anchor['target'][j] and int(r['fold']) == raw['fold']
                and canonical_family(r['record_num']) == raw['family'], 'OOF, source decimal, fold or family changed')
        year = int(r['assay_year']) if r['assay_year'].isdigit() else 0
        slides.append(match.Slide(key, raw['family'], raw['fold'], year, '', value,
                                  int(counts[j]), j, raw['outcome'] == 'miss'))
    require(len(slides) == len({s.key for s in slides}) == len(frozen) == 1428, 'Expected exactly 1,428 training slides')
    return slides, frozen


def source_metadata(paths, pins):
    p = native.pinned(paths['e291_receipt'], pins['e291_receipt'])
    witness = json.loads(p.read_bytes())['source_sha256']
    original = paths['original_tiling']
    slides_path = native.pinned(original / 'slides.parquet', witness['original_tiling_slides'])
    cols = ('id', 'path', 'extent_x', 'extent_y', 'level', 'downsample', 'mpp_x', 'mpp_y',
            'stride_x', 'stride_y', 'tile_extent_x', 'tile_extent_y')
    table = pq.read_table(slides_path, columns=list(cols)).to_pylist()
    names = defaultdict(list)
    for r in table:
        names[Path(r['path']).stem].append(r)
    require(all(len(rs) == 1 for rs in names.values()), 'Source slide key is not unique')
    return {name: rows[0] for name, rows in names.items()}, witness


def exclusions(frozen):
    prior = json.loads(native.pinned(PRIOR_ROUTE, PRIOR_ROUTE_SHA, private=True).read_bytes())
    e456 = old.excluded_families(frozen)
    e463 = {v['custody']['family'] for v in prior['members']}
    e82 = {frozen[v['slide_id']]['family'] for v in old.document('e82')['slides'].values()}
    e334 = {prior['unmatched_negative_e334']['oo_frozen']['family']}
    sets = {'E456': e456, 'E463': e463, 'E82': e82, 'E334': e334}
    require((len(e456), len(e463), len(e82), len(e334)) == (4, 4, 6, 1) and not e456 & e463,
            'Known previous H&E family scopes changed')
    return sets, set().union(*sets.values())


def graph(slides, metadata, source_side, blocked):
    eligible, controls = [], defaultdict(list)
    for s in slides:
        if abs(s.index) < Decimal('0.30') or (s.index >= 0) != (source_side == 'positive') or s.family in blocked:
            continue
        original = metadata.get(s.key)
        suffix = Path(original['path']).suffix.lower() if original else ''
        row = match.Slide(s.key, s.family, s.fold, s.year, suffix, s.index, s.count, s.ordinal, s.wrong)
        eligible.append(row)
        if not row.wrong and row.year and row.suffix in {'.mrxs', '.tiff'}:
            controls[row.fold, row.year, row.suffix].append(row)
    edges = [match.Edge(s, t, abs(s.index - t.index), abs(s.count - t.count))
             for s in eligible if s.wrong and s.year and s.suffix in {'.mrxs', '.tiff'}
             for t in controls[s.fold, s.year, s.suffix]
             if s.family != t.family and abs(s.index - t.index) <= Decimal('0.08')]
    return eligible, sorted(edges, key=lambda e: (e.miss.fold, e.miss.key, e.control.key))


def source_locator(meta):
    p = meta['path'].removeprefix('/mnt/')
    return p if re.fullmatch(r'data/MOU/breast/mammaprint/[A-Za-z0-9_-]+\.(?:mrxs|tiff)', p, flags=re.IGNORECASE) else None


def geom_parity(meta):
    return [meta[k] for k in ('level', 'stride_x', 'stride_y', 'tile_extent_x', 'tile_extent_y')] == [2, 112, 112, 224, 224]


def native_scale(meta):
    return geom_parity(meta) and meta['downsample'] == 4.0 and all(
        abs(Decimal(str(meta[k])) / 4 - NATIVE_PITCH) <= PITCH_TOLERANCE for k in ('mpp_x', 'mpp_y'))


def native_contexts(keys, digest, width, height):
    candidates = []
    for raw in keys.tolist():
        x, y = raw >> 32, raw & 0xFFFFFFFF
        b = (4 * x - 475, 4 * y - 475, 4 * x + 1371, 4 * y + 1371)
        if min(b[:2]) >= 0 and b[2] <= width and b[3] <= height:
            rank = sha256(f'{PREFIX}|{digest}|{x}|{y}'.encode('utf-8')).digest()
            candidates.append((rank, x, y, b))
    ordered = sorted(candidates)
    # Most bags find a partner among their first few entries. A >1846 span on
    # neither axis proves all rectangles intersect and avoids quadratic scans.
    if candidates and any(max(r[i] for r in candidates) - min(r[i] for r in candidates) >= 462 for i in (1, 2)):
        for a_idx, a in enumerate(ordered):
            for b in itertools.islice(ordered, a_idx + 1, None):
                if not old.overlaps(a[3], b[3]):
                    return len(candidates), [{'native_l2_origin': [x, y], 'context_native_xyxy': list(box),
                                              'footprint_native_xyxy': [4 * x, 4 * y, 4 * x + 896, 4 * y + 896]}
                                             for _, x, y, box in (a, b)]
    return len(candidates), []


def cache_metadata(source_names):
    directories = ('e280-grouped-oof-native-review.QJjU4AQ4', 'e285-second-high-oof-review.YaS7lZmW',
                   'e301-control-morphology.ZU7YNw3F', 'e334-negative-miss-registration.X8CvpE6Q', 'e339-negative-pair.zB6gc7jE',
                   'e344-negative-reserve-acquisition.k4gu4Tdb', 'e420-project-native.LZgZtz7C', 'e448-native.6FDSA0Y6')
    candidates = []
    for folder in directories:
        root = ROOT / folder
        for path in root.rglob('*.json'):
            if ('metadata' in path.name or 'metadata' in path.parent.name) and not any('mock' in q or 'fixture' in q for q in path.parts):
                candidates.append(path)
    matches = defaultdict(list)
    for path in sorted(set(candidates)):
        if path.is_symlink() or path.stat().st_size > 64000 or path.stat().st_mode & 0o077:
            continue
        try:
            obj = json.loads(path.read_bytes())
        except (ValueError, UnicodeError):
            continue
        entries = obj if isinstance(obj, list) else [obj]
        for record in entries:
            if not isinstance(record, dict) or not {'id', 'levels', 'extent', 'pixel_size_nm'} <= set(record):
                continue
            source = record['id'].removeprefix('/mnt/')
            if source in source_names:
                matches[source].append((path, record))
    return matches, len(candidates)


def confirm_cached(meta, cached):
    ready = []
    for path, r in cached:
        levels = r['levels']
        if len(levels) <= 2:
            continue
        px = [Decimal(str(r['pixel_size_nm'][k])) / 1000 for k in ('x', 'y')]
        l0 = [int(r['extent'][k]) for k in ('x', 'y')]
        l2 = [int(levels[2]['extent'][k]) for k in ('x', 'y')]
        if ([meta['extent_x'], meta['extent_y']] == l2 and levels[2]['downsample_factor'] == 4.0
                and all(abs(x - NATIVE_PITCH) <= PITCH_TOLERANCE for x in px)
                and all(abs(Decimal(l0[i]) / 4 - l2[i]) < 1 for i in (0, 1))):
            ready.append((path, l0))
    require(not ready or all(r[1] == ready[0][1] for r in ready), 'Cached source extents conflict')
    return ready[0] if ready else None


def check_coordinates(paths, witness, metadata, selected, digest, counts):
    tile_path = native.pinned(paths['original_tiling'] / 'tiles.parquet', witness['original_tiling_tiles'])
    names = {metadata[k]['id']: k for k in selected if k in metadata}
    data = pq.read_table(tile_path, columns=['slide_id', 'x', 'y'], filters=[('slide_id', 'in', sorted(names))])
    source_id = data['slide_id'].to_numpy()
    xy = np.column_stack((data['x'].to_numpy(), data['y'].to_numpy()))
    order = np.argsort(source_id, kind='stable')
    ids, offsets = np.unique(source_id[order], return_index=True)
    result = {}
    for sid, begin, end in zip(ids, offsets, [*offsets[1:], len(order)], strict=True):
        name = names[sid]
        s = selected[name]
        keys = np.sort(native_keys(xy[order[begin:end]]))
        require(geom_parity(metadata[name]) and len(keys) == counts[s.ordinal] == s.count
                and coordinate_digest(keys) == digest[s.ordinal].decode(), 'Original CM5 coordinate witness mismatch')
        result[name] = keys
    require(set(result) == set(selected), 'Local coordinate inventory misses an eligible candidate')
    return result


def cases_document(selected, names, g, coordinates, cached):
    cases = {}
    for key in selected:
        m = names[key]
        k = coordinates[key]
        locator = source_locator(m)
        checksum = g[selected[key].ordinal].decode()
        confirmed = confirm_cached(m, cached.get(locator, []))
        cases[key] = {'owner_locator': locator, 'archived_source_geometry': m,
                      'coordinate_sha256': checksum, 'coordinate_count': len(k), 'historical_native_scale_matches': native_scale(m),
                      'cached_authoritative_metadata': None if not confirmed else {'owner_path': str(confirmed[0]),
                                                                                'sha256': native.sha(confirmed[0]), 'native_extent': confirmed[1]}}
    return cases


def main_run(out):
    os.umask(0o077)
    native.owner(out, directory=True)
    native.pinned(LOCK, LOCK_SHA)
    raw_paths = json.loads(E322_PATH.read_bytes())
    paths = {k: Path(v) for k, v in raw_paths.items()}
    pins = match.read(old.PUBLIC / 'e322-negative-oof-joint-matching-lock.json', E322_LOCK_SHA)['pins']
    metadata, witness = source_metadata(paths, pins)
    geom_path = native.pinned(paths['e180_coordinates'], witness['sealed_original_training_coordinate_digests'], private=True)
    with np.load(geom_path, allow_pickle=False) as geom:
        g, counts = geom['coordinate_sha256'], geom['original_counts']
    slides, frozen = training(paths, pins, counts)
    previous, blocked = exclusions(frozen)
    sides = ('negative', 'positive')
    graphs = {side: graph(slides, metadata, side, blocked) for side in sides}
    endpoints = {side: {s.key: s for e in graphs[side][1] for s in (e.miss, e.control)} for side in sides}
    fams = {side: {s.family for s in endpoints[side].values()} for side in sides}
    require(not fams['positive'] & fams['negative'], 'A family crosses recorded sides. Exact joint solver needed before nomination.')
    with threadpool_limits(limits=1):
        selections = {side: match.optimize(graphs[side][1], distinct_fold_limit=2) for side in sides}
        sizes = {side: len(match.optimize(graphs[side][1])) for side in sides}
    chosen = [{'side': side, 'fold': e.miss.fold, 'assay_year': e.miss.year, 'suffix': e.miss.suffix,
               'index_gap': str(e.gap), 'tile_count_gap': e.count_gap,
               'miss_id': e.miss.key, 'correct_id': e.control.key} for side in sides for e in selections[side]]
    native.write(out / 'nomination.private.json', {'experiment': 'E465', 'protocol_sha256': LOCK_SHA, 'pairs': chosen})
    pool = endpoints['negative'] | endpoints['positive']
    data = check_coordinates(paths, witness, metadata, pool, g, counts)
    match_cache, scanned = cache_metadata({source_locator(metadata[k]) for k in pool} - {None})
    cases = cases_document(pool, metadata, g, data, match_cache)
    sealed = {key for row in chosen for key in (row['miss_id'], row['correct_id'])}
    pending = []
    for key in sorted(sealed):
        record = cases[key]
        if record['historical_native_scale_matches']:
            meta = metadata[key]
            # With separately verified factor and integer extent tolerance, any exact L0 extent
            # allowed by the archived L2 grid is at least this big. A future query
            # still confirms scale, identity and extents before freezing pixels.
            historical_min = [4 * int(meta[k]) - 3 for k in ('extent_x', 'extent_y')]
            l0_verified = record['cached_authoritative_metadata']
            bound = l0_verified['native_extent'] if l0_verified else historical_min
            n, fixed = native_contexts(data[key], record['coordinate_sha256'], *bound)
            record['provisional_complete_context_candidates'] = n
            record['provisional_boxes' if l0_verified is None else 'source_extent_confirmed_boxes'] = fixed
            if not l0_verified and record['owner_locator']:
                pending.append({'method': 'GET', 'route': '/files/info', 'query': {'paths': record['owner_locator']},
                                'maximum_response_bytes': METADATA_CAP, 'expected_archived_l2_extent': [meta['extent_x'], meta['extent_y']],
                                'expected_native_l2_scale': 4.0, 'expected_source_mpp': [str(NATIVE_PITCH)] * 2})
    scope = {'experiment': 'E465', 'protocol_sha256': LOCK_SHA, 'excluded_families': {k: sorted(v) for k, v in previous.items()},
             'all_candidate_cases': cases, 'nomination_sha256': native.sha(out / 'nomination.private.json'),
             'prospective_metadata_requests': {'base_origin': 'https://xopat.rationai.cloud.trusted.e-infra.cz/wsi-service/v3',
                                               'sequential_json_requests': pending, 'cap_bytes_total': METADATA_CAP * len(pending)}}
    native.write(out / 'asset-routing.private.json', scope)
    per_side = {}
    for side in sides:
        eligible, edges = graphs[side]
        per_side[side] = {'strong_eligible_slides_before_matching': len(eligible),
                          'strong_missed_before_matching': sum(s.wrong for s in eligible),
                          'strong_misses_with_any_match': len({e.miss.key for e in edges}), 'identified_exact_pair_edges': len(edges),
                          'family_disjoint_pair_pool': sizes[side], 'distinct_candidate_slides': len(endpoints[side]),
                          'nominated_pairs': len(selections[side]),
                          'has_expected_original_cm5_coordinates': sum(k in data for k in endpoints[side]),
                          'official_manifest_locator_resolvable': sum(cases[k]['owner_locator'] is not None for k in endpoints[side]),
                          'has_matching_original_archived_native_scale': sum(cases[k]['historical_native_scale_matches'] for k in endpoints[side]),
                          'cached_exact_native_extent': sum(cases[k]['cached_authoritative_metadata'] is not None for k in endpoints[side])}
    safe_pairs = [{k: v for k, v in row.items() if not k.endswith('_id')} | {
        f'{role}_local_readiness': {'exact_coordinates': key in data, 'official_locator': cases[key]['owner_locator'] is not None,
                                   'original_native_scale': cases[key]['historical_native_scale_matches'],
                                   'native_extent_verified': cases[key]['cached_authoritative_metadata'] is not None,
                                   'has_two_provisional_geometry_contexts': len(cases[key].get('provisional_boxes', cases[key].get('source_extent_confirmed_boxes', []))) == 2,
                                   'provisional_candidate_count': cases[key].get('provisional_complete_context_candidates', 0)}
        for role, key in [('miss', row['miss_id']), ('correct', row['correct_id'])]} for row in chosen]
    result = {'experiment': 'E465', 'stage': 'verified_offline_nomination_and_coordinate_readiness', 'fixed_train_oof_slides': len(slides),
              'prior_exclusion_counts': {k: len(v) for k, v in previous.items()}, 'prior_distinct_families_total': len(blocked),
              'per_recorded_side': per_side, 'fixed_nominations': safe_pairs, 'existing_metadata_files_screened': scanned,
              'candidate_original_coordinate_rows_verified': sum(len(v) for v in data.values()), 'prospective_nominations_metadata_requests': len(pending),
              'prospective_metadata_body_cap_bytes': len(pending) * METADATA_CAP,
              'original_manifest_local_bytes': (paths['original_tiling'] / 'slides.parquet').stat().st_size,
              'original_tiling_local_bytes': (paths['original_tiling'] / 'tiles.parquet').stat().st_size,
              'coordinate_witness_sha256': native.sha(geom_path), 'protocol_sha256': LOCK_SHA,
              'nomination_sha256': scope['nomination_sha256'], 'owner_asset_routing_sha256': native.sha(out / 'asset-routing.private.json'),
              'model_scores_beyond_oof_sign_used_in_ranking': False, 'tile_mask_values_read': 0, 'rgb_reads': 0, 'network_reads': 0}
    native.write(out / 'readiness.deidentified.json', result)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--out', type=Path, required=True)
    main_run(parser.parse_args().out)


if __name__ == '__main__':
    main()
