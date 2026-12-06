"""Verify E465's fixed native geometry with eight exact source metadata reads."""

import argparse
import http.client
import json
import os
import tempfile
from collections import Counter
from decimal import Decimal
from pathlib import Path
from types import SimpleNamespace
from urllib.parse import urlencode

import numpy as np

from scripts.ml import acquire_e301_registered_control_overviews as prior
from scripts.ml import acquire_e420_project_native_he as transport
from scripts.ml import audit_e465_outcome_neutral_visibility as e465


HOST = 'xopat.rationai.cloud.trusted.e-infra.cz'
ENDPOINT = '/wsi-service/v3/files/info'
COUNT_CAP = 8
RESPONSE_CAP = 16_000
TOTAL_CAP = COUNT_CAP * RESPONSE_CAP
ROUTE_SHA = '45aa5e15e8c343b19db7ca9591b6cef7ec55fd1c56ce853f64ec9b712a35fa6b'
NOMINATION_SHA = 'f5e62bc64c32e73566a6c65dd60c3002df944d35110562be2d59204ec6ab6c58'
E301_SHA = '0dbfa6abf1113c6b2f10e4d401d2213e93c22ec7db3661e11a370ab463bcb2ef'
native, require = e465.native, e465.require


def unique(entries):
    obj = dict(entries)
    require(len(obj) == len(entries), 'JSON repeats a metadata property')
    return obj


def decode(blob):
    require(0 < len(blob) <= RESPONSE_CAP, 'Invalid metadata byte size')
    return json.loads(blob, object_pairs_hook=unique)


def gate_headers(response):
    head = lambda name: transport.single_header(response, name)
    require(response.status == 200 and head('location') is None and head('content-range') is None
            and head('content-encoding') in (None, 'identity'), 'Unexpected metadata response origin or framing')
    mime = head('content-type')
    require(mime is not None and mime.split(';', 1)[0].strip().lower() == 'application/json', 'Expected JSON source metadata')
    length, transfer = head('content-length'), head('transfer-encoding')
    if length is None:
        require(transfer in (None, 'chunked'), 'Unsupported metadata response encoding')
        return None
    require(transfer is None and length.isascii() and length.isdecimal()
            and 0 < int(length) <= RESPONSE_CAP, 'Invalid metadata body declaration')
    return int(length)


def fetch_metadata(locator, connection_factory=http.client.HTTPSConnection):
    query = urlencode({'paths': locator})
    connection = connection_factory(HOST, 443, timeout=24)
    try:
        connection.request('GET', ENDPOINT + '?' + query,
                           headers={'Accept': 'application/json', 'Accept-Encoding': 'identity', 'Connection': 'close'})
        response = connection.getresponse()
        size = gate_headers(response)
        blob = response.read(RESPONSE_CAP if size is None else size)
        require((0 < len(blob) < RESPONSE_CAP) if size is None else len(blob) == size,
                'Metadata body truncated or reached unconfirmed cap')
        return blob
    except (OSError, http.client.HTTPException):
        raise ValueError('Fixed source metadata transport closed before validation') from None
    finally:
        connection.close()


def qualified_metadata(blob, locator, meta):
    data = decode(blob)
    require(isinstance(data, list) and len(data) == 1 and isinstance(data[0], dict), 'Expected one metadata response record')
    row = data[0]
    require(row.get('id') == locator, 'Unexpected metadata identity')
    l0, l2, factor = prior.metadata_geometry(blob, locator, [meta['mpp_x'], meta['mpp_y']])
    pitch = [Decimal(str(row['pixel_size_nm'][k])) / 1000 for k in ('x', 'y')]
    require(l2.tolist() == [meta['extent_x'], meta['extent_y']] and factor == meta['downsample'] == 4.0
            and all(abs(x - e465.NATIVE_PITCH) <= e465.PITCH_TOLERANCE for x in pitch)
            and all(abs(px * 4 - Decimal(str(meta[k]))) <= e465.PITCH_TOLERANCE
                    for px, k in zip(pitch, ('mpp_x', 'mpp_y'), strict=True)),
            'Metadata native geometry does not match the fixed E465 archive')
    return l0.tolist(), l2.tolist(), list(map(str, pitch))


def src_records(route_path, nomination_path):
    native.pinned(e465.LOCK, e465.LOCK_SHA)
    native.pinned(Path(prior.__file__), E301_SHA)
    route = json.loads(native.pinned(route_path, ROUTE_SHA, private=True).read_bytes())
    nomination = json.loads(native.pinned(nomination_path, NOMINATION_SHA, private=True).read_bytes())
    require(route['experiment'] == nomination['experiment'] == 'E465'
            and route['protocol_sha256'] == nomination['protocol_sha256'] == e465.LOCK_SHA
            and route['nomination_sha256'] == NOMINATION_SHA,
            'Expected the original frozen E465 case and asset receipts')
    plan = route['prospective_metadata_requests']
    calls = plan['sequential_json_requests']
    require(plan['base_origin'] == 'https://' + HOST + '/wsi-service/v3' == prior.BASE
            and plan['cap_bytes_total'] == TOTAL_CAP and len(calls) == COUNT_CAP,
            'Managed response origin or transfer cap changed')
    bound = {key: pair['side'] for pair in nomination['pairs'] for key in (pair['miss_id'], pair['correct_id'])}
    require(len(bound) == COUNT_CAP and Counter(bound.values()) == {'positive': 4, 'negative': 4}, 'Expected exactly eight sealed balanced sources')
    cases = route['all_candidate_cases']
    output = []
    for key, op in zip(sorted(bound), calls, strict=True):
        case = cases[key]
        meta = case['archived_source_geometry']
        locator = e465.source_locator(meta)
        require(locator and case['owner_locator'] == locator and case['cached_authoritative_metadata'] is None
                and e465.native_scale(meta)
                and op == {'method': 'GET', 'route': '/files/info', 'query': {'paths': locator},
                           'maximum_response_bytes': RESPONSE_CAP, 'expected_archived_l2_extent': [meta['extent_x'], meta['extent_y']],
                           'expected_native_l2_scale': 4.0, 'expected_source_mpp': [str(e465.NATIVE_PITCH)] * 2},
                'Request would differ from the eight exact pinned source operations')
        output.append((key, bound[key], locator, case))
    require(len({x[2] for x in output}) == COUNT_CAP, 'Unexpected duplicate requested source')
    return output


def exact_coordinates(records):
    manifest = json.loads(e465.E322_PATH.read_bytes())
    paths = {k: Path(v) for k, v in manifest.items()}
    pins = e465.match.read(e465.old.PUBLIC / 'e322-negative-oof-joint-matching-lock.json', e465.E322_LOCK_SHA)['pins']
    audited, witness = e465.source_metadata(paths, pins)
    path, checksum, private = e465.old.PINS['e14']
    with np.load(native.pinned(path, checksum, private=private), allow_pickle=False) as g:
        index = {x: j for j, x in enumerate(g['slides'])}
    with np.load(native.pinned(paths['e180_coordinates'], witness['sealed_original_training_coordinate_digests'], private=True), allow_pickle=False) as g:
        coordinates, counts = g['coordinate_sha256'], g['original_counts']
    picked = {}
    for key, _, _, case in records:
        ordn = index[key]
        require(audited[key] == case['archived_source_geometry'] and counts[ordn] == case['coordinate_count']
                and coordinates[ordn].decode() == case['coordinate_sha256'], 'Sealed material disagrees with E180 or archive route')
        picked[key] = SimpleNamespace(ordinal=ordn, count=case['coordinate_count'])
    return e465.check_coordinates(paths, witness, audited, picked, coordinates, counts)


def run(root, route, nomination, reader=fetch_metadata):
    os.umask(0o077)
    transport.private_directory(root.parent)
    require(not root.exists() and not root.is_symlink(), 'Choose a fresh managed output')
    records = src_records(route, nomination)
    keys = exact_coordinates(records)
    with tempfile.TemporaryDirectory(prefix='.e467-', dir=root.parent) as temp:
        stage = Path(temp) / 'record'
        stage.mkdir(mode=0o700)
        proof = []
        attempts = 0
        body_bytes = 0
        completed = False
        try:
            for i, (key, side, locator, case) in enumerate(records, start=1):
                require(attempts < COUNT_CAP and body_bytes + RESPONSE_CAP <= TOTAL_CAP, 'Source response would exceed the authorized cap')
                attempts += 1
                blob = reader(locator)
                size = len(blob)
                require(size <= RESPONSE_CAP, 'Protected source response exceeds its byte allocation')
                body_bytes += size
                l0, l2, pitch = qualified_metadata(blob, locator, case['archived_source_geometry'])
                asset = stage / f'metadata-{i:02d}.private.json'
                prior.private_write(asset, blob)
                n, placement = e465.native_contexts(keys[key], case['coordinate_sha256'], *l0)
                proof.append({'slot': i, 'recorded_side': side, 'native_extent_px': l0, 'archived_l2_extent_px': l2, 'native_pixel_pitch_um': pitch,
                              'metadata_file_private': asset.name, 'metadata_sha256': native.sha(asset), 'source_locator': locator,
                              'coordinate_count': len(keys[key]), 'coordinate_sha256': case['coordinate_sha256'],
                              'eligible_context_count': n, 'fixed_fields': placement, 'field_support_abstention': len(placement) != 2})
            completed = True
        finally:
            status = {'experiment': 'E467', 'status': 'verified_exact_source_geometry' if completed else 'terminal_scope_or_transfer_failure',
                      'nomination_sha256': NOMINATION_SHA, 'route_sha256': ROUTE_SHA, 'attempted_metadata_reads': attempts,
                      'verified_metadata_responses': len(proof), 'accepted_body_bytes': body_bytes,
                      'fixed_native_contexts': sum(len(r['fixed_fields']) for r in proof),
                      'coordinate_rows_independently_reverified': sum(len(v) for v in keys.values()),
                      'field_support_abstentions': sum(r['field_support_abstention'] for r in proof), 'rgb_reads': 0,
                      'worker_sha256': native.sha(Path(__file__))}
            if completed:
                output = stage / 'geometry.private.json'
                native.write(output, {'experiment': 'E467', 'e465_nomination_sha256': NOMINATION_SHA, 'e465_route_sha256': ROUTE_SHA,
                                      'sources': proof})
                status['geometry_sha256'] = native.sha(output)
                status['per_recorded_side'] = {side: {'sources': sum(x['recorded_side'] == side for x in proof),
                                                     'fixed_fields': sum(len(x['fixed_fields']) for x in proof if x['recorded_side'] == side)}
                                               for side in ('negative', 'positive')}
            native.write(stage / 'receipt.deidentified.json', status)
            os.rename(stage, root)
    return status


def fixture_body():
    px = float(e465.NATIVE_PITCH * 1000)
    return [{'id': 'data/MOU/breast/mammaprint/FIXTURE.mrxs', 'num_levels': 3,
             'pixel_size_nm': {'x': px, 'y': px}, 'extent': {'x': 5000, 'y': 5200},
             'levels': [{'extent': {'x': 5000, 'y': 5200}, 'downsample_factor': 1},
                        {'extent': {'x': 2500, 'y': 2600}, 'downsample_factor': 2},
                        {'extent': {'x': 1250, 'y': 1300}, 'downsample_factor': 4}]}]


def self_test():
    from copy import deepcopy
    from scripts.ml.e180_tissue_membership_contract import coordinate_digest, native_keys

    row = fixture_body()
    mpp = float(e465.NATIVE_PITCH * 4)
    meta = {'extent_x': 1250, 'extent_y': 1300, 'downsample': 4, 'mpp_x': mpp, 'mpp_y': mpp}
    identity = row[0]['id']
    good = native.encoded(row)
    require(qualified_metadata(good, identity, meta)[0] == [5000, 5200], 'Valid fixture failed')
    corrupt = [b'{"x":1,"x":2}', b'PNG' * 100, b' ' * (RESPONSE_CAP + 1), native.encoded(row + row)]
    for domain, key, altered in [('', 'id', identity + 'x'), ('extent', 'y', 5700), ('pixel_size_nm', 'x', 242.7)]:
        changed = deepcopy(row)
        (changed[0][domain] if domain else changed[0])[key] = altered
        corrupt.append(native.encoded(changed))
    for body in corrupt:
        try:
            qualified_metadata(body, identity, meta)
        except (ValueError, KeyError, TypeError):
            continue
        raise ValueError('Invalid metadata fixture accepted')
    good_headers = [('Content-Type', 'application/json'), ('Content-Length', str(len(good)))]
    response = lambda status, headers: SimpleNamespace(status=status, getheaders=lambda: headers)
    require(gate_headers(response(200, good_headers)) == len(good), 'Valid declared metadata response failed')
    require(gate_headers(response(200, [('Content-Type', 'application/json'), ('Transfer-Encoding', 'chunked')])) is None,
            'Valid bounded chunked metadata response failed')
    for headers in [good_headers + [('Location', '/wrong')], good_headers + [('Content-Length', '1')],
                    [('Content-Type', 'text/html'), ('Content-Length', '30')], [('Content-Type', 'application/json'), ('Content-Length', '16001')]]:
        try:
            gate_headers(response(200, headers))
        except (ValueError, transport.GateError):
            continue
        raise ValueError('Invalid protected header fixture accepted')
    a = np.array([[224, 224], [224, 336], [336, 224], [896, 896], [0, 0]], dtype=np.int64)
    k = np.sort(native_keys(a))
    n, fields = e465.native_contexts(k, coordinate_digest(k), 5000, 5200)
    require(n == 4 and len(fields) == 2 and not e465.old.overlaps(*(f['context_native_xyxy'] for f in fields)), 'Fixed disjoint native selector failed')
    print('E467 local synthetic identity, extent, pitch, framing and fixed-field fixtures passed')


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--self-test', action='store_true')
    parser.add_argument('--route', type=Path)
    parser.add_argument('--nomination', type=Path)
    parser.add_argument('--output', type=Path)
    parser.add_argument('--authorized-count', type=int)
    parser.add_argument('--authorized-bytes', type=int)
    args = parser.parse_args()
    if args.self_test:
        self_test()
        return
    require(args.route and args.nomination and args.output and (args.authorized_count, args.authorized_bytes) == (COUNT_CAP, TOTAL_CAP),
            'Expected the exact eight-source 128,000-byte managed scope')
    print(native.encoded(run(args.output, args.route, args.nomination)).decode(), end='')


if __name__ == '__main__':
    main()
