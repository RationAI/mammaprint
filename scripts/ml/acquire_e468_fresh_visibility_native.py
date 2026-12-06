"""Plan and verify the exact E467 native geometry, without changing placements."""

import argparse
import http.client
import itertools
import json
import os
import re
import shutil
import tempfile
from collections import Counter
from pathlib import Path
from urllib.parse import urlencode

import numpy as np

from scripts.ml import acquire_e420_project_native_he as transport
from scripts.ml import restore_e440_project_beetle_context as bounds
from scripts.ml import restore_e448_negative_beetle_context as registration


E467_RECEIPT_SHA = '1857f23537ec1e96c3527df165a217f9db62e9dea6053ada5be850f56e0ab688'
E467_GEOMETRY_SHA = '026aea0b6e0de4cd193529b374c60d808171ad79655628808cff7f4d5672d6d1'
E467_WORKER_SHA = '55e48eea460787d76745fbe2e55a3947f990bb11215152d3a3c4155c62ffd50e'
E465_ROUTE_SHA = '45aa5e15e8c343b19db7ca9591b6cef7ec55fd1c56ce853f64ec9b712a35fa6b'
E465_NOMINATION_SHA = 'f5e62bc64c32e73566a6c65dd60c3002df944d35110562be2d59204ec6ab6c58'
E420_WORKER_SHA = 'c8645ccab38b7115eedf472b762a479b9d79e3089ae098bd64c373797bed9787'
E448_WORKER_SHA = 'ddaa2c509b75d691f7285846da2c8ea63dbd63777355ffb6e87da3e0c0fad3df'
CONTEXT, FOOTPRINT, OVERLAP, WITNESS = 1846, 896, 32, 456
MARGIN = (CONTEXT - FOOTPRINT) // 2
PHASE_RADIUS = registration.RADIUS
PNG_ALLOWANCE = transport.PNG_ALLOWANCE
SOURCE_FRAMES, MAX_REQUESTS, MAX_BODY_BYTES = 16, 80, 184_514_240
MAX_DECODED_BYTES = 179_271_360
REQUIRED_FREE_DISK_BYTES = 220_000_000
PITCH_STR = '0.242797397769517'
require = transport.require
area, intersection, shape, sl = bounds.box_area, bounds.intersection, bounds.image_shape, bounds.relative_slice


def box_inside(inner, outer):
    return area(inner) > 0 and area(intersection(inner, outer)) == area(inner)


def request(level, box):
    width, height = shape(box)[::-1]
    require(level in {0, 2} and 0 < min(width, height) <= max(width, height) <= transport.MAX_NATIVE_AXIS,
            'Region exceeds its verified source and service envelope')
    return {'level': level, 'xyxy': list(box), 'start_xy': list(box[:2]), 'size_xy': [width, height],
            'decoded_rgb_bytes': 3 * area(box), 'body_cap_bytes': 3 * area(box) + PNG_ALLOWANCE}


def precise_regions(box, native_extent, l2_extent):
    x, y, right, bottom = box
    require(shape(box) == (CONTEXT, CONTEXT) and x % 4 == y % 4 == 1
            and box_inside(box, (0, 0, *native_extent)), 'Unexpected exact native context placement')
    dx, dy = (right + x) // 2, (bottom + y) // 2
    ops = [request(0, tile) for tile in [(x, y, dx + 16, dy + 16), (dx - 16, y, right, dy + 16),
                                        (x, dy - 16, dx + 16, bottom), (dx - 16, dy - 16, right, bottom)]]
    # Prove exactly the four fixed quadrants account for the whole region,
    # with all four joins 32 pixels wide and both diagonal seams explicit.
    coverage = np.zeros((CONTEXT, CONTEXT), dtype=np.uint8)
    for t in ops:
        require(t['size_xy'] == [939, 939] and box_inside(t['xyxy'], box), 'Native region changed its locked overlap envelope')
        coverage[sl(t['xyxy'], box)] += 1
    require(np.min(coverage) == 1 and np.max(coverage) == 4 and np.count_nonzero(coverage > 1) == 117_120,
            'Native chunks have incorrect union or seam support')
    seams = [area(intersection(a['xyxy'], b['xyxy'])) for a, b in itertools.combinations(ops, 2)]
    require(sorted(seams) == [OVERLAP**2] * 2 + [OVERLAP * 939] * 4, 'Native joins changed exact conservation')
    l2 = registration.align_l2(box, PHASE_RADIUS)
    require(shape(l2) == (WITNESS, WITNESS) and box_inside(l2, (0, 0, *l2_extent)), 'L2 witness lacks exact full-cell guard-band support')
    ops.append(request(2, l2))
    return ops, sum(seams)


def plan(e467):
    transport.private_directory(e467)
    require(bounds.sha_file(transport.__file__) == E420_WORKER_SHA
            and bounds.sha_file(registration.__file__) == E448_WORKER_SHA, 'Transport or registration code changed')
    receipt = json.loads(transport.read_private(e467 / 'receipt.deidentified.json', E467_RECEIPT_SHA, limit=20000))
    geometry = json.loads(transport.read_private(e467 / 'geometry.private.json', E467_GEOMETRY_SHA, limit=50000))
    require(receipt['experiment'] == geometry['experiment'] == 'E467' and receipt['status'] == 'verified_exact_source_geometry'
            and receipt['geometry_sha256'] == E467_GEOMETRY_SHA and receipt['worker_sha256'] == E467_WORKER_SHA
            and receipt['nomination_sha256'] == geometry['e465_nomination_sha256'] == E465_NOMINATION_SHA
            and receipt['route_sha256'] == geometry['e465_route_sha256'] == E465_ROUTE_SHA
            and receipt['verified_metadata_responses'] == 8 and receipt['accepted_body_bytes'] == 8432
            and receipt['coordinate_rows_independently_reverified'] == 96589 and receipt['fixed_native_contexts'] == SOURCE_FRAMES
            and receipt['field_support_abstentions'] == 0 and len(geometry['sources']) == 8, 'Exact managed E467 evidence does not reconcile')
    frames = []
    metadata_bytes = 0
    locators = set()
    for i, source in enumerate(geometry['sources'], start=1):
        locator = source['source_locator']
        p = source['metadata_file_private']
        require(source['slot'] == i and p == f'metadata-{i:02d}.private.json'
                and re.fullmatch(r'data/MOU/breast/mammaprint/[A-Za-z0-9_-]+\.mrxs', locator, re.IGNORECASE)
                and locator not in locators and not source['field_support_abstention']
                and len(source['fixed_fields']) == 2, 'Source metadata identity or role-free field order changed')
        locators.add(locator)
        blob = transport.read_private(e467 / p, source['metadata_sha256'], limit=16000)
        metadata_bytes += len(blob)
        (meta,) = json.loads(blob)
        axes = ('x', 'y')
        require(meta['id'] == locator and [meta['extent'][k] for k in axes] == source['native_extent_px']
                and [meta['levels'][2]['extent'][k] for k in axes] == source['archived_l2_extent_px']
                and meta['levels'][2]['downsample_factor'] == 4
                and source['native_pixel_pitch_um'] == [PITCH_STR] * 2, 'Original raw source geometry does not reconcile')
        contexts = []
        for j, field in enumerate(source['fixed_fields'], start=1):
            native_box = field['context_native_xyxy']
            footprint = field['footprint_native_xyxy']
            x, y = field['native_l2_origin']
            require(footprint == [4 * x, 4 * y, 4 * x + FOOTPRINT, 4 * y + FOOTPRINT]
                    and native_box == [footprint[0] - MARGIN, footprint[1] - MARGIN, footprint[2] + MARGIN, footprint[3] + MARGIN]
                    and all(not area(intersection(native_box, prev)) for prev in contexts), 'Exact CM5 footprint geometry changed or contexts overlap')
            contexts.append(native_box)
            ops, overlap_count = precise_regions(native_box, source['native_extent_px'], source['archived_l2_extent_px'])
            frames.append({'frame_id': f'S{i:02d}-F{j:02d}', 'source_locator': locator, 'source_slot': i,
                           'source_metadata_sha256': source['metadata_sha256'], 'field_slot': j,
                           'coordinate_sha256': source['coordinate_sha256'], 'context_native_xyxy': native_box,
                           'footprint_native_xyxy': footprint, 'native_l2_origin': [x, y], 'ops': ops,
                           'pairwise_overlap_comparison_px': overlap_count})
    require(metadata_bytes == 8432 and len(frames) == SOURCE_FRAMES and len(locators) == 8,
            'Full verified native metadata inventory changed')
    reqs = [o for f in frames for o in f['ops']]
    counts = Counter(r['level'] for r in reqs)
    captured = sum(r['decoded_rgb_bytes'] for r in reqs)
    caps = sum(r['body_cap_bytes'] for r in reqs)
    seams = sum(f['pairwise_overlap_comparison_px'] for f in frames)
    require(counts == {0: 64, 2: 16} and len(reqs) == MAX_REQUESTS and caps == MAX_BODY_BYTES
            and captured == MAX_DECODED_BYTES and seams == 1_955_840, 'Frozen transport cap or pixel support totals changed')
    return {'experiment': 'E468', 'e467_geometry_sha256': E467_GEOMETRY_SHA,
            'e467_receipt_sha256': E467_RECEIPT_SHA, 'e465_nomination_sha256': E465_NOMINATION_SHA,
            'origin': 'https://' + transport.HOST + transport.PREFIX, 'frames': frames,
            'limits': {'requests': MAX_REQUESTS, 'max_body_bytes': caps, 'max_decoded_response_rgb_bytes': captured,
                       'native_overlap_comparison_px': seams, 'unique_native_output_bytes': SOURCE_FRAMES * 3 * CONTEXT**2,
                       'minimum_free_disk_bytes': REQUIRED_FREE_DISK_BYTES}}


def fetch(op, locator, connect=http.client.HTTPSConnection):
    if op['level'] == 0:
        return transport.fetch(op, locator, connect=connect)
    require(op['level'] == 2, 'Unexpected source pyramid level')
    x, y = op['start_xy']
    w, h = op['size_xy']
    query = urlencode({'slide_id': locator, 'image_format': 'png'})
    route = f'{transport.PREFIX}/slides/region/level/2/start/{x}/{y}/size/{w}/{h}?{query}'
    c = connect(transport.HOST, 443, timeout=24)
    try:
        c.request('GET', route, headers={'Accept': 'image/png', 'Accept-Encoding': 'identity', 'Connection': 'close'})
        response = c.getresponse()
        size = transport.gate_headers(response, op['body_cap_bytes'])
        body = response.read(size)
        require(len(body) == size, 'Bounded source L2 witness was truncated')
        return body
    except (OSError, http.client.HTTPException):
        raise transport.GateError('Verified L2 witness connection closed before validation') from None
    finally:
        c.close()


def registered(rgb, box, witness, wbox):
    inset = registration.align_l2(box, PHASE_RADIUS)
    require(box_inside(inset, wbox), 'The independent L2 witness does not cover the zero-phase search')
    proof = registration.register_native(rgb, box, witness, wbox, inset)
    require(proof['native_phase_xy'] == [0, 0], 'The independent L2 witness rejects nominal zero native phase')
    return proof


def checked_array(path):
    a = np.load(path, allow_pickle=False, mmap_mode='r')
    return a, bounds.sha_file(path)


def restore_frame(frame, rendered, raw_records, stage):
    frame_box = frame['context_native_xyxy']
    ops = frame['ops']
    wbox = ops[-1]['xyxy']
    witness = rendered[-1]
    pieces = rendered[:-1]
    comparisons = 0
    for a, b in itertools.combinations(range(4), 2):
        a_box, b_box = ops[a]['xyxy'], ops[b]['xyxy']
        overlap = intersection(a_box, b_box)
        require(area(overlap) > 0 and np.array_equal(pieces[a][sl(overlap, a_box)], pieces[b][sl(overlap, b_box)]),
                'Raw native responses disagree on an exact overlap')
        comparisons += area(overlap)
    require(comparisons == frame['pairwise_overlap_comparison_px'], 'Native seam support changed')
    rgb = np.zeros((CONTEXT, CONTEXT, 3), dtype=np.uint8)
    for piece, op in zip(pieces, ops[:4], strict=True):
        rgb[sl(op['xyxy'], frame_box)] = piece
    # Verify the explicit received overlap and recovered positions even if an
    # exact native seam is glass, with an independent absolute L2 witness.
    proof = [registered(rgb, frame_box, witness, wbox)]
    proof += [registered(piece, op['xyxy'], witness, wbox) for piece, op in zip(pieces, ops[:4], strict=True)]
    native_file = stage / f"{frame['frame_id']}.native.rgb.npy"
    witness_file = stage / f"{frame['frame_id']}.l2.rgb.npy"
    native_sha = registration.save_rgb(native_file, rgb)
    witness_sha = registration.save_rgb(witness_file, witness)
    restored, rehash = checked_array(native_file)
    reference, reference_hash = checked_array(witness_file)
    require(restored.shape == (CONTEXT, CONTEXT, 3) and restored.dtype == reference.dtype == np.uint8
            and reference.shape == (WITNESS, WITNESS, 3) and native_sha == rehash and witness_sha == reference_hash,
            'Exact local files or verified layouts differ after writing')
    require(all(transport.digest(np.ascontiguousarray(restored[sl(op['xyxy'], frame_box)]).tobytes()) == rec['decoded_rgb_sha256']
                for op, rec in zip(ops[:4], raw_records[:4], strict=True))
            and transport.digest(reference.tobytes()) == raw_records[-1]['decoded_rgb_sha256'],
            'Independent local reload changes exact observed L0 or L2 pixels')
    return {k: v for k, v in frame.items() if k != 'ops'} | {'native_rgb_filename': native_file.name, 'native_rgb_sha256': native_sha,
            'registered_l2_rgb_filename': witness_file.name, 'registered_l2_rgb_sha256': witness_sha,
            'registered_l2_xyxy': wbox, 'verified_regions': raw_records, 'registration_complete_and_four_chunks': proof}


def acquire(scope, scope_sha, out, *, request_reader=fetch, synthetic_only=False):
    os.umask(0o077)
    transport.private_directory(out.parent)
    require(not out.exists() and not out.is_symlink() and shutil.disk_usage(out.parent).free >= REQUIRED_FREE_DISK_BYTES,
            'Use a fresh private destination with sufficient scoped free disk')
    limits = scope['limits']
    tally = Counter({'attempted_requests': 0, 'transported_responses': 0, 'verified_responses': 0, 'compressed_body_bytes': 0,
                     'decoded_rgb_bytes': 0, 'reserved_body_bytes': 0, 'pairwise_seam_comparison_px': 0})
    proof = []
    with tempfile.TemporaryDirectory(prefix='.e468-', dir=out.parent) as tmp:
        top = Path(tmp)
        private = top / 'verified'
        private.mkdir(mode=0o700)
        try:
            for frame in scope['frames']:
                observed, receipts = [], []
                for op in frame['ops']:
                    max_bytes = op['body_cap_bytes']
                    require(tally['attempted_requests'] < limits['requests']
                            and tally['reserved_body_bytes'] + max_bytes <= limits['max_body_bytes'], 'Protected request reservation would exceed caps')
                    tally['attempted_requests'] += 1
                    tally['reserved_body_bytes'] += max_bytes
                    body = request_reader(op, frame['source_locator'])
                    require(0 < len(body) <= max_bytes, 'Original PNG exceeds its authorized body cap')
                    tally['transported_responses'] += 1
                    tally['compressed_body_bytes'] += len(body)
                    rgb = transport.decode_png(body, op['size_xy'])
                    require(rgb.nbytes == op['decoded_rgb_bytes']
                            and tally['decoded_rgb_bytes'] + rgb.nbytes <= limits['max_decoded_response_rgb_bytes'], 'Decoded project RGB exceeds budget')
                    tally['decoded_rgb_bytes'] += rgb.nbytes
                    tally['verified_responses'] += 1
                    observed.append(rgb)
                    receipts.append(op | {'compressed_body_bytes': len(body), 'compressed_png_sha256': transport.digest(body),
                                          'decoded_rgb_sha256': transport.digest(rgb.tobytes())})
                proof.append(restore_frame(frame, observed, receipts, private))
                tally['pairwise_seam_comparison_px'] += frame['pairwise_overlap_comparison_px']
            require(len(proof) == SOURCE_FRAMES and tally['verified_responses'] == tally['attempted_requests'] == limits['requests']
                    and tally['reserved_body_bytes'] == limits['max_body_bytes']
                    and tally['decoded_rgb_bytes'] == limits['max_decoded_response_rgb_bytes']
                    and tally['pairwise_seam_comparison_px'] == limits['native_overlap_comparison_px'], 'Sealed exact native union did not complete')
            private_receipt = private / 'receipt.private.json'
            transport.write_private(private_receipt, transport.encoded({'experiment': 'E468', 'scope_sha256': scope_sha,
                                    'metadata_geometry_sha256': scope['e467_geometry_sha256'], 'frames': proof, 'counts': tally}))
            results = {'experiment': 'E468', 'status': 'verified_exact_native_contexts', 'scope_sha256': scope_sha,
                       'scope_was_synthetic_fixture': synthetic_only, 'worker_sha256': bounds.sha_file(__file__),
                       'counts': tally, 'registered_exact_native_frames': len(proof), 'verified_zero_phase_checks': 5 * len(proof),
                       'minimum_l2_correlation': min(p['archived_l2_correlation'] for f in proof for p in f['registration_complete_and_four_chunks']),
                       'minimum_l2_peak_gap': min(p['unique_phase_gap'] for f in proof for p in f['registration_complete_and_four_chunks']),
                       'protected_receipt_sha256': bounds.sha_file(private_receipt)}
            transport.write_private(private / 'receipt.deidentified.json', transport.encoded(results))
            os.rename(private, out)
            return results
        except (ValueError, KeyError, TypeError, OSError):
            terminal = top / 'terminal'
            terminal.mkdir(mode=0o700)
            transport.write_private(terminal / 'receipt.deidentified.json', transport.encoded({'experiment': 'E468',
                                    'status': 'terminal_restore_failure_no_partial_images_published', 'scope_sha256': scope_sha,
                                    'scope_was_synthetic_fixture': synthetic_only, 'counts': tally,
                                    'verified_before_stop_frames': len(proof)}))
            os.rename(terminal, out)
            raise transport.GateError('Exact bounded native acquisition stopped; see terminal receipt') from None


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--mode', choices=('prepare', 'execute'), required=True)
    parser.add_argument('--e467', type=Path, required=True)
    parser.add_argument('--scope', type=Path, required=True)
    parser.add_argument('--scope-sha256')
    parser.add_argument('--output', type=Path)
    parser.add_argument('--authorized-count', type=int)
    parser.add_argument('--authorized-bytes', type=int)
    args = parser.parse_args()
    os.umask(0o077)
    p = plan(args.e467)
    exact = transport.encoded(p)
    if args.mode == 'prepare':
        require(all(v is None for v in (args.scope_sha256, args.output, args.authorized_count, args.authorized_bytes)), 'Preparation does not accept transport authorization flags')
        transport.private_directory(args.scope.parent)
        transport.write_private(args.scope, exact)
        print(json.dumps({'scope_sha256': transport.digest(exact), **p['limits']}, sort_keys=True))
        return
    require((args.authorized_count, args.authorized_bytes) == (MAX_REQUESTS, MAX_BODY_BYTES)
            and args.scope_sha256 and args.output, 'Expected exactly the bounded reviewed E468 scope')
    require(transport.read_private(args.scope, args.scope_sha256, limit=200_000) == exact, 'Exact frozen E468 geometry did not reproduce')
    print(transport.encoded(acquire(p, args.scope_sha256, args.output)).decode(), end='')


if __name__ == '__main__':
    main()
