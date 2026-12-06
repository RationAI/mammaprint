"""Exercise the full E468 path using generated RGB and an offline HTTP fixture."""

import argparse
import json
from pathlib import Path
from urllib.parse import parse_qs, urlsplit

from scripts.ml import acquire_e468_fresh_visibility_native as native


require = native.require
transport = native.transport


def expected_failure(action):
    try:
        action()
    except transport.GateError:
        return
    raise AssertionError('Expected hard rejection of a synthetic fault')


def reader_for(shift_every_native=False, shift_first_native=False, response_mode=None):
    calls = []

    def reader(op, source):
        calls.append(op['level'])
        box = op['xyxy']
        if op['level'] == 0:
            if shift_every_native or (shift_first_native and len(calls) == 1):
                box = [v + (i % 2 == 0) for i, v in enumerate(box)]
            rgb = native.registration.synthetic_texture(box)
        else:
            rgb = native.registration.synthetic_l2(box)
        data = native.registration.png(rgb)

        class Response:
            status = 302 if response_mode == 'redirect' else 200

            def getheaders(self):
                length = op['body_cap_bytes'] + 1 if response_mode == 'oversized' else len(data)
                content = [('Content-Type', 'image/png'), ('Content-Length', str(length))]
                return content + [('Content-Length', str(length))] if response_mode == 'duplicate_length' else content

            def read(self, n):
                require(n <= op['body_cap_bytes'], 'An offline response read exceeded its declared cap')
                return data[:n - 1 if response_mode == 'truncated' else n]

        class Connection:
            def __init__(self, host, port, timeout):
                require(host == transport.HOST and port == 443 and timeout == 24, 'Exact offline HTTPS destination changed')

            def request(self, method, route, headers):
                x, y = op['start_xy']
                w, h = op['size_xy']
                url = urlsplit(route)
                require(method == 'GET' and url.path == f"{transport.PREFIX}/slides/region/level/{op['level']}/start/{x}/{y}/size/{w}/{h}"
                        and not url.netloc and not url.scheme
                        and parse_qs(url.query) == {'slide_id': [source], 'image_format': ['png']}
                        and headers['Accept-Encoding'] == 'identity', 'Fixed offline HTTP method, request rectangle or locator changed')

            def getresponse(self):
                return Response()

            def close(self):
                pass

        return native.fetch(op, source, connect=Connection)

    return reader, calls


def self_test(scope, e467, out):
    transport.private_directory(out)
    raw = transport.read_private(scope, limit=200_000)
    exact = native.plan(e467)
    require(raw == transport.encoded(exact), 'Offline synthetic runs require exact frozen geometry')
    digest = transport.digest(raw)
    real_to_mock = {row['source_locator']: 'synthetic-source-' + str(row['source_slot']) for row in exact['frames']}
    for row in exact['frames']:
        row['source_locator'] = real_to_mock[row['source_locator']]
    for fault in ('redirect', 'oversized', 'duplicate_length', 'truncated'):
        reader, calls = reader_for(response_mode=fault)
        expected_failure(lambda: reader(exact['frames'][0]['ops'][-1], 'synthetic-l2-source'))
        require(calls == [2], 'A failed synthetic L2 response was retried')
    reader, calls = reader_for()
    passed = native.acquire(exact, digest, out / 'full-fixture', request_reader=reader, synthetic_only=True)
    require(calls == [0, 0, 0, 0, 2] * 16 and passed['registered_exact_native_frames'] == 16
            and passed['verified_zero_phase_checks'] == 80, 'Incomplete full synthetic replay')
    for label, kwargs in [('one-piece-shift', {'shift_first_native': True}), ('all-piece-shift', {'shift_every_native': True})]:
        reader, failed_calls = reader_for(**kwargs)
        stage = out / label
        expected_failure(lambda: native.acquire(exact, digest, stage, request_reader=reader, synthetic_only=True))
        failure = json.loads(transport.read_private(stage / 'receipt.deidentified.json'))
        require(failed_calls == [0, 0, 0, 0, 2] and failure['verified_before_stop_frames'] == 0
                and {p.name for p in stage.iterdir()} == {'receipt.deidentified.json'}, 'Synthetic failure published part of a field or retried')
    print(transport.encoded(passed | {'synthetic_l2_http_negative_cases': 4,
                                    'isolated_and_common_one_pixel_displacements_rejected': True}).decode(), end='')


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--scope', type=Path, required=True)
    parser.add_argument('--e467', type=Path, required=True)
    parser.add_argument('--out', type=Path, required=True)
    args = parser.parse_args()
    self_test(args.scope, args.e467, args.out)


if __name__ == '__main__':
    main()
