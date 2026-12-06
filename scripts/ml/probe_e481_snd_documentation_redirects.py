"""Inspect exactly three official SND origin redirects without reading any body."""

import argparse
import http.client
import json
import os
import re
from collections import Counter
from pathlib import Path
from urllib.parse import parse_qsl, unquote, urlsplit

from scripts.ml import verify_e481_acrobat_documentation as original


secure, require = original.secure, original.require
ORIGINAL_TERMINAL_SHA = '66b1669ed2effb38a06a51ee71da9da6f4f08d3d825909baed98980ef4917b0b'
ORIGINAL_WORKER_SHA = '56321527b661f69be80720d38d2215cf7fb9991783e3a7341131cef01b8901fa'
REDIRECT_HOST = 'ki.open.care.snd.se'
AUTHORIZATION = 'exact-E481-three-SND-origin-HEADs-zero-body'
MAX_HEADER_BYTES = 16_384
MAX_LOCATION_CHARS = 8192
SAFE_SEGMENTS = {'case', 'data', 'dataset', 'document', 'documentation', 'download', 'file', 'files',
                 'open', 'researchdata', 'care', 'ki', '2022-190-1', '1', 'v1', 'storage', 'public'}
REDIRECT_STATUSES = {301, 302, 303, 307, 308}


def location_parts(value):
    require(isinstance(value, str) and 0 < len(value) <= MAX_LOCATION_CHARS
            and all(0x21 <= ord(ch) <= 0x7e and ch != '\\' for ch in value), 'Redirect location framing is unsafe')
    url = urlsplit(value)
    require(url.scheme == 'https' and url.hostname == REDIRECT_HOST and url.port in (None, 443)
            and url.username is None and url.password is None and not url.fragment
            and url.netloc in {REDIRECT_HOST, f'{REDIRECT_HOST}:443'}, 'Redirect authority differs from the exact official SND carrier')
    path = url.path.split('/')
    require(path[0] == '' and 1 <= len(path) - 1 <= 16 and all(0 < len(seg) <= 512 for seg in path[1:]),
            'Unexpected documented endpoint path depth or segment bound')
    decoded = tuple(unquote(seg, encoding='utf-8', errors='strict') for seg in path[1:])
    require(all(x not in {'.', '..'} and all(0x20 <= ord(c) <= 0x7e and c not in '/\\%?#' for c in x) for x in decoded),
            'Redirect path has unsafe escaping or traversal')
    pairs = parse_qsl(url.query, keep_blank_values=True, strict_parsing=True, encoding='utf-8', errors='strict', max_num_fields=24)
    require(all(re.fullmatch(r'[A-Za-z0-9._~-]{1,80}', name) for name, _ in pairs), 'Redirect query parameter format is unsafe')
    return url, decoded, pairs


def segment_profile(segment, expected_filename):
    if segment == expected_filename or segment in SAFE_SEGMENTS:
        return {'form': 'observed_exact_literal', 'literal': segment}
    if re.fullmatch(r'[0-9A-Fa-f]{8}-(?:[0-9A-Fa-f]{4}-){3}[0-9A-Fa-f]{12}', segment):
        kind = 'uuid'
    elif re.fullmatch(r'[0-9a-fA-F]+', segment):
        kind = 'hex_or_digits'
    elif re.fullmatch(r'[A-Za-z0-9._~ -]+', segment):
        kind = 'path_component'
    else:
        kind = 'printable_ascii'
    return {'form': kind, 'characters': len(segment), 'sha256': secure.digest(segment.encode('utf-8'))}


def observation(location, expected_filename):
    uri, segments, pairs = location_parts(location)
    keys = Counter(name for name, _ in pairs)
    return {'redirect_scheme': uri.scheme, 'redirect_host': uri.hostname, 'uses_explicit_default_port': uri.port == 443,
            'decoded_path_components': [segment_profile(seg, expected_filename) for seg in segments],
            'encoded_path_sha256': secure.digest(uri.path.encode('ascii')),
            'query_parameter_names_and_counts': dict(sorted(keys.items())),
            'exact_expected_filename_in_path_count': segments.count(expected_filename),
            'expected_filename_is_last_path_component': segments[-1] == expected_filename,
            'query_values_persisted': False}


def head_asset(name, connection_factory=http.client.HTTPSConnection):
    require(name in {a[0] for a in original.ASSETS}, 'Unexpected origin HEAD target')
    c = connection_factory(original.HOST, 443, timeout=24)
    try:
        c.request('HEAD', original.ENDPOINT + name, headers={'Accept-Encoding': 'identity', 'Connection': 'close'})
        response = c.getresponse()
        require(sum(len(k) + len(v) + 4 for k, v in response.getheaders()) <= MAX_HEADER_BYTES,
                'Origin response headers exceed the diagnostic scope')
        length = secure.single_header(response, 'content-length')
        mime = secure.single_header(response, 'content-type')
        data = {'fixed_origin_file': name, 'origin_method': 'HEAD', 'origin_status': response.status,
                'origin_declared_bytes': int(length) if length and length.isascii() and length.isdecimal() and len(length) <= 16 else None,
                'origin_media_type': mime.split(';', 1)[0].strip().lower() if mime else None,
                'content_body_reads': 0, 'redirect_target_contacted': False}
        loc = secure.single_header(response, 'location')
        if response.status in REDIRECT_STATUSES:
            data['redirect'] = observation(loc, name)
        else:
            require(loc is None, 'Unexpected nonredirect status with a location')
            data['redirect'] = None
        return data
    except (OSError, http.client.HTTPException, UnicodeError, ValueError):
        raise secure.GateError('Scoped origin HEAD closed or failed verification before headers qualified') from None
    finally:
        c.close()


def fixtures():
    from types import SimpleNamespace

    name = original.ASSETS[0][0]
    location = f'https://{REDIRECT_HOST}/open/1234/documentation/{name}?signature=HIDE-VALUE&name=HIDE-THIS'
    row = observation(location, name)
    require(row['expected_filename_is_last_path_component'] and row['query_parameter_names_and_counts'] == {'name': 1, 'signature': 1}
            and 'HIDE-' not in json.dumps(row), 'Query-value-free logging fixture failed')
    for wrong in (location.replace(REDIRECT_HOST, 'unexpected.example'), location.replace('/open/', '/%2e%2e/'),
                  location.replace('/open/', '/path%2fother/'), location.replace('https://', 'http://'),
                  location.replace(REDIRECT_HOST, 'principal@' + REDIRECT_HOST)):
        try:
            observation(wrong, name)
        except secure.GateError:
            continue
        raise AssertionError('Off-scope or encoded path handling failed')

    class Mock:
        def __init__(self, host, port, timeout):
            assert (host, port, timeout) == (original.HOST, 443, 24)

        def request(self, method, path, headers):
            assert method == 'HEAD' and path == original.ENDPOINT + name

        def getresponse(self):
            return SimpleNamespace(status=302, getheaders=lambda: [('Location', location)],
                                   read=lambda *a: (_ for _ in ()).throw(AssertionError('HEAD attempted body read')))

        def close(self):
            pass

    proof = head_asset(name, connection_factory=Mock)
    require(proof['redirect'] == row and proof['content_body_reads'] == 0 and not proof['redirect_target_contacted'], 'Zero-body HEAD fixture failed')
    return True


def main():
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument('--self-test', action='store_true')
    cli.add_argument('--original-terminal', type=Path)
    cli.add_argument('--output', type=Path)
    cli.add_argument('--authorized-count', type=int)
    cli.add_argument('--authorized-bytes', type=int)
    cli.add_argument('--authorization')
    args = cli.parse_args()
    os.umask(0o077)
    require(fixtures(), 'Offline E481 redirect fixtures failed')
    if args.self_test:
        print('E481 synthetic origin authority, HEAD-only framing, query redaction and path safety verified')
        return
    require(args.authorization == AUTHORIZATION and args.output and args.original_terminal
            and (args.authorized_count, args.authorized_bytes) == (3, 0), 'Expected only three exact origin HEADs, zero body')
    prior = json.loads(secure.read_private(args.original_terminal, ORIGINAL_TERMINAL_SHA, limit=10000))
    require(prior['experiment'] == 'E481' and prior['status'] == 'terminal_metadata_gate_failure'
            and prior['attempted_requests'] == 1 and prior['accepted_document_body_bytes'] == 0
            and secure.digest(Path(original.__file__).read_bytes()) == ORIGINAL_WORKER_SHA, 'Exact terminal receipt or old bounds changed')
    secure.private_directory(args.output.parent)
    require(not args.output.exists() and not args.output.is_symlink(), 'Use a fresh exact HEAD receipt path')
    done = []
    attempted = 0
    try:
        for name, _, _ in original.ASSETS:
            attempted += 1
            done.append(head_asset(name))
    finally:
        report = {'experiment': 'E481', 'stage': 'zero_body_origin_redirect_metadata', 'complete': len(done) == 3,
                  'attempted_exact_origin_HEADs': attempted, 'body_bytes_read': 0, 'carrier_HEAD_or_GET_requests': 0,
                  'observations': done, 'original_terminal_sha256': ORIGINAL_TERMINAL_SHA,
                  'worker_sha256': secure.digest(Path(__file__).read_bytes())}
        secure.write_private(args.output, secure.encoded(report))
    print(secure.encoded(report).decode(), end='')


if __name__ == '__main__':
    main()
