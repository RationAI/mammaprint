"""Read exact SND documentation through one independently qualified redirect."""

import argparse
import http.client
import json
import os
from pathlib import Path
from urllib.parse import urlunsplit

from scripts.ml import probe_e481_snd_documentation_redirects as probe
from scripts.ml import verify_e481_acrobat_documentation as original


AUTHORIZATION = 'exact-E481-three-SND-documents-one-qualified-carrier-hop'
PROBE_SHA = '08774b0d0a7989f65517a8b85b2b4886d5382bcad39aab8b7fb71208f97e2d3b'
HEAD_QUALIFICATION_SHA = 'bef9e740692905e6534718cca88ec7560edcef75cb64fa78dff931d466043a7f'
EXPECTED_PATH_SHA = {
    'df_acrobat_meta_readme.txt': '0ad368474c65e9a94451159edd7efa7ecf8d8cea6f349b35e545d69dc1e7a0f9',
    'df_acrobat_meta.csv': '95a9fd19086807408ae293d1213ca4a99cce0b80b98d41d19a497b4c528c378e',
    'valid_zip_listing.txt': '08bfcb5939550aa6a30905cc0e225943faf360f8b879dfa02226459407013c33',
}
OPAQUE_COMPONENT_SHA = '4eed41d911d757231f6cdd95a0ac455a81910fdb663e547b2cf0253e587cd0d7'
secure, require = original.secure, original.require


def load_qualification(path, digest, original_terminal):
    require(digest == HEAD_QUALIFICATION_SHA and secure.digest(Path(probe.__file__).read_bytes()) == PROBE_SHA
            and secure.digest(Path(original.__file__).read_bytes()) == probe.ORIGINAL_WORKER_SHA, 'Reviewed metadata workers changed')
    before = json.loads(secure.read_private(original_terminal, probe.ORIGINAL_TERMINAL_SHA, limit=10000))
    state = json.loads(secure.read_private(path, digest, limit=50000))
    require(before['experiment'] == 'E481' and before['status'] == 'terminal_metadata_gate_failure'
            and before['accepted_document_body_bytes'] == 0 and state['experiment'] == 'E481'
            and state['stage'] == 'zero_body_origin_redirect_metadata' and state['complete'] is True
            and state['attempted_exact_origin_HEADs'] == 3 and state['body_bytes_read'] == state['carrier_HEAD_or_GET_requests'] == 0
            and state['original_terminal_sha256'] == probe.ORIGINAL_TERMINAL_SHA and state['worker_sha256'] == PROBE_SHA,
            'Complete independent zero-body redirect qualification is required')
    expected = {}
    for observed, (file, _, _) in zip(state['observations'], original.ASSETS, strict=True):
        redirect = observed['redirect']
        require(observed['fixed_origin_file'] == file and observed['origin_method'] == 'HEAD'
                and observed['origin_status'] == 302 and observed['content_body_reads'] == 0
                and observed['redirect_target_contacted'] is False, 'Exact origin capability proof changed')
        validate_identity(redirect)
        require(redirect['encoded_path_sha256'] == EXPECTED_PATH_SHA[file]
                and redirect['decoded_path_components'] == [
                    {'form': 'path_component', 'characters': 9, 'sha256': OPAQUE_COMPONENT_SHA},
                    *[{'form': 'observed_exact_literal', 'literal': piece}
                      for piece in ('public', '2022-190-1', '1', 'documentation', file)],
                ], 'Expected precisely the proved carrier directory grammar and encoded path')
        expected[file] = redirect
    return expected


def validate_identity(redirect):
    require(redirect and redirect['redirect_scheme'] == 'https' and redirect['redirect_host'] == probe.REDIRECT_HOST
            and redirect['expected_filename_is_last_path_component'] and redirect['exact_expected_filename_in_path_count'] == 1
            and redirect['uses_explicit_default_port'] is False and redirect['query_values_persisted'] is False
            and redirect['query_parameter_names_and_counts'] == {},
            'The observed redirect lacks one explicit document basename or introduces extra query arguments')


def get_exact(name, cap, media, expected, connect=http.client.HTTPSConnection):
    require(any((name, cap, media) == a for a in original.ASSETS), 'Only exact three official SND documents are allowed')
    validate_identity(expected)
    headers = {'Accept': ', '.join(sorted(media)), 'Accept-Encoding': 'identity', 'Connection': 'close'}
    origin = connect(original.HOST, 443, timeout=24)
    try:
        origin.request('GET', original.ENDPOINT + name, headers=headers)
        reply = origin.getresponse()
        require(reply.status == 302
                and sum(len(k) + len(v) + 4 for k, v in reply.getheaders()) <= probe.MAX_HEADER_BYTES,
                'Exact origin did not produce the qualified redirect')
        redirect_location = secure.single_header(reply, 'location')
        actual = probe.observation(redirect_location, name)
        require(actual == expected and '?' not in redirect_location,
                'Current redirect path or query differs from the independently qualified exact file')
        uri, _, _ = probe.location_parts(redirect_location)
        target = urlunsplit(('', '', uri.path, uri.query, ''))
    except (OSError, http.client.HTTPException, UnicodeError, ValueError):
        raise secure.GateError('Scoped official origin request did not qualify before the carrier hop') from None
    finally:
        origin.close()
    carrier = connect(probe.REDIRECT_HOST, 443, timeout=24)
    try:
        carrier.request('GET', target, headers=headers)
        final = carrier.getresponse()
        require(sum(len(k) + len(v) + 4 for k, v in final.getheaders()) <= probe.MAX_HEADER_BYTES,
                'Carrier response exceeded bounded header metadata')
        size = original.gate(final, cap, media)
        blob = final.read(size)
        require(len(blob) == size, 'Exact redirected document body was truncated')
        return blob, {'declared_bytes': size,
                      'media_type': secure.single_header(final, 'content-type').split(';', 1)[0].strip().lower(),
                      'transfer_body_sha256': secure.digest(blob), 'exact_one_official_redirect': True,
                      'qualified_carrier_path_sha256': expected['encoded_path_sha256'], 'credential_headers_sent': False}
    except (OSError, http.client.HTTPException, UnicodeError, ValueError):
        raise secure.GateError('Scoped official carrier response did not pass complete text verification') from None
    finally:
        carrier.close()


def fixtures():
    from types import SimpleNamespace

    name, cap, media = original.ASSETS[0]
    path = '/documentation/exact-object/' + name
    location = f'https://{probe.REDIRECT_HOST}{path}'
    exact = probe.observation(location, name)
    sent = []

    def scenario(where=location, final_status=200, declared=4, returned=b'TEST'):
        class Mock:
            def __init__(self, host, port, timeout):
                assert host in {original.HOST, probe.REDIRECT_HOST} and port == 443 and timeout == 24
                self.host = host

            def request(self, method, uri, headers):
                assert method == 'GET' and set(headers) == {'Accept', 'Accept-Encoding', 'Connection'}
                if self.host == original.HOST:
                    assert uri == original.ENDPOINT + name
                else:
                    assert uri == path
                sent.append((self.host, uri))

            def getresponse(self):
                if self.host == original.HOST:
                    return SimpleNamespace(status=302, getheaders=lambda: [('Location', where)],
                                           read=lambda *args: (_ for _ in ()).throw(AssertionError('Origin redirect body was read')))
                headers = [('Content-Type', 'text/plain'), ('Content-Length', str(declared))]
                return SimpleNamespace(status=final_status, getheaders=lambda: headers, read=lambda n: returned[:n])

            def close(self):
                pass
        return Mock

    okay, receipt = get_exact(name, cap, media, exact, connect=scenario())
    require(okay == b'TEST' and receipt['exact_one_official_redirect'] and len(sent) == 2, 'Authorized one-hop fixture failed')
    for alt, calls in ((scenario(where=location.replace('exact-object', 'different-object')), 1),
                       (scenario(where=location + '?token=opaque'), 1), (scenario(where=location + '/extra'), 1),
                       (scenario(final_status=302), 2), (scenario(declared=cap + 1), 2),
                       (scenario(returned=b'BAD'), 2)):
        sent.clear()
        try:
            get_exact(name, cap, media, exact, connect=alt)
        except secure.GateError:
            require(len(sent) == calls, 'A failed redirect gate repeated or followed an off-scope network request')
            continue
        raise AssertionError('Off-scope or incomplete fixture incorrectly qualified')
    return True


def main():
    os.umask(0o077)
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--self-test', action='store_true')
    parser.add_argument('--original-terminal', type=Path)
    parser.add_argument('--head-proof', type=Path)
    parser.add_argument('--head-proof-sha256')
    parser.add_argument('--candidate-manifest', type=Path)
    parser.add_argument('--output', type=Path)
    parser.add_argument('--authorized-count', type=int)
    parser.add_argument('--authorized-bytes', type=int)
    parser.add_argument('--authorization')
    args = parser.parse_args()
    require(fixtures(), 'Exact one-hop SND fixtures failed')
    if args.self_test:
        print('E481 synthetic exact one-hop, no credential headers, no retries and bounded final response verified')
        return
    require(args.authorization == AUTHORIZATION and all((args.original_terminal, args.head_proof, args.head_proof_sha256,
             args.candidate_manifest, args.output)) and (args.authorized_count, args.authorized_bytes) == (6, original.TOTAL_CAP),
            'At most six exact request slots may carry at most three bounded metadata bodies')
    expected = load_qualification(args.head_proof, args.head_proof_sha256, args.original_terminal)
    owners = original.load_owner(args.candidate_manifest)
    summary = original.run(owners, args.output, reader=lambda name, cap, media: get_exact(name, cap, media, expected[name]))
    print(secure.encoded(summary).decode(), end='')


if __name__ == '__main__':
    main()
