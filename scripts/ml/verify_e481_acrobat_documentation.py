"""Verify three bounded SND documentation objects and six exact ACROBAT cases."""

import argparse
import csv
import http.client
import io
import json
import math
import os
import re
import tempfile
from collections import Counter, defaultdict
from pathlib import Path, PurePosixPath

from scripts.ml import acquire_e420_project_native_he as secure
from scripts.ml import audit_e478_acrobat_focus_annotations as source


HOST = 'api.researchdata.se'
ENDPOINT = '/dataset/2022-190-1/1/file/documentation/'
ASSETS = (
    ('df_acrobat_meta_readme.txt', 4096, {'text/plain', 'application/octet-stream', 'binary/octet-stream'}),
    ('df_acrobat_meta.csv', 1_200_000, {'text/csv', 'text/plain', 'application/vnd.ms-excel', 'application/octet-stream', 'binary/octet-stream'}),
    ('valid_zip_listing.txt', 12_288, {'text/plain', 'application/octet-stream', 'binary/octet-stream'}),
)
TOTAL_CAP = 1_216_384
AUTHORIZATION = 'exact-E481-three-SND-documentation-files'
CANDIDATE_SHA = '8266932fdaacbf838e77c9cd7a69358ca031a3ffa09eefc6cb5e11b8b0c00a15'
COLUMNS = {'anon_id', 'set', 'stain', 'filename', 'vendor', 'model', 'mpp_lvl_0'}
SIZE_PAIRS = (('width_px_lvl_0', 'height_px_lvl_0'), ('width_lvl_0', 'height_lvl_0'), ('size_x_lvl_0', 'size_y_lvl_0'))
require = secure.require


def decode(blob):
    text = blob.decode('utf-8-sig', errors='strict')
    require('\x00' not in text and max(map(len, text.splitlines()), default=0) <= 8192, 'Publisher documentation text is malformed')
    return text


def filename_key(value):
    name = re.fullmatch(r'([0-9]+)_([A-Za-z0-9]+)_(train|valid|test)\.tiff', value)
    if name is None:
        return None
    case, stain, split = name.groups()
    return (case, stain.casefold(), split)


def gate(response, cap, media):
    h = lambda name: secure.single_header(response, name)
    require(response.status == 200 and h('location') is None and h('content-range') is None
            and h('transfer-encoding') is None and h('content-encoding') in (None, 'identity'),
            'Unexpected documented endpoint status, origin or transport encoding')
    content, length = h('content-type'), h('content-length')
    require(content and content.split(';', 1)[0].strip().lower() in media
            and length and length.isascii() and length.isdecimal()
            and 0 < int(length) <= cap, 'SND file response exceeds its bounded declared media or length')
    return int(length)


def get_asset(name, cap, media, connect=http.client.HTTPSConnection):
    require(any((name, cap, media) == a for a in ASSETS), 'Only exact three official SND documentation objects are allowed')
    con = connect(HOST, 443, timeout=24)
    try:
        con.request('GET', ENDPOINT + name, headers={'Accept': ', '.join(sorted(media)), 'Accept-Encoding': 'identity', 'Connection': 'close'})
        response = con.getresponse()
        size = gate(response, cap, media)
        body = response.read(size)
        require(len(body) == size, 'Bounded SND documentation response was truncated')
        return body, {'declared_bytes': size, 'media_type': secure.single_header(response, 'content-type').split(';', 1)[0].strip().lower(),
                      'transfer_body_sha256': secure.digest(body)}
    except (OSError, http.client.HTTPException):
        raise secure.GateError('Scoped SND public metadata request closed before verification') from None
    finally:
        con.close()


def load_owner(path):
    original = json.loads(secure.read_private(path, CANDIDATE_SHA, limit=500_000))
    cand = original['six_exact_HE_case_candidates']
    require(original['experiment'] == 'E478' and original['archive_sha256'] == source.SOURCE_SHA
            and len(cand) == 6 and len({r['xml_case_token'] for r in cand}) == len(cand)
            and all(r['stain'] == 'HE' and r['release_split_token'] == 'val'
                    and filename_key(r['canonical_candidate_filename']) == (r['xml_case_token'], 'he', 'valid')
                    and r['focus_per_member'] for r in cand), 'Exact E478 owner case list differs')
    return cand


def csv_sources(blob):
    text = decode(blob)
    first = text.splitlines()[0]
    options = [delimiter for delimiter in (',', '\t', ';') if COLUMNS <= set(next(csv.reader([first], delimiter=delimiter)))]
    require(len(options) == 1, 'Expected one published SND column layout')
    r = csv.DictReader(io.StringIO(text, newline=''), delimiter=options[0], strict=True)
    require(r.fieldnames and len(set(r.fieldnames)) == len(r.fieldnames), 'SND CSV repeats a header')
    by_key = defaultdict(list)
    all_rows = 0
    for row in r:
        all_rows += 1
        require(all_rows <= 5000 and None not in row and None not in row.values(), 'SND table row count or width changed')
        key = filename_key(row['filename'])
        if key is not None and key[-1] == 'valid':
            by_key[key].append(row)
    require(len(by_key) <= 300 and all_rows > 0, 'Unexpected SND filename inventory scope')
    return by_key, all_rows


def validation_members(blob):
    text = decode(blob)
    out = defaultdict(list)
    # The publisher listing can be a plain filename list or an archive-index
    # display with sizes and dates. Only explicit TIFF names enter the join.
    pattern = re.compile(r'(?<![A-Za-z0-9_])((?:[A-Za-z0-9._-]+/)*[0-9]+_[A-Za-z0-9]+_(?:train|valid|test)\.tiff)(?![A-Za-z0-9_.-])')
    for line in text.splitlines():
        hits = pattern.findall(line)
        require(len(hits) <= 1, 'Ambiguous SND archive listing row')
        if not hits:
            continue
        p = PurePosixPath(hits[0])
        key = filename_key(p.name)
        require(not p.is_absolute() and '..' not in p.parts and key and key[-1] == 'valid', 'Unexpected source in validation-only member listing')
        out[key].append(str(p))
    require(0 < len(out) <= 300, 'Validation document lists no original TIFF members')
    return out


def known_dims(row, readme):
    eligible = [(a, b) for a, b in SIZE_PAIRS if a in row and b in row
                and all(re.search(rf'\b{re.escape(key)}\b', readme) for key in (a, b))]
    if len(eligible) != 1:
        return None
    values = [row[key] for key in eligible[0]]
    if not all(v.isascii() and v.isdecimal() and 0 < int(v) for v in values):
        return None
    return list(map(int, values))


def crosswalk(candidates, by_key, listing, readme_text):
    results = []
    seen_donors = set()
    for case in candidates:
        wanted = case['canonical_candidate_filename']
        key = filename_key(wanted)
        rows = by_key.get(key, [])
        members = listing.get(key, [])
        reported = {'expected_filename': wanted, 'annotation_donor_token': case['xml_case_token'],
                    'csv_hits': len(rows), 'validation_index_hits': len(members), 'xml_registered_to_public_tiff': False}
        if len(rows) != 1 or len(members) != 1:
            reported['status'] = 'unresolved_missing_or_ambiguous_filename_match'
            results.append(reported)
            continue
        r = rows[0]
        if (r['set'] != 'valid' or r['stain'].strip().casefold() not in {'he', 'h&e'}
                or not r['anon_id'].isascii() or not r['anon_id'].isdecimal()
                or int(r['anon_id']) != int(case['xml_case_token'])
                or r['filename'] != PurePosixPath(members[0]).name):
            reported['status'] = 'unresolved_SND_identity_stain_or_split_disagreement'
            results.append(reported)
            continue
        try:
            pitch = float(r['mpp_lvl_0'])
        except (ValueError, TypeError):
            pitch = math.nan
        if not (math.isfinite(pitch) and pitch > 0 and r['vendor'].strip() and r['model'].strip()):
            reported['status'] = 'unresolved_public_pixel_pitch_or_scanner'
            results.append(reported)
            continue
        donor = (r['set'], int(r['anon_id']))
        require(donor not in seen_donors, 'Actual SND source table repeats a focus donor')
        seen_donors.add(donor)
        d = known_dims(r, readme_text)
        annotation_rois = [p for p in case['focus_per_member'] if p['status'] == 'valid_focus_geometry']
        mismatch = None if d is None else sum(any(v[i] < 0 or v[i + 2] > d[i] for i in (0, 1))
                                                for v in [p['native_annotation_bounds_xyxy'] for p in annotation_rois])
        results.append(reported | {'status': 'verified_published_HE_case_metadata', 'published_filename': r['filename'],
                                  'published_listing_member': members[0], 'published_stain': r['stain'], 'published_split': r['set'],
                                  'published_vendor': r['vendor'], 'published_model': r['model'], 'public_tiff_level0_mpp_um_per_px': pitch,
                                  'documented_public_tiff_level0_width_height_or_null': d,
                                  'annotation_polygons_outside_public_dimensions_if_identity_mapping_only': mismatch,
                                  'known_coordinate_transform': None, 'resolved_focus_geometry_polygons': len(annotation_rois)})
    require(len(results) == 6, 'The planned SND metadata scope is fixed to six cases')
    return results


def process(payloads, candidates):
    readme, table, listing = [payloads[x[0]] for x in ASSETS]
    readme_text = decode(readme)
    require('mpp' in readme_text.casefold() and 'filename' in readme_text.casefold(), 'Unexpected publisher metadata documentation schema')
    by_key, lines = csv_sources(table)
    members = validation_members(listing)
    require(lines == 4212 and len(members) == 200, 'SND public release cardinality differs from authoritative catalogue')
    return crosswalk(candidates, by_key, members, readme_text), lines, len(members)


def run(candidates, destination, reader=get_asset):
    secure.private_directory(destination.parent)
    require(not destination.exists() and not destination.is_symlink() and sum(cap for _, cap, _ in ASSETS) == TOTAL_CAP,
            'Use a fresh exact bounded SND metadata stage')
    with tempfile.TemporaryDirectory(prefix='.e481-', dir=destination.parent) as temp:
        work = Path(temp) / 'data'
        work.mkdir(mode=0o700)
        receipts, body_by_name = {}, {}
        attempted = 0
        accepted = 0
        try:
            for name, cap, media in ASSETS:
                require(attempted < len(ASSETS) and accepted + cap <= TOTAL_CAP, 'SND scope would exceed sealed reserves')
                attempted += 1
                raw, response = reader(name, cap, media)
                require(0 < len(raw) == response['declared_bytes'] <= cap and response['transfer_body_sha256'] == secure.digest(raw),
                        'Original documentation length or identity changed')
                accepted += len(raw)
                body_by_name[name] = raw
                receipts[name] = response
                secure.write_private(work / name, raw)
            records, lines, members = process(body_by_name, candidates)
            ready = [r for r in records if r['status'] == 'verified_published_HE_case_metadata']
            path = work / 'six-case-catalogue-crosswalk.private.json'
            secure.write_private(path, secure.encoded({'experiment': 'E481', 'case_rows': records, 'E478_candidate_sha256': CANDIDATE_SHA, 'transport': receipts}))
            summary = {'experiment': 'E481', 'status': 'verified_exact_three_metadata_documents', 'attempted_requests': attempted,
                       'metadata_bytes': accepted, 'metadata_object_receipts': receipts,
                       'table_all_rows': lines, 'published_valid_tiffs_indexed': members, 'exact_case_matches': len(ready),
                       'six_candidate_join_status': dict(Counter(r['status'] for r in records)),
                       'matched_unique_scanners': dict(Counter(r['published_model'] for r in ready)),
                       'matched_public_pitch_values': [r['public_tiff_level0_mpp_um_per_px'] for r in ready],
                       'cases_with_documented_public_dimensions': sum(r['documented_public_tiff_level0_width_height_or_null'] is not None for r in ready),
                       'has_XML_transform_verified': 0, 'image_data_reads': 0, 'valid_zip_reads': 0,
                       'case_manifest_sha256': secure.digest(path.read_bytes())}
            secure.write_private(work / 'receipt.deidentified.json', secure.encoded(summary))
            os.rename(work, destination)
            return summary
        except (ValueError, KeyError, TypeError, OSError, csv.Error):
            secure.write_private(work / 'receipt.deidentified.json', secure.encoded({'experiment': 'E481', 'status': 'terminal_metadata_gate_failure',
                                 'attempted_requests': attempted, 'verified_document_objects': len(receipts), 'accepted_document_body_bytes': accepted,
                                 'image_data_reads': 0, 'valid_zip_reads': 0}))
            os.rename(work, destination)
            raise secure.GateError('Exact bounded SND documentation stage stopped; see terminal receipt') from None


def fixtures():
    from types import SimpleNamespace

    case = {'xml_case_token': '010', 'canonical_candidate_filename': '010_HE_valid.tiff',
            'focus_per_member': [{'status': 'valid_focus_geometry', 'native_annotation_bounds_xyxy': [4, 8, 24, 50]}]}
    csv_payload = b'filename,set,anon_id,stain,vendor,model,mpp_lvl_0,width_px_lvl_0,height_px_lvl_0\n010_HE_valid.tiff,valid,10,HE,Hamamatsu,XR,0.92,20,60\n'
    index = validation_members(b'Archive: valid.zip\n 505 2004-10-10 11:38 valid/010_HE_valid.tiff\n')
    rows, _ = csv_sources(csv_payload)
    bundle = [case] + [dict(case, xml_case_token=str(i), canonical_candidate_filename=f'{i}_HE_valid.tiff') for i in range(20, 25)]
    matched, *unknown = crosswalk(bundle, rows, index, 'filename mpp_lvl_0 width_px_lvl_0 height_px_lvl_0')
    require(matched['status'] == 'verified_published_HE_case_metadata' and matched['public_tiff_level0_mpp_um_per_px'] == 0.92
            and matched['annotation_polygons_outside_public_dimensions_if_identity_mapping_only'] == 1
            and matched['known_coordinate_transform'] is None
            and all(r['status'] == 'unresolved_missing_or_ambiguous_filename_match' for r in unknown), 'Exact SND filename/pitch and unavailable transform fixture failed')
    double = validation_members(b'010_HE_valid.tiff\nbackup/010_HE_valid.tiff\n')
    bad = crosswalk(bundle, rows, double, 'filename mpp_lvl_0')[0]
    require(bad['status'] == 'unresolved_missing_or_ambiguous_filename_match', 'Repeated original member was accepted')
    exact = [('Content-Type', 'text/plain'), ('Content-Length', '14')]
    header = lambda st, val: SimpleNamespace(status=st, getheaders=lambda: val)
    require(gate(header(200, exact), 100, {'text/plain'}) == 14, 'Bounded valid mock header failed')
    for st, headers in ((302, exact), (200, exact + [('Location', '/elsewhere')]),
                        (200, exact + [('Content-Length', '14')]), (200, [exact[0], ('Content-Length', '200')]),
                        (200, [exact[0], ('Transfer-Encoding', 'chunked')])):
        try:
            gate(header(st, headers), 100, {'text/plain'})
        except secure.GateError:
            continue
        raise AssertionError('Incorrect mock header framing accepted')
    requested = []

    class MockConnection:
        def __init__(self, host, port, timeout):
            require((host, port, timeout) == (HOST, 443, 24), 'Unexpected mock transfer authority')

        def request(self, method, path, headers):
            require(method == 'GET' and path == ENDPOINT + ASSETS[0][0]
                    and headers['Accept-Encoding'] == 'identity', 'Unexpected mock target')
            requested.append(path)

        def getresponse(self):
            obj = header(200, exact)
            obj.read = lambda count: b'a' * count
            return obj

        def close(self):
            pass

    result, _ = get_asset(*ASSETS[0], connect=MockConnection)
    require(len(result) == 14 and len(requested) == 1, 'Unexpected mock transfer amount')
    try:
        get_asset('valid.zip', 4096, {'text/plain'}, connect=MockConnection)
    except secure.GateError:
        require(len(requested) == 1, 'A WSI ZIP network request should never be attempted')
    else:
        raise AssertionError('Unexpected archive request accepted')
    return True


def main():
    os.umask(0o077)
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument('--self-test', action='store_true')
    cli.add_argument('--candidate-manifest', type=Path)
    cli.add_argument('--output', type=Path)
    cli.add_argument('--authorized-count', type=int)
    cli.add_argument('--authorized-bytes', type=int)
    cli.add_argument('--authorization')
    args = cli.parse_args()
    require(fixtures(), 'Exact E481 offline fixtures failed')
    if args.self_test:
        if args.candidate_manifest:
            require(len(load_owner(args.candidate_manifest)) == 6, 'Exact owner candidate cue changed')
        print('E481 synthetic headers, exact filename joins, ambiguity and dimensional fixture passed')
        return
    require(args.authorization == AUTHORIZATION and args.output and args.candidate_manifest
            and (args.authorized_count, args.authorized_bytes) == (3, TOTAL_CAP), 'Expected only the assessed exact three metadata files and caps')
    print(secure.encoded(run(load_owner(args.candidate_manifest), args.output)).decode(), end='')


if __name__ == '__main__':
    main()
