"""Replay the exact three sealed SND documents using the actual release schema."""

import argparse
import csv
import io
import json
import math
import os
import re
import time
from collections import Counter, defaultdict
from pathlib import Path

from scripts.ml import probe_e481_snd_documentation_redirects as first
from scripts.ml import retry_e481_snd_documentation_once as transport
from scripts.ml import verify_e481_acrobat_documentation as planned


secure, require = planned.secure, planned.require
BODY_STOPS_SHA = '06bdfb78979670f486978b97fd3eeeaa04c675aefd5f58c9ca7b910d0676d480'
RETRY_WORKER_SHA = 'acf98fecc097f0ea000cf8882021aeef2c9396bc5362b2a53e8b46df1de8a83a'
BODIES = {'df_acrobat_meta.csv': (1168275, 'd18bd71c3686a90a8d1a6e0486a06615407745bcb3c90aa097f82e0ccd9fd1ae'),
          'df_acrobat_meta_readme.txt': (2982, '051cf9a1505e78d37a5c9f6b76d3f2314c2b0eea023b414b833800bcf936ef32'),
          'valid_zip_listing.txt': (10301, 'cf6399c7836190174565dd23f3efc8357e7d127303d5dd55df1e570574781906')}
COUNTS = {'train': 3406, 'val': 200, 'test': 606}
LEVELS = 9
HEADER = ('anon_id', 'stain', 'filename', *(name for i in range(LEVELS) for name in (f'mpp_lvl_{i}', f'magnification_lvl_{i}')),
          'vendor', 'model', 'set')
STAIN = {'HE', 'ER', 'PGR', 'HER2', 'KI67'}
ARTIFACT = r'[0-9]+_(?:HE|ER|PGR|HER2|KI67)_(?:train|val|test)\.tif'
TIF_RX = re.compile(r'([0-9]+)_(HE|ER|PGR|HER2|KI67)_(train|val|test)\.tif')


def staged(root, origin, redirect_proof):
    secure.private_directory(root)
    transport.load_qualification(redirect_proof, transport.HEAD_QUALIFICATION_SHA, origin)
    require(secure.digest(Path(transport.__file__).read_bytes()) == RETRY_WORKER_SHA, 'Preserved planned transport worker changed')
    received = json.loads(secure.read_private(root / 'receipt.deidentified.json', BODY_STOPS_SHA, limit=10_000))
    require(received['experiment'] == 'E481' and received['status'] == 'terminal_metadata_gate_failure'
            and received['attempted_requests'] == received['verified_document_objects'] == 3
            and received['accepted_document_body_bytes'] == sum(x[0] for x in BODIES.values()) == 1_181_558
            and received['image_data_reads'] == received['valid_zip_reads'] == 0
            and {p.name for p in root.iterdir()} == set(BODIES) | {'receipt.deidentified.json'}, 'Original persisted content-stage terminal inventory changed')
    data = {}
    for key, (size, sha) in BODIES.items():
        blob = secure.read_private(root / key, sha, limit=size)
        require(len(blob) == size, 'Exact managed document bytes changed')
        data[key] = blob
    return data


def original_table(blob):
    r = csv.DictReader(io.StringIO(planned.decode(blob), newline=''), strict=True)
    require(tuple(r.fieldnames or []) == HEADER, 'Unexpected authoritative SND CSV header')
    keys, val = Counter(), {}
    patient = defaultdict(Counter)
    names = set()
    for row in r:
        require(None not in row and None not in row.values(), 'CSV has a malformed row width')
        match = TIF_RX.fullmatch(row['filename'])
        require(match and row['stain'] in STAIN and row['set'] in COUNTS and row['filename'] not in names,
                'Duplicate or non-authoritative original WSI filename')
        token, stain, split = match.groups()
        require(row['anon_id'].isascii() and row['anon_id'].isdecimal() and int(row['anon_id']) == int(token)
                and (stain, split) == (row['stain'], row['set']), 'CSV filename, explicit stain, split, or original group differ')
        names.add(row['filename'])
        keys[split] += 1
        patient[(split, int(token))][stain] += 1
        if split == 'val':
            val[row['filename']] = row
    val_groups = [hist for (group, _), hist in patient.items() if group == 'val']
    require(keys == COUNTS and len(names) == 4212 and len(patient) == 1153 and len(val_groups) == 100
            and all(a['HE'] == 1 and sum(a.values()) == 2 for a in val_groups), 'Original roster/split and paired validation population differ')
    return val, dict(keys), len(patient)


def validation_index(blob):
    lines = planned.decode(blob).strip().splitlines()
    require(lines[0] == 'Archive:  valid.zip' and len(lines) == 206 and re.fullmatch(r'\s*Length\s+Date\s+Time\s+Name\s*', lines[1]),
            'Expected the original publisher unzip listing header')
    require(lines[2].lstrip().startswith('---------') and lines[-2].lstrip().startswith('---------'), 'Publisher index section delimiters changed')
    rows = {}
    folder = 0
    for line in lines[3:-2]:
        m = re.fullmatch(r'\s*(\d+)\s+(\d\d-\d\d-\d{4})\s+(\d\d:\d\d)\s+(\S+)\s*', line)
        require(m is not None, 'A complete publisher archive member line was not parsed')
        n, _, _, slash = m.groups()
        if slash == 'valid/':
            require(int(n) == 0, 'Unknown validation directory byte size')
            folder += 1
            continue
        hit = re.fullmatch(rf'valid/({ARTIFACT})', slash)
        require(hit and hit.group(1).endswith('_val.tif') and hit.group(1) not in rows and int(n) > 0,
                'Duplicate or out-of-scope validation TIFF entry')
        rows[hit.group(1)] = {'exact_archive_member': slash, 'uncompressed_TIFF_member_bytes': int(n)}
    footer = re.fullmatch(r'\s*(\d+)\s+(\d+)\s+files\s*', lines[-1])
    require(footer and folder == 1 and len(rows) == 200 and int(footer.group(2)) == len(rows) + folder
            and sum(v['uncompressed_TIFF_member_bytes'] for v in rows.values()) == int(footer.group(1)),
            'Validation member count or ZIP listing footer byte conservation differs')
    return rows, int(footer.group(1))


def case_crosswalk(candidates, csv_map, zip_map):
    require(set(csv_map) == set(zip_map), 'CSV and independent validation index filenames differ')
    ready = []
    for record in candidates:
        alias = record['xml_case_token']
        original_xml = record['archive_member'].rsplit('/', 1)[-1]
        expected = f'{alias}_HE_val.tif'
        require(original_xml == expected.removesuffix('.tif') + '.xml'
                and record['stain'] == 'HE' and record['release_split_token'] == 'val'
                and expected in csv_map and expected in zip_map, 'Exact H&E validation candidate does not uniquely match both authoritative sources')
        meta = csv_map[expected]
        try:
            pitch = float(meta['mpp_lvl_0'])
        except ValueError:
            pitch = math.nan
        require(math.isfinite(pitch) and pitch > 0 and meta['magnification_lvl_0'] == '10X' and meta['vendor'] and meta['model'],
                'Candidate does not provide authoritative public TIFF level-zero pitch and scanner')
        ready.append({'exact_XML_source_member': record['archive_member'], 'original_annotation_XML_sha256': record['xml_sha256'],
                      'catalogue_case_id': meta['anon_id'], 'catalogue_set_token': meta['set'], 'catalogue_stain': meta['stain'],
                      'catalogue_filename': expected, 'public_tiff_level0_mpp_um_per_px': pitch,
                      'public_tiff_level0_mpp_csv_text': meta['mpp_lvl_0'], 'public_tiff_level0_magnification': meta['magnification_lvl_0'],
                      'scanner_vendor': meta['vendor'], 'scanner_model_code': meta['model'], **zip_map[expected],
                      'author_focus_polygon_count': len(record['focus_per_member']),
                      'validated_focus_polygon_count': sum(r['status'] == 'valid_focus_geometry' for r in record['focus_per_member']),
                      'public_TIFF_width_height_unavailable_in_documentation': True,
                      'XML_origin_scale_orientation_verified': False})
    require(len(ready) == len({(r['catalogue_set_token'], int(r['catalogue_case_id'])) for r in ready}) == 6 and all(
        r['catalogue_stain'] == 'HE' and r['catalogue_set_token'] == 'val' for r in ready), 'Expected original six distinct SND H&E case rows')
    return ready


def replay(out, bodies, candidates):
    text = planned.decode(bodies['df_acrobat_meta_readme.txt'])
    require(all(v in text for v in ('starting at 10X', 'mpp_lvl_X', 'anon_id', 'filename', 'scanner')),
            'Author release does not document required pitch or identity fields')
    csv_map, split, donors = original_table(bodies['df_acrobat_meta.csv'])
    zip_map, total = validation_index(bodies['valid_zip_listing.txt'])
    matches = case_crosswalk(candidates, csv_map, zip_map)
    private = out / 'six-case-catalogue-crosswalk.private.json'
    owner = {'experiment': 'E481', 'case_rows': matches, 'E478_candidate_sha256': planned.CANDIDATE_SHA,
             'source_body_sha256s': {k: v[1] for k, v in BODIES.items()}, 'terminal_receipt_sha256': BODY_STOPS_SHA}
    secure.write_private(private, secure.encoded(owner))
    pitch = [r['public_tiff_level0_mpp_um_per_px'] for r in matches]
    result = {'experiment': 'E481', 'status': 'verified_offline_actual_SND_release_schema',
              'CSV_rows_and_split_values': split, 'CSV_distinct_case_and_split_pairs': donors,
              'validation_TIFFs_CSV_and_listing_exact_set_equal': len(csv_map), 'validation_uncompressed_TIFF_member_bytes': total,
              'exactly_joined_owner_H_and_E_cases': len(matches),
              'matched_focus_polygons': sum(w['validated_focus_polygon_count'] for w in matches),
              'scanner_model_counts': dict(Counter(r['scanner_model_code'] for r in matches)),
              'public_tiff_level0_mpp_values': sorted(set(pitch)),
              'public_tiff_level0_magnification_values': sorted(set(r['public_tiff_level0_magnification'] for r in matches)),
              'six_case_uncompressed_TIFF_member_bytes': sum(r['uncompressed_TIFF_member_bytes'] for r in matches),
              'accepted_managed_document_body_bytes': sum(v[0] for v in BODIES.values()),
              'actual_release_extension_and_validation_token': {'suffix': '.tif', 'validation_token': 'val'},
              'authoritative_documentation_includes_no_TIFF_dimensions': True,
              'XML_coordinate_transform_verified_per_case_count': 0,
              'TIFF_header_image_zip_body_requests_or_reads_in_replay': 0,
              'matched_owner_case_manifest_sha256': secure.digest(private.read_bytes()),
              'original_planned_worker_sha256': first.ORIGINAL_WORKER_SHA,
              'original_body_stage_terminal_receipt_sha256': BODY_STOPS_SHA,
              'original_body_payloads_sha256': {k: v[1] for k, v in BODIES.items()}}
    secure.write_private(out / 'receipt.deidentified.json', secure.encoded(result))


def main():
    os.umask(0o077)
    cli = argparse.ArgumentParser(description=__doc__)
    for name in ('accepted', 'candidate-manifest', 'original-terminal', 'head-proof', 'out'):
        cli.add_argument(f'--{name}', required=True, type=Path)
    args = cli.parse_args()
    secure.private_directory(args.out)
    start = time.monotonic()
    replay(args.out, staged(args.accepted, args.original_terminal, args.head_proof), planned.load_owner(args.candidate_manifest))
    print(f'E481 exact offline document replay completed in {time.monotonic() - start:.3f}s')


if __name__ == '__main__':
    main()
