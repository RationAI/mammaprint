"""Verify the exact author ZIP and annotation-only ACROBAT focus coverage."""

import argparse
import io
import itertools
import json
import math
import os
import re
import stat
import xml.etree.ElementTree as ET
import zipfile
from collections import Counter, defaultdict
from decimal import Decimal, localcontext
from pathlib import Path, PurePosixPath

import shapely
from shapely.geometry import Polygon, box

from scripts.ml import acquire_e420_project_native_he as custody


SOURCE_SHA = 'c485485f22980ea30384a11fe20df3389ef7ff4306a8bd5323a8f75360bb7eff'
SIZE = 415_814
MEMBER_LIMIT, XML_TOTAL_LIMIT, MAX_XML = 80, 10 * 1024**2, 256 * 1024
META = 'https://researchdata.se/en/catalogue/dataset/2022-190-1/1'
PAPER = 'https://pmc.ncbi.nlm.nih.gov/articles/PMC11294620/'
DESCRIPTOR = 'https://www.utupub.fi/bitstream/handle/10024/191283/s41597-023-02422-6.pdf?sequence=1#page=4'
LABELS = {'focus', 'tissue', 'ink', 'air', 'dust', 'marker'}
OTHER = LABELS - {'focus'}
require = custody.require


def verify_member(info):
    p = PurePosixPath(info.filename)
    require(not p.is_absolute() and all(v not in {'', '.', '..'} for v in info.filename.rstrip('/').split('/'))
            and '\\' not in info.filename and p.parts[0] == 'artifacts' and not info.flag_bits & 1
            and not stat.S_ISLNK(info.external_attr >> 16) and info.compress_type in (zipfile.ZIP_STORED, zipfile.ZIP_DEFLATED),
            'Unexpected archive member path, type or framing')
    require(info.is_dir() or p.suffix in ('.xml', '.md'), 'Unexpected data body in annotation archive')
    return p


def entry_bytes(archive, info):
    require(0 < info.file_size <= MAX_XML, 'Annotation member length exceeds the parser bound')
    with archive.open(info) as stream:
        raw = stream.read(info.file_size + 1)
    require(len(raw) == info.file_size, 'Declared in-memory annotation length differs')
    return raw


def parse_xml(blob):
    require(0 < len(blob) <= MAX_XML, 'XML exceeds the strict in-memory parse cap')
    text = blob.decode('utf-8-sig', errors='strict')
    require(not re.search(r'<!\s*(DOCTYPE|ENTITY)', text, flags=re.IGNORECASE) and '\x00' not in text,
            'XML DTD or entity declarations prohibited')
    root = ET.fromstring(text)
    require(root.tag == 'ASAP_Annotations' and [r.tag for r in root] == ['Annotations', 'AnnotationGroups']
            and sum(1 for _ in root.iter()) <= 12_000, 'Unsupported ASAP XML structure')
    stated = [r.attrib['Name'] for r in root.find('AnnotationGroups') if r.tag == 'Group']
    require(len(stated) == len(set(stated)) and set(stated) <= LABELS, 'Unexpected artifact group declaration')
    return root.find('Annotations'), set(stated)


def sha_area(coordinates):
    with localcontext() as precision:
        precision.prec = 70
        a, b = coordinates[0]
        moved = [(x - a, y - b) for x, y in coordinates]
        return abs(sum(x * Y - y * X for (x, y), (X, Y) in itertools.pairwise([*moved, moved[0]]))) / 2


def annotation(row, ordinal, stated):
    require(row.tag == 'Annotation' and row.attrib.get('Type') == 'Polygon' and len(row) == 1 and row[0].tag == 'Coordinates',
            'Unsupported annotation topology or coordinate layout')
    label = row.attrib['PartOfGroup']
    require(label in stated, 'An actual polygon label is undeclared')
    raw = row[0]
    require(3 <= len(raw) <= 1024
            and all(c.tag == 'Coordinate' and not len(c) and set(c.attrib) == {'Order', 'X', 'Y'} for c in raw),
            'Unexpected vertex count or coordinate nodes')
    dec = [(Decimal(c.attrib['X']), Decimal(c.attrib['Y'])) for c in raw]
    require(all(x.is_finite() and y.is_finite() and max(abs(x), abs(y)) <= 100_000_000 for x, y in dec),
            'Nonfinite or out-of-scope annotation vertex')
    issues = []
    if list(map(lambda c: int(c.attrib['Order']), raw)) != list(range(len(raw))):
        issues.append('unordered_or_repeated_ordinals')
    if len(set(dec)) != len(dec):
        issues.append('repeated_vertex')
    p = Polygon([(float(x), float(y)) for x, y in dec])
    if not p.is_valid:
        issues.append(shapely.is_valid_reason(p).split('[')[0])
    if not math.isfinite(p.area) or p.area <= 0:
        issues.append('nonpositive_area')
    if not issues:
        alternate = float(sha_area(dec))
        require(math.isclose(float(p.area), alternate, rel_tol=1e-10, abs_tol=1e-6), 'Independent decimal area differs')
    return {'ordinal': ordinal, 'label': label, 'native_annotation_bounds_xyxy': list(p.bounds), 'vertices': len(dec),
            'area_in_unresolved_annotation_units_squared': float(p.area) if not issues else None,
            'geometry_issues': issues}, p


def classify_member(path):
    if path.parts[1] == 'ANHIR':
        return {'dataset': 'ANHIR', 'scope': 'separate_annotation_only'}
    match = re.fullmatch(r'([0-9]+)_(HE|ER|PGR|KI67|HER2)_(val)\.xml', path.name)
    require(path.parts[1] == 'ACROBAT' and len(path.parts) == 3 and match, 'Unresolved exact ACROBAT stain or release split token')
    donor, stain, release_split = match.groups()
    return {'dataset': 'ACROBAT', 'xml_case_token': donor, 'stain': stain, 'release_split_token': release_split,
            'documented_catalogue_split_candidate': 'valid', 'canonical_candidate_filename': f'{donor}_{stain}_valid.tiff',
            'catalogue_membership_pitch_and_annotation_space_verified': False}


def interactions(polys):
    fine = defaultdict(list)
    invalid = []
    for row, shape in polys:
        if row['label'] == 'focus':
            continue
        if row['geometry_issues']:
            invalid.append(box(*row['native_annotation_bounds_xyxy']))
        else:
            fine[row['label']].append(shape)
    candidate = {label: shapely.union_all(v) for label, v in fine.items()}
    joined = shapely.union_all(list(candidate.values()))
    focus = []
    for r, shape in polys:
        if r['label'] != 'focus':
            continue
        record = dict(r)
        if r['geometry_issues']:
            record['status'] = 'invalid_focus_geometry'
        else:
            area = float(shape.intersection(joined).area)
            pos = {k: float(shape.intersection(v).area) for k, v in candidate.items()}
            require(area >= 0 and area <= shape.area * (1 + 1e-10) and math.isclose(float(joined.intersection(shape).area), area, rel_tol=0, abs_tol=1e-8),
                    'Focus union intersection is inconsistent')
            record |= {'status': 'valid_focus_geometry', 'other_artifact_positive_overlap_area': area,
                       'other_artifact_overlap_fraction': area / shape.area, 'class_positive_intersection_area': pos,
                       'other_artifact_boundary_only_contact': bool(area == 0.0 and shape.intersects(joined)),
                       'potential_invalid_confounds_by_bbox': sum(shape.intersects(p) for p in invalid),
                       'nearest_nonfocus_geometry_distance_annotation_units': None if joined.is_empty else float(shape.distance(joined))}
        focus.append(record)
    valid_focus = [p for r, p in polys if r['label'] == 'focus' and not r['geometry_issues']]
    same_label_overlap = sum(a.intersection(b).area > 0 for a, b in itertools.combinations(valid_focus, 2))
    return focus, same_label_overlap


def fixtures():
    p = lambda x, y: Polygon([(x, y), (x + 2, y), (x + 2, y + 2), (x, y + 2)])
    source = lambda label, g: {'label': label, 'geometry_issues': [], 'native_annotation_bounds_xyxy': list(g.bounds)}
    a, b, c = p(0, 0), p(1, 0), p(1, 1)
    test = [(source(name, g), g) for name, g in [('focus', a), ('tissue', b), ('ink', c)]]
    digest, _ = interactions(test)
    require(digest[0]['other_artifact_positive_overlap_area'] == 2.0
            and digest[0]['class_positive_intersection_area'] == {'tissue': 2.0, 'ink': 1.0}, 'Overlapping confounds must be counted by union')
    g = p(2, 0)
    row, _ = interactions([(source('focus', a), a), (source('tissue', g), g)])
    require(row[0]['other_artifact_boundary_only_contact'] and row[0]['other_artifact_positive_overlap_area'] == 0, 'Boundary contact contaminates the area denominator')
    for bad in (b'<!DOCTYPE attack [<!ENTITY x "a">]><x/>', b'\x00<root/>', b'<' * (MAX_XML + 1)):
        try:
            parse_xml(bad)
        except custody.GateError:
            continue
        raise AssertionError('Malformed or out-of-scope XML fixture accepted')
    return True


def inventory(path):
    raw = custody.read_private(path, SOURCE_SHA, limit=SIZE)
    require(len(raw) == SIZE, 'Exact managed annotation archive size differs')
    full, lookup, label_counts, valid, invalid = [], {}, defaultdict(Counter), defaultdict(Counter), defaultdict(Counter)
    with zipfile.ZipFile(io.BytesIO(raw)) as archive:
        objects = archive.infolist()
        require(0 < len(objects) == 51 <= MEMBER_LIMIT and len({x.filename for x in objects}) == len(objects), 'Exact release internal names differ')
        parsed = [(entry, verify_member(entry)) for entry in objects]
        require(sum(entry.file_size for entry, _ in parsed) <= XML_TOTAL_LIMIT, 'Declared annotation archive exceeds bounded XML size')
        for entry, path in parsed:
            if entry.is_dir() or path.suffix != '.xml':
                continue
            identity = classify_member(path)
            body = entry_bytes(archive, entry)
            rows, declared = parse_xml(body)
            polys = [annotation(row, j, declared) for j, row in enumerate(rows, start=1)]
            key = identity['dataset']
            label_counts[key].update(row['label'] for row, _ in polys)
            valid[key].update(row['label'] for row, _ in polys if not row['geometry_issues'])
            invalid[key].update(row['label'] for row, _ in polys if row['geometry_issues'])
            blob = {'archive_member': str(path), 'xml_sha256': custody.digest(body), 'xml_bytes': len(body), **identity,
                    'polygons': [row for row, _ in polys]}
            if key == 'ACROBAT':
                name = identity['canonical_candidate_filename']
                require(name not in lookup, 'More than one annotation document claims one canonical source candidate')
                f, same = interactions(polys)
                lookup[name] = blob | {'focus_per_member': f, 'same_focus_label_positive_area_overlap_pairs': same}
            full.append(blob)
        measured = {'archive_members': len(parsed), 'XML_members': len(full), 'uncompressed_XML_bytes': sum(x['xml_bytes'] for x in full),
                    'total_declared_uncompressed_bytes': sum(e.file_size for e, _ in parsed), 'nonXML_members_unopened': len(parsed) - len(full)}
    require(label_counts == {'ACROBAT': {'air': 67, 'dust': 137, 'tissue': 89, 'ink': 87, 'marker': 97, 'focus': 14},
                             'ANHIR': {'air': 17, 'dust': 130, 'tissue': 62, 'ink': 44, 'marker': 19, 'focus': 25}},
            'Archive label counts differ from the publication')
    return lookup, full, {'source': {'sha256': SOURCE_SHA, 'bytes': SIZE, 'publisher_labels': PAPER, 'catalogue': META,
                                     'public_dataset_definition': DESCRIPTOR}, **measured,
                          'annotation_count_by_corpus': {k: dict(v) for k, v in label_counts.items()},
                          'valid_count_by_corpus': {k: dict(v) for k, v in valid.items()},
                          'invalid_count_by_corpus': {k: dict(v) for k, v in invalid.items()}}


def aggregate(by_source):
    stain = defaultdict(list)
    for row in by_source.values():
        stain['HE' if row['stain'] == 'HE' else 'IHC'].append(row)
    data = {}
    for k, records in stain.items():
        f = [x for r in records for x in r['focus_per_member']]
        entered = [r for r in records if r['focus_per_member']]
        good = [x for x in f if x['status'] == 'valid_focus_geometry']
        overlap = [x for x in good if x['other_artifact_positive_overlap_area'] > 0]
        touch = [x for x in good if x['other_artifact_boundary_only_contact']]
        danger = [x for x in good if x['potential_invalid_confounds_by_bbox']]
        def no_contact(x):
            return (x['status'] == 'valid_focus_geometry' and x['other_artifact_positive_overlap_area'] == 0
                    and x['potential_invalid_confounds_by_bbox'] == 0 and not x['other_artifact_boundary_only_contact'])

        valid_without = [r for r in entered if any(map(no_contact, r['focus_per_member']))]
        ratios = [x['other_artifact_overlap_fraction'] for x in good]
        raw_sum = sum(x['area_in_unresolved_annotation_units_squared'] for x in good)
        data[k] = {'annotation_members': len(records), 'focus_polygons': len(f), 'valid_focus_polygons': len(good),
                   'invalid_focus_polygons': len(f) - len(good), 'unique_focused_source_stems': len(entered),
                   'unique_focused_case_split_tokens': len({(r['xml_case_token'], r['release_split_token']) for r in entered}),
                   'valid_focus_positive_area_overlap': len(overlap), 'valid_focus_boundary_only_contact': len(touch),
                   'valid_focus_ambiguous_other_geometry_coverage': len(danger),
                   'valid_focus_without_any_other_geometry_contact': sum(map(no_contact, good)),
                   'focus_members_with_at_least_one_no_contact_polygon': len(valid_without),
                   'positive_overlapping_label_counts': dict(Counter(label for x in good for label, a in x['class_positive_intersection_area'].items() if a > 0)),
                   'positive_overlap_fraction_range': [min(ratios), max(ratios)] if ratios else None,
                   'area_weighted_positive_overlap_fraction': sum(x['other_artifact_positive_overlap_area'] for x in good) / raw_sum if raw_sum else None,
                   'focus_focus_positive_overlap_pairs': sum(r['same_focus_label_positive_area_overlap_pairs'] for r in entered)}
    return data


def main():
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument('--zip', type=Path, required=True)
    cli.add_argument('--out', type=Path, required=True)
    args = cli.parse_args()
    os.umask(0o077)
    custody.private_directory(args.out)
    require(fixtures(), 'Expected fixed offline parser and geometry checks')
    by_source, all_rows, proof = inventory(args.zip)
    candidates = [r for r in by_source.values() if r['stain'] == 'HE' and r['focus_per_member']]
    require(len(candidates) == 6 and len({r['xml_case_token'] for r in candidates}) == 6, 'Expected exactly six original H&E focus cases')
    owner = args.out / 'annotation-candidates.private.json'
    custody.write_private(owner, custody.encoded({'experiment': 'E478', 'six_exact_HE_case_candidates': candidates,
                                                   'whole_annotation_inventory': all_rows, 'archive_sha256': SOURCE_SHA}))
    result = {'experiment': 'E478', 'parse_and_union_fixtures_pass': True, 'no_member_extraction_or_image_access': True,
              'exact_stem_stain_and_split_knowledge_only': True, **proof, 'ACROBAT_stains': aggregate(by_source),
              'candidate_owner_manifest_sha256': custody.digest(owner.read_bytes()),
              'coordinate_units_registered_to_public_TIFF': 0, 'exact_SND_csv_row_joins': 0,
              'bounds_or_coordinate_values_used_as_pitch_proxy': False}
    custody.write_private(args.out / 'receipt.deidentified.json', custody.encoded(result))


if __name__ == '__main__':
    main()
