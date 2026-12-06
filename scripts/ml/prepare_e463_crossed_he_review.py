"""Prepare two anonymous E463 packets from the exact frozen E459 fields."""

import argparse
import json
import os
import shutil
import tempfile
from collections import Counter
from pathlib import Path

import numpy as np
from PIL import Image

from scripts.ml import prepare_e426_blinded_he_reader_packets as native
from scripts.ml import prepare_e456_crossed_he_review as crossed
from scripts.ml.audit_e459_fresh_visibility_scope import frame, overlaps, within
from scripts.ml.prepare_e453_blinded_negative_review import CONTEXT, PITCH, VIEWS, views_for


ROUTE_SHA = 'f88752f4a4a62524a62ecec41b9d312d6d5f634799bbbf575fc12d9467d05613'
RECEIPT_SHA = 'd239add97f90415d7475c89c7c95c91dfc2b75ed2e50babd2b8396160f658e5c'
PROMPT = crossed.PROMPT.replace('all ten members', 'all eight members')
require = native.require


def crop_member(array, field, context):
    require(within(context, field), 'Context requires pixels outside original registered field')
    x, y = field[:2]
    left, top, right, bottom = context
    pixels = array[top - y:bottom - y, left - x:right - x]
    require(pixels.shape == (CONTEXT, CONTEXT, 3) and pixels.dtype == np.uint8,
            'Unexpected exact native context size or dtype')
    return pixels


def synthetic_proof():
    canvas = np.zeros((1855, 1853, 3), dtype=np.uint8)
    canvas[4, 3] = [3, 9, 97]
    canvas[5, 4] = [120, 10, 4]
    canvas[479, 478] = [2, 185, 241]
    canvas[703, 702] = [82, 25, 16]
    box = (13, 24, 13 + CONTEXT, 24 + CONTEXT)
    views = views_for(crop_member(canvas, (10, 20, 1863, 1875), box))
    require(views['context'][0, 0].tolist() == [31, 5, 25]
            and views['footprint'][0, 0].tolist() == [2, 185, 241]
            and views['inset'][0, 0].tolist() == [82, 25, 16],
            'Nonzero-coordinate crop, exact BOX or nested view fixture failed')
    try:
        crop_member(canvas, (13, 25, 1863, 1875), box)
    except ValueError:
        return
    raise ValueError('Expected hard rejection of out-of-frame source support')


def load_route(route_path, receipt_path):
    custody = crossed.load_pinned_json(route_path, ROUTE_SHA)
    receipt = crossed.load_pinned_json(receipt_path, RECEIPT_SHA)
    members = custody['members']
    require(custody['experiment'] == receipt['experiment'] == 'E459'
            and receipt['owner_route_sha256'] == ROUTE_SHA
            and custody['pins'] == receipt['pins'] and receipt['selected_overlap_with_e456_families'] == 0
            and len({r['member_id'] for r in members}) == len(members) == 8
            and sorted(Counter(r['custody']['family'] for r in members).values()) == [2, 2, 2, 2]
            and custody['native_pitch_um_per_px'] == receipt['native_pitch_um_per_px'] == PITCH,
            'Unexpected frozen E459 cohort or integrity binding')
    return members


def render_sources(members, folder):
    cache = {}
    for row in members:
        source = native.pinned(Path(row['canonical_rgb_npy_path']), row['canonical_rgb_sha256'], private=True)
        context = row['context_native_xyxy']
        require(list(frame(row['footprint_native_xyxy'])) == context
                and all(not overlaps(context, prior) for prior in row['prior_exact_native_regions_xyxy']),
                'Exact symmetric context no longer matches the original fresh footprint')
        pixels = np.load(source, mmap_mode='r', allow_pickle=False)
        require(list(pixels.shape) == row['canonical_rgb_shape_yx3'] and pixels.flags.c_contiguous,
                'Cached field shape or storage differs from E420')
        views = views_for(crop_member(pixels, row['canonical_l0_xyxy'], context))
        names = {}
        for kind, size, _ in VIEWS:
            path = folder / (row['member_id'] + '-' + kind + '.png')
            native.save_png(path, views[kind], (size, size))
            with Image.open(path, formats=('PNG',)) as image:
                require(image.mode == 'RGB' and not image.info and np.array_equal(np.asarray(image), views[kind]),
                        'Reader PNG differs from exact view or contains metadata')
            names[kind] = path
        cache[row['member_id']] = names
    return cache


def write_packet(folder, packet, rows, sources):
    folder.mkdir(mode=0o700)
    geometry, form = crossed.neutral_documents(packet, rows)
    native.write(folder / 'view_geometry.json', geometry)
    native.write(folder / 'review_form.json', form)
    (folder / 'reader_prompt.md').write_text(PROMPT, encoding='utf-8')
    metadata = {p.name: native.sha(p) for p in folder.iterdir()}
    images = {}
    for row in rows:
        for kind, origin in sources[row['source_member_private']].items():
            filename = row['views'][kind] + '.png'
            destination = folder / filename
            shutil.copyfile(origin, destination)
            native.owner(destination)
            check = native.sha(destination)
            require(check == native.sha(origin), 'Neutral reader pixels differ from prepared source')
            images[filename] = {'sha256': check, 'bytes': destination.stat().st_size}
    require(len(images) == 24 and set(metadata) | set(images) == {p.name for p in folder.iterdir()},
            'Each reader must receive 24 exact images and only neutral documents')
    return {'metadata_sha256': metadata, 'pngs': images,
            'members_in_review_order': [row['member_alias'] for row in rows]}


def build(route_path, receipt_path, output):
    native.owner(output.parent, directory=True)
    require(not output.exists() and not output.is_symlink(), 'Use a fresh destination')
    synthetic_proof()
    members = load_route(route_path, receipt_path)
    sources_by_id = {row['member_id']: row for row in members}
    packets = crossed.plan_readers([{'source_member_private': source_id} for source_id in sources_by_id], [])
    with tempfile.TemporaryDirectory(prefix='.e463-', dir=output.parent) as temp:
        stage = Path(temp) / 'complete'
        stage.mkdir(mode=0o700)
        for folder in ('blind', 'custody', 'readers'):
            (stage / folder).mkdir(mode=0o700)
        cache = Path(temp) / 'native-preparation'
        cache.mkdir(mode=0o700)
        sources = render_sources(members, cache)
        seals = {packet: write_packet(stage / 'readers' / packet, packet, rows, sources)
                 for packet, rows in packets.items()}
        hashes = [Counter(r['sha256'] for r in inventory['pngs'].values()) for inventory in seals.values()]
        expected = Counter(native.sha(path) for views in sources.values() for path in views.values())
        require(len(hashes) == 2 and hashes == [expected, expected], 'Both readers must have identical source views')
        neutral = stage / 'blind' / 'packet-seal.private.json'
        native.write(neutral, {'packets': seals, 'feature_names': crossed.FEATURES,
                              'allowed_gradability': crossed.GRADES, 'prevalence_codes': crossed.PREVALENCE})
        routing = stage / 'custody' / 'role-map.private.json'
        aliases = {packet: [row | {'custody': sources_by_id[row['source_member_private']]['custody'],
                                   'original_field': sources_by_id[row['source_member_private']]['original_field']}
                            for row in rows] for packet, rows in packets.items()}
        native.write(routing, {'experiment': 'E463', 'e459_route_sha256': ROUTE_SHA,
                              'neutral_packet_seal_sha256': native.sha(neutral), 'routes_by_packet_alias': aliases})
        receipt = {
            'experiment': 'E463', 'status': 'verified_crossed_reader_packets', 'reader_packets': len(seals),
            'members_per_reader': len(members), 'views_per_reader': 24, 'verified_png_copies': 48,
            'verified_png_bytes_total': sum(x['bytes'] for inv in seals.values() for x in inv['pngs'].values()),
            'registered_rgb_sources_rehashed': len(sources), 'verified_png_metadata_free': True,
            'identical_source_views_in_independently_permuted_alias_orders': True,
            'synthetic_offset_crop_exact_box_and_inset_passed': True,
            'e459_route_sha256': ROUTE_SHA, 'e459_audit_sha256': RECEIPT_SHA,
            'neutral_packet_seal_sha256': native.sha(neutral), 'owner_role_map_sha256': native.sha(routing),
            'worker_sha256': native.sha(Path(__file__)),
        }
        native.write(stage / 'blind' / 'preparation-receipt.private.json', receipt)
        os.rename(stage, output)
    return receipt


def main():
    os.umask(0o077)
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument('--route', type=Path, required=True)
    cli.add_argument('--receipt', type=Path, required=True)
    cli.add_argument('--output', type=Path, required=True)
    args = cli.parse_args()
    print(native.encoded(build(args.route, args.receipt, args.output)).decode(), end='')


if __name__ == '__main__':
    main()
