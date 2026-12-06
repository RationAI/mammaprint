"""Score only the fully verified E468 contexts under neutral aliases."""

import argparse
import hashlib
import itertools
import json
import math
import os
import re
import secrets
import shutil
import tempfile
from collections import Counter, defaultdict
from fractions import Fraction
from pathlib import Path
from random import SystemRandom
from types import SimpleNamespace

import numpy as np
from PIL import Image

from scripts.ml import audit_e452_negative_native_model_scoring as old


AUTH = 'exact-E470-sixteen-neutral-E468-contexts'
SCOPE_SHA = '4a55d783e62144d8a4f94373cb26a8dddd797b3ff36aa27cfc1fa907dc7d0365'
PUBLIC_RESTORATION_SHA = '6617c85dcc088fa4d1c1a382e5d49588068fec09fb189a3c630723053f93e6e0'
RESTORATION_SHA = '7ab28d436a388f016e065d978263a4984f556acb57e815c68a3427c20371830b'
WORKER_PINS = {
    'audit_e452_negative_native_model_scoring.py': '8fc2fb448ac9c5a230a2d3ca685219bc38cea78e19293a771d9ec9d91c9bac4a',
    'audit_e416_tilseg_native_components.py': 'dc82a0bf9b51c178980b293cff3a2914e51203639817410432fbf9aff0e5dbcb',
    'audit_e435_distilled_beetle_native_readout.py': 'e2ee0a3dc7d9f3b02315c095c0bfd35ea6ab22d8f48a63068374be3a15e921fb',
    'audit_e442_project_beetle_tilseg_shared_area.py': 'e96f2484f5202ed33906847fd805e9286fe5a0a7da1ef60734419ec77f781062',
}
MEMBERS, EXACT_CELLS = 16, 5_664
RGB_BYTES = 1846**2 * 3 + 128
require, e420, t416, e440 = old.require, old.e420, old.t416, old.e440


def check_worker_pins():
    require(all(e440.sha_file(Path(__file__).with_name(k)) == v for k, v in WORKER_PINS.items()),
            'Pinned E452 model or exact native area implementation changed')


def geom_row(source):
    frame = source['context_native_xyxy']
    footprint = source['footprint_native_xyxy']
    lower = [str((v + 448) * old.PITCH - 224) for v in footprint[:2]]
    grid, _ = old.exact_geometry({'native_xyxy': frame, 'central_native_xyxy': footprint,
                                  'author_lattice_lower_um_fraction': lower})
    return {'frame': frame, 'footprint': footprint, 'lower': lower, 'til_grid': list(grid)}


def ordered_cells(groups, idx):
    for group in groups:
        coords = []
        for alias in group:
            x0, y0, x1, y1 = idx[alias]['til_grid']
            coords.extend((x, y, alias) for x in range(x0, x1, old.EDGE) for y in range(y0, y1, old.EDGE))
        coords.sort()
        require(len({(x, y) for x, y, _ in coords}) == len(coords), 'Two same-source source footprints share a tile')
        yield coords


def validate_neutral(manifest):
    require(set(manifest) == {'experiment', 'restoration_sha256', 'members', 'groups'}
            and manifest['experiment'] == 'E470' and manifest['restoration_sha256'] == RESTORATION_SHA,
            'Neutral scoring provenance differs')
    idx = {}
    for m in manifest['members']:
        require(set(m) == {'alias', 'filename', 'rgb_sha256', 'frame', 'footprint', 'lower', 'til_grid'}
                and re.fullmatch(r'V[A-F0-9]{14}', m['alias']) and m['alias'] not in idx
                and m['filename'] == m['alias'] + '.npy' and re.fullmatch(r'[a-f0-9]{64}', m['rgb_sha256'])
                and geom_row({'context_native_xyxy': m['frame'], 'footprint_native_xyxy': m['footprint']})
                == {k: m[k] for k in ('frame', 'footprint', 'lower', 'til_grid')}, 'Unexpected neutral member fields or geometry')
        idx[m['alias']] = m
    groups = manifest['groups']
    require(len(idx) == MEMBERS and len(groups) == 8 and all(len(g) == 2 for g in groups)
            and Counter(itertools.chain.from_iterable(groups)) == Counter(idx.keys())
            and sum(map(len, ordered_cells(groups, idx))) == EXACT_CELLS, 'Unexpected neutral scoring support inventory')
    return idx


def input_records(root, scope_path):
    e420.private_directory(root)
    scope = old.private(scope_path, SCOPE_SHA)
    public = old.private(root / 'receipt.deidentified.json', PUBLIC_RESTORATION_SHA)
    private = old.private(root / 'receipt.private.json', RESTORATION_SHA)
    require(scope['experiment'] == public['experiment'] == private['experiment'] == 'E468'
            and private['scope_sha256'] == public['scope_sha256'] == SCOPE_SHA
            and private['metadata_geometry_sha256'] == scope['e467_geometry_sha256']
            and public['protected_receipt_sha256'] == RESTORATION_SHA and public['status'] == 'verified_exact_native_contexts'
            and public['registered_exact_native_frames'] == MEMBERS and public['verified_zero_phase_checks'] == 80
            and not public['scope_was_synthetic_fixture'] and public['counts'] == private['counts']
            and len(private['frames']) == len(scope['frames']) == MEMBERS, 'Exact real E468 custody did not verify')
    grouped = defaultdict(list)
    for wanted, record in zip(scope['frames'], private['frames'], strict=True):
        require(all(record.get(k) == v for k, v in wanted.items() if k != 'ops')
                and len(record['verified_regions']) == len(wanted['ops']) == 5
                and all(all(v == delivered[k] for k, v in expected.items())
                        for expected, delivered in zip(wanted['ops'], record['verified_regions'], strict=True))
                and len(record['registration_complete_and_four_chunks']) == 5
                and all(x['native_phase_xy'] == [0, 0] for x in record['registration_complete_and_four_chunks'])
                and record['native_rgb_filename'] == record['frame_id'] + '.native.rgb.npy', 'An original verified native member moved')
        grouped[record['source_slot']].append(record | geom_row(record))
    require(sorted(map(len, grouped.values())) == [2] * 8, 'The original 16 input fields must remain balanced across eight sources')
    return grouped


def neutralize(args):
    # Source locators and exact link to original slots are handled only here.
    # E465, E469 reviews, and all outcome assignments are absent from this stage.
    grouped = input_records(args.e468, args.scope)
    dest = args.out
    e420.private_directory(dest.parent)
    require(not dest.exists() and not dest.is_symlink() and shutil.disk_usage(dest.parent).free >= 360_000_000,
            'Neutral scoring needs a fresh private destination and scoped scratch')
    with tempfile.TemporaryDirectory(prefix='.e470-', dir=dest.parent) as temp:
        work = Path(temp) / 'bundle'
        work.mkdir(mode=0o700)
        for sub in ('neutral', 'neutral/rgb', 'custody'):
            (work / sub).mkdir(mode=0o700)
        rng = SystemRandom()
        groups = list(grouped.values())
        rng.shuffle(groups)
        neutral, member_groups, routing = [], [], {}
        for group in groups:
            members = []
            rng.shuffle(group)
            for source in group:
                path = args.e468 / source['native_rgb_filename']
                hashed = source['native_rgb_sha256']
                e420.read_private(path, hashed, digest_only=True, limit=RGB_BYTES)
                require(path.stat().st_size == RGB_BYTES, 'Unexpected source raster byte size')
                alias = 'V' + secrets.token_hex(7).upper()
                require(alias not in routing, 'Unexpected neutral alias collision')
                filename = alias + '.npy'
                copy = work / 'neutral/rgb' / filename
                shutil.copyfile(path, copy)
                e420.read_private(copy, hashed, digest_only=True, limit=RGB_BYTES)
                neutral.append({'alias': alias, 'filename': filename, 'rgb_sha256': hashed,
                                **{k: source[k] for k in ('frame', 'footprint', 'lower', 'til_grid')}})
                members.append(alias)
                routing[alias] = {k: source[k] for k in ('frame_id', 'source_slot', 'field_slot', 'native_rgb_sha256')}
            member_groups.append(members)
        rng.shuffle(neutral)
        manifest = {'experiment': 'E470', 'restoration_sha256': RESTORATION_SHA, 'members': neutral, 'groups': member_groups}
        validate_neutral(manifest)
        manifest_sha = old.private_write(work / 'neutral/manifest.private.json', manifest)
        role_sha = old.private_write(work / 'custody/aliases.private.json', {'experiment': 'E470', 'neutral_manifest_sha256': manifest_sha,
                                      'nominal_source_scope_sha256': SCOPE_SHA, 'neutral_source_to_original_slots': routing})
        completion = {'experiment': 'E470', 'neutral_members': MEMBERS, 'source_groups': 8, 'TILseg_tile_candidates': EXACT_CELLS,
                      'native_rgb_copy_bytes': MEMBERS * RGB_BYTES, 'neutral_manifest_sha256': manifest_sha,
                      'custody_routing_sha256': role_sha, 'source_restoration_sha256': RESTORATION_SHA,
                      'no_nomination_outcomes_or_visual_reader_returns_opened': True}
        old.private_write(work / 'preparation.deidentified.json', completion)
        os.rename(work, dest)
        return completion


def til_model(checkpoint):
    lock = old.REPORT / 'e416-tilseg-native-components-lock.json'
    require(e440.sha_file(lock) == old.E416_LOCK, 'Pinned TILseg release protocol changed')
    p = old.REPORT
    base = SimpleNamespace(e415_lock=p / 'e415-tilseg-default-weights-lock.json',
                           e415_probe=p / 'e415-tilseg-default-weights-probe.json',
                           e415_transport=p / 'e415-tilseg-default-weights-transport.json',
                           e412_receipt=p / 'e412-tilseg-3cc-cpu.json', checkpoint=checkpoint)
    return t416.load_model(base, json.loads(lock.read_bytes()))


def tilseg(args, manifest, idx, stage):
    model, runtime = til_model(args.checkpoint)
    images = {k: old.original_rgb(args.neutral, m) for k, m in idx.items()}
    statuses = {k: np.full(old.axes_shape(m['til_grid']), 255, dtype=np.uint8) for k, m in idx.items()}
    scores = {k: np.full((*v.shape, 3), np.nan, dtype=np.float32) for k, v in statuses.items()}
    pending, positions, total = [], [], Counter()

    def flush():
        if not pending:
            return
        raw = np.asarray(model.predict(np.stack(pending).astype(np.float32) / np.float32(255), verbose=0))
        valid_tile_prob(raw, len(pending))
        for (alias, ix, iy), row in zip(positions, raw, strict=True):
            scores[alias][ix, iy] = row
        pending.clear()
        positions.clear()

    for group in ordered_cells(manifest['groups'], idx):
        for x, y, alias in group:
            member = idx[alias]
            tile = old.clipped(images[alias], member['frame'], (x, y, x + old.EDGE, y + old.EDGE))
            resized = np.asarray(Image.fromarray(tile).resize((48, 48)))
            i, j = (x - member['til_grid'][0]) // old.EDGE, (y - member['til_grid'][1]) // old.EDGE
            require(statuses[alias][i, j] == 255, 'Unexpected duplicate native tile index')
            blank = t416.blank(resized)
            statuses[alias][i, j] = t416.BLANK if blank else t416.SCORED
            total['blank' if blank else 'scored'] += 1
            if not blank:
                pending.append(resized)
                positions.append((alias, i, j))
                if len(pending) == t416.AUTHOR_BATCH:
                    flush()
        flush()
    require(total['blank'] + total['scored'] == EXACT_CELLS, 'Incomplete neutral TILseg cell inventory')
    slots = {}
    for alias in sorted(idx):
        status, prob = statuses[alias], scores[alias]
        valid_tile_bundle(status, prob, idx[alias])
        dest = stage / f'{alias}.til.npz'
        with dest.open('xb') as fd:
            np.savez_compressed(fd, status=status, probability=prob)
        slots[alias] = {'file': dest.name, 'sha256': e440.sha_file(dest), 'status_x_y_sha256': old.tensor_sha(status),
                        'raw_x_y_channel_sha256': old.tensor_sha(prob)}
    return {'runtime': runtime, 'slots': slots, 'unique_native_tiles': EXACT_CELLS,
            'unique_scored_tiles': total['scored'], 'unique_blank_tiles': total['blank']}


def valid_tile_prob(raw, n):
    require(raw.dtype == np.float32 and raw.shape == (n, 3)
            and np.all(np.isfinite(raw) & (raw >= 0) & (raw <= 1))
            and np.max(np.abs(raw.sum(axis=-1) - 1), initial=0) <= 2e-6,
            'Raw pre-cleanup TILseg probabilities violate the pinned contract')


def valid_tile_bundle(status, prob, member):
    require(status.dtype == np.uint8 and status.shape == old.axes_shape(member['til_grid'])
            and prob.shape == (*status.shape, 3) and np.all((status == t416.SCORED) | (status == t416.BLANK))
            and np.all(np.isnan(prob[status == t416.BLANK])), 'Unexpected native TILseg score support')
    valid_tile_prob(prob[status == t416.SCORED], int(np.count_nonzero(status == t416.SCORED)))


def beetle(args, manifest, stage):
    from scripts.ml import audit_e435_distilled_beetle_native_readout as scorer

    pin = scorer.read(old.REPORT / 'e435-distilled-beetle-native-readout-lock.json', old.E435_LOCK)['pins']
    contracts = scorer.read(old.REPORT / 'e432-distilled-beetle-learned-compatibility-lock.json', old.E432_LOCK)
    model, torch = scorer.load_model(args, pin, contracts)
    slots = {}
    (stage / 'raw').mkdir(mode=0o700)
    runner = {'model': model, 'out': stage, 'slots': slots, 'torch': torch}
    for m in manifest['members']:
        rgb = old.original_rgb(args.neutral, m)
        output = scorer.score(runner, m['alias'], rgb, old.PITCH, tuple(map(Fraction, m['lower'])),
                              tuple(m['frame'][:2]), {'source_rgb_sha256': m['rgb_sha256']})
        require(output is not None, 'An exact complete author BEETLE patch had invalid probabilities')
    require(len(slots) == MEMBERS, 'Expected exactly 16 genuine author BEETLE patches')
    return {'slots': slots, 'strict_E432_tensor_digest_sha256': pin['e432_strict_assigned_tensor_digest'], 'threads': [4, 1]}


def exact_cutlines(member, area):
    args = [(member['footprint'][i], member['til_grid'][i], Fraction(member['lower'][i])) for i in range(2)]
    cut = [area.axes(*a) for a in args]
    literal = [area.literal_axis(*a) for a in args]
    for primary, other in zip(cut, literal, strict=True):
        counts = defaultdict(int)
        for t, b, weight in primary:
            counts[t, b] += weight
        require(dict(counts) == other, 'Exact and literal original cutline areas disagree')
    sx, sy = old.axes_shape(member['til_grid'])
    c = area.projected_csr(*cut, sy)
    exact_xy = [np.bincount((np.arange(member['footprint'][i], member['footprint'][i + 2]) - member['til_grid'][i]) // old.EDGE,
                            minlength=(sx, sy)[i]) for i in range(2)]
    require(c == dict(enumerate(map(int, np.multiply.outer(*exact_xy).ravel()))), 'Exact and literal native support disagree')
    return {'cutlines': cut, 'e421_csr': list(c.items())}, literal


def reconcile_literal(literal, status, t_prob, b_prob, aggregate, area):
    t_weights, b_weights = defaultdict(int), defaultdict(int)
    for ((tx, bx), xmass), ((ty, by), ymass) in itertools.product(*[axis.items() for axis in literal]):
        if status[tx, ty] == t416.SCORED:
            t_weights[tx, ty] += xmass * ymass
            b_weights[by, bx] += xmass * ymass
    total = sum(t_weights.values())
    require(total == sum(b_weights.values()) == aggregate['scored_shared_native_area_px2'] * area.NATIVE**2,
            'Independent exact intersections report a different common denominator')
    for label, prob, names, weights in [('tilseg', t_prob, area.TILSEG_CHANNELS, t_weights),
                                        ('beetle', b_prob, area.BEETLE_CHANNELS, b_weights)]:
        row = aggregate[label]
        if not total:
            require(row['raw_channel_means'] is None, 'Unavailable shared area received scores')
            continue
        hard = Counter()
        for ix, weight in weights.items():
            hard[int(prob[ix].argmax())] += weight
        for i, name in enumerate(names):
            mean = math.fsum(float(prob[ix][i]) * (w / total) for ix, w in weights.items())
            require(math.isclose(mean, row['raw_channel_means'][name], rel_tol=0, abs_tol=1e-14)
                    and float(Fraction(hard[i], total)) == row['raw_leading_class_fraction'][name],
                    'Independent exact cutline-weighted soft or hard area changed')


def existing_file(root, row, name):
    require(row['file'] == name, 'Raw source file is outside the frozen neutral score layout')
    path = root / name
    require(not path.is_symlink() and e440.sha_file(path) == row['sha256'], 'Raw score archive SHA changed')
    return path


def neutral_join(args, idx, stage):
    from scripts.ml import audit_e442_project_beetle_tilseg_shared_area as area
    from scripts.ml import audit_e435_distilled_beetle_native_readout as scorer

    receipts = {name: old.private(root / 'score-receipt.private.json', sha) for name, root, sha in (
        ('tilseg', args.tilseg, args.tilseg_sha256), ('beetle', args.beetle, args.beetle_sha256))}
    k = scorer.read(old.REPORT / 'e435-distilled-beetle-native-readout-lock.json', old.E435_LOCK)['pins']
    for label, receipt in receipts.items():
        require(receipt['experiment'] == 'E470' and receipt['model'] == label and set(receipt['slots']) == set(idx)
                and receipt['neutral_manifest_sha256'] == args.neutral_sha256 and receipt['worker_sha256'] == e440.sha_file(__file__),
                'Exact neutral rollout or raw file roster changes outside frozen scope')
    t, b = receipts['tilseg'], receipts['beetle']
    require(t['unique_native_tiles'] == t['unique_scored_tiles'] + t['unique_blank_tiles'] == EXACT_CELLS
            and b['threads'] == [4, 1] and b['strict_E432_tensor_digest_sha256'] == k['e432_strict_assigned_tensor_digest'],
            'Original direct model score scope or loaded tensor parity changed')
    result = {}
    for alias, m in idx.items():
        a, row = t['slots'][alias], b['slots'][alias]
        file = existing_file(args.tilseg, a, f'{alias}.til.npz')
        e420.read_private(file, a['sha256'], digest_only=True, limit=20_000)
        with np.load(file, allow_pickle=False) as archive:
            s, p = archive['status'], archive['probability']
        valid_tile_bundle(s, p, m)
        require(old.tensor_sha(s) == a['status_x_y_sha256'] and old.tensor_sha(p) == a['raw_x_y_channel_sha256'],
                'Stored TILseg score arrays differ')
        require(row['state'] == 'scored' and row['raw_file'] == f'raw/{alias}.npy'
                and row['source_rgb_sha256'] == m['rgb_sha256'] and row['patch_lower_xy_um_fraction'] == m['lower'],
                'BEETLE full author-scale patch provenance differs')
        bprob = np.load(scorer.exact(args.beetle / row['raw_file'], row['raw_file_sha256'], private=True), allow_pickle=False)
        require(scorer.valid_probability(bprob) and scorer.tensor_sha(bprob) == row['raw_probability_sha256'],
                'Exact BEETLE float32 raw probability bytes differ')
        geom, independent = exact_cutlines(m, area)
        outcome, exact = area.shared(geom, s, p, bprob)
        reconcile_literal(independent, s, p, bprob, outcome, area)
        result[alias] = {**outcome, 'exact_epithelial_probability_or_null': {k: str(v[0]) if v[0] is not None else None for k, v in exact.items()},
                         'exact_leading_epithelial_fraction_or_null': {k: str(v[1]) if v[1] is not None else None for k, v in exact.items()}}
    return old.private_write(stage / 'neutral-joined.private.json', {'experiment': 'E470', 'neutral_manifest_sha256': args.neutral_sha256,
                             'tilseg_raw_receipt_sha256': args.tilseg_sha256, 'beetle_raw_receipt_sha256': args.beetle_sha256,
                             'custody_unopened': True, 'members': result})


def reader_manifest(args):
    e420.private_directory(args.neutral)
    e420.private_directory(args.neutral / 'rgb')
    m = old.private(args.neutral / 'manifest.private.json', args.neutral_sha256, limit=30_000)
    return m, validate_neutral(m)


def verify_repeats(first, repeat):
    result = {}
    for model in ('tilseg', 'beetle', 'join'):
        left, right = first / model, repeat / model
        e420.private_directory(left)
        e420.private_directory(right)
        aa = {p.relative_to(left) for p in left.rglob('*') if p.is_file()}
        bb = {p.relative_to(right) for p in right.rglob('*') if p.is_file()}
        require(aa == bb and len(aa) == (1 if model == 'join' else 17), 'Repeated exact raw file inventory differs')
        for path in sorted(aa):
            sha = e440.sha_file(left / path)
            e420.read_private(left / path, sha, digest_only=True, limit=5_000_000)
            e420.read_private(right / path, sha, digest_only=True, limit=5_000_000)
        f = 'neutral-joined.private.json' if model == 'join' else 'score-receipt.private.json'
        result[model] = e440.sha_file(left / f)
    return {'experiment': 'E470', 'verified_file_pairs': 35, 'verified_raw_probability_file_pairs': 32,
            'member_count': MEMBERS, 'byte_identical_neutral_stage_receipt_sha256': result,
            'independent_exact_area_check_passed_both_reductions': True,
            'owner_or_HE_crosswalk_opened': False}


def fixtures(scope):
    from scripts.ml import audit_e442_project_beetle_tilseg_shared_area as area

    p = old.private(scope, SCOPE_SHA)
    geoms = [geom_row(member) for member in p['frames']]
    require(sum(math.prod(old.axes_shape(m['til_grid'])) for m in geoms) == EXACT_CELLS,
            'Real scoped coordinate-only candidate count failed')
    for m in geoms:
        _, indep = exact_cutlines(m, area)
        require(all(x for x in indep), 'Independent literal author cutline check failed')
    m = geoms[0]
    dims = old.axes_shape(m['til_grid'])
    status = np.full(dims, t416.SCORED, dtype=np.uint8)
    status[0] = t416.BLANK
    til = np.empty((*dims, 3), dtype=np.float32)
    til[:] = (0.50, 0.125, 0.375)
    til[0] = np.nan
    beet = np.empty((448, 448, 5), dtype=np.float32)
    beet[:] = (0.125, 0.375, 0.125, 0.25, 0.125)
    g, independent = exact_cutlines(m, area)
    outcome, exact = area.shared(g, status, til, beet)
    reconcile_literal(independent, status, til, beet, outcome, area)
    require(0 < outcome['excluded_tilseg_blank_native_area_px2'] < 896**2
            and exact['tilseg'] == (Fraction(1, 2), 1) and exact['beetle'] == (Fraction(3, 8), 0),
            'Fixture common-area denominator or raw epithelial score changed')
    status[:] = t416.BLANK
    til[:] = np.nan
    outcome, exact = area.shared(g, status, til, beet)
    reconcile_literal(independent, status, til, beet, outcome, area)
    require(outcome['scored_shared_native_area_px2'] == 0 and exact['beetle'] == (None, None), 'All-blank fixture failed')
    return {'experiment': 'E470', 'fixed_exact_CM5_footprints': len(geoms), 'global_TILseg_cells': EXACT_CELLS,
            'distinct_contexts_have_native_448um_exact_cutlines': True, 'partial_and_all_blank_common_support_fixtures_passed': True,
            'rgb_or_checkpoint_bodies_opened': False}


def main():
    os.umask(0o077)
    check_worker_pins()
    cli = argparse.ArgumentParser(description=__doc__)
    sub = cli.add_subparsers(dest='mode', required=True)
    sub.add_parser('fixture').add_argument('--scope', type=Path, required=True)
    prepare = sub.add_parser('neutralize')
    prepare.add_argument('--e468', type=Path, required=True)
    prepare.add_argument('--scope', type=Path, required=True)
    stages = {name: sub.add_parser(name) for name in ('tilseg', 'beetle', 'join')}
    for name in stages.values():
        name.add_argument('--neutral', type=Path, required=True)
        name.add_argument('--neutral-sha256', required=True)
    stages['tilseg'].add_argument('--checkpoint', type=Path, required=True)
    for label in ('e431-runtime', 'e432-stage'):
        stages['beetle'].add_argument(f'--{label}', type=Path, required=True)
    for label in ('tilseg', 'beetle'):
        stages['join'].add_argument(f'--{label}', type=Path, required=True)
        stages['join'].add_argument(f'--{label}-sha256', required=True)
    for stage in [prepare, *stages.values()]:
        stage.add_argument('--authorization', choices=[AUTH], required=True)
        stage.add_argument('--out', type=Path, required=True)
    check = sub.add_parser('verify')
    check.add_argument('--first', type=Path, required=True)
    check.add_argument('--repeat', type=Path, required=True)
    args = cli.parse_args()
    if args.mode == 'fixture':
        result = fixtures(args.scope)
    elif args.mode == 'neutralize':
        result = neutralize(args)
    elif args.mode == 'verify':
        result = verify_repeats(args.first, args.repeat)
    else:
        m, idx = reader_manifest(args)
        old.new_output(args.out)
        if args.mode == 'join':
            sha = neutral_join(args, idx, args.out)
        else:
            if args.mode == 'tilseg':
                receipt = tilseg(args, m, idx, args.out)
            else:
                receipt = beetle(args, m, args.out)
            sha = old.private_write(args.out / 'score-receipt.private.json', receipt | {
                'experiment': 'E470', 'model': args.mode, 'worker_sha256': e440.sha_file(__file__),
                'neutral_manifest_sha256': args.neutral_sha256})
        result = {'experiment': 'E470', 'mode': args.mode, 'receipt_sha256': sha, 'custody_unopened': True}
    print(e420.encoded(result).decode(), end='')


if __name__ == '__main__':
    main()
