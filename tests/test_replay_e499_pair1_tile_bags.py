import json
import stat
import struct

import numpy as np
import pyarrow as pa
import pyarrow.parquet as pq
import pytest

from scripts.ml import replay_e499_pair1_tile_bags as replay


@pytest.fixture
def detached(tmp_path, monkeypatch):
    tmp_path.chmod(0o700)
    rng = np.random.default_rng(42)
    keys = replay.attribution.ENCODERS
    widths = dict(zip(keys, (4, 6), strict=True))
    monkeypatch.setattr(replay, "DIMENSIONS", widths)
    bundles, objects, layouts, supports, members, geometry = {}, [], [], [], [], []
    oracle = {}
    for slot, n in ((1, 517), (2, 519)):
        xy = 224 * (np.column_stack((np.arange(n) // 25, np.arange(n) % 25)) + 1)
        tissue = rng.uniform(0, 1, n).astype(np.float32)
        expected, sources, centered = {}, {}, {}
        for key in keys:
            x = rng.normal(size=(n, widths[key])).astype(np.float32)
            w = rng.normal(size=widths[key])
            b = float(rng.normal())
            mean = x.mean(axis=0, dtype=np.float64).astype(np.float32)
            training = bundles.setdefault(
                f"selected_{key}_means", np.zeros((4, widths[key]), dtype=np.float32)
            )
            training[slot - 1] = mean
            bundles[f"fold_{slot}_{key}_weights"] = w
            bundles[f"fold_{slot}_{key}_intercept"] = np.asarray(b)
            expected[key] = str(b + mean @ w)
            q = x @ w
            centered[key] = q - q.mean()

            path = tmp_path / f"slot{slot}-{key}.parquet"
            order = rng.permutation(n)
            t = pa.table(
                {
                    "x": xy[order, 0],
                    "y": xy[order, 1],
                    "tissue_overlap": tissue[order],
                    "embedding": pa.FixedSizeListArray.from_arrays(
                        x[order].ravel(), widths[key]
                    ),
                }
            )
            pq.write_table(t, path, row_group_size=263)
            path.chmod(0o600)
            body = path.read_bytes()
            footer_n = struct.unpack("<I", body[-8:-4])[0] + 8
            locator = f"mock/slot{slot}/{key}"
            rev = ["ETag", '"synthetic"']
            objects.append(
                {
                    "slot": slot,
                    "encoder": key,
                    "path": str(path),
                    "bytes": len(body),
                    "sha256": replay.pairing.sha(body),
                    "revision": rev,
                    "source_path_sha256": replay.pairing.sha(locator.encode()),
                }
            )
            layouts.append(
                {
                    "slot": slot,
                    "role": key,
                    "listed_bytes": len(body),
                    "rows": n,
                    "row_groups": 2,
                    "footer_sha256": replay.pairing.sha(body[-footer_n:]),
                    "footer_and_trailer_bytes": footer_n,
                    "revision": rev,
                    "projected_physical_types": {
                        "x": "INT64",
                        "y": "INT64",
                        "tissue_overlap": "FLOAT",
                    },
                }
            )
            sources[key] = {
                "xopat_exact_raw_path": locator,
                "exact_listed_bytes": len(body),
            }
        oracle[slot] = (xy, np.argsort(centered[keys[0]] - centered[keys[1]]))
        members.append(
            {
                "role": replay.pairing.ROLES[slot - 1],
                "status": "provisional_probe_only",
                "eligible_to_view": None,
                "owner_candidate": {
                    "fold": slot,
                    "fcos_manifest_tile_count": n,
                    **expected,
                },
                "exact_E90_embedding_objects": sources,
                "fcos_original_L1_geometry": {
                    "extent_x": 6000,
                    "extent_y": 6000,
                    "grid_origin_x": 0,
                    "grid_origin_y": 0,
                },
            }
        )
        geometry.append(
            {
                "provisional_slot": slot,
                "geometry": {
                    "original_grid_extent_pitch_verified": True,
                    "original_origin_orientation_and_field_registration_verified": False,
                    "native_l1_downsample": 2,
                    "native_l1_extent_px": [6000, 6000],
                    "native_l0_extent_px": [12000, 12000],
                },
            }
        )
        supports.append(
            {
                "slot": slot,
                "verified_common_coordinates": n,
                "exact_equal_center_tissue_scores": n,
                "bounded_L1_core_224_tiles": n,
                "bounded_L1_context_448_tiles": n,
                "two_disjoint_in_bounds_contexts_geometrically_possible": True,
                "origin_orientation_registration_verified": False,
                "full_core_or_context_tissue_support_verified": False,
                "candidate_field_eligibility": None,
            }
        )
    paths = {}

    def save(name, value):
        path = tmp_path / f"{name}.json"
        replay.pairing.write_owner(path, value)
        paths[name] = path
        return replay.file_digest(path)

    heads = tmp_path / "heads.npz"
    np.savez(heads, **bundles)
    heads.chmod(0o600)
    paths["heads"] = heads
    monkeypatch.setattr(replay, "HEADS_SHA", replay.file_digest(heads))
    scope = save(
        "tranche",
        {"experiment": "E499", "records": [{"provisional_pair": 1, "files": members}]},
    )
    geo = save(
        "native_geometry",
        {"experiment": "E499", "scope_sha256": scope, "provisional_slots": geometry},
    )
    layout = save(
        "layout",
        {"scope_sha256": scope, "native_geometry_sha256": geo, "layouts": layouts},
    )
    support = save(
        "support",
        {
            "scope_sha256": scope,
            "layout_proof_sha256": layout,
            "anonymous_geometry_counts": supports,
        },
    )
    stage = save(
        "staged",
        {
            "experiment": "E499",
            "scope_sha256": scope,
            "layout_sha256": layout,
            "provisional_pair": 1,
            "objects": objects,
        },
    )
    for key, value in (
        ("TRANCHE_SHA", scope),
        ("GEOMETRY_SHA", geo),
        ("LAYOUT_SHA", layout),
        ("SUPPORT_SHA", support),
        ("PAIR1_BYTES", sum(row["bytes"] for row in objects)),
    ):
        monkeypatch.setattr(replay, key, value)
    return paths, stage, oracle


def test_detached_whole_bags_and_changed_footer(detached, tmp_path):
    paths, stage, oracle = detached
    out = tmp_path / "success"
    receipt = replay.run(paths, stage, out)
    assert receipt["complete_bags_replayed_and_means_bitwise_verified"] == 4
    assert receipt["verified_common_tile_coordinates"] == 1036
    assert receipt["maximum_absolute_held_prediction_error"] < 1e-12
    assert receipt["exact_equal_center_tissue_scores"] == 1036
    assert not receipt["score_values_written"]
    ranks = out / replay.PRIVATE_NAME
    assert stat.S_IMODE(ranks.stat().st_mode) == 0o600
    with np.load(ranks, allow_pickle=False) as arrays:
        assert len(arrays.files) == 6
        for slot, (xy, order) in oracle.items():
            np.testing.assert_array_equal(arrays[f"slot_{slot}_xy"], xy)
            np.testing.assert_array_equal(arrays[f"slot_{slot}_low_to_high"], order)

    receipt = json.loads(paths["staged"].read_bytes())
    obj = receipt["objects"][0]
    bag = tmp_path / "slot1-h_optimus_1.parquet"
    body = bytearray(bag.read_bytes())
    body[-9] ^= 1
    bag.write_bytes(body)
    obj["sha256"] = replay.pairing.sha(body)
    paths["staged"].write_bytes(replay.pairing.encode(receipt))
    rejected = tmp_path / "rejected"
    with pytest.raises(replay.BindingError, match="pair1_bag_parity"):
        replay.run(paths, replay.file_digest(paths["staged"]), rejected)
    assert not rejected.exists()
