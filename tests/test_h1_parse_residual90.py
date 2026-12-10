import hashlib
import json
from contextlib import contextmanager

import numpy as np
import pyarrow as pa
import pyarrow.parquet as pq
import pytest

from scripts.ml import run_e553_parse_expression_stack as e553
from scripts.ml import run_h1_parse_residual90 as scorer
from scripts.ml.pool_magnification_masks import Archive


def test_joint_pool_aligns_different_orders_and_enforces_exact_membership():
    xy = np.array([[0, 0], [224, 0], [448, 0]])
    vectors = np.array([[1, 2], [3, 4], [500, 600]])
    values = np.array([[10, 20], [30, 40], [900, 1000]], dtype=np.float64)
    parse_order = [2, 0, 1]
    keep = np.array([True, True, False])
    h1, parse, clean = scorer.pool_matched(
        xy, vectors, xy[parse_order], values[parse_order], keep
    )
    np.testing.assert_array_equal(clean, xy[:2])
    np.testing.assert_array_equal(h1, [2, 3])
    np.testing.assert_allclose(parse, [20, 30, 28, 38])

    changed_xy = np.array([[0, 0], [224, 0], [672, 0]])
    with pytest.raises(ValueError, match="parent coordinates differ"):
        scorer.pool_matched(xy, vectors, changed_xy, values, keep)
    with pytest.raises(ValueError, match="no shared Residual90"):
        scorer.pool_matched(xy, vectors, xy, values, np.zeros(3, dtype=bool))


def test_h1_reader_enforces_strict_threshold_and_unique_coordinates(
    tmp_path, monkeypatch
):
    monkeypatch.setattr(scorer, "WIDTH", 2)
    path = tmp_path / "embeddings.parquet"

    def write_h1(x):
        pq.write_table(
            pa.table(
                {
                    "x": x,
                    "y": [224, 224, 224],
                    "embedding": pa.array(
                        [[1, 2], [3, 4], [5, 6]], type=pa.list_(pa.float32(), 2)
                    ),
                    "residual_overlap": [
                        np.nextafter(0.9, 0),
                        0.9,
                        np.nextafter(0.9, 1),
                    ],
                }
            ),
            path,
        )

    write_h1([0, 224, 448])
    _, _, keep = scorer.read_h1(path, 3)
    np.testing.assert_array_equal(keep, [False, False, True])
    write_h1([224, 224, 448])
    with pytest.raises(ValueError, match="duplicate tile coordinates"):
        scorer.read_h1(path, 3)


def test_split_inventory_rejects_missing_or_extra_members():
    archive = Archive("synthetic", None, {"s0": {"name": "s0.parquet", "bytes": 42}})
    assert scorer.verify_inventory(archive, {"s0"})["files"] == 1
    with pytest.raises(ValueError, match="development membership"):
        scorer.verify_inventory(archive, {"s0", "s1"})
    with pytest.raises(ValueError, match="development membership"):
        scorer.verify_inventory(archive, set())


def test_parse_receipt_binds_bytes_selection_and_float16_drift(tmp_path, monkeypatch):
    slide = "dev0"
    genes = ["MKI67", "BIRC5"]
    values = np.array([[0.1111, 0.2251], [1.2233, 4.5151]], dtype=np.float32)
    path = tmp_path / f"{slide}.parquet"
    receipt_path = tmp_path / f"{slide}.json"
    selection = {"tile_count": 2, "selection_digest": "a" * 64}
    original = scorer.pool_expression(values.astype(np.float64))
    expected_artifacts = [
        (f"{scorer.PARSE_ROOT}/complete", f"{slide}.json"),
        (f"{scorer.PARSE_ROOT}/expression", f"{slide}.parquet"),
    ]
    seen = []

    @contextmanager
    def stage(uri, directory, name, size, scratch):
        assert directory is None and size is None and scratch == tmp_path
        seen.append((uri, name))
        assert (uri, name) in expected_artifacts
        yield tmp_path / name

    def write_expression(x):
        pq.write_table(
            pa.table(
                {
                    "slide_id": [slide, slide],
                    "x": x,
                    "y": [0, 0],
                    **{
                        gene: pa.array(values[:, i].astype(np.float16))
                        for i, gene in enumerate(genes)
                    },
                }
            ),
            path,
        )

    def write_receipt(sha):
        receipt_path.write_text(
            json.dumps(
                {
                    "selection_digest": selection["selection_digest"],
                    "tiles": 2,
                    "genes": genes,
                    "sha256": sha,
                    "mean": original[0].tolist(),
                    "q90": original[1].tolist(),
                }
            )
        )

    monkeypatch.setattr(scorer, "_staged_file", stage)
    write_expression([0, 224])
    write_receipt(scorer.file_digest(path))
    _, archived, drift, _ = scorer.read_parse(slide, selection, genes, tmp_path)
    np.testing.assert_allclose(
        drift,
        np.max(np.abs(np.asarray(scorer.pool_expression(archived)) - original), axis=1),
    )
    assert seen == expected_artifacts and (drift > 0).all()

    write_receipt("b" * 64)
    with pytest.raises(ValueError, match="checksum differs"):
        scorer.read_parse(slide, selection, genes, tmp_path)
    write_expression([0, 0])
    write_receipt(scorer.file_digest(path))
    with pytest.raises(ValueError, match="duplicate tile coordinates"):
        scorer.read_parse(slide, selection, genes, tmp_path)


def test_collect_checks_development_custody_and_never_opens_test_bags(
    tmp_path, monkeypatch
):
    train = {f"train{i}" for i in range(5)}
    roster = tmp_path / "roster.csv"
    roster.write_text(
        "slide_id,split,record_num,fold\n"
        + "".join(f"train{i},train,2024/{i},{i + 1}\n" for i in range(5))
        + "val0,val,2024/0-1,0\n"
    )
    mapping = tmp_path / "mapping.csv"
    mapping.write_text(
        "path,split,record_num,mammaprint_index\n"
        + "".join(f"/private/train{i}.tiff,train,2024/{i},0.1\n" for i in range(5))
        + "/private/val0.tiff,val,2024/0-1,-0.1\n"
        + "/private/test0.tiff,test,2024/99,opaque\n"
    )
    config = {"include_validation": True}
    for key, path, attr in (
        ("reference_roster", roster, "ROSTER_SHA256"),
        ("data_mapping", mapping, "MAPPING_SHA256"),
    ):
        config[key] = {"path": str(path), "sha256": scorer.file_digest(path)}
        monkeypatch.setattr(scorer, attr, config[key]["sha256"])
    monkeypatch.setattr(scorer, "gene_subset", lambda: ["MKI67"])
    monkeypatch.setattr(scorer, "WIDTH", 1)
    monkeypatch.setattr(scorer, "SPLIT_COUNTS", {"train": 5, "val": 1})
    monkeypatch.setattr(scorer, "PARENT_TILES", {"train": 10, "val": 2})
    monkeypatch.setattr(scorer, "RESIDUAL_TILES", {"train": 5, "val": 1})

    h1_path = tmp_path / "h1.parquet"
    pq.write_table(
        pa.table(
            {
                "x": [224, 0],
                "y": [0, 0],
                "embedding": pa.array([[3.0], [9.0]], type=pa.list_(pa.float32(), 1)),
                "residual_overlap": [0.98, 0.90],
            }
        ),
        h1_path,
    )
    files, inventories, selection, original = {}, {}, [], {}
    for split, names in (("train", train), ("val", {"val0"}), ("test", {"test0"})):
        manifest_key = "a" * 64
        selection.extend(
            {
                "slide_id": slide,
                "split": split,
                "selection_digest": manifest_key,
                "tile_count": 2,
            }
            for slide in sorted(names)
        )
        if split == "test":
            continue
        uri = scorer.H1_ARCHIVES[split]
        archives = {}
        for slide in names:
            parquet_name, receipt_name = f"{slide}.parquet", f"{slide}.json"
            original[slide] = {
                "split": split,
                "selection_digest": manifest_key,
                "size": h1_path.stat().st_size,
                "tiles": 2,
                "sha256": scorer.file_digest(h1_path),
            }
            files[(uri, parquet_name)] = h1_path
            archives[slide] = {"name": parquet_name, "bytes": h1_path.stat().st_size}
            parse_path, receipt_path = tmp_path / parquet_name, tmp_path / receipt_name
            pq.write_table(
                pa.table(
                    {
                        "slide_id": [slide, slide],
                        "x": [0, 224],
                        "y": [0, 0],
                        "MKI67": pa.array(np.array([9.0, 3.0], dtype=np.float16)),
                    }
                ),
                parse_path,
            )
            receipt_path.write_text(
                json.dumps(
                    {
                        "selection_digest": manifest_key,
                        "tiles": 2,
                        "sha256": scorer.file_digest(parse_path),
                        "genes": ["MKI67"],
                        "mean": [6.0],
                        "q90": [8.4],
                    }
                )
            )
            files[(f"{scorer.PARSE_ROOT}/expression", parquet_name)] = parse_path
            files[(f"{scorer.PARSE_ROOT}/complete", receipt_name)] = receipt_path
        inventories[uri] = Archive(uri, None, archives)
    monkeypatch.setattr(
        scorer,
        "INVENTORY_PINS",
        {a.uri: scorer.digest(a.files) for a in inventories.values()},
    )
    monkeypatch.setattr(Archive, "open", lambda uri: inventories[uri])

    manifest = {"slides": selection}
    selection_digest = hashlib.sha256(
        json.dumps(manifest, sort_keys=True).encode()
    ).hexdigest()
    manifest_path = tmp_path / "manifest.json"
    manifest_path.write_text(json.dumps(manifest | {"digest": selection_digest}))
    inventory_path = tmp_path / "l1_inventory.json"
    inventory_path.write_text(
        json.dumps({"complete": original, "missing_or_invalid": [], "unexpected": []})
    )
    files[(f"{scorer.PARSE_ROOT}/selection", manifest_path.name)] = manifest_path
    files[(scorer.H1_ORIGINAL_METADATA, inventory_path.name)] = inventory_path
    monkeypatch.setattr(scorer, "SELECTION_DIGEST", selection_digest)
    monkeypatch.setattr(
        scorer, "PARSE_SELECTION_SHA256", scorer.file_digest(manifest_path)
    )
    monkeypatch.setattr(
        scorer, "H1_ORIGINAL_INVENTORY_SHA256", scorer.file_digest(inventory_path)
    )
    seen = []

    @contextmanager
    def stage(uri, directory, name, size, scratch):
        seen.append((uri, name))
        yield files[uri, name]

    monkeypatch.setattr(scorer, "_staged_file", stage)
    h1, parse, _, _, _, rows, custody = scorer.collect(config, tmp_path)
    assert set(seen) == set(files)
    assert set(rows) == {"train", "val"}
    np.testing.assert_array_equal(h1, np.full((6, 1), 3))
    np.testing.assert_array_equal(parse, np.full((6, 2), 3))
    assert custody["train"]["shared_clean_tiles_per_modality"] == 5
    assert custody["train"]["shared_clean_tiles_min_per_slide"] == 1
    assert custody["val"]["h1_files_verified_against_original_inventory"] == 1


def test_nested_aggregate_matches_e553_heads_and_excludes_reused_validation_family():
    rng = np.random.default_rng(42)
    folds = np.r_[np.repeat(np.arange(1, 6), 8), np.zeros(7, dtype=int)]
    target = np.tile([-0.5, 0.3], 24)[: len(folds)]
    h1 = rng.normal(size=(len(folds), 4)) + target[:, None]
    parse = rng.normal(size=(len(folds), 4)) + target[:, None]
    families = np.array([f"2024/{i}" for i in range(len(folds))])
    families[5] = families[0]
    families[-1] = families[0]
    rows = {"train": np.flatnonzero(folds), "val": np.flatnonzero(folds == 0)}

    gram = h1 @ h1.T
    _, fit, held = scorer.cross_validation(rows["train"], folds, families, target)[0]
    scores = scorer.nested_scores(gram, parse, target, folds, families, fit, held)
    original = e553.nested_scores(
        {
            "y": target,
            "gram": gram,
            "folds": folds,
            "families": families,
            "density": np.full(len(target), np.nan),
            "parse": {"mean": parse[:, :2], "all": parse},
        },
        fit,
        held,
    )
    for arm, original_arm in [
        (scorer.H1, e553.BASE),
        (scorer.PARSE, e553.PARSE_ALONE),
        (scorer.COMBINED, e553.PARSE_STACK),
    ]:
        np.testing.assert_allclose(scores[arm], original[original_arm])

    cohorts, outer_folds = scorer.evaluate(
        h1, parse, target, folds, families, rows, draws_count=48
    )
    assert outer_folds == [1, 2, 3, 4, 5]
    train = cohorts[scorer.TRAIN]
    assert set(train["arm_metrics"]) == set(scorer.ARMS)
    assert train["slides"] == 40 and train["families"] == 39
    comparison = train["contrasts"][f"{scorer.COMBINED}_vs_{scorer.H1}"]
    assert comparison["promotes_combination"] == (
        comparison["advancement"]["passes"]
        and comparison["strong_high_risk_misses_candidate"]
        <= comparison["strong_high_risk_misses_baseline"]
    )
    val = cohorts["reused_validation_family_disjoint"]
    assert val["slides"] == 6 and val["archived_validation_slides"] == 7
    assert val["overlapping_family_slides_excluded"] == 1 and val["fit_slides"] == 40
    assert all("advancement" not in row for row in val["contrasts"].values())
    serialized = json.dumps(cohorts, allow_nan=False)
    assert all(family not in serialized for family in families)
