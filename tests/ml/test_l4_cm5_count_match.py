import hashlib
import json
from pathlib import Path
from stat import S_IMODE

import numpy as np
import pyarrow as pa
import pyarrow.parquet as pq
import pytest

from scripts.ml import pool_l4_cm5_count_match as worker
from scripts.ml import render_l4_cm5_count_match_job as renderer


def test_uniform_count_matches_and_ignores_row_order():
    xy = np.array([[0, 0], [0, 112], [112, 0], [112, 112], [224, 0], [224, 112]])
    vectors = np.arange(30, dtype=np.float32).reshape(6, 5)
    selected = worker.cm5_rows(xy, xy[[0, 3, 5]])
    means, counts = worker.pooling("synthetic", xy, vectors, xy, selected)
    order = np.array([3, 2, 5, 1, 0, 4])
    m, n = worker.pooling("synthetic", xy[order], vectors[order], xy, selected)
    np.testing.assert_array_equal(m, means)
    np.testing.assert_array_equal(n, [6, 3, 3, 3, 3])
    np.testing.assert_array_equal(counts, n)
    np.testing.assert_array_equal(means[1], vectors[[0, 3, 5]].mean(axis=0))
    for i, seed in enumerate(worker.SEEDS, start=2):
        digest = hashlib.sha256(f"{seed}:synthetic".encode()).digest()[:16]
        rng = np.random.default_rng(int.from_bytes(digest, "big"))
        eligible = rng.choice(len(xy), 3, replace=False)
        assert len(set(eligible)) == 3
        np.testing.assert_array_equal(means[i], vectors[eligible].mean(axis=0))
    with pytest.raises(ValueError, match="exact subset"):
        worker.cm5_rows(xy, np.array([[448, 0]]))
    with pytest.raises(ValueError, match="differ from the original scan"):
        worker.pooling("synthetic", xy + 112, vectors, xy, selected)


def test_local_pool_handles_only_training_and_fails_closed(tmp_path, monkeypatch):
    root = tmp_path
    tissue_dir = root / "tissue"
    cm5_dir = root / "cm5"
    embed_dir = root / "embed"
    for path in (tissue_dir, cm5_dir, embed_dir):
        path.mkdir()
    slides = ["train-a", "train-b"]
    xy = np.array([[0, 0], [112, 0], [224, 0], [336, 0], [448, 0]])
    selected = [0, 2, 4]
    vectors = np.arange(40, dtype=np.float32).reshape(2, 5, 4)
    meta = [
        {
            "id": i,
            "path": f"/synthetic/{slide}.svs",
            "extent_x": 1000,
            "extent_y": 1000,
            "tile_extent_x": 224,
            "tile_extent_y": 224,
            "stride_x": 112,
            "stride_y": 112,
            "mpp_x": 3.88,
            "mpp_y": 3.88,
            "level": 4,
            "downsample": 16.0,
        }
        for i, slide in enumerate([*slides, "forbidden-val"])
    ]
    for directory, use in ((tissue_dir, range(len(xy))), (cm5_dir, selected)):
        pq.write_table(pa.Table.from_pylist(meta), directory / "slides.parquet")
        pq.write_table(
            pa.Table.from_pylist(
                [
                    {"slide_id": i, "x": int(xy[j, 0]), "y": int(xy[j, 1])}
                    for j in use
                    for i in range(len(meta))
                ]
            ),
            directory / "tiles.parquet",
        )
    order = [4, 2, 1, 3, 0]
    for i, slide in enumerate(slides):
        pq.write_table(
            pa.table(
                {
                    "x": xy[order, 0],
                    "y": xy[order, 1],
                    "embedding": pa.FixedSizeListArray.from_arrays(
                        pa.array(vectors[i, order].ravel()), 4
                    ),
                }
            ),
            embed_dir / f"{slide}.parquet",
        )

    def lock(p):
        return {"path": str(p), "sha256": worker.file_digest(p)}

    roster = root / "roster.csv"
    roster.write_text(
        "slide_id,record_num,split,fold\n"
        "train-b,record-b,train,2\nforbidden-val,record-v,val,0\ntrain-a,record-a,train,1\n"
    )
    prior = root / "old-pool.npz"
    register = root / "old-pool.json"
    cache_means = np.stack((vectors.mean(axis=1), vectors[:, selected].mean(axis=1)))
    cache_counts = np.array([[5, 5, 0], [3, 3, 0]])
    archive = worker.Archive.open(str(embed_dir))
    inventory = {
        "artifact_uri": str(embed_dir),
        "bytes": sum(r["bytes"] for r in archive.files.values()),
        "files": len(archive.files),
        "inventory_sha256": worker.digest(archive.files),
    }
    config = {
        "output_root": str(root / "output"),
        "reference_roster": lock(roster),
        "geometry_audit_sha256": "a" * 64,
        "upstream_config_sha256": "b" * 64,
        "embedding_width": 4,
        "embedding_train": inventory,
        "geometry": {
            name: {
                "uri": str(directory),
                "sha256": {
                    file: worker.file_digest(directory / file)
                    for file in ("slides.parquet", "tiles.parquet")
                },
            }
            for name, directory in (("tissue", tissue_dir), ("cm5", cm5_dir))
        },
        "expected": {"train_slides": 2, "tissue_tiles": 10, "cm5_tiles": 6},
        "random_seeds": list(worker.SEEDS),
    }
    config_path = root / "config.json"

    def seal_reference(means):
        np.savez(
            prior,
            slide_ids=[*slides, "forbidden-val"],
            splits=["train", "train", "val"],
            labels=np.array([{"forbidden": True}], dtype=object),
            records=np.array([{"forbidden": True}], dtype=object),
            indices=np.array([{"forbidden": True}], dtype=object),
            policy_ids=["tissue", "cm5"],
            features=np.concatenate(
                (means, np.full((2, 1, 4), np.nan, np.float32)), axis=1
            ),
            counts=cache_counts,
        )
        register.write_text(
            json.dumps(
                {
                    "level": 4,
                    "stride_px": 112,
                    "embedding_width": 4,
                    "config_sha256": config["upstream_config_sha256"],
                    "reference_roster": config["reference_roster"],
                    "pooled_sha256": worker.file_digest(prior),
                    "scored_scan_files_sha256": config["geometry"]["tissue"]["sha256"],
                    "embedding_inventory": {"tissue/train": inventory},
                    "coverage": {"train": {"included_slides": 2}},
                    "cm5_fallbacks": {"train": 0},
                }
            )
        )
        config["reference_pool"] = {"manifest": lock(register), "pooled": lock(prior)}
        config_path.write_text(json.dumps(config))

    seen = []
    original_table = worker.Archive.table

    def checked_table(self, slide, *args):
        seen.append(slide)
        return original_table(self, slide, *args)

    monkeypatch.setattr(worker.Archive, "table", checked_table)
    old_umask = worker.os.umask(0o077)
    try:
        seal_reference(cache_means)
        worker.run(config_path, root / "scratch", 2)
        assert sorted(seen) == slides
        out = Path(config["output_root"])
        manifest = json.loads((out / "manifest.json").read_bytes())
        assert manifest["pooled_sha256"] == worker.file_digest(out / "pooled.npz")
        assert manifest["maximum_absolute_mean_difference"] == {"tissue": 0, "cm5": 0}
        assert manifest["training_slides"] == 2
        for path in out.iterdir():
            assert S_IMODE(path.stat().st_mode) == 0o600
        with np.load(out / "pooled.npz", allow_pickle=False) as bundle:
            assert set(bundle.files) == {
                "slide_ids",
                "policy_ids",
                "features",
                "counts",
            }
            np.testing.assert_array_equal(bundle["slide_ids"], slides)
            np.testing.assert_array_equal(bundle["policy_ids"], worker.POLICIES)
            np.testing.assert_array_equal(bundle["features"][:2], cache_means)
            np.testing.assert_array_equal(bundle["counts"][1:], np.full((4, 2), 3))

        config["output_root"] = str(root / "original-fail")
        cm5_different = cache_means.copy()
        cm5_different[1, 0, 0] += 1e-4
        cm5_different[1, 0, 1] -= 2e-4
        seal_reference(cm5_different)
        with pytest.raises(ValueError, match="cached mean parity failed"):
            worker.run(config_path, root / "scratch", 2)
        assert not Path(config["output_root"]).exists()

        config["output_root"] = str(root / "corrected")
        config["cm5_comparison_mode"] = worker.COMMON_SOURCE
        config["parity_diagnosis_sha256"] = "c" * 64
        seal_reference(cm5_different)
        worker.run(config_path, root / "scratch", 2)
        corrected = Path(config["output_root"])
        receipt = json.loads((corrected / "manifest.json").read_bytes())
        differences = cm5_different[1].astype(float) - cache_means[1]
        assert receipt["cm5_reference_comparison"] == {
            "mode": worker.COMMON_SOURCE,
            "maximum_absolute_difference": float(np.abs(differences).max()),
            "rms_component_difference": pytest.approx(
                np.sqrt(np.square(differences).mean()), rel=0, abs=1e-16
            ),
            "bags_above_absolute_threshold": 1,
            "absolute_reporting_threshold": worker.MEAN_TOL,
            "compared_bags": 2,
            "compared_components": 8,
        }
        assert receipt["maximum_absolute_mean_difference"]["tissue"] == 0
        with np.load(corrected / "pooled.npz", allow_pickle=False) as bundle:
            np.testing.assert_array_equal(bundle["features"][:2], cache_means)
            np.testing.assert_array_equal(bundle["counts"][1:], np.full((4, 2), 3))

        config["output_root"] = str(root / "retry-fails-on-tissue")
        tissue_different = cm5_different.copy()
        tissue_different[0, 0, 0] += 3e-4
        seal_reference(tissue_different)
        with pytest.raises(ValueError, match=r"cached mean parity failed \(tissue"):
            worker.run(config_path, root / "scratch", 2)
        assert not Path(config["output_root"]).exists()
    finally:
        worker.os.umask(old_umask)


@pytest.mark.parametrize(
    ("suffix", "job_name", "output"),
    [
        ("", renderer.JOB_NAME, renderer.OUTPUT),
        ("-r1", renderer.RETRY_JOB_NAME, renderer.RETRY_OUTPUT),
    ],
)
def test_render_has_exact_scope_and_no_runtime_or_storage_limit(
    suffix, job_name, output
):
    path = Path(
        f"outputs/mask-error-driven-loop-20261205/l4-cm5-count-match{suffix}-inputs.json"
    )
    job = renderer.render(path)
    assert job["metadata"]["name"] == job_name
    assert job["metadata"]["namespace"] == "rationai-jobs-ns"
    assert (
        job["metadata"]["annotations"]["mammaprint.rationai.org/output-root"] == output
    )
    assert (
        job["metadata"]["annotations"]["mammaprint.rationai.org/target-context"]
        == "kubas-cluster"
    )
    assert "activeDeadlineSeconds" not in job["spec"]
    pod = job["spec"]["template"]["spec"]
    assert pod["volumes"][1]["emptyDir"] == {}
    (c,) = pod["containers"]
    assert c["resources"] == {
        "requests": {"cpu": "4", "memory": "12Gi", "ephemeral-storage": "10Gi"},
        "limits": {"cpu": "4", "memory": "12Gi"},
    }
    assert [m["mountPath"] for m in c["volumeMounts"]] == ["/results", "/scratch"]
