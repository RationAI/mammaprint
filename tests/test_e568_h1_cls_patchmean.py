"""Synthetic offline tests for the E568 H-optimus-1 CLS+patch-mean embedding and ridge Jobs."""

import base64
import gzip
import hashlib
import io
import json
import re
import shutil
import sys
import tarfile
from pathlib import Path
from types import ModuleType, SimpleNamespace
from typing import ClassVar

import numpy as np
import pyarrow as pa
import pyarrow.parquet as pq
import pytest
import torch
from timm.models.vision_transformer import VisionTransformer

from preprocessing.embedding_selection import TILE_SCHEMA, selection_digest
from preprocessing.resolution_embeddings import _normalize
from preprocessing.slide_statistics import file_digest, write_json
from preprocessing.tile_encoders import ENCODERS
from scripts.ml import run_e563_h1_residual90_ridge as e563
from scripts.ml import run_e568_h1_cls_patchmean_embed as embed
from scripts.ml import run_e568_h1_cls_patchmean_ridge as ridge
from scripts.ml import run_e584_h1_laplacian_scores as s1
from scripts.ml import run_e586_h1_fold_ensemble as e586
from scripts.ml.fit_magnification_mask_screen import stratified_record_draws
from scripts.ml.render_e568_h1_cls_patchmean_embed_jobs import (
    PREFIX,
    SHARDS,
)
from scripts.ml.render_e568_h1_cls_patchmean_embed_jobs import (
    render as render_embed,
)
from scripts.ml.render_e568_h1_cls_patchmean_ridge_job import JOB as RIDGE_JOB
from scripts.ml.render_e568_h1_cls_patchmean_ridge_job import (
    render as render_ridge,
)
from scripts.ml.render_magnification_mask_screen_jobs import (
    CONFIG_NAME,
    PAYLOAD_ENV,
    ROOT,
)


SLIDE_PREFIX = "qslideid"  # absent from pytest's tmp paths, so a hit means a leaked ID
EVIDENCE = ROOT / "outputs/experiment-overview/evidence"


def tiny_vit(registers=4, dim=8, seed=0):
    torch.manual_seed(seed)
    return VisionTransformer(
        img_size=224,
        patch_size=14,
        embed_dim=dim,
        depth=1,
        num_heads=2,
        reg_tokens=registers,
        no_embed_class=True,
        class_token=True,
        global_pool="token",
        num_classes=0,
        init_values=1e-5,
    ).eval()


# ------------------------------------------------------------------ readout


def test_full_size_architecture_is_one_cls_four_registers_and_256_patches():
    import timm

    with torch.device("meta"):
        module = timm.create_model(
            embed.ARCHITECTURE,
            pretrained=False,
            num_classes=0,
            init_values=1e-5,
            dynamic_img_size=False,
            img_size=224,  # timm's default is 518 (37 x 37); H1 is fixed at 224
        )
    layout = embed.check_layout(module)
    assert layout["num_prefix_tokens"] == 5 and layout["grid_size"] == [16, 16]
    tokens = module.forward_features(torch.empty(2, 3, 224, 224, device="meta"))
    assert tokens.shape == (2, 261, 1536)
    assert module.pretrained_cfg["architecture"] == embed.ARCHITECTURE


def test_cls_half_is_the_pooled_output_and_patch_half_skips_the_registers():
    module = tiny_vit()
    model = embed.ClsPatchMean(module, 8)
    images = torch.randn(3, 3, 224, 224)
    with torch.inference_mode():
        out = model(images)
        tokens = module.forward_features(images)
        pooled = module(images)
    assert out.shape == (3, 16)
    assert torch.equal(out[:, :8], pooled)
    assert torch.allclose(out[:, 8:], tokens[:, 5:].mean(1))
    assert not torch.allclose(out[:, 8:], tokens[:, 1:].mean(1))  # registers excluded


def test_layout_check_rejects_a_model_without_registers_or_with_avg_pooling():
    with pytest.raises(ValueError, match="token layout"):
        embed.ClsPatchMean(tiny_vit(registers=0), 8)
    module = tiny_vit()
    module.global_pool = "avg"
    with pytest.raises(ValueError, match="token layout"):
        embed.check_layout(module, 8)


# ------------------------------------------------------------------ embedding worker

TRAIN, VAL, TEST = 8, 2, 1
GRID = (5, 4)
HALF = 8


class FakeClient:
    def __init__(self, root):
        self.root, self.runs = root, {}

    def create_run(self, experiment_id, tags, run_name):
        run_id = f"{len(self.runs) + 1:032x}"
        info = SimpleNamespace(
            run_id=run_id,
            experiment_id=experiment_id,
            artifact_uri=f"mlflow-artifacts:/3/{run_id}/artifacts",
            status="RUNNING",
        )
        self.runs[run_id] = info
        return SimpleNamespace(info=info)

    def get_run(self, run_id):
        return SimpleNamespace(info=self.runs[run_id])

    def log_artifact(self, run_id, path, artifact_path):
        target = self.root / run_id / artifact_path
        target.mkdir(parents=True, exist_ok=True)
        shutil.copy(path, target / Path(path).name)

    def list_artifacts(self, run_id, path):
        return [
            SimpleNamespace(
                path=f"{path}/{p.name}", is_dir=False, file_size=p.stat().st_size
            )
            for p in sorted((self.root / run_id / path).iterdir())
        ]

    def set_terminated(self, run_id, status):
        self.runs[run_id].status = status


def slide_image(index):
    rng = np.random.default_rng(100 + index)
    return rng.integers(40, 240, (GRID[1] * 224, GRID[0] * 224, 3), dtype=np.uint8)


def direct_tokens(module, image, xy):
    spec = ENCODERS["h_optimus_1"]
    tiles = np.stack([image[y : y + 224, x : x + 224] for x, y in xy])
    mean = torch.tensor(spec.mean) * 255
    scale = (torch.tensor(spec.std) * 255).reciprocal()
    with torch.inference_mode():
        return module.forward_features(_normalize(torch.from_numpy(tiles), mean, scale))


@pytest.fixture
def study(tmp_path, monkeypatch):
    """Roster, frozen selection archive, fake WSIs and E562-like stored CLS bags."""
    monkeypatch.setattr(embed, "HALF", HALF)
    monkeypatch.setattr(embed, "WIDTH", 2 * HALF)
    monkeypatch.setattr(
        embed,
        "EMBEDDING_SCHEMA",
        pa.schema(
            [
                ("x", pa.int64()),
                ("y", pa.int64()),
                ("embedding", pa.list_(pa.float32(), 2 * HALF)),
            ]
        ),
    )
    module = tiny_vit(dim=HALF)
    wsi, selection, baseline = (
        tmp_path / name for name in ("wsi", "selection", "e562")
    )
    for directory in (wsi, selection, baseline / "train", baseline / "val"):
        directory.mkdir(parents=True)
    entries, tables, images, slides = [], {}, {}, []
    roster_rows = ["slide_id,split,record_num,fold"]
    for i in range(TRAIN + VAL + TEST):
        slide = f"{SLIDE_PREFIX}{i:02d}"
        split = "train" if i < TRAIN else "val" if i < TRAIN + VAL else "test"
        ys, xs = np.meshgrid(
            np.arange(GRID[1]) * 224, np.arange(GRID[0]) * 224, indexing="ij"
        )
        n = xs.size
        residual = np.full(n, 0.95)
        residual[0], residual[1] = 0.5, 0.90  # equality is rejected
        table = pa.table(
            {
                "x": xs.ravel(),
                "y": ys.ravel(),
                "sample_rank": np.arange(n),
                "tissue_overlap": np.ones(n),
                "blur_overlap": np.ones(n),
                "folding_overlap": np.ones(n),
                "residual_overlap": residual,
                "cancer_overlap": np.ones(n),
                "epithelium_overlap": np.ones(n),
            },
            schema=TILE_SCHEMA,
        )
        tables[slide] = table
        path = wsi / f"{slide}.tiff"
        path.write_bytes(b"synthetic")
        images[str(path)] = slide_image(i)
        entries.append(
            {
                "slide_id": slide,
                "split": split,
                "path": str(path),
                "level": 1,
                "tile_extent_x": 224,
                "tile_extent_y": 224,
                "tile_count": n,
                "selection_digest": selection_digest(table),
                "shard": 0,
            }
        )
        if split == "test":
            continue
        slides.append(slide)
        roster_rows.append(
            f"{slide},{split},external{i},{i // 2 + 1 if split == 'train' else 0}"
        )
        xy = np.column_stack((xs.ravel(), ys.ravel()))[2:]
        cls = direct_tokens(module, images[str(path)], xy)[:, 0].numpy()
        order = np.random.default_rng(i).permutation(
            len(xy)
        )  # stored order is irrelevant
        pq.write_table(
            pa.table(
                {
                    "x": xy[order, 0],
                    "y": xy[order, 1],
                    "embedding": pa.FixedSizeListArray.from_arrays(
                        pa.array(cls[order].ravel()), HALF
                    ),
                }
            ),
            baseline / split / f"{slide}.parquet",
        )
    manifest = {
        "schema_version": 1,
        "level": 1,
        "cap": 3000,
        "seed": 42,
        "shards": 1,
        "slides": entries,
    }
    manifest["digest"] = hashlib.sha256(
        json.dumps(manifest, sort_keys=True, allow_nan=False).encode()
    ).hexdigest()
    (selection / "manifest.json").write_text(json.dumps(manifest))
    with tarfile.open(selection / "frozen.tar.gz", "w:gz") as archive:
        for slide, table in tables.items():
            buffer = io.BytesIO()
            pq.write_table(table, buffer)
            info = tarfile.TarInfo(f"selection/tiles/{slide}.parquet")
            info.size = buffer.tell()
            buffer.seek(0)
            archive.addfile(info, buffer)
    roster = tmp_path / "roster.csv"
    roster.write_text("\n".join(roster_rows) + "\n")
    roster_pin = {"path": str(roster), "sha256": file_digest(roster)}
    monkeypatch.setattr(s1, "ROSTER_SHA256", roster_pin["sha256"])
    monkeypatch.setattr(s1, "SELECTION_DIGEST", manifest["digest"])
    monkeypatch.setattr(s1, "MANIFEST_SHA256", file_digest(selection / "manifest.json"))
    monkeypatch.setattr(s1, "SELECTION_URI", str(selection))
    monkeypatch.setattr(s1, "SOURCE_ROOTS", (str(wsi),))
    log = []

    class FakeOpenSlide:
        fail: ClassVar[set] = set()

        def __init__(self, path):
            log.append(path)
            if path in FakeOpenSlide.fail:
                raise OSError("synthetic read failure")
            self.image = images[path]

        def read_tile(self, x, y, width, height, level):
            assert level == 1
            return self.image[y : y + height, x : x + width]

        def close(self):
            pass

    fake = ModuleType("ratiopath.openslide")
    fake.OpenSlide = FakeOpenSlide
    monkeypatch.setitem(sys.modules, "ratiopath.openslide", fake)
    config = {
        "reference_roster": roster_pin,
        "selection": {
            "uri": str(selection),
            "manifest_sha256": file_digest(selection / "manifest.json"),
            "digest": manifest["digest"],
        },
        "encoder": {
            "model_id": embed.MODEL_ID,
            "revision": embed.REVISION,
            "readout": embed.READOUT,
        },
        "baseline_archive": {"uris": {s: str(baseline / s) for s in ("train", "val")}},
    }
    return SimpleNamespace(
        root=tmp_path,
        config=config,
        slides=slides,
        module=module,
        images=images,
        log=log,
        opener=FakeOpenSlide,
        baseline=baseline,
        test_path=entries[-1]["path"],
        path=lambda slide: str(wsi / f"{slide}.tiff"),
    )


def run_shard(study, client, shard, shards=2):
    return embed.run(
        study.config,
        shard,
        shards,
        study.root / "state" / f"shard-{shard}",
        study.root / "scratch",
        batch_size=7,
        workers=0,
        device="cpu",
        client=client,
        model_factory=lambda device: embed.ClsPatchMean(study.module, HALF),
    )


def test_embeds_only_development_residual90_tiles_with_the_cls_parity_gate(study):
    client = FakeClient(study.root / "mlflow")
    aggregates = [run_shard(study, client, shard) for shard in range(2)]
    assert study.test_path not in study.log
    published = {}
    for aggregate in aggregates:
        run = aggregate["run_id"]
        assert client.runs[run].status == "FINISHED"
        for path in (study.root / "mlflow" / run / "embeddings").iterdir():
            assert path.stem not in published
            published[path.stem] = pq.read_table(path)
        manifest = json.loads(
            (
                study.root / "mlflow" / run / "metadata" / "shard_manifest.json"
            ).read_text()
        )
        gated = [row for row in manifest["slides"] if "cls_parity" in row]
        assert [row["slide_id"] for row in gated] == [
            row["slide_id"] for row in manifest["slides"][:2]
        ]
        assert all(row["cls_parity"]["max_relative_l2"] <= 1e-5 for row in gated)
        assert manifest["tags"]["readout"] == embed.READOUT
        assert aggregate["cls_parity"]["tiles"] == 2 * (GRID[0] * GRID[1] - 2)
        assert SLIDE_PREFIX not in json.dumps(aggregate)
        assert aggregate["test_inputs"] == []
    assert sorted(published) == study.slides
    slide = study.slides[3]
    table = published[slide]
    assert table.schema == embed.EMBEDDING_SCHEMA
    xy = np.column_stack((table["x"].to_numpy(), table["y"].to_numpy()))
    assert len(xy) == GRID[0] * GRID[1] - 2
    tokens = direct_tokens(study.module, study.images[study.path(slide)], xy).numpy()
    vectors = np.stack(table["embedding"].to_numpy(zero_copy_only=False))
    np.testing.assert_allclose(vectors[:, :HALF], tokens[:, 0], rtol=1e-5, atol=1e-6)
    np.testing.assert_allclose(
        vectors[:, HALF:], tokens[:, 5:].mean(1), rtol=1e-5, atol=1e-6
    )


def test_parity_failure_stops_before_any_non_gate_slide_is_read(study):
    shard_slides = study.slides[0::2]
    stored = study.baseline / "train" / f"{shard_slides[0]}.parquet"
    table = pq.read_table(stored)
    vectors = np.stack(table["embedding"].to_numpy(zero_copy_only=False)) * 1.01
    pq.write_table(
        table.set_column(
            2,
            "embedding",
            pa.FixedSizeListArray.from_arrays(pa.array(vectors.ravel()), HALF),
        ),
        stored,
    )
    client = FakeClient(study.root / "mlflow")
    with pytest.raises(ValueError, match="CLS half differs"):
        run_shard(study, client, 0)
    (run_id,) = client.runs
    assert client.runs[run_id].status == "FAILED"
    assert set(study.log) <= {study.path(s) for s in shard_slides[:2]}


def test_interrupted_shard_resumes_in_the_same_run(study):
    client = FakeClient(study.root / "mlflow")
    shard_slides = study.slides[0::2]
    study.opener.fail = {study.path(shard_slides[3])}
    with pytest.raises(ValueError, match="could not be read"):
        run_shard(study, client, 0)
    (run_id,) = client.runs
    done = (
        (study.root / "state" / "shard-0" / "progress.jsonl").read_text().splitlines()
    )
    assert len(done) == 3
    study.opener.fail = set()
    study.log.clear()
    aggregate = run_shard(study, client, 0)
    assert aggregate["run_id"] == run_id
    assert set(study.log) == {study.path(s) for s in shard_slides[3:]}
    with pytest.raises(ValueError, match="already finished"):
        run_shard(study, client, 0)


def test_embedding_worker_refuses_another_revision_or_readout(study):
    study.config["encoder"]["revision"] = "0" * 40
    with pytest.raises(ValueError, match="pinned H-optimus-1"):
        run_shard(study, FakeClient(study.root / "mlflow"), 0)


# ------------------------------------------------------------------ ridge worker

R_HALF, DRAWS, PRIVATE, TILES = 6, 40, "synthetic-private", 7


def synthetic(n_families=40, per_family=3, n_val_families=10, seed=0):
    rng = np.random.default_rng(seed)
    names = [f"2024/{i:03d}" for i in range(n_families)]
    families = np.repeat(names, per_family)
    n = len(families)
    val_rows = np.arange(n - n_val_families * per_family, n)
    splits = np.array(["train"] * n)
    splits[val_rows] = "val"
    families[val_rows[0]] = names[0]
    fold_by_family = {f: 1 + i % 5 for i, f in enumerate(names)}
    folds = np.where(splits == "train", [fold_by_family[f] for f in families], 0)
    latent = rng.normal(size=n)
    target = np.where(latent > 0, 1, -1) * (0.05 + np.abs(latent)) * 0.3
    x = rng.normal(size=(n, R_HALF))
    x[:, 0] += 3 * latent
    patch = rng.normal(size=(n, R_HALF))
    patch[:, 1] += 2 * latent
    ids = np.array([f"{PRIVATE}-{i:03d}" for i in range(n)])
    return (
        ids,
        splits,
        families,
        folds,
        target,
        x.astype(np.float32),
        patch.astype(np.float32),
    )


def write_e563(directory, ids, splits, families, folds, target, x):
    train, val = np.flatnonzero(splits == "train"), np.flatnonzero(splits == "val")
    scores = e563.score_cohorts(x, target, families, folds, train, val)
    directory.mkdir()
    np.savez_compressed(
        directory / e586.POOLED,
        slide_ids=ids,
        counts=np.full(len(ids), TILES, dtype=np.int64),
        features=x,
    )
    np.savez_compressed(
        directory / e586.PREDICTIONS,
        train_ids=ids[train],
        val_ids=ids[val],
        **{f"{e586.ARM}__{cohort}": s for cohort, s in scores.items()},
    )
    witnesses, cohorts = {}, {}
    for cohort, rows in zip(e563.COHORTS, (train, val), strict=True):
        metrics = e563.arm_metrics(target[rows], scores[cohort])
        draws = stratified_record_draws(
            target[rows] >= 0, families[rows], DRAWS, e563.SEED
        )
        witnesses[cohort] = {
            "auroc": metrics["auroc"],
            "index_mae": metrics["index_mae"],
            "bootstrap_draw_sha256": e563.draw_digest(draws),
        }
        cohorts[cohort] = {
            "arm_metrics": {e586.ARM: metrics},
            "bootstrap_draw_sha256": witnesses[cohort]["bootstrap_draw_sha256"],
        }
    head = "e" * 64
    write_json(
        directory / e586.AGGREGATE,
        {"experiment": "E563", "head_sha256": head, "cohorts": cohorts},
    )
    write_json(
        directory / e586.MANIFEST,
        {
            "experiment": "E563",
            "head_sha256": head,
            "roster_sha256": e563.ROSTER_SHA256,
            "mapping_sha256": e586.MAPPING_SHA256,
            "artifacts": {
                name: file_digest(directory / name) for name in e586.ARTIFACTS
            },
        },
    )
    return {
        "reference_roster": {"path": "roster", "sha256": e563.ROSTER_SHA256},
        "data_mapping": {"path": "mapping", "sha256": e586.MAPPING_SHA256},
        "e563": {
            "directory": str(directory),
            "manifest_sha256": file_digest(directory / e586.MANIFEST),
            "head_sha256": head,
        },
        "witnesses": witnesses,
    }


def write_shards(root, ids, splits, x, patch, shards=2, cls_noise=0.0):
    """Per-slide bags whose CLS-half mean is the E563 slide mean, published per shard."""
    rng = np.random.default_rng(7)
    xy_by_slide, uris = {}, {}
    rows = {shard: [] for shard in range(shards)}
    for position, slide in enumerate(ids):
        shard = position % shards
        base = root / f"run{shard}"
        (base / "embeddings").mkdir(parents=True, exist_ok=True)
        noise = rng.normal(size=(TILES, 2 * R_HALF))
        noise -= noise.mean(axis=0)
        center = np.concatenate([x[position] * (1 + cls_noise), patch[position]])
        vectors = (center + noise).astype(np.float32)
        xy = np.column_stack(
            (np.arange(TILES) * 224 + 224 * position, np.full(TILES, 448))
        )
        path = base / "embeddings" / f"{slide}.parquet"
        pq.write_table(
            pa.table(
                {
                    "x": xy[:, 0],
                    "y": xy[:, 1],
                    "embedding": pa.FixedSizeListArray.from_arrays(
                        pa.array(vectors.ravel()), 2 * R_HALF
                    ),
                }
            ),
            path,
        )
        xy_by_slide[str(slide)] = xy
        row = {
            "slide_id": str(slide),
            "split": str(splits[position]),
            "tiles": TILES,
            "sha256": file_digest(path),
            "bytes": path.stat().st_size,
        }
        if len(rows[shard]) < 2:
            row["cls_parity"] = {"tiles": TILES, "max_relative_l2": 1e-7}
        rows[shard].append(row)
    for shard in range(shards):
        base = root / f"run{shard}"
        tags = {
            "workflow": ridge.WORKFLOW,
            "encoder_revision": ridge.REVISION,
            "readout": ridge.READOUT,
            "feature_dim": str(2 * R_HALF),
            "selection_digest": ridge.SELECTION_DIGEST,
            "roster_sha256": ridge.ROSTER_SHA256,
            "shard": str(shard),
            "shards": str(shards),
        }
        write_json(
            base / "metadata" / "shard_manifest.json",
            {"tags": tags, "slides": rows[shard]},
        )
        uris[str(shard)] = str(base)
    witness = ridge.coordinate_digests([str(s) for s in ids], splits, xy_by_slide)
    return uris, witness


@pytest.fixture
def saved(tmp_path, monkeypatch):
    ids, splits, families, folds, target, x, patch = synthetic()
    roster = {
        s: {"split": sp, "record_num": f, "fold": int(k)}
        for s, sp, f, k in zip(ids, splits, families, folds, strict=True)
    }
    members = {
        s: SimpleNamespace(split=sp, record_num=f, target=float(t))
        for s, sp, f, t in zip(ids, splits, families, target, strict=True)
    }
    counts = {
        "train": int((splits == "train").sum()),
        "val": int((splits == "val").sum()),
    }
    monkeypatch.setattr(e586, "SPLIT_COUNTS", counts)
    monkeypatch.setattr(ridge, "SPLIT_COUNTS", counts)
    monkeypatch.setattr(e586, "WIDTHS", {"h_optimus_1": R_HALF})
    monkeypatch.setattr(ridge, "DRAWS", DRAWS)
    monkeypatch.setattr(ridge, "HALF", R_HALF)
    monkeypatch.setattr(ridge, "WIDTH", 2 * R_HALF)
    monkeypatch.setattr(
        ridge,
        "VIEWS",
        {
            ridge.CLS_NEW: slice(0, R_HALF),
            ridge.CLS_PATCHMEAN: slice(0, 2 * R_HALF),
            ridge.PATCHMEAN: slice(R_HALF, 2 * R_HALF),
        },
    )
    monkeypatch.setattr(ridge, "SHARD_URI", re.compile(r"/.+"))
    monkeypatch.setattr(e586, "load_reference_roster", lambda config: roster)
    monkeypatch.setattr(e586, "load_membership", lambda path, labels: members)
    monkeypatch.setattr(e586, "check_file", lambda spec: spec["path"])
    monkeypatch.setattr(e586, "canonical_family", lambda record: record)
    config = write_e563(tmp_path / "e563", ids, splits, families, folds, target, x)
    shards, witness = write_shards(tmp_path / "mlflow", ids, splits, x, patch)
    config["embeddings"] = {
        "card": "card.yaml",
        "card_sha256": "c" * 64,
        "shards": shards,
    }
    config["coordinates"] = witness
    (tmp_path / "scratch").mkdir()
    return SimpleNamespace(
        config=config,
        root=tmp_path,
        data=(ids, splits, families, folds, target, x, patch),
    )


def run_ridge(saved, name="out"):
    return ridge.run(saved.config, saved.root / name, saved.root / "scratch")


def test_ridge_replays_e563_checks_parity_and_scores_every_arm(saved):
    aggregate = run_ridge(saved)
    assert SLIDE_PREFIX not in json.dumps(aggregate) and PRIVATE not in json.dumps(
        aggregate
    )
    assert aggregate["test_inputs"] == []
    for cohort in ridge.COHORTS:
        assert aggregate["e563_replay"][cohort]["score_max_abs_difference"] <= 1e-10
        assert (
            aggregate["cls_parity"]["ridge_scores"][cohort]["score_max_abs_difference"]
            <= 1e-5
        )
    assert aggregate["cls_parity"]["slide_means"]["max_relative_l2"] <= 1e-6
    primary = aggregate["cohorts"]["grouped_oof_1428"]
    assert set(primary["arm_metrics"]) == {
        "e563",
        "cls_new_run",
        "cls_patchmean",
        "patchmean",
        "e563_nested_alpha",
        "cls_patchmean_nested_alpha",
    }
    assert set(primary["contrasts"]) == {
        "cls_patchmean_minus_e563",
        "cls_patchmean_nested_alpha_minus_e563_nested_alpha",
        "patchmean_minus_e563",
        "cls_new_run_minus_e563",
    }
    assert set(primary["decision"]) >= {"go", "auroc_gain_with_ci_above_zero"}
    for ledger in primary["nested_alpha_per_outer_fold"].values():
        assert [row["fold"] for row in ledger] == [1, 2, 3, 4, 5]
        assert all(row["chosen_alpha"] in (1.0, 10.0, 100.0) for row in ledger)
    validation = aggregate["cohorts"]["validation_304"]
    assert "cls_patchmean_nested_alpha" not in validation["arm_metrics"]
    files = sorted(p.name for p in (saved.root / "out").iterdir())
    assert files == [
        "aggregate.json",
        "manifest.json",
        "pooled-cls_patchmean.private.npz",
        "predictions.private.npz",
    ]


def test_nested_alpha_at_fixed_alpha_one_equals_the_grouped_oof(saved, monkeypatch):
    _, splits, families, folds, target, x, _ = saved.data
    train, val = np.flatnonzero(splits == "train"), np.flatnonzero(splits == "val")
    monkeypatch.setattr(ridge, "NESTED_ALPHAS", np.array([1.0]))
    scores, ledger = ridge.nested_alpha_oof(x, target, families, folds, train)
    reference = e563.score_cohorts(x, target, families, folds, train, val)[
        "grouped_oof_1428"
    ]
    assert np.max(np.abs(scores - reference)) <= 1e-10
    assert all(row["chosen_alpha"] == 1.0 for row in ledger)


def test_ridge_stops_when_the_new_cls_half_drifts_from_e563(saved):
    ids, splits, _, _, _, x, patch = saved.data
    shards, _ = write_shards(
        saved.root / "drift", ids, splits, x, patch, cls_noise=0.01
    )
    saved.config["embeddings"]["shards"] = shards
    with pytest.raises(ValueError, match="differ from E563"):
        run_ridge(saved)
    assert not (saved.root / "out").exists()


def test_ridge_refuses_changed_coordinates_or_bags(saved):
    witness = json.loads(json.dumps(saved.config["coordinates"]))
    saved.config["coordinates"]["val"]["sha256"] = "0" * 64
    with pytest.raises(ValueError, match="residual90 witness"):
        run_ridge(saved)
    saved.config["coordinates"] = witness
    bag = next(
        (Path(saved.config["embeddings"]["shards"]["0"]) / "embeddings").iterdir()
    )
    with bag.open("ab") as stream:
        stream.write(b"x")
    with pytest.raises(
        ValueError, match=r"listing differs|differs from its shard manifest"
    ):
        run_ridge(saved)


def test_ridge_refuses_placeholder_shards():
    with pytest.raises(ValueError, match="unpublished"):
        ridge.refuse_unpublished({"0": "mlflow-artifacts:/3/<run_id>/artifacts"})
    ridge.refuse_unpublished({"0": "mlflow-artifacts:/3/" + "a" * 32 + "/artifacts"})


def test_ridge_repeats_the_embedding_identity_exactly():
    for name in ("WORKFLOW", "REVISION", "READOUT", "PARITY_REL_TOL", "HALF", "WIDTH"):
        assert getattr(ridge, name) == getattr(embed, name)
    assert ridge.SELECTION_DIGEST == s1.SELECTION_DIGEST
    assert ridge.ROSTER_SHA256 == s1.ROSTER_SHA256


# ------------------------------------------------------------------ manifests


def decoded(job):
    container = job["spec"]["template"]["spec"]["containers"][0]
    env = {item["name"]: item.get("value") for item in container["env"]}
    payload = base64.b64decode(env[PAYLOAD_ENV], validate=True)
    assert len(env[PAYLOAD_ENV]) <= 120 * 1024
    assert (
        hashlib.sha256(payload).hexdigest()
        == job["metadata"]["annotations"][PREFIX + "source-payload-sha256"]
    )
    return json.loads(gzip.decompress(payload))


def assert_no_storage_limits_or_deadlines(job):
    text = json.dumps(job)
    assert "ephemeral-storage" not in text
    assert "activeDeadlineSeconds" not in text
    pod = job["spec"]["template"]["spec"]
    assert {"name": "scratch", "emptyDir": {}} in pod["volumes"]
    for volume in pod["volumes"]:
        if "sizeLimit" in json.dumps(volume):
            assert volume["emptyDir"]["medium"] == "Memory"  # only /dev/shm, never disk


def test_embedding_render_has_one_a40_job_per_shard_and_matches_the_manifest():
    rendered = render_embed()
    jobs = rendered["items"]
    assert rendered["kind"] == "List" and len(jobs) == SHARDS == 4
    assert len({job["metadata"]["name"] for job in jobs}) == SHARDS
    for shard, job in enumerate(jobs):
        name = job["metadata"]["name"]
        assert len(name) <= 57 and job["metadata"]["namespace"] == "rationai-jobs-ns"
        assert (
            job["metadata"]["annotations"][PREFIX + "target-context"] == "kubas-cluster"
        )
        assert job["spec"]["backoffLimit"] == 0
        assert_no_storage_limits_or_deadlines(job)
        pod = job["spec"]["template"]["spec"]
        assert pod["nodeSelector"] == {"nvidia.com/gpu.product": "NVIDIA-A40"}
        container = pod["containers"][0]
        assert container["resources"] == {
            key: {"cpu": "16", "memory": "64Gi", "nvidia.com/gpu": "1"}
            for key in ("requests", "limits")
        }
        secrets = {
            e["name"]: e["valueFrom"]["secretKeyRef"]["name"]
            for e in container["env"]
            if "valueFrom" in e
        }
        assert secrets["HF_TOKEN"] == f"{name}-hf"
        mounts = {m["mountPath"]: m for m in container["volumeMounts"]}
        assert (
            mounts["/mnt/data"]["readOnly"]
            and mounts["/fit-input/roster.csv"]["readOnly"]
        )
        assert mounts["/mnt/projects/quality_control/resampled_mammaprint"]["readOnly"]
        files = decoded(job)
        config = json.loads(files[CONFIG_NAME])
        assert set(config) == {
            "reference_roster",
            "selection",
            "encoder",
            "baseline_archive",
        }
        assert config["encoder"]["revision"] == embed.REVISION
        assert all(
            "<" not in uri for uri in config["baseline_archive"]["uris"].values()
        )
        assert "scripts/ml/run_e568_h1_cls_patchmean_embed.py" in files
        assert f"--shard {shard} --shards {SHARDS}" in container["args"][0]
    committed = json.loads(
        (EVIDENCE / "e568-h1-cls-patchmean-embed.jobs.json").read_text()
    )
    assert committed == rendered


def test_ridge_render_is_a_refused_draft_until_the_card_is_published():
    job = render_ridge()
    assert job["metadata"]["name"] == RIDGE_JOB
    assert job["metadata"]["annotations"][PREFIX + "input-cards-published"] == "false"
    assert_no_storage_limits_or_deadlines(job)
    config = json.loads(decoded(job)[CONFIG_NAME])
    assert len(config["embeddings"]["shards"]) == SHARDS
    with pytest.raises(ValueError, match="unpublished"):
        ridge.refuse_unpublished(config["embeddings"]["shards"])
    assert config["coordinates"]["train"]["tiles"] == 4_132_220
    assert config["coordinates"]["val"]["tiles"] == 870_352
    with pytest.raises(ValueError, match="placeholders"):
        render_ridge(require_published=True)
    committed = json.loads(
        (EVIDENCE / "e568-h1-cls-patchmean-ridge.job.json").read_text()
    )
    assert committed == job
