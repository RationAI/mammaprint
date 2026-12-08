import hashlib
import json
import shutil
from argparse import Namespace
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

import numpy as np
import pyarrow as pa
import pyarrow.parquet as pq
import pytest
import torch
from PIL import Image
from torch import nn
from torchvision import transforms

from preprocessing import parse_expression as pe
from preprocessing.embedding_selection import TILE_SCHEMA, selection_digest


ROOT = Path(__file__).resolve().parents[2]
SUBSET = ROOT / "configs" / "data" / "features" / "parse_gene_subset.tsv"
PROLIFERATION = {
    "BIRC5", "CCNB1", "CDC20", "CEP55", "MKI67", "NDC80", "NUF2", "PTTG1",
    "RRM2", "TYMS", "UBE2C",
}  # fmt: skip


def test_gene_subset_file_is_versioned_unique_and_excludes_missing_vocabulary_gene():
    symbols = pe.read_gene_subset(SUBSET)
    assert len(symbols) == 66
    assert set(symbols) >= PROLIFERATION
    assert "MTDH" not in symbols  # absent from PARSE's 15,032-gene vocabulary
    groups = {
        line.split("\t")[0]: line.split("\t")[1]
        for line in SUBSET.read_text().splitlines()
        if line and not line.startswith("#") and not line.startswith("symbol")
    }
    assert set(groups.values()) == {"mammaprint70", "proliferation", "both"}
    assert sum(g in {"mammaprint70", "both"} for g in groups.values()) == 56


def test_gene_subset_rejects_duplicates_and_missing_header(tmp_path):
    path = tmp_path / "genes.tsv"
    path.write_text("symbol\tgroup\nA\tx\nA\tx\n")
    with pytest.raises(ValueError, match="duplicate"):
        pe.read_gene_subset(path)
    path.write_text("A\tx\n")
    with pytest.raises(ValueError, match="header"):
        pe.read_gene_subset(path)


def _expected_parse_shapes() -> dict[str, tuple[int, ...]]:
    """Tensor names and shapes read from the safetensors header at the pinned revision."""
    block = {
        "attn.proj.bias": (1024,), "attn.proj.weight": (1024, 1024),
        "attn.qkv.bias": (3072,), "attn.qkv.weight": (3072, 1024),
        "ls1.gamma": (1024,), "ls2.gamma": (1024,),
        "mlp.fc1.bias": (4096,), "mlp.fc1.weight": (4096, 1024),
        "mlp.fc2.bias": (1024,), "mlp.fc2.weight": (1024, 4096),
        "norm1.bias": (1024,), "norm1.weight": (1024,),
        "norm2.bias": (1024,), "norm2.weight": (1024,),
    }  # fmt: skip
    other = {
        "adapter.fc1.bias": (3072,), "adapter.fc1.weight": (3072, 768),
        "adapter.fc2.bias": (768,), "adapter.fc2.weight": (768, 3072),
        "adapter.out_norm.bias": (768,), "adapter.out_norm.weight": (768,),
        "expression_head.fc1.bias": (768,), "expression_head.fc1.weight": (768, 1536),
        "expression_head.fc2.bias": (256,), "expression_head.fc2.weight": (256, 768),
        "expression_head.fc3.bias": (1,), "expression_head.fc3.weight": (1, 256),
        "visual.cls_token": (1, 1, 1024), "visual.norm.bias": (1024,),
        "visual.norm.weight": (1024,), "visual.patch_embed.proj.bias": (1024,),
        "visual.patch_embed.proj.weight": (1024, 3, 16, 16),
        "visual.pos_embed": (1, 197, 1024),
        "visual_head.0.bias": (768,), "visual_head.0.weight": (768, 1024),
        "visual_head.2.bias": (768,), "visual_head.2.weight": (768, 768),
    }  # fmt: skip
    shapes = dict(other)
    for index in range(24):
        shapes.update({f"visual.blocks.{index}.{k}": v for k, v in block.items()})
    return shapes


def test_architecture_matches_the_pinned_safetensors_header_without_weights():
    with torch.device("meta"):
        model = pe.Parse()
    actual = {k: tuple(v.shape) for k, v in model.state_dict().items()}
    expected = _expected_parse_shapes()
    assert len(expected) == 358  # tensors in model.safetensors at the pinned revision
    assert actual == expected


class Tiny(nn.Module):
    def __init__(self):
        super().__init__()
        self.layer = nn.Linear(2, 1)


def test_weight_loading_is_strict_about_prefix_names_and_extras():
    tensors = {f"parse.{k}": v.clone() for k, v in Tiny().state_dict().items()}
    model = pe.load_parse_weights(Tiny(), tensors)
    assert not any(p.requires_grad for p in model.parameters())
    with pytest.raises(ValueError, match="Unexpected tensor names"):
        pe.load_parse_weights(Tiny(), {"layer.weight": torch.zeros(1, 2)})
    with pytest.raises(RuntimeError, match="Unexpected key"):
        pe.load_parse_weights(Tiny(), {**tensors, "parse.extra": torch.zeros(1)})
    with pytest.raises(RuntimeError, match="Missing key"):
        pe.load_parse_weights(Tiny(), {"parse.layer.weight": torch.zeros(1, 2)})


def test_gene_matrix_selects_in_requested_order_and_rejects_unknown_genes(tmp_path):
    path = tmp_path / "genes.pt"
    torch.save(
        {"genes": ["A", "B", "C"], "embeddings": torch.arange(1, 2305.0).view(3, 768)},
        path,
    )
    vectors = pe.gene_matrix(path, ["C", "A"])
    assert vectors.shape == (2, 768)
    assert torch.allclose(vectors.norm(dim=-1), torch.ones(2))
    with pytest.raises(ValueError, match="absent from the PARSE vocabulary"):
        pe.gene_matrix(path, ["A", "MTDH"])


class StubParse(nn.Module):
    """Mean tile colour as the embedding; each gene reads one embedding channel."""

    def encode(self, x):
        return x.mean((2, 3))

    def predict(self, features, genes):
        return features @ genes.T


def test_device_normalization_equals_the_official_pil_path_on_224_tiles():
    rng = np.random.default_rng(0)
    tiles = rng.integers(0, 256, (3, 224, 224, 3), dtype=np.uint8)
    predictor = pe.Predictor(StubParse(), torch.eye(3))
    reference = transforms.Compose(
        [
            transforms.Resize(224, interpolation=transforms.InterpolationMode.BICUBIC),
            transforms.CenterCrop(224),
            transforms.ToTensor(),
            transforms.Normalize(pe.MEAN, pe.STD),
        ]
    )
    expected = torch.stack([reference(Image.fromarray(t)) for t in tiles]).mean((2, 3))
    np.testing.assert_allclose(
        predictor(torch.from_numpy(tiles)).numpy(), expected.numpy(), atol=1e-5
    )
    with pytest.raises(ValueError, match="224"):
        predictor(torch.zeros(1, 4, 4, 3, dtype=torch.uint8))


def test_pooling_is_mean_and_linear_interpolated_q90_in_float64():
    values = np.random.default_rng(1).normal(size=(11, 3)).astype(np.float32)
    mean, q90 = pe.pool(values)
    np.testing.assert_allclose(mean, values.astype(np.float64).mean(0))
    np.testing.assert_allclose(
        q90, np.percentile(values.astype(np.float64), 90, axis=0)
    )
    assert mean.dtype == q90.dtype == np.float64


def _fixture(tmp_path, counts):
    selection = tmp_path / "input"
    (selection / "tiles").mkdir(parents=True)
    slides = []
    for stem, count, split in counts:
        rows = [
            {
                n: index if n in {"x", "y", "sample_rank"} else 0
                for n in TILE_SCHEMA.names
            }
            for index in range(count)
        ]
        tiles = pa.Table.from_pylist(rows, schema=TILE_SCHEMA)
        pq.write_table(tiles, selection / "tiles" / f"{stem}.parquet")
        slides.append(
            {
                "slide_id": stem,
                "split": split,
                "shard": 0,
                "path": f"{stem}.svs",
                "level": 1,
                "tile_extent_x": 2,
                "tile_extent_y": 2,
                "tile_count": count,
                "selection_digest": selection_digest(tiles),
            }
        )
    return selection, slides


class Reader:
    def __init__(self, path):
        if path == "missing.svs":
            raise OSError("missing WSI")

    def read_tile(self, x, _y, width, height, _level):
        return np.full((height, width, 3), x, dtype=np.uint8)

    def close(self):
        pass


class Scores(nn.Module):
    """Gene g scores tile pixel value * (g + 1); pixel 7 on slide 'nan' gives NaN."""

    def forward(self, batch):
        value = batch[:, 0, 0, 0].float()
        out = torch.stack([value, value * 2], dim=1)
        return torch.where(value[:, None] == 7, torch.full_like(out, float("nan")), out)


def _summary():
    summary = dict.fromkeys(
        (
            "committed_tiles", "loader_wait_seconds", "read_worker_seconds",
            "gpu_seconds", "write_worker_seconds", "writer_wait_seconds",
        ),
        0,
    )  # fmt: skip
    summary["failures"] = {}
    return summary


def test_cross_slide_batches_keep_alignment_and_pooled_schema_is_exact(tmp_path):
    selection, slides = _fixture(
        tmp_path,
        [("first.scan", 5, "train"), ("missing", 2, "val"), ("third", 4, "test")],
    )
    output = tmp_path / "out"
    symbols = ["GA", "GB"]
    args = Namespace(batch_size=4, workers=0, prefetch=2, loader_timeout=5)
    summary = _summary()
    with patch.dict(
        "sys.modules", {"ratiopath.openslide": SimpleNamespace(OpenSlide=Reader)}
    ):
        pe.infer(
            args, selection, output, slides, symbols, summary,
            torch.device("cpu"), Scores(),
        )  # fmt: skip
    assert summary["committed_tiles"] == 9
    assert summary["failures"] == {"missing": "OSError: missing WSI"}
    receipts = {s["slide_id"]: pe.read_receipt(output, s, symbols) for s in slides}
    assert receipts["missing"] is None
    table = pq.read_table(output / "expression" / "third.parquet")
    assert table.schema.equals(pe.expression_schema(symbols))
    assert table["slide_id"].to_pylist() == ["third"] * 4
    assert table["x"].to_pylist() == [0, 1, 2, 3]
    assert table["GB"].to_numpy().dtype == np.float16
    np.testing.assert_array_equal(table["GB"].to_numpy(), np.arange(4) * 2)
    frozen = pq.read_table(selection / "tiles" / "third.parquet")
    assert table["y"].to_pylist() == frozen["y"].to_pylist()
    assert (
        pe.read_receipt(output, slides[2], symbols)["selection_digest"]
        == (slides[2]["selection_digest"])
    )

    complete = [s for s in slides if receipts[s["slide_id"]]]
    pooled = pe.build_pooled(complete, receipts, symbols)
    assert pooled.column_names == [
        "slide_id", "n_tiles", "mean_GA", "mean_GB", "q90_GA", "q90_GB",
    ]  # fmt: skip
    row = dict(zip(pooled.column_names, pooled.to_pylist()[0].values(), strict=True))
    assert row["slide_id"] == "first.scan" and row["n_tiles"] == 5
    assert row["mean_GA"] == pytest.approx(2.0)
    assert row["q90_GB"] == pytest.approx(np.percentile(np.arange(5) * 2.0, 90))
    assert pooled.schema.equals(pe.pooled_schema(symbols))


def test_receipt_rejects_changed_bytes_gene_order_and_selection(tmp_path):
    selection, slides = _fixture(tmp_path, [("a", 3, "train")])
    output = tmp_path / "out"
    symbols = ["GA", "GB"]
    values = np.arange(6, dtype=np.float32).reshape(3, 2)
    pe.publish_slide(selection, output, slides[0], values, symbols)
    assert pe.read_receipt(output, slides[0], symbols)
    assert pe.read_receipt(output, slides[0], ["GB", "GA"]) is None
    assert (
        pe.read_receipt(output, {**slides[0], "selection_digest": "0" * 64}, symbols)
        is None
    )
    parquet = output / "expression" / "a.parquet"
    data = bytearray(parquet.read_bytes())
    data[len(data) // 2] ^= 1
    parquet.write_bytes(bytes(data))
    assert pe.read_receipt(output, slides[0], symbols) is None


def test_non_finite_slide_is_a_recorded_failure_not_a_written_file(tmp_path):
    selection, slides = _fixture(tmp_path, [("bad", 9, "train")])  # pixel 7 -> NaN
    args = Namespace(batch_size=4, workers=0, prefetch=2, loader_timeout=5)
    summary = _summary()
    with patch.dict(
        "sys.modules", {"ratiopath.openslide": SimpleNamespace(OpenSlide=Reader)}
    ):
        pe.infer(
            args, selection, tmp_path / "o", slides, ["GA", "GB"], summary,
            torch.device("cpu"), Scores(),
        )  # fmt: skip
    assert "Non-finite" in summary["failures"]["bad"]
    assert summary["committed_tiles"] == 0
    assert not (tmp_path / "o" / "expression" / "bad.parquet").exists()
    with pytest.raises(ValueError, match="Non-finite"):
        pe.publish_slide(
            selection, tmp_path / "o", slides[0],
            np.full((9, 2), 1e6, dtype=np.float32), ["GA", "GB"],
        )  # fmt: skip


def test_pilot_is_deterministic_evenly_spaced_and_never_uses_test_slides():
    slides = [
        {
            "slide_id": f"s{i:03d}",
            "split": ("test" if i % 5 == 0 else "train"),
            "tile_count": 1,
        }
        for i in range(100)
    ] + [{"slide_id": "empty", "split": "train", "tile_count": 0}]
    pilot = pe.select_pilot(slides, 8)
    assert len(pilot) == 8
    assert pilot == pe.select_pilot(list(reversed(slides)), 8)
    assert all(s["split"] != "test" and s["tile_count"] for s in pilot)


def test_asset_download_verifies_pinned_size_and_sha256(tmp_path):
    good = tmp_path / "model.safetensors"
    good.write_bytes(b"x" * 4)
    pins = {"model.safetensors": (hashlib.sha256(b"x" * 4).hexdigest(), 4)}
    calls = []

    def fetch(repo, name, revision, cache_dir):
        calls.append((repo, name, revision))
        return str(good)

    with (
        patch.object(pe, "ASSETS", pins),
        patch("huggingface_hub.hf_hub_download", fetch),
    ):
        assert pe.download_assets(tmp_path, ("model.safetensors",)) == {
            "model.safetensors": good
        }
        assert calls == [(pe.REPO_ID, "model.safetensors", pe.REVISION)]
        good.write_bytes(b"y" * 4)
        with pytest.raises(ValueError, match="pinned size and SHA-256"):
            pe.download_assets(tmp_path, ("model.safetensors",))
    assert len(pe.REVISION) == 40
    assert all(len(d) == 64 for d, _ in pe.ASSETS.values())


class FakeClient:
    """In-memory MLflow stand-in holding artifacts as copied files."""

    def __init__(self, root):
        self.root = root
        self.tags = {}
        self.created = 0
        self.status = None

    def get_experiment_by_name(self, _name):
        return SimpleNamespace(experiment_id="3")

    def create_run(self, experiment_id, run_name, tags):
        self.created += 1
        self.tags = dict(tags)
        return SimpleNamespace(
            info=SimpleNamespace(run_id="r" * 32, artifact_uri="mem://"),
            data=SimpleNamespace(tags=tags),
        )

    def get_run(self, run_id):
        return SimpleNamespace(
            info=SimpleNamespace(
                run_id=run_id,
                experiment_id="3",
                lifecycle_stage="active",
                artifact_uri="mem://",
            ),
            data=SimpleNamespace(tags=self.tags),
        )

    def log_artifact(self, _run, path, artifact_path=""):
        target = self.root / artifact_path / Path(path).name
        target.parent.mkdir(parents=True, exist_ok=True)
        shutil.copyfile(path, target)

    def list_artifacts(self, _run, path=""):
        base = self.root / path
        if not base.exists():
            return []
        return [
            SimpleNamespace(
                path=f"{path}/{p.name}".lstrip("/"),
                is_dir=p.is_dir(),
                file_size=None if p.is_dir() else p.stat().st_size,
            )
            for p in sorted(base.iterdir())
        ]

    def download_artifacts(self, _run, path, dst):
        source = self.root / path
        target = Path(dst) / Path(path).name
        if source.is_dir():
            shutil.copytree(source, target, dirs_exist_ok=True)
        else:
            target.parent.mkdir(parents=True, exist_ok=True)
            shutil.copyfile(source, target)
        return str(target)

    def set_terminated(self, _run, status):
        self.status = status


def _run_job(tmp_path, selection, slides, work, fake, limit=0, run_id=None):
    manifest = selection / "manifest.json"
    manifest.write_text("{}")
    args = Namespace(
        selection_run_id="s" * 32, selection_digest="d" * 64, gene_subset=SUBSET,
        runtime_id="image@git:test", work_dir=work, device="cpu", batch_size=4,
        workers=0, prefetch=2, loader_timeout=5, limit=limit, run_id=run_id,
        dry_run=False,
    )  # fmt: skip
    symbols = pe.read_gene_subset(SUBSET)

    class Scores66(nn.Module):
        def forward(self, batch):
            return batch[:, 0, 0, 0].float()[:, None].repeat(
                1, len(symbols)
            ) + torch.arange(len(symbols))

    with (
        patch(
            "preprocessing.reembed_l1_dataset._source",
            return_value=(manifest, None, {"slides": slides}),
        ),
        patch.object(pe, "download_assets", return_value={}),
        patch.object(pe, "build_predictor", return_value=Scores66()),
        patch.object(pe, "download_assets_sample", return_value=tmp_path),
        patch.object(pe, "sanity_check", return_value={"tiles": 16}),
        patch.dict(
            "sys.modules", {"ratiopath.openslide": SimpleNamespace(OpenSlide=Reader)}
        ),
    ):
        return pe.run(fake, args)


def test_run_publishes_pooled_tables_and_resumes_without_recomputing(tmp_path):
    selection, slides = _fixture(
        tmp_path,
        [("a", 3, "train"), ("b", 2, "val"), ("c", 4, "test"), ("z", 0, "train")],
    )
    fake = FakeClient(tmp_path / "mlflow")
    assert _run_job(tmp_path, selection, slides, tmp_path / "w1", fake) == 0
    assert fake.status == "FINISHED" and fake.created == 1
    assert fake.tags["genes"] == "66" and fake.tags["smoke"] == "false"
    pooled = pq.read_table(tmp_path / "mlflow" / "pooled" / "slide_expression.parquet")
    symbols = pe.read_gene_subset(SUBSET)
    assert pooled.column_names == [
        "slide_id", "n_tiles",
        *[f"mean_{s}" for s in symbols], *[f"q90_{s}" for s in symbols],
    ]  # fmt: skip
    assert pooled["slide_id"].to_pylist() == ["a", "b", "c"]
    assert pooled["n_tiles"].to_pylist() == [3, 2, 4]
    splits = pq.read_table(tmp_path / "mlflow" / "pooled" / "slide_splits.parquet")
    assert splits["split"].to_pylist() == ["train", "val", "test"]
    inventory = json.loads(
        (tmp_path / "mlflow" / "metadata" / "inventory.json").read_text()
    )
    assert inventory["slides_complete"] == 3 and inventory["tiles_complete"] == 9
    assert (
        inventory["zero_tile_slides"] == ["z"] and inventory["missing_or_invalid"] == []
    )

    # Resume: nothing is recomputed, the same tables are rebuilt from receipts.
    again = FakeClient(tmp_path / "mlflow")
    again.tags = dict(fake.tags)
    assert (
        _run_job(tmp_path, selection, slides, tmp_path / "w2", again, run_id="r" * 32)
        == 0
    )
    assert again.created == 0
    attempts = sorted((tmp_path / "mlflow" / "attempts").iterdir())
    assert json.loads(attempts[-1].read_text())["attempted_tiles"] == 0
    assert pq.read_table(
        tmp_path / "mlflow" / "pooled" / "slide_expression.parquet"
    ).equals(pooled)

    # A different gene subset or model identity must not resume this run.
    other = FakeClient(tmp_path / "mlflow")
    other.tags = {**fake.tags, "model_revision": "0" * 40}
    with pytest.raises(ValueError, match="different model"):
        _run_job(tmp_path, selection, slides, tmp_path / "w3", other, run_id="r" * 32)


def test_pilot_run_is_tagged_smoke_and_skips_test_slides(tmp_path):
    selection, slides = _fixture(
        tmp_path, [(f"s{i}", 2, "test" if i % 2 else "train") for i in range(6)]
    )
    fake = FakeClient(tmp_path / "mlflow")
    assert _run_job(tmp_path, selection, slides, tmp_path / "w", fake, limit=2) == 0
    assert fake.tags["smoke"] == "true"
    pooled = pq.read_table(tmp_path / "mlflow" / "pooled" / "slide_expression.parquet")
    assert pooled.num_rows == 2
    splits = pq.read_table(tmp_path / "mlflow" / "pooled" / "slide_splits.parquet")
    assert set(splits["split"].to_pylist()) == {"train"}
