import hashlib
import json
from argparse import Namespace
from types import SimpleNamespace
from unittest.mock import patch

import numpy as np
import pyarrow as pa
import pyarrow.parquet as pq
import pytest
import torch

from preprocessing.embedding_selection import TILE_SCHEMA, selection_digest
from preprocessing.resolution_embeddings import (
    _environment,
    _infer,
    _parser,
    _run,
    is_complete,
    write_json,
)


@pytest.mark.parametrize("encoder", ["virchow2", "h_optimus_0", "h_optimus_1"])
def test_cross_slide_batch_keeps_tile_alignment_and_rejects_corruption(
    tmp_path, encoder
):
    from preprocessing.tile_encoders import encoder_spec

    spec = encoder_spec(encoder)
    width = spec.feature_dim
    selection = tmp_path / "input"
    (selection / "tiles").mkdir(parents=True)
    output = tmp_path / "output"
    slides = []
    for stem, count in (("first.scan", 3), ("missing", 2), ("third", 4)):
        rows = [
            {
                name: index if name in {"x", "sample_rank"} else 0
                for name in TILE_SCHEMA.names
            }
            for index in range(count)
        ]
        tiles = pa.Table.from_pylist(rows, schema=TILE_SCHEMA)
        pq.write_table(tiles, selection / "tiles" / f"{stem}.parquet")
        slides.append(
            {
                "slide_id": stem,
                "path": f"{stem}.svs",
                "level": 1,
                "tile_extent_x": 2,
                "tile_extent_y": 2,
                "tile_count": count,
                "selection_digest": selection_digest(tiles),
            }
        )

    class Reader:
        def __init__(self, path):
            if path == "missing.svs":
                raise OSError("missing WSI")

        def read_tile(self, x, _y, width, height, _level):
            return np.full((height, width, 3), x, dtype=np.uint8)

        def close(self):
            pass

    class Encoder(torch.nn.Module):
        def forward(self, batch):
            return batch[:, 0, 0, 0, None].expand(-1, width)

    args = Namespace(
        batch_size=4, workers=0, prefetch=2, precision="fp32", encoder=encoder
    )
    summary = dict.fromkeys(
        (
            "committed_tiles",
            "loader_wait_seconds",
            "read_worker_seconds",
            "gpu_seconds",
            "write_worker_seconds",
            "writer_wait_seconds",
        ),
        0,
    )
    summary["failures"] = {}
    provider = SimpleNamespace(OpenSlide=Reader)
    with patch.dict("sys.modules", {"ratiopath.openslide": provider}):
        _infer(
            args, selection, output, slides, summary, torch.device("cpu"), Encoder(), {}
        )

    assert summary["committed_tiles"] == 7
    assert summary["failures"] == {"missing": "OSError: missing WSI"}
    assert is_complete(output, slides[0], width)
    assert not is_complete(output, slides[1], width)
    assert is_complete(output, slides[2], width)
    assert not is_complete(output, slides[2], 10)
    sample = output / "embeddings" / "third.parquet"
    table = pq.read_table(sample)
    values = table["embedding"].combine_chunks().values.to_numpy().reshape(-1, width)
    np.testing.assert_allclose(
        values[:, 0], (np.arange(4) - spec.mean[0] * 255) / (spec.std[0] * 255)
    )
    assert selection_digest(table) == slides[2]["selection_digest"]
    with sample.open("r+b") as stream:
        stream.seek(24)
        value = stream.read(1)
        stream.seek(24)
        stream.write(bytes([value[0] ^ 1]))
    assert not is_complete(output, slides[2], width)


def _worker_fixture(tmp_path, encoder):
    selection = tmp_path / "selection"
    (selection / "tiles").mkdir(parents=True)
    rows = [dict.fromkeys(TILE_SCHEMA.names, 0)]
    tiles = pa.Table.from_pylist(rows, schema=TILE_SCHEMA)
    pq.write_table(tiles, selection / "tiles" / "sample.parquet")
    manifest = {
        "level": 1,
        "shards": 1,
        "slides": [
            {
                "slide_id": "sample",
                "split": "train",
                "shard": 0,
                "path": "sample.svs",
                "level": 1,
                "tile_extent_x": 224,
                "tile_extent_y": 224,
                "tile_count": 1,
                "selection_digest": selection_digest(tiles),
            }
        ],
    }
    manifest["digest"] = hashlib.sha256(
        json.dumps(manifest, sort_keys=True).encode()
    ).hexdigest()
    path = selection / "manifest.json"
    write_json(path, manifest)
    return _parser().parse_args(
        [
            "--manifest",
            str(path),
            "--output",
            str(tmp_path / "output"),
            "--shard",
            "0",
            "--encoder",
            encoder,
            "--encoder-revision",
            "a" * 40,
            "--runtime-id",
            "test-runtime",
            "--device",
            "cpu",
            "--workers",
            "0",
            "--batch-size",
            "2",
        ]
    )


@pytest.mark.parametrize("encoder", ["h_optimus_0", "h_optimus_1"])
def test_worker_runs_and_resumes_without_reusing_another_encoder(tmp_path, encoder):
    args = _worker_fixture(tmp_path, encoder)

    class Reader:
        def __init__(self, _path):
            pass

        def read_tile(self, _x, _y, width, height, _level):
            return np.zeros((height, width, 3), dtype=np.uint8)

        def close(self):
            pass

    class Encoder(torch.nn.Module):
        def forward(self, images):
            return images[:, 0, 0, 0, None].expand(-1, 1536)

    with (
        patch.dict(
            "sys.modules", {"ratiopath.openslide": SimpleNamespace(OpenSlide=Reader)}
        ),
        patch(
            "preprocessing.resolution_embeddings.create_encoder", return_value=Encoder()
        ) as load,
    ):
        assert _run(args) == 0
        assert _run(args) == 0
        load.assert_called_once_with(encoder, revision="a" * 40)
        config = json.loads((args.output / "production" / "run.json").read_text())
        assert config["encoder"] == encoder
        assert config["feature_dim"] == 1536
        assert config["normalization"] == "h-optimus-rgb-fp32-v1"
        args.encoder = "h_optimus_1" if encoder == "h_optimus_0" else "h_optimus_0"
        with pytest.raises(ValueError, match="different workload"):
            _run(args)


def test_virchow2_metadata_keeps_historical_resume_contract(tmp_path):
    args = _worker_fixture(tmp_path, "virchow2")
    expected = {
        "encoder_revision": "a" * 40,
        "runtime_id": "test-runtime",
        "precision": "fp32",
        "normalization": "imagenet-rgb-fp32-v1",
        "torch": torch.__version__,
        "cuda": torch.version.cuda,
        "cudnn": torch.backends.cudnn.version(),
        "device": "cpu",
    }
    assert _environment(args, torch.device("cpu")) == expected


def test_optimus_dry_run_reports_identity_without_writing(tmp_path, capsys):
    args = _worker_fixture(tmp_path, "h_optimus_1")
    args.dry_run = True
    assert _run(args) == 0
    report = json.loads(capsys.readouterr().out)
    assert report["model_id"] == "bioptimus/H-optimus-1"
    assert report["feature_dim"] == 1536
    assert not args.output.exists()


@pytest.mark.parametrize(
    "change, message",
    [
        ({"reuse_source": {"run_id": "old-virchow"}}, "full selection"),
        ({"tile_extent_x": 112}, "224 x 224"),
    ],
)
def test_optimus_rejects_incompatible_selections(tmp_path, change, message):
    args = _worker_fixture(tmp_path, "h_optimus_0")
    args.dry_run = True
    manifest = json.loads(args.manifest.read_text())
    del manifest["digest"]
    if "reuse_source" in change:
        manifest.update(change)
    else:
        manifest["slides"][0].update(change)
    manifest["digest"] = hashlib.sha256(
        json.dumps(manifest, sort_keys=True).encode()
    ).hexdigest()
    write_json(args.manifest, manifest)
    with pytest.raises(ValueError, match=message):
        _run(args)


def test_optimus_accepts_full_tissue_with_reuse_provenance(tmp_path):
    args = _worker_fixture(tmp_path, "h_optimus_0")
    args.dry_run = True
    manifest = json.loads(args.manifest.read_text())
    del manifest["digest"]
    manifest.update(selection_kind="full_tissue", reuse_source={"run_id": "virchow2"})
    manifest["slides"][0]["full_tile_count"] = 1
    manifest["digest"] = hashlib.sha256(
        json.dumps(manifest, sort_keys=True).encode()
    ).hexdigest()
    write_json(args.manifest, manifest)
    assert _run(args) == 0
    del manifest["digest"]
    manifest["slides"][0]["full_tile_count"] = 2
    manifest["digest"] = hashlib.sha256(
        json.dumps(manifest, sort_keys=True).encode()
    ).hexdigest()
    write_json(args.manifest, manifest)
    with pytest.raises(ValueError, match="full selection"):
        _run(args)
