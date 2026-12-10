import csv
import subprocess
import sys
from pathlib import Path

import numpy as np
import pyarrow as pa
import pyarrow.parquet as pq
import pytest
import torch
from hydra import compose, initialize_config_dir
from hydra.utils import instantiate
from threadpoolctl import threadpool_limits

from ml.data.datasets.single_scale import SingleScaleDataset
from ml.models.aggregators import ClusterTokenPool
from ml.models.encoders import CountedTileProjector
from scripts.ml.stage_h1_cluster_tokens import (
    EMBEDDING_DIM,
    MAX_TOKENS,
    ContractError,
    cluster_tokens,
    stage_bags,
)


ROOT = Path(__file__).resolve().parents[1]


def write_bag(path, bag):
    pq.write_table(
        pa.table(
            {
                "x": np.arange(len(bag)),
                "y": np.zeros(len(bag), dtype=int),
                "embedding": pa.FixedSizeListArray.from_arrays(
                    bag.ravel(), bag.shape[1]
                ),
            }
        ),
        path,
    )


def test_staging_uses_admitted_roster_and_is_process_order_independent(tmp_path):
    source = tmp_path / "raw"
    source.mkdir()
    rng = np.random.default_rng(42)
    bags = {
        "large": rng.standard_normal((160, EMBEDDING_DIM), dtype=np.float32),
        "small": rng.standard_normal((3, EMBEDDING_DIM), dtype=np.float32),
    }
    for slide, bag in bags.items():
        write_bag(source / f"{slide}.parquet", bag)
    (source / "other.parquet").write_bytes(b"not a parquet file")
    roster = tmp_path / "roster.private.csv"
    with roster.open("w", newline="") as handle:
        writer = csv.writer(handle)
        writer.writerow(("slide_id", "family", "fold", "mammaprint_index"))
        writer.writerows((slide, "family", 1, "unused") for slide in reversed(bags))

    outputs = [tmp_path / "serial", tmp_path / "parallel"]
    for workers, destination in enumerate(outputs, start=1):
        result = subprocess.run(
            [
                sys.executable,
                "-m",
                "scripts.ml.stage_h1_cluster_tokens",
                "--input",
                str(source),
                "--roster",
                str(roster),
                "--output",
                str(destination),
                "--workers",
                str(workers),
            ],
            cwd=ROOT,
            check=True,
            capture_output=True,
            text=True,
        )
        assert '"slides": 2' in result.stdout
        assert destination.stat().st_mode & 0o777 == 0o700
        assert sorted(path.name for path in destination.iterdir()) == [
            "large.parquet",
            "small.parquet",
        ]

    for slide, bag in bags.items():
        first, second = [path / f"{slide}.parquet" for path in outputs]
        assert first.read_bytes() == second.read_bytes()
        table = pq.read_table(first)
        positions = zip(table["x"].to_pylist(), table["y"].to_pylist(), strict=True)
        assert len(set(positions)) == len(table)
        tokens = np.array(table["embedding"].to_pylist(), dtype=np.float32)
        assert tokens.shape[1] == EMBEDDING_DIM + 1
        assert 1 <= len(tokens) <= min(MAX_TOKENS, len(bag))
        counts = tokens[:, -1]
        assert (counts > 0).all()
        np.testing.assert_array_equal(counts, counts.astype(np.int64))
        assert counts.sum() == len(bag)
        np.testing.assert_allclose(
            np.average(tokens[:, :-1], weights=counts.astype(np.float64), axis=0),
            bag.mean(axis=0, dtype=np.float64),
            atol=1e-7,
            rtol=1e-6,
        )

    mapping = tmp_path / "mapping.csv"
    mapping.write_text(
        "path,split,mammaprint_index\nlarge.parquet,train,0.2\nsmall.parquet,train,-0.5\n"
    )
    dataset = SingleScaleDataset(
        split="train",
        levels={"1": {"uris": {"train": outputs[0].as_uri()}}},
        data_mapping=mapping,
        label_mode="index",
        train_tile_cap=MAX_TOKENS,
        validate_index_split=True,
    )
    for bag, _, metadata in dataset:
        assert bag.shape[1] == EMBEDDING_DIM + 1
        assert bag[:, -1].sum() == len(bags[metadata["slide_id"]])


def test_staging_rejects_symlink_and_invalid_width_without_partial_output(tmp_path):
    source = tmp_path / "raw"
    source.mkdir()
    roster = tmp_path / "roster.private.csv"
    roster.write_text("slide_id,family,fold,mammaprint_index\nvalid,family,1,unused\n")
    external = tmp_path / "external.parquet"
    write_bag(external, np.zeros((1, 2), dtype=np.float32))
    source_bag = source / "valid.parquet"
    source_bag.symlink_to(external)
    destination = tmp_path / "tokens"
    with pytest.raises(ContractError, match="regular staged file"):
        stage_bags(source, roster, destination, 1)
    source_bag.unlink()
    external.rename(source_bag)
    with pytest.raises(ContractError, match="1536-wide vectors"):
        stage_bags(source, roster, destination, 1)
    assert not destination.exists()


def test_cluster_tokens_drop_empty_groups():
    bag = np.repeat([[1.25, -2.0]], MAX_TOKENS + 1, axis=0).astype(np.float32)
    with threadpool_limits(limits=1):
        tokens = cluster_tokens(bag, "repeated")
    np.testing.assert_array_equal(tokens, [[1.25, -2.0, MAX_TOKENS + 1]])


@pytest.mark.parametrize("contextualize", [False, True])
def test_readout_equates_counted_tokens_and_explicit_repetition(contextualize):
    torch.manual_seed(7)
    pool = ClusterTokenPool(feature_dim=8, contextualize=contextualize).eval()
    centroids = torch.randn(4, 8)
    counts = torch.tensor([2, 1, 3, 5])
    bag = torch.column_stack((centroids, counts))
    order = torch.tensor([1, 3, 2, 0])
    repeated = centroids.repeat_interleave(counts, dim=0)
    with torch.no_grad():
        pooled, weights = pool(bag)
        permuted, permuted_weights = pool(bag[order])
        expanded, _ = pool(torch.column_stack((repeated, torch.ones(len(repeated)))))
        if not contextualize:
            torch.testing.assert_close(pooled, pool.output_norm(repeated.mean(dim=0)))
    torch.testing.assert_close(pooled, permuted, rtol=1e-5, atol=1e-6)
    torch.testing.assert_close(pooled, expanded, rtol=1e-5, atol=1e-6)
    torch.testing.assert_close(weights, counts / counts.sum())
    torch.testing.assert_close(weights[order], permuted_weights)
    with pytest.raises(ValueError, match="nonempty counted bag"):
        pool(bag[:0])


@pytest.mark.parametrize("contextualize", [False, True])
def test_cluster_recipe_composes_and_backpropagates_through_signed_head(contextualize):
    with initialize_config_dir(config_dir=str(ROOT / "configs"), version_base=None):
        config = compose(
            config_name="ml",
            overrides=[
                "+experiment=ml/train_mil_embeddings_compact_transformer_regression",
                "seed=7",
                "ml/encoder=counted_tile_projector",
                "ml/aggregator=cluster_tokens",
                "feature_dim=256",
                f"ml.aggregator.contextualize={str(contextualize).lower()}",
            ],
        )
    model = instantiate(config.ml)
    assert isinstance(model.encoder, CountedTileProjector)
    assert model.encoder.out_dim == 257
    assert isinstance(model.aggregator, ClusterTokenPool)
    assert model.aggregator.out_dim == config.ml.head.in_dim == 256
    assert isinstance(model.output_activation, torch.nn.Identity)
    counts = torch.tensor([1.0, 7.0, 500.0])
    tokens = torch.column_stack((torch.randn(3, EMBEDDING_DIM), counts))
    assert model.encoder(tokens).shape == (3, 257)
    torch.testing.assert_close(model.encoder(tokens)[:, -1], counts)
    prediction, weights = model(tokens)
    assert prediction.shape == (1,)
    torch.testing.assert_close(weights, counts / counts.sum())
    (prediction + 0.4).square().sum().backward()
    for parameter in model.parameters():
        assert parameter.grad is not None
        assert parameter.grad.isfinite().all()
