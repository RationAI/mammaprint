import hashlib
import json
import tarfile
from argparse import Namespace
from types import SimpleNamespace
from unittest.mock import patch

import pyarrow as pa
import pyarrow.parquet as pq
import pytest
from mlflow import MlflowClient

from preprocessing.embedding_selection import TILE_SCHEMA, selection_digest
from preprocessing.reembed_l1_dataset import SOURCE_WORKFLOWS, run, validate_selection


def fixture(tmp_path, dataset):
    client = MlflowClient(tracking_uri=f"sqlite:///{tmp_path / 'mlflow.db'}")
    experiment = client.create_experiment(
        "MammaPrint", artifact_location=(tmp_path / "artifacts").as_uri()
    )
    source = client.create_run(experiment, tags={"workflow": SOURCE_WORKFLOWS[dataset]})
    root = tmp_path / "frozen" / "selection"
    (root / "tiles").mkdir(parents=True)
    rows = pa.Table.from_pylist(
        [dict.fromkeys(TILE_SCHEMA.names, 0)], schema=TILE_SCHEMA
    )
    pq.write_table(rows, root / "tiles" / "slide.one.parquet")
    manifest = {
        "level": 1,
        "shards": 1,
        "cap": 3000,
        "seed": 42,
        "score_missing": {"cancer_overlap": 0, "epithelium_overlap": 0},
        "source_gates": {} if dataset == "tissue_only" else {"cancer_overlap": 0.5},
        "slides": [
            {
                "slide_id": "slide.one",
                "path": "/mnt/data/slide.one.svs",
                "split": "val",
                "shard": 0,
                "tile_count": 1,
                "full_tile_count": 1,
                "tile_extent_x": 224,
                "tile_extent_y": 224,
                "selection_digest": selection_digest(rows),
            }
        ],
    }
    if dataset == "tissue_only":
        manifest.update(
            selection_kind="full_tissue", reuse_source={"run_id": "old-cancer"}
        )
    manifest["digest"] = hashlib.sha256(
        json.dumps(manifest, sort_keys=True).encode()
    ).hexdigest()
    path = root / "manifest.json"
    path.write_text(json.dumps(manifest))
    archive = tmp_path / "frozen.tar.gz"
    with tarfile.open(archive, "w:gz") as stream:
        stream.add(root, arcname="selection")
    for file in (path, archive):
        client.log_artifact(source.info.run_id, str(file), artifact_path="selection")
    client.set_terminated(source.info.run_id)
    args = Namespace(
        dataset=dataset,
        selection_run_id=source.info.run_id,
        selection_digest=manifest["digest"],
        encoder="h_optimus_0",
        encoder_revision="a" * 40,
        runtime_id="pinned-runtime",
        batch_size=64,
        workers=8,
        work_dir=tmp_path / "work",
        run_id=None,
        dry_run=False,
    )
    return client, args, path


@pytest.mark.parametrize("dataset", ["cancer_mask_5", "tissue_only"])
@pytest.mark.parametrize("encoder", ["h_optimus_0", "h_optimus_1"])
def test_reembedding_uses_full_frozen_sample_in_separate_run(
    tmp_path, dataset, encoder
):
    client, args, path = fixture(tmp_path, dataset)
    args.encoder = encoder
    with patch(
        "preprocessing.reembed_l1_dataset.subprocess.run",
        return_value=SimpleNamespace(returncode=0),
    ) as execute:
        assert run(client, args) == 0
    command = execute.call_args.args[0]
    assert command[command.index("--encoder") + 1] == encoder
    assert command[command.index("--batch-size") + 1] == "64"
    dest_run = command[command.index("--mlflow-run-id") + 1]
    assert dest_run != args.selection_run_id
    target = client.get_run(dest_run)
    assert target.info.status == "FINISHED"
    assert target.data.tags["dataset"] == dataset
    assert target.data.tags["selection_digest"] == args.selection_digest
    restored = args.work_dir / "input" / "selection" / "manifest.json"
    assert restored.read_bytes() == path.read_bytes()
    args.run_id = dest_run
    args.work_dir = tmp_path / "resume"
    with patch(
        "preprocessing.reembed_l1_dataset.subprocess.run",
        return_value=SimpleNamespace(returncode=0),
    ):
        assert run(client, args) == 0
    args.encoder_revision = "b" * 40
    args.work_dir = tmp_path / "wrong-resume"
    with pytest.raises(ValueError, match="different encoder"):
        run(client, args)


def test_dry_run_reads_source_without_creating_target_run(tmp_path):
    client, args, _ = fixture(tmp_path, "tissue_only")
    args.dry_run = True
    with (
        patch.object(client, "create_run") as create,
        patch("subprocess.run") as execute,
    ):
        assert run(client, args) == 0
        create.assert_not_called()
        execute.assert_not_called()


def test_reembedding_rejects_wrong_digest_or_unfinished_source(tmp_path):
    client, args, _ = fixture(tmp_path, "cancer_mask_5")
    args.selection_digest = "b" * 64
    with patch.object(client, "create_run") as create:
        with pytest.raises(ValueError, match="pinned digest"):
            run(client, args)
        create.assert_not_called()
    args.work_dir = tmp_path / "unfinished"
    client.set_terminated(args.selection_run_id, status="FAILED")
    with pytest.raises(ValueError, match="completed dataset"):
        run(client, args)


def test_selection_rejects_missing_only_tissue_and_modified_rows(tmp_path):
    _, _args, path = fixture(tmp_path, "tissue_only")
    manifest = json.loads(path.read_text())
    del manifest["digest"]
    manifest["selection_kind"] = "missing_tissue_embeddings"
    manifest["digest"] = hashlib.sha256(
        json.dumps(manifest, sort_keys=True).encode()
    ).hexdigest()
    path.write_text(json.dumps(manifest))
    with pytest.raises(ValueError, match="full tissue"):
        validate_selection(path, "tissue_only", manifest["digest"])
    del manifest["digest"]
    manifest["selection_kind"] = "full_tissue"
    manifest["digest"] = hashlib.sha256(
        json.dumps(manifest, sort_keys=True).encode()
    ).hexdigest()
    path.write_text(json.dumps(manifest))
    pq.write_table(pa.table({"x": [1]}), path.parent / "tiles" / "slide.one.parquet")
    with pytest.raises((ValueError, KeyError)):
        validate_selection(path, "tissue_only", manifest["digest"])


def test_failed_worker_marks_only_destination_run_failed(tmp_path):
    client, args, _ = fixture(tmp_path, "cancer_mask_5")
    with patch(
        "preprocessing.reembed_l1_dataset.subprocess.run",
        return_value=SimpleNamespace(returncode=1),
    ) as execute:
        assert run(client, args) == 1
    command = execute.call_args.args[0]
    dest = command[command.index("--mlflow-run-id") + 1]
    assert client.get_run(dest).info.status == "FAILED"
    assert client.get_run(args.selection_run_id).info.status == "FINISHED"
