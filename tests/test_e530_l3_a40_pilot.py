import base64
import gzip
import json
from email.message import Message
from hashlib import sha256
from io import BytesIO
from pathlib import Path
from types import SimpleNamespace

import pyarrow as pa
import pyarrow.parquet as pq
import pytest
import torch
from lightning.pytorch import LightningModule, Trainer
from lightning.pytorch.callbacks import ModelCheckpoint
from torch.utils.data import DataLoader, TensorDataset

from scripts.ml import e529_l3_readiness as e529
from scripts.ml import l3_a40_pilot_configs as config
from scripts.ml import l3_a40_pilot_run as run
from scripts.ml import l3_a40_pilot_stage as stage_worker
from scripts.ml import l3_a40_pilot_telemetry as metrics
from scripts.ml import render_e530_l3_a40_pilot_job as render
from scripts.ml.l3_a40_pilot_dataset import CheckedL3SpatialScaleDataset
from scripts.ml.l3_a40_pilot_inputs import PilotInputError, bind_inputs


def write_bag(path, rows, width=2560):
    table = pa.Table.from_arrays(
        [
            pa.array(list(range(rows)), type=pa.int32()),
            pa.array(list(range(rows)), type=pa.int32()),
            pa.array([[0.01] * width] * rows, type=pa.list_(pa.float32())),
        ],
        names=["x", "y", "embedding"],
    )
    pq.write_table(table, path)


def receipts(staged, mapping, monkeypatch):
    mapping_receipt = {
        "mapping_sha256": sha256(mapping).hexdigest(),
        "index_mapping_column_present": True,
        "requests": 2,
        "splits": {},
    }
    footer_receipt = {
        "requests": e529.MAX_REQUESTS,
        "schema": {"x": "int32", "y": "int32", "embedding": "list<float32>"},
        "whole_file_hash_verified": False,
        "per_row_embedding_width_verified": False,
        "splits": {},
    }
    monkeypatch.setattr(e529, "MAPPING_SHA", mapping_receipt["mapping_sha256"])
    for split, order in (("train", ["b", "a"]), ("val", ["c"])):
        tuples = []
        for path in sorted((staged / split).iterdir()):
            raw = path.read_bytes()
            trailer = int.from_bytes(raw[-8:-4], "little")
            tuples.append(
                (
                    f"embeddings_{split}/{path.name}",
                    len(raw),
                    pq.read_metadata(path).num_rows,
                    sha256(raw[-trailer - 8 :]).hexdigest(),
                )
            )
        listed = {
            "file_count": len(tuples),
            "listed_bytes": sum(row[1] for row in tuples),
            "list_sha256": e529.canonical_sha([row[:2] for row in tuples]),
            "ordered_listing_stems_sha256": e529.canonical_sha(sorted(order)),
        }
        monkeypatch.setitem(e529.SPLITS, split, ("fixture", len(tuples)))
        monkeypatch.setitem(e529.LIST_SHA, split, listed["list_sha256"])
        counts = [row[2] for row in tuples]
        monkeypatch.setitem(e529.MAX_ROWS, split, max(counts))
        mapping_receipt["splits"][split] = listed | {
            "ordered_mapping_stems_sha256": e529.canonical_sha(order)
        }
        footer_receipt["splits"][split] = listed | {
            "min_tiles": min(counts),
            "max_tiles": max(counts),
            "total_tiles": sum(counts),
            "ordered_footer_inventory_sha256": e529.canonical_sha(tuples),
        }
    return mapping_receipt, footer_receipt


@pytest.fixture
def staged(tmp_path, monkeypatch):
    root = tmp_path / "stage"
    (root / "train").mkdir(parents=True)
    (root / "val").mkdir()
    write_bag(root / "train/a.parquet", 2)
    write_bag(root / "train/b.parquet", 1)
    write_bag(root / "val/c.parquet", 2)
    mapping = tmp_path / "mapping.csv"
    raw = (
        b"path,split,mammaprint_index,ignored\r\n"
        b"/synthetic/b.svs,train,-0.5,\xff\r\n"
        b'"/synthetic/\xff.svs",test,"\xff,\x95",\xff\r\n'
        b"/synthetic/not-admitted.svs,val,\xff,\xff\r\n"
        b"/synthetic/c.svs,val,0.2,\xff\r\n"
        b"/synthetic/a.svs,train,0,\xff\r\n"
    )
    mapping.write_bytes(raw)
    return root, mapping, *receipts(root, raw, monkeypatch)


def test_staged_digest_and_projection_reach_the_actual_loader(staged, tmp_path):
    root, mapping, map_receipt, footer = staged
    inputs = tmp_path / "admitted"
    proof = bind_inputs(root, mapping, map_receipt, footer, inputs)
    assert proof["per_row_embedding_width_verified"] is False
    assert (inputs / "mapping.csv").read_bytes() == (
        b"path,split,mammaprint_index\nb.parquet,train,-0.5\nc.parquet,val,0.2\na.parquet,train,0\n"
    )
    ds = CheckedL3SpatialScaleDataset(
        "train",
        {3: {"uris": {split: str(root / split) for split in ("train", "val")}}},
        inputs / "mapping.csv",
        "index",
        attestation=inputs / "input-lock.private.json",
        attestation_sha=proof["input_lock_sha256"],
    )
    assert [ds[index][0].shape for index in range(len(ds))] == [(1, 2562), (2, 2562)]
    write_bag(root / "train/a.parquet", 2, width=4)
    with pytest.raises(PilotInputError, match="mismatched or nonfinite bag"):
        ds[1]


def test_changed_footer_order_labels_fail_without_writing_projection(
    staged, tmp_path, monkeypatch
):
    root, mapping, map_receipt, footer = staged
    expected_order = map_receipt["splits"]["train"]["ordered_mapping_stems_sha256"]
    map_receipt["splits"]["train"]["ordered_mapping_stems_sha256"] = "0" * 64
    with pytest.raises(PilotInputError, match="roster or order"):
        bind_inputs(root, mapping, map_receipt, footer, tmp_path / "out")
    map_receipt["splits"]["train"]["ordered_mapping_stems_sha256"] = expected_order
    changed = mapping.read_bytes().replace(b"train,-0.5", b"train,inf")
    mapping.write_bytes(changed)
    monkeypatch.setattr(e529, "MAPPING_SHA", sha256(changed).hexdigest())
    map_receipt["mapping_sha256"] = e529.MAPPING_SHA
    with pytest.raises(PilotInputError, match="missing or nonfinite"):
        bind_inputs(root, mapping, map_receipt, footer, tmp_path / "out")
    assert not (tmp_path / "out").exists()
    write_bag(root / "train/a.parquet", 3)
    with pytest.raises(PilotInputError, match="metadata differs"):
        bind_inputs(root, mapping, map_receipt, footer, tmp_path / "out")


def test_resolved_full_hydra_arms_and_unrelated_mutation():
    root = Path(__file__).resolve().parents[1] / "configs"
    paths = (Path("/stage"), Path("/admitted"), "f" * 64, Path("/out"))
    pair = config.resolved_pair(root, *paths)
    assert set(pair) == {"pe-zero", "pe-point-one"}
    argv = list(pair["pe-zero"][2:])
    data = config.resolve(root, argv)
    data["trainer"]["limit_train_batches"] = 0.9
    with pytest.raises(PilotInputError, match="trainer"):
        config.comparable(data, "pe-zero", *paths)


class Tiny(LightningModule):
    def __init__(self):
        super().__init__()
        self.layer = torch.nn.Linear(1, 1)

    def training_step(self, batch, idx):
        x, y = batch
        return torch.nn.functional.mse_loss(self.layer(x), y)

    def validation_step(self, batch, idx):
        x, y = batch
        self.log("valid/loss", torch.nn.functional.mse_loss(self.layer(x), y))

    def configure_optimizers(self):
        return torch.optim.Adam(self.parameters())


@pytest.fixture
def locked_precision(monkeypatch):
    previous = (
        torch.get_default_dtype(),
        torch.get_float32_matmul_precision(),
        torch.backends.cuda.matmul.allow_tf32,
        torch.backends.cudnn.allow_tf32,
    )
    monkeypatch.setenv("NVIDIA_TF32_OVERRIDE", "0")
    monkeypatch.delenv("TORCH_ALLOW_TF32_CUBLAS_OVERRIDE", raising=False)
    metrics.configure_pure_fp32()
    yield
    dtype, precision, matmul_tf32, cudnn_tf32 = previous
    torch.set_default_dtype(dtype)
    torch.set_float32_matmul_precision(precision)
    torch.backends.cuda.matmul.allow_tf32 = matmul_tf32
    torch.backends.cudnn.allow_tf32 = cudnn_tf32


def test_callback_requires_actual_complete_lightning_epoch_and_checkpoint(
    tmp_path, monkeypatch, locked_precision
):
    monkeypatch.setenv("TRAIN_RUN_DIR", str(tmp_path))
    monkeypatch.setitem(e529.SPLITS, "train", ("fixture", 2))
    monkeypatch.setitem(e529.SPLITS, "val", ("fixture", 1))
    observed = []
    monkeypatch.setattr(metrics, "ACTIVE", SimpleNamespace(set_phase=observed.append))
    callback = metrics.PilotCallback()
    checkpoint = ModelCheckpoint(
        dirpath=tmp_path / "checkpoints",
        monitor="valid/loss",
        mode="min",
        save_top_k=1,
        filename="best",
    )
    trainer = Trainer(
        accelerator="cpu",
        devices=1,
        max_epochs=1,
        num_sanity_val_steps=0,
        logger=False,
        enable_progress_bar=False,
        enable_model_summary=False,
        callbacks=[callback, checkpoint],
    )

    def loader(n):
        return DataLoader(
            TensorDataset(torch.zeros(n, 1), torch.ones(n, 1)), batch_size=1
        )

    trainer.fit(Tiny(), loader(2), loader(1))
    outcome = json.loads((tmp_path / "epoch-receipt.json").read_bytes())
    assert observed == ["train", "val", "finalize"]
    assert outcome["train_batches"] == 2 and outcome["validation_batches"] == 1
    assert outcome["checkpoint_bytes"] > 0 and outcome["test_evaluated"] is False
    assert set(outcome["precision_boundary_checks"]) == metrics.PRECISION_BOUNDARIES


def test_precision_drift_and_mixed_precision_fail_at_real_callback_hooks(
    monkeypatch, locked_precision
):
    monkeypatch.setattr(
        metrics, "ACTIVE", SimpleNamespace(set_phase=lambda phase: None)
    )
    callback = metrics.PilotCallback()
    trainer = SimpleNamespace(precision="32-true", sanity_checking=False)
    model = Tiny()
    callback.on_fit_start(trainer, model)
    callback.on_train_epoch_start(trainer, model)
    torch.backends.cudnn.allow_tf32 = True
    with pytest.raises(PilotInputError, match="FP32 policy"):
        callback.on_validation_epoch_start(trainer, model)
    metrics.configure_pure_fp32()
    trainer.precision = "16-mixed"
    with pytest.raises(PilotInputError, match="FP32 policy"):
        callback.on_train_epoch_end(trainer, model)
    trainer.precision = "32-true"
    with pytest.raises(PilotInputError, match="parameters are not FP32"):
        callback.on_train_epoch_end(trainer, model.double())


def test_runtime_receipt_redaction_and_pair_equality(locked_precision):
    physical = "GPU-12345678-1234-1234-1234-123456789012"
    raw = {
        "device": "NVIDIA A40",
        "nvml_device": "NVIDIA A40",
        "nvml_full_device_proof": "nvml_non_mig",
        "compute_capability": [8, 6],
        "sm_count": 84,
        "torch": "2.11.0+cu130",
        "cuda": "13.0",
        "cudnn": 91900,
        "allocator": "native",
        "first_block_sdp_flags": {
            "flash": True,
            "efficient": True,
            "math": True,
            "cudnn": True,
        },
        "float32_matmul_precision": "highest",
        "cuda_total_bytes": 46 * 2**30,
        "cuda_property_total_bytes": 46 * 2**30,
        "nvml_total_bytes": 46 * 2**30,
        "cuda_gpu_uuid": physical,
        "nvml_gpu_uuid": physical,
    }
    observed = metrics.verify_pure_fp32("32-true")
    runtime = metrics.sanitized_runtime(raw, observed)
    assert set(runtime) == metrics.RUNTIME_FIELDS
    assert physical not in json.dumps(runtime)
    first = {
        "runtime": runtime,
        "precision_boundary_checks": sorted(metrics.PRECISION_BOUNDARIES),
    }
    receipts = {"pe-zero": first, "pe-point-one": first}
    assert run.matched_runtime(receipts)
    second = first | {"runtime": runtime | {"cudnn": 91901}}
    assert not run.matched_runtime(receipts | {"pe-point-one": second})
    assert not run.matched_runtime(
        receipts | {"pe-point-one": first | {"precision_boundary_checks": []}}
    )


def test_manifest_isolates_project_mapping_to_cpu_init():
    manifest = render.render()
    spec = manifest["spec"]["template"]["spec"]
    (init,) = spec["initContainers"]
    (app,) = spec["containers"]
    assert manifest["spec"]["activeDeadlineSeconds"] == 21600
    assert init["resources"] == {
        "requests": {"cpu": "8", "memory": "32Gi", "ephemeral-storage": "96Gi"},
        "limits": {"cpu": "8", "memory": "32Gi"},
    }
    assert app["resources"] == {
        "requests": {
            "cpu": "8",
            "memory": "48Gi",
            "ephemeral-storage": "96Gi",
            "nvidia.com/gpu": "1",
        },
        "limits": {"cpu": "8", "memory": "48Gi", "nvidia.com/gpu": "1"},
    }
    volumes = {volume["name"]: volume for volume in spec["volumes"]}
    assert volumes["scratch"]["emptyDir"] == {}
    assert volumes["shm"]["emptyDir"] == {"medium": "Memory", "sizeLimit": "8Gi"}
    assert any(m["name"] == "mapping" and m["readOnly"] for m in init["volumeMounts"])
    assert not any(m["name"] == "mapping" for m in app["volumeMounts"])
    assert not any("valueFrom" in env for env in app["env"])
    joined = "".join(
        e["value"] for e in init["env"] if e["name"].startswith("E530_PAYLOAD_")
    )
    files = json.loads(gzip.decompress(base64.b64decode(joined, validate=True)))
    assert set(files) == {*render.MODELS, *render.PRIMITIVES, *render.HELPERS}


def test_internal_stager_enforces_exact_streamed_object_length(tmp_path, monkeypatch):
    class Response(BytesIO):
        status = 200

        def __init__(self, value):
            super().__init__(value)
            self.headers = Message()
            self.headers["Transfer-Encoding"] = "chunked"

        def geturl(self):
            return self.url

    def install(value):
        def request(req, timeout):
            assert req.full_url.endswith("/artifacts/embeddings_train/demo.parquet")
            response = Response(value)
            response.url = req.full_url
            return response

        monkeypatch.setattr(
            stage_worker, "build_opener", lambda *args: SimpleNamespace(open=request)
        )

    install(b"1234")
    target = tmp_path / "accepted"
    expected = stage_worker.fetch("fixture", "embeddings_train/demo.parquet", 4, target)
    assert target.read_bytes() == b"1234" and expected == sha256(b"1234").hexdigest()
    install(b"123")
    with pytest.raises(PilotInputError, match="ended early"):
        stage_worker.fetch(
            "fixture", "embeddings_train/demo.parquet", 4, tmp_path / "short"
        )
    install(b"12345")
    with pytest.raises(PilotInputError, match="exceeded"):
        stage_worker.fetch(
            "fixture", "embeddings_train/demo.parquet", 4, tmp_path / "long"
        )
