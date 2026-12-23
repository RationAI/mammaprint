import base64
import gzip
import json
import subprocess
from types import SimpleNamespace

import pytest
import torch
from hydra import compose, initialize_config_dir
from omegaconf import OmegaConf

from ml.data import DataModule, SingleScaleDataset
from ml.models import MammaprintModule
from ml.models.aggregators import AttentionMIL, MeanPool
from ml.models.aggregators.mean_layernorm import LayerNormMeanPool
from ml.models.encoders import IdentityEncoder
from ml.models.heads import LinearHead
from scripts.ml import render_mp_mil_1_layernorm_mean_jobs as jobs


DIM = 6


@pytest.fixture
def bag():
    generator = torch.Generator().manual_seed(0)
    scale = torch.logspace(-1, 2, DIM)
    return torch.randn(40, DIM, generator=generator) * scale + 3


def uniform_attention():
    """Attention pooling whose weights are uniform and whose norm is trained."""
    attention = AttentionMIL(DIM, attention_dim=4)
    with torch.no_grad():
        attention.attention_weights.weight.zero_()
        attention.attention_weights.bias.zero_()
        attention.norm.weight.uniform_(0.5, 2)
        attention.norm.bias.uniform_(-1, 1)
    return attention


def test_control_equals_attention_with_uniform_weights_and_raw_mean_does_not(bag):
    attention = uniform_attention()
    control = LayerNormMeanPool(DIM)
    control.norm.load_state_dict(attention.norm.state_dict())

    pooled, weights = attention(bag)
    torch.testing.assert_close(weights, torch.full((40,), 1 / 40))
    torch.testing.assert_close(control(bag)[0], pooled)
    assert control(bag)[1] is None
    # The original comparison: even with uniform weights the two arms differ.
    assert not torch.allclose(MeanPool(DIM)(bag)[0], pooled, atol=0.1)


def test_existing_aggregators_and_their_checkpoint_keys_are_unchanged(bag):
    assert torch.equal(MeanPool(DIM)(bag)[0], bag.mean(dim=0))
    assert list(MeanPool(DIM).state_dict()) == []
    assert list(AttentionMIL(DIM).state_dict()) == [
        "norm.weight",
        "norm.bias",
        "attention_v.weight",
        "attention_v.bias",
        "attention_u.weight",
        "attention_u.bias",
        "attention_weights.weight",
        "attention_weights.bias",
    ]
    assert list(LayerNormMeanPool(DIM).state_dict()) == ["norm.weight", "norm.bias"]


def test_control_keeps_the_seeded_head_and_random_state_of_the_mean_arm():
    def build(pool):
        torch.manual_seed(0)
        pool(DIM)
        head = LinearHead(DIM)
        return head.linear.weight, torch.get_rng_state()

    for expected, actual in zip(build(MeanPool), build(LayerNormMeanPool), strict=True):
        assert torch.equal(expected, actual)


def test_mean_cache_refuses_the_control(monkeypatch):
    prepared = []
    monkeypatch.setattr(
        SingleScaleDataset, "prepare_mean_cache", lambda self: prepared.append(self)
    )
    dataset = SingleScaleDataset.__new__(SingleScaleDataset)

    def prepare(pool):
        module = MammaprintModule(IdentityEncoder(DIM), pool(DIM), LinearHead(DIM))
        trainer = SimpleNamespace(lightning_module=module)
        DataModule._prepare_mean_cache(SimpleNamespace(trainer=trainer), dataset)

    prepare(MeanPool)
    assert prepared == [dataset]
    with pytest.raises(ValueError, match="cache_bag_means requires"):
        prepare(LayerNormMeanPool)


def training_overrides(job):
    spec = json.loads(
        job["spec"]["template"]["spec"]["containers"][0]["args"][3].replace("$$", "$")
    )
    assert [run["id"] for run in spec["runs"]] == ["seed-0", "seed-1", "seed-2"]
    argv = spec["runs"][0]["argv"]
    return [value for value in argv[6:] if not value.startswith("hydra.")]


@pytest.mark.parametrize(
    ("name", "commit", "gpu"),
    [
        ("mp-h1-l1-mil-1-layernorm-mean-r2", jobs.H1_SOURCE, "mig-1g.10gb"),
        ("mp-l1-encoder-mask-mil-1-v2-layernorm-mean", jobs.SOURCE, "mig-2g.20gb"),
        ("mp-l1-encoder-mask-mil-1-h0-layernorm-mean", jobs.SOURCE, "mig-2g.20gb"),
    ],
)
def test_job_policy_and_committed_manifest(name, commit, gpu):
    job = jobs.render(name)
    committed = jobs.EVIDENCE / f"{name}.job.json"
    assert committed.read_text() == json.dumps(job, indent=2) + "\n"

    assert len(job["metadata"]["name"]) <= 61
    assert "ephemeral-storage" not in json.dumps(job)
    assert "activeDeadlineSeconds" not in json.dumps(job)
    pod = job["spec"]["template"]["spec"]
    assert {"name": "scratch", "emptyDir": {}} in pod["volumes"]
    container = pod["containers"][0]
    assert container["args"][2] == commit
    for resources in container["resources"].values():
        assert [key for key in resources if key.startswith("nvidia.com/")] == [
            f"nvidia.com/{gpu}"
        ]


@pytest.mark.parametrize("name", list(jobs.JOBS))
def test_patched_source_changes_only_the_aggregator(name, tmp_path, monkeypatch):
    job = jobs.render(name)
    args = job["spec"]["template"]["spec"]["containers"][0]["args"]
    archive = subprocess.run(
        ["git", "archive", args[2], "configs", "ml/models/aggregators"],
        cwd=jobs.ROOT,
        capture_output=True,
        check=True,
    ).stdout
    subprocess.run(["tar", "-x", "-C", str(tmp_path)], input=archive, check=True)
    patch = gzip.decompress(base64.b64decode(args[jobs.OVERLAY_ARGUMENT]))
    subprocess.run(["git", "apply"], cwd=tmp_path, input=patch, check=True)
    for path in jobs.CONTROL_FILES:
        assert (tmp_path / path).read_bytes() == (jobs.ROOT / path).read_bytes()

    for key in ("RUN_DIR", "BATCH_ID", "RUN_ID", "ATTEMPT_ID", "EXECUTION_ID"):
        monkeypatch.setenv(f"TRAIN_{key}", key)
    overrides = training_overrides(job)
    original = [
        jobs.POOLING if value == "ml/aggregator=mean_layernorm" else value
        for value in overrides
    ]
    assert original != overrides
    with initialize_config_dir(str(tmp_path / "configs"), version_base=None):
        control, mean = (
            OmegaConf.to_container(compose("ml", overrides=value), resolve=True)
            for value in (overrides, original)
        )
    target = "ml.models.aggregators.mean_layernorm.LayerNormMeanPool"
    assert control["ml"]["aggregator"]["_target_"] == target
    assert mean["ml"]["aggregator"].pop("_target_") == "ml.models.aggregators.MeanPool"
    control["ml"]["aggregator"].pop("_target_")
    for config in (control, mean):
        config["metadata"]["hyperparameters"].pop("aggregator")
    assert control == mean


def test_renderer_refuses_a_missing_control(monkeypatch):
    monkeypatch.setattr(jobs, "CONTROL_FILES", ("ml/models/aggregators/absent.py",))
    with pytest.raises(FileNotFoundError):
        jobs.render("mp-h1-l1-mil-1-layernorm-mean-r2")


def test_renderer_refuses_missing_or_pending_embeddings(monkeypatch):
    name = "mp-h1-l1-mil-1-layernorm-mean-r2"
    spec = jobs.JOBS[name]
    pending = tuple(
        value.replace("859fac2062e84837b3c2cbe66d4c165a", "<run_id>")
        for value in spec["overrides"]
    )
    assert pending != spec["overrides"]
    monkeypatch.setitem(jobs.JOBS, name, {**spec, "overrides": pending})
    with pytest.raises(ValueError, match="unpublished embedding split"):
        jobs.render(name)

    monkeypatch.setitem(jobs.JOBS, name, jobs.encoder_job("absent_card", 2560))
    with pytest.raises(SystemExit):
        jobs.render(name)
