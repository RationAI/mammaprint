import json
import subprocess
import sys
from argparse import Namespace
from unittest.mock import patch

import pytest

from scripts.preprocessing import run_l1_dataset_a40 as renderer


def arguments(encoder="h_optimus_0", dataset="tissue_only"):
    return Namespace(
        source_commit="a" * 40,
        context="kubas-cluster",
        namespace="rationai-jobs-ns",
        job_name="mammaprint-l1-h0-tissue-a40",
        run_id=None,
        tissue_preparation_run_id=None,
        encoder=encoder,
        encoder_revision="b" * 40,
        dataset=dataset,
        selection_run_id="c" * 32,
        selection_digest="d" * 64,
        batch_size=64,
        workers=8,
        image="cerit.io/rationai/base@sha256:" + "e" * 64,
    )


@pytest.mark.parametrize("encoder", ["h_optimus_0", "h_optimus_1"])
@pytest.mark.parametrize("dataset", ["cancer_mask_5", "tissue_only"])
def test_reembedding_job_pins_encoder_source_resources_and_read_only_inputs(
    encoder, dataset
):
    args = arguments(encoder, dataset)
    patch_bytes = b"diff --git a/preprocessing/reembed_l1_dataset.py b/preprocessing/reembed_l1_dataset.py\n"
    with patch.object(
        renderer.subprocess, "check_output", return_value=patch_bytes
    ) as git:
        manifest = renderer.job(args)
    assert manifest["metadata"]["namespace"] == "rationai-jobs-ns"
    assert (
        manifest["metadata"]["annotations"]["mammaprint/cluster-context"]
        == "kubas-cluster"
    )
    pod = manifest["spec"]["template"]["spec"]
    assert pod["nodeSelector"] == {"nvidia.com/gpu.product": "NVIDIA-A40"}
    (container,) = pod["containers"]
    resources = container["resources"]
    assert resources["requests"] == resources["limits"]
    assert resources["limits"] == {
        "cpu": "24",
        "memory": "64Gi",
        "ephemeral-storage": "40Gi",
        "nvidia.com/gpu": 1,
    }
    assert container["image"] == args.image
    assert all(
        mount["readOnly"]
        for mount in container["volumeMounts"]
        if mount["mountPath"].startswith("/mnt/")
    )
    assert {env["name"]: env.get("valueFrom") for env in container["env"]}[
        "HF_TOKEN"
    ] == {"secretKeyRef": {"name": "huggingface-secret", "key": "token"}}
    script = container["command"][2]
    assert f"--encoder {encoder}" in script
    assert f"--dataset {dataset}" in script
    assert f"--encoder-revision {args.encoder_revision}" in script
    assert f"--selection-run-id {args.selection_run_id}" in script
    assert f"--selection-digest {args.selection_digest}" in script
    assert "--batch-size 64" in script
    assert "preprocessing/reembed_l1_dataset.py" in git.call_args.args[0]
    assert "preprocessing/tile_encoders.py" in git.call_args.args[0]
    subprocess.run(["bash", "-n"], input=script, text=True, check=True)


def test_renderer_rejects_missing_or_misleading_optimus_scope():
    args = arguments()
    args.selection_digest = None
    with pytest.raises(ValueError, match="Optimus requires"):
        renderer.job(args)
    args = arguments()
    args.encoder_revision = renderer.REVISION[:8]
    with pytest.raises(ValueError, match="model commit"):
        renderer.job(args)
    args = arguments()
    args.tissue_preparation_run_id = "missing-only"
    with pytest.raises(ValueError, match="missing-only"):
        renderer.job(args)


def test_historical_renderer_still_uses_virchow2_worker():
    args = arguments("virchow2", None)
    args.selection_run_id = args.selection_digest = None
    args.encoder_revision = renderer.REVISION
    args.batch_size = 1024
    with patch.object(
        renderer.subprocess,
        "check_output",
        return_value=b"diff --git a/preprocessing/create_l1_dataset.py b/preprocessing/create_l1_dataset.py\n",
    ):
        manifest = renderer.job(args)
    script = manifest["spec"]["template"]["spec"]["containers"][0]["command"][2]
    assert "preprocessing.create_l1_dataset" in script
    assert "--batch-size 1024" in script
    assert "preprocessing.reembed_l1_dataset" not in script


@pytest.mark.parametrize("dataset", ["cancer_mask_5", "tissue_only"])
def test_h100_selector_and_startup_check_match_requested_gpu(dataset):
    args = arguments("h_optimus_1", dataset)
    args.gpu = "H100"
    args.job_name = f"mammaprint-l1-h1-{dataset}-h100"
    with patch.object(
        renderer.subprocess,
        "check_output",
        return_value=b"diff --git a/preprocessing/reembed_l1_dataset.py b/preprocessing/reembed_l1_dataset.py\n",
    ):
        manifest = renderer.job(args)
    pod = manifest["spec"]["template"]["spec"]
    assert pod["nodeSelector"] == {"nvidia.com/gpu.product": "NVIDIA-H100-NVL"}
    (container,) = pod["containers"]
    script = container["command"][2]
    assert "Expected H100" in script
    assert "Expected A40" not in script
    assert container["resources"]["limits"]["nvidia.com/gpu"] == 1
    assert "--batch-size 64" in script
    subprocess.run(["bash", "-n"], input=script, text=True, check=True)


def test_local_token_manifest_contains_only_dedicated_secret_reference():
    args = arguments()
    args.hf_secret_name = args.job_name + "-hf"
    with patch.object(
        renderer.subprocess,
        "check_output",
        return_value=b"diff --git a/preprocessing/reembed_l1_dataset.py b/preprocessing/reembed_l1_dataset.py\n",
    ):
        manifest = renderer.job(args)
    (container,) = manifest["spec"]["template"]["spec"]["containers"]
    (hf_env,) = [item for item in container["env"] if item["name"] == "HF_TOKEN"]
    assert hf_env == {
        "name": "HF_TOKEN",
        "valueFrom": {"secretKeyRef": {"name": args.hf_secret_name, "key": "token"}},
    }


@pytest.mark.parametrize("submit", [False, True])
def test_cli_local_token_mode_never_uses_legacy_submission(submit, capsys):
    argv = [
        "run_l1_dataset_a40",
        "--source-commit",
        "a" * 40,
        "--job-name",
        "local-token-test",
        "--encoder",
        "h_optimus_0",
        "--encoder-revision",
        "b" * 40,
        "--dataset",
        "tissue_only",
        "--selection-run-id",
        "c" * 32,
        "--selection-digest",
        "d" * 64,
        "--hf-token-env",
        "HF_TOKEN",
    ]
    if submit:
        argv.append("--submit")
    patch_bytes = b"diff --git a/preprocessing/reembed_l1_dataset.py b/preprocessing/reembed_l1_dataset.py\n"
    with (
        patch.object(sys, "argv", argv),
        patch.object(
            renderer.subprocess,
            "check_output",
            side_effect=["a" * 40 + "\n", patch_bytes],
        ),
        patch.object(renderer.subprocess, "run") as legacy_submit,
        patch(
            "scripts.preprocessing.hf_job_auth.submit_with_local_token"
        ) as local_submit,
    ):
        renderer.main()
    legacy_submit.assert_not_called()
    if submit:
        local_submit.assert_called_once()
        args, manifest = local_submit.call_args.args
        assert args.hf_token_env == "HF_TOKEN"
        assert args.hf_secret_name == "local-token-test-hf"
    else:
        local_submit.assert_not_called()
        manifest = json.loads(capsys.readouterr().out)
    env = manifest["spec"]["template"]["spec"]["containers"][0]["env"]
    assert (
        next(item for item in env if item["name"] == "HF_TOKEN")["valueFrom"][
            "secretKeyRef"
        ]["name"]
        == "local-token-test-hf"
    )


@pytest.mark.parametrize("encoder", ["midnight_12k", "midnight_12k_spectra"])
def test_midnight_job_adds_transformers_and_omits_storage_limits(encoder):
    args = arguments(encoder, "cancer_mask_5")
    args.memory = "96Gi"
    patch_bytes = b"diff --git a/preprocessing/reembed_l1_dataset.py b/preprocessing/reembed_l1_dataset.py\n"
    with patch.object(renderer.subprocess, "check_output", return_value=patch_bytes):
        manifest = renderer.job(args)
    spec = manifest["spec"]
    assert "activeDeadlineSeconds" not in spec
    pod = spec["template"]["spec"]
    (container,) = pod["containers"]
    assert container["resources"]["requests"] == container["resources"]["limits"]
    assert container["resources"]["limits"] == {
        "cpu": "24",
        "memory": "96Gi",
        "nvidia.com/gpu": 1,
    }
    volumes = {volume["name"]: volume for volume in pod["volumes"]}
    assert volumes["scratch"]["emptyDir"] == {}
    script = container["command"][2]
    assert (
        "--with transformers==4.57.6 python -m preprocessing.reembed_l1_dataset"
        in script
    )
    assert f"--encoder {encoder}" in script
    subprocess.run(["bash", "-n"], input=script, text=True, check=True)


def test_optimus_job_keeps_historical_resources_and_has_no_transformers():
    args = arguments("h_optimus_1", "cancer_mask_5")
    patch_bytes = b"diff --git a/preprocessing/reembed_l1_dataset.py b/preprocessing/reembed_l1_dataset.py\n"
    with patch.object(renderer.subprocess, "check_output", return_value=patch_bytes):
        manifest = renderer.job(args)
    pod = manifest["spec"]["template"]["spec"]
    volumes = {volume["name"]: volume for volume in pod["volumes"]}
    assert volumes["scratch"]["emptyDir"] == {"sizeLimit": "32Gi"}
    assert "transformers" not in pod["containers"][0]["command"][2]


def test_memory_option_is_validated():
    args = arguments("midnight_12k", "cancer_mask_5")
    args.memory = "lots"
    with pytest.raises(ValueError, match="--memory"):
        renderer.job(args)
