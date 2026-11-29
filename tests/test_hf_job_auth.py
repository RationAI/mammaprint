import base64
import json
import logging
from argparse import Namespace
from contextlib import nullcontext
from types import SimpleNamespace
from unittest.mock import Mock, patch

import pytest

from scripts.preprocessing.hf_job_auth import submit_with_local_token


def inputs():
    args = Namespace(
        hf_token_env="HF_TOKEN",
        hf_secret_name="test-job-hf",
        encoder="h_optimus_0",
        context="target-context",
        namespace="target-namespace",
        job_name="test-job",
    )
    job = {
        "metadata": {"name": args.job_name, "namespace": args.namespace},
        "spec": {
            "template": {
                "spec": {
                    "containers": [
                        {
                            "env": [
                                {
                                    "name": "HF_TOKEN",
                                    "valueFrom": {
                                        "secretKeyRef": {
                                            "name": args.hf_secret_name,
                                            "key": "token",
                                        }
                                    },
                                }
                            ]
                        }
                    ]
                }
            }
        },
    }
    return args, job


def allowed():
    return {
        "credential_valid": True,
        "models": [{"model": "bioptimus/H-optimus-0", "authorized": True}],
    }


def test_exported_token_is_passed_only_in_secret_request(capsys):
    args, job = inputs()
    core, batch = Mock(), Mock()
    batch.create_namespaced_job.return_value = SimpleNamespace(
        metadata=SimpleNamespace(uid="job-uid")
    )
    with (
        patch.dict("os.environ", {"HF_TOKEN": "private-test-credential"}),
        patch(
            "scripts.preprocessing.hf_job_auth.check_access", return_value=allowed()
        ) as check,
        patch("scripts.preprocessing.hf_job_auth.config.load_kube_config") as load,
        patch("scripts.preprocessing.hf_job_auth.client.ApiClient"),
        patch("scripts.preprocessing.hf_job_auth.client.CoreV1Api", return_value=core),
        patch(
            "scripts.preprocessing.hf_job_auth.client.BatchV1Api", return_value=batch
        ),
    ):
        submit_with_local_token(args, job)
    check.assert_called_once_with("private-test-credential", ["bioptimus/H-optimus-0"])
    load.assert_called_once_with(context="target-context")
    secret = core.create_namespaced_secret.call_args.kwargs["body"]
    assert secret.string_data == {"token": "private-test-credential"}
    assert secret.immutable
    assert secret.metadata.name == "test-job-hf"
    assert (
        core.create_namespaced_secret.call_args.kwargs["namespace"]
        == "target-namespace"
    )
    assert batch.create_namespaced_job.call_args.kwargs["body"] == job
    assert (
        core.patch_namespaced_secret.call_args.kwargs["body"]["metadata"][
            "ownerReferences"
        ][0]["uid"]
        == "job-uid"
    )
    assert "private-test-credential" not in json.dumps(job)
    assert "private-test-credential" not in capsys.readouterr().out


def test_missing_local_token_never_falls_back_to_cluster_secret():
    args, job = inputs()
    with (
        patch.dict("os.environ", {}, clear=True),
        patch("scripts.preprocessing.hf_job_auth.check_access") as check,
        patch("scripts.preprocessing.hf_job_auth.config.load_kube_config") as load,
    ):
        with pytest.raises(ValueError, match="Export HF_TOKEN"):
            submit_with_local_token(args, job)
        check.assert_not_called()
        load.assert_not_called()


def test_denied_local_token_creates_no_cluster_resources():
    args, job = inputs()
    report = {"credential_valid": True, "models": [{"authorized": False}]}
    with (
        patch.dict("os.environ", {"HF_TOKEN": "private-test-credential"}),
        patch("scripts.preprocessing.hf_job_auth.check_access", return_value=report),
        patch("scripts.preprocessing.hf_job_auth.config.load_kube_config") as load,
    ):
        with pytest.raises(ValueError, match="nothing was submitted"):
            submit_with_local_token(args, job)
        load.assert_not_called()


@pytest.mark.parametrize("stage", ["secret", "job"])
def test_api_failure_is_sanitized_and_does_not_delete_ambiguous_submission(
    capsys, stage
):
    args, job = inputs()
    core, batch = Mock(), Mock()
    error = RuntimeError("private-test-credential")
    error.status = 409
    if stage == "secret":
        core.create_namespaced_secret.side_effect = error
    else:
        batch.create_namespaced_job.side_effect = error
    with (
        patch.dict("os.environ", {"HF_TOKEN": "private-test-credential"}),
        patch("scripts.preprocessing.hf_job_auth.check_access", return_value=allowed()),
        patch("scripts.preprocessing.hf_job_auth.config.load_kube_config"),
        patch("scripts.preprocessing.hf_job_auth.client.ApiClient"),
        patch("scripts.preprocessing.hf_job_auth.client.CoreV1Api", return_value=core),
        patch(
            "scripts.preprocessing.hf_job_auth.client.BatchV1Api", return_value=batch
        ),
        pytest.raises(RuntimeError) as caught,
    ):
        submit_with_local_token(args, job)
    assert "private-test-credential" not in str(caught.value)
    assert "private-test-credential" not in capsys.readouterr().out
    core.delete_namespaced_secret.assert_not_called()
    core.patch_namespaced_secret.assert_not_called()
    if stage == "secret":
        batch.create_namespaced_job.assert_not_called()


def test_wrong_manifest_target_is_rejected_before_token_use():
    args, job = inputs()
    job["metadata"]["namespace"] = "other-namespace"
    with patch("scripts.preprocessing.hf_job_auth.check_access") as check:
        with pytest.raises(ValueError, match="target"):
            submit_with_local_token(args, job)
        check.assert_not_called()


@pytest.mark.parametrize("fail", [False, True])
def test_secret_response_debug_logging_is_suppressed_and_restored(caplog, fail):
    args, job = inputs()
    core, batch = Mock(), Mock()
    batch.create_namespaced_job.return_value = SimpleNamespace(
        metadata=SimpleNamespace(uid="job-uid")
    )
    token = "private-test-credential"
    encoded = base64.b64encode(token.encode()).decode()
    logger = logging.getLogger("kubernetes.client.rest")
    original_disabled = logger.disabled

    def create_secret(**_):
        logger.debug("response body: %s %s", token, encoded)
        if fail:
            raise RuntimeError(token)

    core.create_namespaced_secret.side_effect = create_secret
    with (
        caplog.at_level(logging.DEBUG, logger="kubernetes.client.rest"),
        patch.dict("os.environ", {"HF_TOKEN": token}),
        patch("scripts.preprocessing.hf_job_auth.check_access", return_value=allowed()),
        patch("scripts.preprocessing.hf_job_auth.config.load_kube_config"),
        patch("scripts.preprocessing.hf_job_auth.client.ApiClient"),
        patch("scripts.preprocessing.hf_job_auth.client.CoreV1Api", return_value=core),
        patch(
            "scripts.preprocessing.hf_job_auth.client.BatchV1Api", return_value=batch
        ),
        pytest.raises(RuntimeError) if fail else nullcontext(),
    ):
        submit_with_local_token(args, job)
    assert logger.disabled == original_disabled
    assert token not in caplog.text
    assert encoded not in caplog.text
