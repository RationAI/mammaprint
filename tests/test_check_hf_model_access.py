import json
from types import SimpleNamespace
from unittest.mock import Mock, patch

import pytest

from scripts.preprocessing.check_hf_model_access import main


def test_reports_model_specific_access_without_printing_token(capsys):
    api = Mock()
    api.whoami.return_value = {
        "name": "test-account",
        "auth": {"accessToken": {"role": "read"}},
    }
    error = RuntimeError("sensitive-test-token")
    error.response = SimpleNamespace(status_code=403)
    api.auth_check.side_effect = [None, error]
    with (
        patch(
            "scripts.preprocessing.check_hf_model_access.get_token",
            return_value="sensitive-test-token",
        ),
        patch("scripts.preprocessing.check_hf_model_access.HfApi", return_value=api),
    ):
        assert main(["--models", "paige-ai/Virchow2", "bioptimus/H-optimus-0"]) == 1
    output = capsys.readouterr().out
    assert "sensitive-test-token" not in output
    report = json.loads(output)
    assert report["credential_valid"]
    assert report["models"][0]["authorized"]
    assert report["models"][1]["http_status"] == 403


def test_cluster_credential_requires_explicit_target():
    with patch(
        "scripts.preprocessing.check_hf_model_access.subprocess.check_output"
    ) as execute:
        with pytest.raises(SystemExit):
            main(["--models", "example/model", "--secret-name", "named-secret"])
        execute.assert_not_called()


def test_reads_named_secret_and_keeps_value_out_of_report(capsys):
    api = Mock()
    api.whoami.return_value = {"name": "test-account"}
    with (
        patch(
            "scripts.preprocessing.check_hf_model_access.subprocess.check_output",
            return_value=b'{"data":{"token":"c2Vuc2l0aXZlLXRlc3QtdG9rZW4="}}',
        ) as execute,
        patch(
            "scripts.preprocessing.check_hf_model_access.HfApi", return_value=api
        ) as factory,
    ):
        assert (
            main(
                [
                    "--models",
                    "example/model",
                    "--context",
                    "target-context",
                    "--namespace",
                    "target-ns",
                    "--secret-name",
                    "named-secret",
                ]
            )
            == 0
        )
    assert execute.call_args.args[0] == [
        "kubectl",
        "--context",
        "target-context",
        "--namespace",
        "target-ns",
        "get",
        "secret",
        "named-secret",
        "-o",
        "json",
    ]
    factory.assert_called_once_with(
        endpoint="https://huggingface.co", token="sensitive-test-token"
    )
    assert "sensitive-test-token" not in capsys.readouterr().out


def test_authentication_failure_stops_before_model_checks(capsys):
    api = Mock()
    api.whoami.side_effect = RuntimeError("sensitive-test-token")
    with (
        patch(
            "scripts.preprocessing.check_hf_model_access.get_token",
            return_value="sensitive-test-token",
        ),
        patch("scripts.preprocessing.check_hf_model_access.HfApi", return_value=api),
    ):
        assert main(["--models", "example/model"]) == 1
    assert "sensitive-test-token" not in capsys.readouterr().out
    api.auth_check.assert_not_called()
