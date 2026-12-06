"""Tests for shared MLflow-backed dataset sources."""

from pathlib import Path
from unittest.mock import call, patch

import pytest
from mlflow.entities import FileInfo
from mlflow.exceptions import MlflowException

from ml.data.datasets._sources import download_artifacts_with_retries


def test_download_artifacts_retries_only_incomplete_files(tmp_path: Path) -> None:
    destination = tmp_path / "download"
    complete = FileInfo("dataset/complete.parquet", False, 8)
    incomplete = FileInfo("dataset/incomplete.parquet", False, 8)

    def download(*, artifact_uri: str, dst_path: str) -> str:
        local_root = Path(dst_path)
        dataset = local_root / "dataset"
        dataset.mkdir(parents=True, exist_ok=True)
        if artifact_uri.endswith("/dataset"):
            (dataset / "complete.parquet").write_bytes(b"complete")
            (dataset / "incomplete.parquet").write_bytes(b"x")
            raise MlflowException("one artifact failed")
        if artifact_uri.endswith("/dataset/incomplete.parquet"):
            (dataset / "incomplete.parquet").write_bytes(b"repaired")
            return str(dataset / "incomplete.parquet")
        raise AssertionError(f"Unexpected download: {artifact_uri}")

    with (
        patch(
            "ml.data.datasets._sources.tempfile.mkdtemp",
            return_value=str(destination),
        ),
        patch(
            "ml.data.datasets._sources._list_artifacts",
            return_value=[complete, incomplete],
        ),
        patch(
            "ml.data.datasets._sources._download_artifacts",
            side_effect=download,
        ) as download_mock,
        patch("ml.data.datasets._sources.time.sleep") as sleep,
    ):
        result = download_artifacts_with_retries(
            "mlflow-artifacts:/3/run/artifacts/dataset"
        )

    assert result == destination / "dataset"
    assert (result / "complete.parquet").read_bytes() == b"complete"
    assert (result / "incomplete.parquet").read_bytes() == b"repaired"
    assert [call.kwargs["artifact_uri"] for call in download_mock.call_args_list] == [
        "mlflow-artifacts:/3/run/artifacts/dataset",
        "mlflow-artifacts:/3/run/artifacts/dataset/incomplete.parquet",
    ]
    sleep.assert_called_once_with(1.0)


def test_download_artifacts_raises_after_retries_are_exhausted(
    tmp_path: Path,
) -> None:
    error = MlflowException("still failing")
    destination = tmp_path / "download"
    with (
        patch(
            "ml.data.datasets._sources.tempfile.mkdtemp",
            return_value=str(destination),
        ),
        patch(
            "ml.data.datasets._sources._list_artifacts",
            return_value=[FileInfo("dataset/missing.parquet", False, 8)],
        ),
        patch(
            "ml.data.datasets._sources._download_artifacts",
            side_effect=error,
        ) as download,
        patch("ml.data.datasets._sources.time.sleep") as sleep,
        pytest.raises(MlflowException, match="still failing"),
    ):
        download_artifacts_with_retries(
            "mlflow-artifacts:/3/run/artifacts/dataset",
            max_retries=2,
            initial_backoff_seconds=0.25,
        )

    assert download.call_count == 3
    assert sleep.call_args_list == [call(0.25), call(0.5)]


@pytest.mark.parametrize(
    ("kwargs", "message"),
    [
        ({"max_retries": -1}, "max_retries"),
        ({"initial_backoff_seconds": -1}, "initial_backoff_seconds"),
    ],
)
def test_download_artifacts_rejects_invalid_retry_configuration(
    kwargs: dict[str, int], message: str
) -> None:
    with pytest.raises(ValueError, match=message):
        download_artifacts_with_retries("mlflow-artifacts:/dataset", **kwargs)
