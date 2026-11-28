import json
from argparse import Namespace
from unittest.mock import patch

import pytest

from scripts.preprocessing.run_resolution_embeddings import _benchmark, _compare


def test_profile_renderer_passes_encoder_without_execution(tmp_path, capsys):
    args = Namespace(
        batch_size=64,
        workers=2,
        series="optimus",
        precision="fp32",
        manifest=tmp_path / "manifest.json",
        output=tmp_path / "embed",
        encoder="h_optimus_1",
        encoder_revision="a" * 40,
        runtime_id="pinned-runtime",
        prefetch=2,
        slides=["sample"],
        stage_dir=None,
        execute=False,
    )
    with patch("subprocess.run") as run:
        assert _benchmark(args) == 0
        run.assert_not_called()
    assert "--encoder h_optimus_1" in capsys.readouterr().out


def test_precision_comparison_rejects_different_models_with_same_revision(tmp_path):
    roots = [tmp_path / "fp32", tmp_path / "bf16"]
    for index, root in enumerate(roots):
        root.mkdir()
        (root / "run.json").write_text(
            json.dumps(
                {
                    "encoder": f"h_optimus_{index}",
                    "model_id": f"bioptimus/H-optimus-{index}",
                    "feature_dim": 1536,
                }
            )
        )
    with pytest.raises(ValueError, match="same tiles, encoder"):
        _compare(*roots)
