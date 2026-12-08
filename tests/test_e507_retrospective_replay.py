import hashlib
import io
import json

import numpy as np
import pytest

from scripts.ml import prepare_e507_retrospective_replay as prepare


def sha(raw):
    return hashlib.sha256(raw).hexdigest()


def npz_bytes(**arrays):
    buffer = io.BytesIO()
    np.savez(buffer, **arrays)
    return buffer.getvalue()


def stage(tmp_path, *, scope, scale=1.0, tamper=False):
    rng = np.random.default_rng(0)
    e503_weights = rng.normal(size=1536)
    e503_intercept = np.float64(0.1)
    reference = tmp_path / "e503"
    reference.mkdir()
    head = npz_bytes(weights=e503_weights, intercept=e503_intercept)
    (reference / "reference-head.npz").write_bytes(head)
    e503 = json.dumps(
        {
            "experiment": "E503",
            "normalized_ridge_alpha": 1.0,
            "test_rows_opened": 0,
            "artifacts": {"reference-head.npz": sha(head)},
        }
    ).encode()
    (reference / "manifest.json").write_bytes(e503)
    metadata_free = scope == prepare.METADATA_FREE_SCOPE
    arrays = {
        "l2_weights": rng.normal(size=2560),
        "l2_intercept": np.float64(0.0),
        "h1_weights": e503_weights * (scale if metadata_free else 1.0),
        "h1_intercept": e503_intercept * (scale if metadata_free else 1.0),
    }
    if metadata_free:
        arrays |= {
            "h1_fcos_weights": e503_weights * 0.9 + (0.5 if tamper else 0.0),
            "h1_fcos_intercept": np.float64(0.0),
            "h1_fcos_log_density_weight": np.float64(0.1),
        }
    frozen = tmp_path / "freeze"
    frozen.mkdir()
    bundle = npz_bytes(**arrays)
    (frozen / "three-arm-heads.npz").write_bytes(bundle)
    manifest = {
        "experiment": "E511",
        "scope": scope,
        "training_slides": 1428,
        "test_rows_opened": 0,
        "external_rows_opened": 0,
        "alpha_l2_raw": 100,
        "alpha_h1_normalized": 1.0,
        "head_bundle_sha256": sha(bundle),
        "sources": {
            "e503_manifest_sha256": sha(e503),
            "e503_head_sha256": sha(head),
        },
    }
    if metadata_free:
        manifest["metadata_inputs"] = "none"
    raw = json.dumps(manifest).encode()
    (frozen / "manifest.json").write_bytes(raw)
    return frozen, sha(raw), reference, sha(e503)


def test_legacy_freeze_requires_the_exact_e503_head(tmp_path):
    result = prepare.prepare(*stage(tmp_path, scope=prepare.LEGACY_SCOPE))
    assert result["test_features_or_outcomes_opened"] is False
    assert result["paired_eligible_roster_verified"] is False
    assert result["test_pooling_worker_available"] is False
    assert set(result["arms"]) == {"l2", "h1"}
    assert all(
        entry["test_uri"].startswith("mlflow-artifacts:/")
        for entry in result["arms"].values()
    )


def test_metadata_free_freeze_must_scale_the_e503_head(tmp_path):
    result = prepare.prepare(
        *stage(tmp_path, scope=prepare.METADATA_FREE_SCOPE, scale=1.7)
    )
    assert result["freeze_scope"] == prepare.METADATA_FREE_SCOPE
    assert result["stacker_scale_on_e503_weights"]["h1"] == pytest.approx(1.7)
    assert result["stacker_scale_on_e503_weights"]["h1_fcos"] == pytest.approx(
        0.9, abs=0.1
    )


def test_unrelated_stacker_head_is_refused(tmp_path):
    with pytest.raises(ValueError, match="scaling of the E503"):
        prepare.prepare(
            *stage(tmp_path, scope=prepare.METADATA_FREE_SCOPE, tamper=True)
        )


def test_opened_test_rows_are_refused(tmp_path):
    frozen, _, reference, reference_sha = stage(
        tmp_path, scope=prepare.LEGACY_SCOPE
    )
    manifest = json.loads((frozen / "manifest.json").read_bytes())
    manifest["test_rows_opened"] = 1
    raw = json.dumps(manifest).encode()
    (frozen / "manifest.json").write_bytes(raw)
    with pytest.raises(ValueError, match="frozen development lineage"):
        prepare.prepare(frozen, sha(raw), reference, reference_sha)
