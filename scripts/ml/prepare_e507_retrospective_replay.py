"""Verify E507 frozen heads and print the deferred test replay input scope.

Reads only the sealed development freeze, the sealed E503 reference and the dataset
cards. It opens no test features, outcomes or archives.
"""

import argparse
import json
from pathlib import Path

import numpy as np
import yaml

from scripts.ml.e147_cluster_feature_contract import sealed


ROOT = Path(__file__).resolve().parents[2]
CARDS = {
    "l2": "configs/data/embedded/cancer_mask_5/l2.yaml",
    "h1": "configs/data/embedded/cancer_mask_5_h_optimus_1/l1.yaml",
}
WIDTHS = {"l2": 2560, "h1": 1536}
LEGACY_SCOPE = "development_training_only_head_freeze"
METADATA_FREE_SCOPE = "development_training_only_metadata_free_head_freeze"
ATOL = 1e-10


def scaled_e503(weights, reference, label):
    """Require that a stacker head is one scalar multiple of the E503 affine weights."""
    scale = float(weights @ reference / (reference @ reference))
    if not np.allclose(weights, scale * reference, rtol=0, atol=ATOL):
        raise ValueError(f"The {label} head is not a scaling of the E503 H1 affine")
    return scale


def prepare(frozen, frozen_sha, reference, reference_sha):
    freeze = json.loads(sealed(frozen / "manifest.json", frozen_sha).read_bytes())
    e503 = json.loads(sealed(reference / "manifest.json", reference_sha).read_bytes())
    scope = freeze.get("scope")
    if (
        freeze.get("experiment") != "E511"
        or scope not in {LEGACY_SCOPE, METADATA_FREE_SCOPE}
        or freeze.get("training_slides") != 1428
        or freeze.get("test_rows_opened") != 0
        or freeze.get("external_rows_opened") != 0
        or freeze.get("alpha_l2_raw") != 100
        or freeze.get("alpha_h1_normalized") != 1.0
        or freeze["sources"]["e503_manifest_sha256"] != reference_sha
        or e503.get("experiment") != "E503"
        or e503.get("normalized_ridge_alpha") != 1.0
        or e503.get("test_rows_opened") != 0
        or e503["artifacts"]["reference-head.npz"]
        != freeze["sources"]["e503_head_sha256"]
    ):
        raise ValueError(
            "The E511 raw heads and E503 reference do not share the frozen development lineage"
        )
    metadata_free = scope == METADATA_FREE_SCOPE
    if metadata_free and freeze.get("metadata_inputs") != "none":
        raise ValueError("A metadata-free freeze must declare that it uses no metadata")
    bundle = sealed(frozen / "three-arm-heads.npz", freeze["head_bundle_sha256"])
    h1 = sealed(
        reference / "reference-head.npz", e503["artifacts"]["reference-head.npz"]
    )
    stacker_scales = {}
    with (
        np.load(bundle, allow_pickle=False) as heads,
        np.load(h1, allow_pickle=False) as e503_head,
    ):
        for name, width in WIDTHS.items():
            weights, intercept = heads[f"{name}_weights"], heads[f"{name}_intercept"]
            if (
                weights.shape != (width,)
                or intercept.shape != ()
                or not (np.isfinite(weights).all() and np.isfinite(intercept))
            ):
                raise ValueError(
                    "A frozen two-arm affine head differs from its expected shape"
                )
        reference_weights = e503_head["weights"]
        if metadata_free:
            # The freeze stores the stacker composed with the E503 affine.
            for name in ("h1", "h1_fcos"):
                stacker_scales[name] = scaled_e503(
                    heads[f"{name}_weights"], reference_weights, name
                )
        elif not (
            np.array_equal(heads["h1_weights"], reference_weights)
            and np.array_equal(heads["h1_intercept"], e503_head["intercept"])
        ):
            raise ValueError(
                "The E511 H1 affine head differs from the original E503 head"
            )
    cards = {
        name: {
            "card": path,
            "test_uri": yaml.safe_load((ROOT / path).read_text())["uris"]["test"],
        }
        for name, path in CARDS.items()
    }
    if any(
        not entry["test_uri"].startswith("mlflow-artifacts:/")
        for entry in cards.values()
    ):
        raise ValueError("An expected historical test publication URI is missing")
    return {
        "experiment": "E507",
        "status": "deferred_frozen_heads_verified",
        "scope": "historical_internal_test_retrospective_only",
        "test_features_or_outcomes_opened": False,
        "freeze_scope": scope,
        "frozen_heads_sha256": freeze["head_bundle_sha256"],
        "frozen_manifest_sha256": frozen_sha,
        "e503_manifest_sha256": reference_sha,
        "e503_head_sha256": e503["artifacts"]["reference-head.npz"],
        "stacker_scale_on_e503_weights": stacker_scales,
        "arms": cards,
        "paired_eligible_roster_verified": False,
        "test_pooling_worker_available": False,
        "missing_inputs": [
            "approved common test roster with original family and assay linkage",
            "verified paired CM5 source coverage and two-arm input manifest",
            "test-split CM5 mean pooling worker (the E90 pooler refuses test archives)",
            "FCOS density for the test bags, if the metadata-free H1 plus density arm is read",
        ],
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--e511-freeze", type=Path, required=True)
    parser.add_argument("--e511-manifest-sha256", required=True)
    parser.add_argument("--e503-freeze", type=Path, required=True)
    parser.add_argument("--e503-manifest-sha256", required=True)
    args = parser.parse_args()
    print(
        json.dumps(
            prepare(
                args.e511_freeze,
                args.e511_manifest_sha256,
                args.e503_freeze,
                args.e503_manifest_sha256,
            ),
            indent=2,
        )
    )


if __name__ == "__main__":
    main()
