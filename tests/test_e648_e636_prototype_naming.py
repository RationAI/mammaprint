"""Check prototype exemplar selection and the development-only Job envelope."""

import base64
import gzip
import json
import subprocess
from pathlib import Path
from types import SimpleNamespace
from unittest import TestCase

import numpy as np

from scripts.ml.render_e636_test_followup_jobs import (
    C16_REPLAY_TOLERANCES,
    E636_REPLAY_NODE,
)
from scripts.ml.render_e648_e636_prototype_naming_job import render
from scripts.ml.render_magnification_mask_screen_jobs import CONFIG_NAME, PAYLOAD_ENV
from scripts.ml.run_e642_e636_test_inference import ReplayMismatchError
from scripts.ml.run_e648_e636_prototype_naming import C, naming_html, select_examples
from scripts.ml.run_e649_e636_c16_prototype_naming import check_c16_replay


def test_closest_dominant_example_and_distinct_family():
    probabilities = np.zeros((4, C))
    probabilities[:, :2] = [[0.99, 0.01], [0.55, 0.45], [0.70, 0.30], [0.45, 0.55]]
    model = SimpleNamespace(
        # Preserve a row marker for the stub probabilities, with distance
        # determined by the second coordinate.
        pca=SimpleNamespace(transform=lambda values: values),
        gmm=SimpleNamespace(
            means_=np.zeros((C, 2)),
            covariances_=np.tile([1e15, 1.0], (C, 1)),
            predict_proba=lambda values: probabilities[values[:, 0].astype(int)],
        ),
    )
    selected = select_examples(
        model,
        [
            (
                "private-a",
                "family-1",
                np.array([[0, 3.0], [1, 0.4]]),
                np.array([[0, 0], [224, 0]]),
            ),
            ("private-b", "family-1", np.array([[2, 0.1]]), np.array([[0, 224]])),
            (
                "private-c",
                "family-2",
                np.array([[1, 0.2], [3, 0.01]]),
                np.array([[448, 0], [224, 224]]),
            ),
        ],
    )
    assert selected.loc[selected.prototype == 0, "slide_id"].tolist() == [
        "private-b",
        "private-c",
    ]
    assert selected.loc[selected.prototype == 1, "example"].tolist() == [1]
    html = naming_html(
        selected, dict.fromkeys(selected.index, ("image", "context")), "packet123"
    )
    assert html.count("data-prototype=") == C
    assert "e648-prototype-labels.json" in html
    assert "Show surrounding tissue" in html
    assert "private-" not in html
    assert "posterior" not in html
    c16_html = naming_html(
        selected,
        dict.fromkeys(selected.index, ("image", "context")),
        "packet16",
        components=16,
        experiment="E649",
    )
    assert c16_html.count("data-prototype=") == 16
    assert "e649-prototype-labels.json" in c16_html


def test_archived_c24_job_pins_replay_inputs():
    path = Path(
        "outputs/experiment-overview/evidence/e648-e636-prototype-naming.job.json"
    )
    inputs = check_review_job(json.loads(path.read_bytes()))
    assert len(inputs["witness"]["oof_beta"]) == 5


def test_c16_review_has_the_correct_archival_witnesses():
    archived = Path(
        "outputs/experiment-overview/evidence/e649-e636-c16-prototype-naming.job.json"
    )
    assert (
        check_review_job(json.loads(archived.read_bytes()))["expected_fit_slides"]
        == 1427
    )
    job = render(16, retry_2=True)
    path = Path(
        "outputs/experiment-overview/evidence/e649-e636-c16-prototype-naming-r2.job.json"
    )
    assert job == json.loads(path.read_bytes())
    inputs = check_review_job(job)
    assert set(inputs["witness"]) == {"validation_beta", "validation_metrics"}
    assert inputs["witness"]["validation_metrics"]["auroc"] == 0.8633106024410372
    assert inputs["replay_tolerances"] == C16_REPLAY_TOLERANCES
    assert (
        job["metadata"]["name"]
        == "mammaprint-e649-e636-c16-prototype-naming-20261214-r2"
    )


def test_c16_review_accepts_logged_drift_and_rejects_ranking_or_large_beta_drift():
    witness = {
        "validation_metrics": {"auroc": 0.86, "index_mae": 0.177},
        "validation_beta": [0.1],
    }
    nearby = {"auroc": 0.86, "index_mae": 0.177000023}
    result = check_c16_replay(nearby, [0.1000054], witness, C16_REPLAY_TOLERANCES)
    np.testing.assert_allclose(result["validation_beta_max_abs_delta"], 5.4e-6)
    with TestCase().assertRaisesRegex(ReplayMismatchError, "coefficients"):
        check_c16_replay(nearby, [0.1002], witness, C16_REPLAY_TOLERANCES)
    with TestCase().assertRaisesRegex(ReplayMismatchError, "metrics"):
        check_c16_replay(
            nearby | {"auroc": 0.861}, [0.1], witness, C16_REPLAY_TOLERANCES
        )


def check_review_job(job):
    pod = job["spec"]["template"]["spec"]
    assert E636_REPLAY_NODE in json.dumps(pod["affinity"])
    assert (
        "activeDeadlineSeconds" not in job["spec"]
        and "activeDeadlineSeconds" not in pod
    )
    assert all(
        volume["emptyDir"] == {} for volume in pod["volumes"] if "emptyDir" in volume
    )
    container = pod["containers"][0]
    assert container["resources"]["requests"] == {"cpu": "4", "memory": "16Gi"}
    assert all(
        mount["readOnly"]
        for mount in container["volumeMounts"]
        if mount["mountPath"].startswith(("/mnt/", "/fit-input/"))
    )
    env = {row["name"]: row["value"] for row in container["env"]}
    encoded = "".join(
        env[key] for key in sorted(env) if key.startswith(f"{PAYLOAD_ENV}_")
    )
    payload = json.loads(gzip.decompress(base64.b64decode(encoded)))
    inputs = json.loads(payload[CONFIG_NAME])
    assert set(inputs["archive"]["uris"]) == {"train", "val"}
    assert inputs["expected_fit_slides"] == 1427
    assert "test" not in inputs and "inference_directory" not in inputs
    subprocess.run(["bash", "-n"], input=container["args"][0], text=True, check=True)
    return inputs
