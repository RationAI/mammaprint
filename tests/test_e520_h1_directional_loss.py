import base64
import gzip
import hashlib
import json
import subprocess
import sys
from dataclasses import replace

import numpy as np

from scripts.ml import render_e520_h1_directional_loss_job as job
from scripts.ml import run_e492_nested_optimus_mitosis as e492
from scripts.ml import run_e520_h1_directional_loss as e520
from scripts.ml.run_e516_cross_scale_density import verify_parity


def training_fixture():
    rng = np.random.default_rng(42)
    n = 75
    records = np.array([f"2024/{i:04d}-1" for i in range(n)])
    records[[18, 38]] = ["2024/0002-2", "2024/0002-3"]
    return e492.training_arrays(
        {
            "ids": np.array([f"synthetic-{i}" for i in range(n)]),
            "records": records,
            "folds": np.repeat(np.arange(1, 6), 15),
            "target": rng.uniform(0.1, 0.9, n) * np.where(np.arange(n) % 2, 1, -1),
            "format": np.where(np.arange(n) % 3, "mrxs", "tiff"),
            "years": np.resize(np.arange(2023, 2027), n),
            "density": rng.uniform(0, 3, n),
            **{key: rng.normal(size=(n, 8)).astype(np.float32) for key in e492.WIDTHS},
        },
        production=False,
    )


def test_frozen_weights_include_boundary_and_treat_symmetry_separately():
    target = np.array([-0.5, -0.30, -0.29, 0.0, 0.29, 0.30, 0.5])
    ordinary, directional, symmetric = e520.weight_vectors(target)
    np.testing.assert_array_equal(ordinary, np.ones(7))
    np.testing.assert_array_equal(directional, [2, 2, 1, 1, 1, 1, 1])
    np.testing.assert_array_equal(symmetric, [2, 2, 1, 1, 1, 2, 2])


def test_wls_preserves_folds_and_reproduces_the_original_reference_scores():
    data = training_fixture()
    original, _ = e492.fit_nested_optimus_mitosis(data)
    reference = {
        arm: original[arm] for arm in (e520.INCUMBENT, e520.BASE, e520.DENSITY)
    }
    predictions, partitions = e520.fit(data)
    assert set(
        verify_parity(predictions, reference, data.ids)["max_absolute_difference"]
    ) == set(reference)
    assert [entry["outer_fold"] for entry in partitions] == [1, 2, 3, 4, 5]
    assert sum(entry["purged_rows"] for entry in partitions) == 6
    assert all(len(entry["inner"]) == 4 for entry in partitions)
    assert all(
        not np.allclose(predictions[a], predictions[b])
        for a, b in (
            (e520.DIRECTIONAL, e520.BASE),
            (e520.CANDIDATE, e520.DENSITY),
            (e520.CANDIDATE, e520.SYMMETRIC_DENSITY),
            (e520.CANDIDATE, e520.DIRECTIONAL),
        )
    )
    for k in range(1, 6):
        held = data.folds == k
        excluded = np.isin(data.families, data.families[held])
        modified = np.where(excluded, -5 * data.target, data.target)
        changed, _ = e520.fit(replace(data, target=modified))
        for arm in e520.ARMS:
            np.testing.assert_array_equal(predictions[arm][held], changed[arm][held])


def test_promotion_cannot_hide_new_strong_misses_at_either_policy():
    n = 1428
    ids = np.array([f"synthetic-{i}" for i in range(n)])
    target = np.where(np.arange(n) % 2, 0.5, -0.5)
    data = e492.Training(ids, ids, None, target, None, None, None, {})
    base = target.copy()
    base[:100] = 2 * -target[:100]
    density = target.copy()
    density[:10] = 2 * -target[:10]
    predictions = dict.fromkeys(e520.ARMS, base) | {
        e520.DENSITY: density,
        e520.CANDIDATE: target,
    }
    good = e520.evaluate(data, predictions, draws_count=101)
    assert good["passes_promotion"]
    assert all(
        arm["answered"] == 662 for arm in good["matched_coverage"]["arms"].values()
    )

    candidate = target.copy()
    candidate[102:104] = -2 * target[102:104]
    bad = e520.evaluate(
        data, predictions | {e520.CANDIDATE: candidate}, draws_count=101
    )
    assert bad["promotion_gates"]["auroc_gain_and_positive_ci_vs_h1"]
    assert not bad["passes_promotion"]
    comparison = f"{e520.CANDIDATE}_vs_{e520.BASE}"
    for policy in ("zero_cutoff", "matched_coverage"):
        for risk in (e520.HIGH, e520.LOW):
            assert bad[policy]["contrasts"][comparison][risk]["introduced"] == 1
            assert (
                bad[policy]["contrasts"][comparison][risk][
                    "paired_delta_misses_per_eligible"
                ]["draws"]
                == 101
            )


def test_render_mounts_only_pinned_inputs_and_runs_packaged_cli(tmp_path):
    manifest = job.render()
    pod = manifest["spec"]["template"]["spec"]
    container = pod["containers"][0]
    assert manifest["metadata"]["namespace"] == "rationai-jobs-ns"
    assert manifest["spec"]["backoffLimit"] == 0
    assert container["resources"]["limits"] == {"cpu": "4", "memory": "6Gi"}
    assert not pod["automountServiceAccountToken"]
    assert pod["volumes"][0]["persistentVolumeClaim"]["readOnly"]
    project_mounts = [
        mount for mount in container["volumeMounts"] if mount["name"] == "results"
    ]
    assert len(project_mounts) == 6
    assert all(mount["readOnly"] for mount in project_mounts)
    assert f"/scratch/{job.OUTPUT}" in container["args"][0]
    env = {item["name"]: item["value"] for item in container["env"]}
    payload = base64.b64decode(
        "".join(env[name] for name in sorted(env) if name.startswith(job.PAYLOAD_ENV))
    )
    assert (
        hashlib.sha256(payload).hexdigest()
        == manifest["metadata"]["annotations"][
            "mammaprint.rationai.org/source-payload-sha256"
        ]
    )
    files = json.loads(gzip.decompress(payload))
    assert hashlib.sha256(files[job.LOCK].encode()).hexdigest() == job.LOCK_SHA
    for name, source in files.items():
        path = tmp_path / name
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(source)
    subprocess.run(
        [sys.executable, "-m", job.ENTRY, "--help"],
        cwd=tmp_path,
        capture_output=True,
        check=True,
    )
