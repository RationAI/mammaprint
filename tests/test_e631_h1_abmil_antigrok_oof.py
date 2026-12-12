"""Unit tests for E631 (5-fold x 3-seed anti-grokking ABMIL OOF evaluation)."""

from __future__ import annotations

import json
import tempfile
import unittest
from pathlib import Path

import numpy as np
import torch

from scripts.ml.grokking_fold_utils import load_fold_partitions
from scripts.ml.render_e631_h1_abmil_antigrok_oof_job import (
    REMOTE_BASE as E631_BASE,
    render as render_e631,
)
from scripts.ml.run_e631_h1_abmil_antigrok_oof import (
    ARM_CONFIGS as E631_ARMS,
    aggregate_fits,
    fit_single_fold_seed,
)
from tests.test_e624_e625_e626_submission import (
    ROOT,
    _assert_cluster_policy,
    _assert_overlay_applies_cleanly,
    _write_synthetic_dataset,
)


class E631ABMILAntigrokOOFTest(unittest.TestCase):
    def test_e631_end_to_end_oof_and_e563_replay_cpu(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            train_dir, val_dir, roster_path, mapping_path = _write_synthetic_dataset(root)
            fit_dir = root / "fits"
            fit_dir.mkdir()
            folds = (1, 2, 3, 4, 5)
            seeds = (0, 1)
            for arm_name in E631_ARMS:
                for fold in folds:
                    parts = load_fold_partitions(
                        train_dir=train_dir,
                        val_dir=val_dir,
                        roster_path=roster_path,
                        roster_sha256=None,
                        data_mapping_path=mapping_path,
                        mapping_sha256=None,
                        outer_fold=fold,
                        inner_val_fraction=0.20,
                    )
                    for seed in seeds:
                        res = fit_single_fold_seed(
                            parts,
                            E631_ARMS[arm_name],
                            outer_fold=fold,
                            seed=seed,
                            epochs=2,
                            train_tile_cap=16,
                            grad_accum_slides=4,
                            proj_dim=12,
                            attention_dim=8,
                            device=torch.device("cpu"),
                            workers=1,
                        )
                        stem = f"{arm_name}_f{fold}_s{seed}"
                        np.savez(
                            fit_dir / f"{stem}.npz",
                            assess_slide_ids=np.asarray(res["assess_slide_ids"], dtype=str),
                            assess_preds=res["assess_preds"],
                            val_slide_ids=np.asarray(res["val_slide_ids"], dtype=str),
                            val_preds=res["val_preds"],
                        )
                        meta = {
                            k: v
                            for k, v in res.items()
                            if k
                            not in {
                                "assess_slide_ids",
                                "assess_preds",
                                "val_slide_ids",
                                "val_preds",
                            }
                        }
                        (fit_dir / f"{stem}.json").write_text(
                            json.dumps(meta), encoding="utf-8"
                        )

            summary = aggregate_fits(
                fit_dir=fit_dir,
                train_dir=train_dir,
                val_dir=val_dir,
                roster_path=roster_path,
                roster_sha256=None,
                data_mapping_path=mapping_path,
                mapping_sha256=None,
                outer_folds=folds,
                seeds=seeds,
                workers=1,
                draws_count=50,
            )
            self.assertEqual(summary["counts"]["oof_slides"], 20)
            self.assertEqual(summary["counts"]["archived_val_slides"], 6)
            self.assertTrue(np.isfinite(summary["e563_replay"]["oof"]["auroc"]))
            for arm_name in E631_ARMS:
                arm_res = summary["arms"][arm_name]
                self.assertTrue(np.isfinite(arm_res["oof_ensemble_metrics"]["auroc"]))
                self.assertEqual(len(arm_res["oof_vs_e563"]["delta_auroc_ci"]), 2)
                self.assertEqual(arm_res["diagnostics"]["fits_completed"], 10)
            self.assertIn("repl_cos_minus_cos_oof", summary["head_to_head"])
            # Aggregate JSON must contain zero slide IDs.
            text = json.dumps(summary)
            self.assertNotIn("S_TR_00", text)
            self.assertNotIn("S_VA_00", text)

    def test_e631_manifest_policy_overlay_and_committed_parity(self) -> None:
        job = render_e631()
        _assert_cluster_policy(self, job)
        self.assertEqual(
            job["metadata"]["name"],
            "mammaprint-e631-h1-abmil-antigrok-oof-mig10-20261212-r2",
        )
        pod = job["spec"]["template"]["spec"]
        self.assertNotIn("nodeSelector", pod)
        container = pod["containers"][0]
        reqs = container["resources"]["requests"]
        self.assertEqual(reqs["nvidia.com/mig-1g.10gb"], "1")
        self.assertEqual(reqs["cpu"], "8")
        self.assertEqual(reqs["memory"], "36Gi")
        env = {e["name"]: e for e in container["env"]}
        self.assertEqual(env["MLFLOW_TRACKING_URI"]["value"], "http://mlflow-s3.rationai-mlflow")
        self.assertEqual(env["HOME"]["value"], "/scratch")
        self.assertEqual(env["GIT_CONFIG_GLOBAL"]["value"], "/scratch/gitconfig")
        self.assertEqual(env["UV_CACHE_DIR"]["value"], "/scratch/uv-cache")
        self.assertEqual(
            env["VCS_USER"]["valueFrom"]["secretKeyRef"],
            {"name": "gitlab-deploy-token", "key": "username"},
        )
        self.assertEqual(
            env["VCS_PASSWORD"]["valueFrom"]["secretKeyRef"],
            {"name": "gitlab-deploy-token", "key": "password"},
        )
        self.assertNotIn("mlflow-credentials", json.dumps(job))
        self.assertNotIn("gitlab-token", json.dumps(job))
        script = container["command"][2]
        self.assertIn("--convert-parquet-dir", script)
        self.assertIn("--aggregate", script)
        _assert_overlay_applies_cleanly(
            self,
            job,
            E631_BASE,
            expected_paths=(
                "scripts/ml/e563_ridge_helpers.py",
                "scripts/ml/grokking_fold_utils.py",
                "scripts/ml/run_e624_h1_abmil_antigrok_diag.py",
                "scripts/ml/run_e631_h1_abmil_antigrok_oof.py",
            ),
        )
        committed = json.loads(
            (
                ROOT
                / "outputs/experiment-overview/evidence/e631-h1-abmil-antigrok-oof-mig10-r2.job.json"
            ).read_text(encoding="utf-8")
        )
        self.assertEqual(job, committed)


if __name__ == "__main__":
    unittest.main()
