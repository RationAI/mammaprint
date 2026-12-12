"""Unit tests for E641 (Attention MIL x PANTHER C=24 + epithelial + FCOS stacking)."""

from __future__ import annotations

import json
import tempfile
import unittest
from pathlib import Path

import numpy as np

from scripts.ml.render_e641_h1_mil_panther_fcos_stack_job import (
    E631_FITS_SUBPATH,
    E635_FITS_SUBPATH,
    JOB as E641_JOB,
    render as render_e641,
)
from scripts.ml.run_e641_h1_mil_panther_fcos_stack import (
    BLEND_WEIGHTS,
    build_locked_blends,
    load_saved_mil_arm,
    summarize_cohort,
)
from tests.test_e624_e625_e626_submission import ROOT, _assert_cluster_policy


class E641MilPantherFcosStackTest(unittest.TestCase):
    def test_load_saved_mil_arm_aligns_shuffled_ids_and_rejects_missing(self) -> None:
        rng = np.random.default_rng(7)
        train_ids = np.array([f"TR_{i:02d}" for i in range(15)])
        val_ids = np.array([f"VA_{i:02d}" for i in range(6)])
        folds = (1, 2, 3)
        seeds = (0, 1)
        expected_oof = np.zeros(len(train_ids), dtype=np.float64)
        expected_val = np.zeros(len(val_ids), dtype=np.float64)

        with tempfile.TemporaryDirectory() as tmp:
            fit_dir = Path(tmp)
            for f_idx, fold in enumerate(folds):
                fold_slice = slice(f_idx * 5, (f_idx + 1) * 5)
                for seed in seeds:
                    a_preds = rng.normal(0.0, 0.3, size=5)
                    v_preds = rng.normal(0.0, 0.3, size=len(val_ids))
                    expected_oof[fold_slice] += a_preds / len(seeds)
                    expected_val += v_preds / (len(folds) * len(seeds))
                    # Shuffle IDs inside the archive to verify exact slide-ID alignment.
                    a_perm = rng.permutation(5)
                    v_perm = rng.permutation(len(val_ids))
                    np.savez(
                        fit_dir / f"arm_a_f{fold}_s{seed}.npz",
                        assess_slide_ids=train_ids[fold_slice][a_perm],
                        assess_preds=a_preds[a_perm],
                        val_slide_ids=val_ids[v_perm],
                        val_preds=v_preds[v_perm],
                    )

            got_oof, got_val = load_saved_mil_arm(
                fit_dir, "arm_a", train_ids, val_ids, outer_folds=folds, seeds=seeds
            )
            np.testing.assert_allclose(got_oof, expected_oof, atol=1e-12)
            np.testing.assert_allclose(got_val, expected_val, atol=1e-12)

            # Removing one fit must fail loudly rather than silently dropping a fold/seed.
            (fit_dir / "arm_a_f2_s1.npz").unlink()
            with self.assertRaises(FileNotFoundError):
                load_saved_mil_arm(
                    fit_dir, "arm_a", train_ids, val_ids, outer_folds=folds, seeds=seeds
                )

    def test_locked_blends_and_summarize_cohort_enforce_witness_and_zero_slide_ids(
        self,
    ) -> None:
        rng = np.random.default_rng(42)
        n = 40
        target = np.concatenate([rng.uniform(-0.8, -0.05, n // 2), rng.uniform(0.05, 0.8, n // 2)])
        families = np.array([f"FAM_{i:02d}" for i in range(n)], dtype=object)
        base_scores = {
            "uniform": target * 0.6 + rng.normal(0.0, 0.25, n),
            "panther_c24_epi": target * 0.7 + rng.normal(0.0, 0.20, n),
            "panther_c24_epi_plus_fcos_inter": target * 0.75 + rng.normal(0.0, 0.18, n),
            "e631_abmil": target * 0.65 + rng.normal(0.0, 0.22, n),
            "e635_head_reg": target * 0.65 + rng.normal(0.0, 0.22, n),
            "e635_nominal": target * 0.62 + rng.normal(0.0, 0.23, n),
        }
        all_scores = build_locked_blends(base_scores, BLEND_WEIGHTS)
        self.assertIn("mil_ens", all_scores)
        self.assertIn(
            "panther_c24_epi_plus_fcos_inter__plus_35pct_e631_abmil", all_scores
        )
        np.testing.assert_allclose(
            all_scores["panther_c24_epi__plus_20pct_e631_abmil"],
            0.80 * base_scores["panther_c24_epi"] + 0.20 * base_scores["e631_abmil"],
            atol=1e-12,
        )

        # First pass with exact witnesses must succeed.
        probe = summarize_cohort(
            "synthetic_oof",
            target,
            families,
            all_scores,
            witnesses={},
            expected_draw_sha=None,
            draws_count=40,
        )
        exact_witness = {
            k: {
                "auroc": probe["arm_metrics"][k]["auroc"],
                "index_mae": probe["arm_metrics"][k]["index_mae"],
            }
            for k in base_scores
        }
        summary = summarize_cohort(
            "synthetic_oof",
            target,
            families,
            all_scores,
            witnesses=exact_witness,
            expected_draw_sha=probe["bootstrap_draw_sha256"],
            draws_count=40,
        )
        self.assertIn(
            "panther_c24_epi_plus_fcos_inter__plus_20pct_e631_abmil_minus_panther_c24_epi_plus_fcos_inter",
            summary["contrasts"],
        )
        self.assertIn("panther_c24_epi__vs__e631_abmil", summary["correlations"])
        text = json.dumps(summary)
        self.assertNotIn("FAM_00", text)

        # Perturbed witness must raise ValueError.
        bad_witness = {
            "uniform": {
                "auroc": exact_witness["uniform"]["auroc"] + 0.01,
                "index_mae": exact_witness["uniform"]["index_mae"],
            }
        }
        with self.assertRaises(ValueError):
            summarize_cohort(
                "synthetic_oof",
                target,
                families,
                all_scores,
                witnesses=bad_witness,
                expected_draw_sha=None,
                draws_count=40,
            )

    def test_e641_manifest_policy_mounts_and_committed_parity(self) -> None:
        job = render_e641()
        _assert_cluster_policy(self, job)
        self.assertEqual(job["metadata"]["name"], E641_JOB)
        pod = job["spec"]["template"]["spec"]
        container = pod["containers"][0]
        reqs = container["resources"]["requests"]
        self.assertEqual(reqs, {"cpu": "4", "memory": "16Gi"})
        self.assertEqual(container["resources"]["limits"], reqs)
        self.assertNotIn("nvidia.com/gpu", reqs)
        self.assertNotIn("nvidia.com/mig-1g.10gb", reqs)
        self.assertTrue(container["securityContext"]["readOnlyRootFilesystem"])
        self.assertTrue(pod["volumes"][0]["persistentVolumeClaim"]["readOnly"])

        mounts = {m["mountPath"]: m for m in container["volumeMounts"]}
        self.assertEqual(mounts["/fit-input/e631-fits"]["subPath"], E631_FITS_SUBPATH)
        self.assertTrue(mounts["/fit-input/e631-fits"]["readOnly"])
        self.assertEqual(mounts["/fit-input/e635-fits"]["subPath"], E635_FITS_SUBPATH)
        self.assertTrue(mounts["/fit-input/e635-fits"]["readOnly"])

        committed = json.loads(
            (
                ROOT
                / "outputs/experiment-overview/evidence/e641-h1-mil-panther-fcos-stack.job.json"
            ).read_text(encoding="utf-8")
        )
        self.assertEqual(job, committed)


if __name__ == "__main__":
    unittest.main()
