"""Unit tests for E618 (LSE_beta), E619 (PANTHER), and E620 (fixed AttentionMIL)."""

from __future__ import annotations

import unittest
from pathlib import Path

import numpy as np
import torch
from hydra import compose, initialize_config_dir
from hydra.utils import instantiate

from ml.models.aggregators import AttentionMIL
from scripts.ml.render_e618_h1_lse_pooling_job import render as render_e618
from scripts.ml.render_e619_h1_panther_pooling_job import render as render_e619
from scripts.ml.render_e620_h1_attention_fixed_job import render as render_e620
from scripts.ml.render_e621_h1_panther_ablation_job import render as render_e621
from scripts.ml.run_e618_h1_lse_pooling import BETAS, anova_icc, beta_label, lse_pool
from scripts.ml.run_e619_h1_panther_pooling import (
    fit_prototype_models,
    panther_encode,
    score_fold_matrix,
)
from scripts.ml.run_e621_h1_panther_ablation import (
    block_gram_predictions,
    nested_block_tuned_predictions,
    panther_blocks,
)


CONFIGS = Path(__file__).resolve().parents[1] / "configs"


def _assert_cluster_policy(case: unittest.TestCase, job: dict) -> None:
    """Verify AGENTS.md cluster job policy: no deadlines, no ephemeral-storage, no scratch sizeLimit."""
    spec = job["spec"]
    pod_spec = spec["template"]["spec"]
    case.assertNotIn("activeDeadlineSeconds", spec)
    case.assertNotIn("activeDeadlineSeconds", pod_spec)
    for container in pod_spec["containers"]:
        resources = container.get("resources", {})
        for bucket in ("requests", "limits"):
            case.assertNotIn("ephemeral-storage", resources.get(bucket, {}))
    for volume in pod_spec.get("volumes", []):
        if "emptyDir" in volume:
            case.assertNotIn("sizeLimit", volume["emptyDir"])


class E618LSEPoolingTest(unittest.TestCase):
    def test_lse_pool_monotonic_and_matches_mean_at_zero(self) -> None:
        scores = np.array([-0.8, -0.2, 0.1, 0.4, 0.9], dtype=np.float64)
        pooled = lse_pool(scores, BETAS)
        zero_idx = BETAS.index(0.0)
        self.assertAlmostEqual(pooled[zero_idx], float(scores.mean()), places=12)
        self.assertTrue(np.all(np.diff(pooled) >= -1e-12))
        self.assertLess(pooled[0], pooled[zero_idx])
        self.assertGreater(pooled[-1], pooled[zero_idx])
        self.assertGreaterEqual(pooled[0], float(scores.min()) - 1e-12)
        self.assertLessEqual(pooled[-1], float(scores.max()) + 1e-12)
        self.assertEqual(beta_label(0.0), "beta_0")
        self.assertEqual(beta_label(-5.0), "beta_neg5")
        self.assertEqual(beta_label(10.0), "beta_pos10")

    def test_anova_icc_separates_global_vs_local_variance(self) -> None:
        counts = np.array([100, 100, 100, 100], dtype=np.int64)
        means = np.array([-0.5, -0.1, 0.2, 0.6], dtype=np.float64)
        low_within = anova_icc(counts, means, np.full(4, 0.01))
        high_within = anova_icc(counts, means, np.full(4, 1.0))
        self.assertGreater(low_within["icc"], 0.9)
        self.assertLess(high_within["icc"], 0.3)

    def test_e618_manifest_renders_with_policy_compliance(self) -> None:
        job = render_e618()
        _assert_cluster_policy(self, job)
        self.assertEqual(job["metadata"]["name"], "mammaprint-e618-h1-lse-pooling-20261211")


class E619PantherPoolingTest(unittest.TestCase):
    def test_fit_and_encode_prototypes_and_dual_ridge(self) -> None:
        rng = np.random.default_rng(7)
        samples = rng.normal(size=(120, 32)).astype(np.float32)
        models = fit_prototype_models(samples, proto_counts=(4,), pca_dim=8, seed=7)
        p_vec, c_vec, eff_c = panther_encode(samples[:20], models[4])
        self.assertEqual(p_vec.shape, (4 + 4 * 32,))
        self.assertEqual(c_vec.shape, (32 + 4 + 4 * 32,))
        self.assertTrue(np.isfinite(p_vec).all())
        self.assertTrue(np.isfinite(c_vec).all())
        self.assertGreaterEqual(eff_c, 1.0)
        self.assertLessEqual(eff_c, 4.0 + 1e-6)

        feats = np.stack([panther_encode(samples[i : i + 10], models[4])[0] for i in range(0, 100, 10)])
        targets = rng.normal(size=10)
        preds = score_fold_matrix(feats, targets, np.arange(8), np.array([8, 9]))
        self.assertEqual(preds.shape, (2,))
        self.assertTrue(np.isfinite(preds).all())

    def test_e619_manifest_renders_with_policy_compliance(self) -> None:
        job = render_e619()
        _assert_cluster_policy(self, job)
        self.assertEqual(
            job["metadata"]["name"], "mammaprint-e619-h1-panther-pooling-20261211"
        )


class E620FixedAttentionMILTest(unittest.TestCase):
    def test_zscored_logits_break_uniformity_and_default_is_unchanged(self) -> None:
        torch.manual_seed(0)
        bag = torch.randn(200, 32)
        default_agg = AttentionMIL(32, attention_dim=16).eval()
        zscored_agg = AttentionMIL(
            32, attention_dim=16, standardize_logits=True, logit_scale=5.0
        ).eval()
        zscored_agg.load_state_dict(default_agg.state_dict())

        _, default_attn = default_agg(bag)
        _, zscored_attn = zscored_agg(bag)
        default_ess = 1.0 / (len(bag) * default_attn.square().sum().item())
        zscored_ess = 1.0 / (len(bag) * zscored_attn.square().sum().item())
        self.assertGreater(default_ess, 0.95)
        self.assertLess(zscored_ess, 0.25)

    def test_hydra_config_composes_with_param_groups_and_diagnostics(self) -> None:
        with initialize_config_dir(config_dir=str(CONFIGS), version_base=None):
            config = compose(
                config_name="ml",
                overrides=[
                    "+experiment=ml/train_mil_h1_l1_residual90_attention_fixed",
                    "seed=0",
                ],
            )
        model = instantiate(config.ml)
        opt_cfg = model.configure_optimizers()
        optimizer = opt_cfg["optimizer"]
        self.assertIsInstance(optimizer, torch.optim.AdamW)
        self.assertEqual(len(optimizer.param_groups), 2)
        head_group, agg_group = optimizer.param_groups
        self.assertAlmostEqual(head_group["lr"], 1e-4)
        self.assertAlmostEqual(head_group["weight_decay"], 1e-3)
        self.assertAlmostEqual(agg_group["lr"], 5e-4)
        self.assertAlmostEqual(agg_group["weight_decay"], 0.0)
        self.assertEqual(config.datamodule.train.train_tile_cap, 512)
        self.assertIn("attention_diagnostics", config.trainer.callbacks)
        model.eval()
        pred, attn = model(torch.randn(64, 1536))
        self.assertEqual(pred.shape, (1,))
        self.assertEqual(attn.shape, (64,))
        torch.testing.assert_close(attn.sum(), torch.tensor(1.0))

    def test_e620_gpu_manifest_renders_with_policy_compliance(self) -> None:
        job = render_e620()
        spec = job["spec"]
        pod_spec = spec["template"]["spec"]
        self.assertNotIn("activeDeadlineSeconds", spec)
        self.assertNotIn("activeDeadlineSeconds", pod_spec)
        for container in pod_spec["containers"]:
            resources = container.get("resources", {})
            for bucket in ("requests", "limits"):
                self.assertNotIn("ephemeral-storage", resources.get(bucket, {}))
        for volume in pod_spec.get("volumes", []):
            if volume["name"] == "scratch":
                self.assertNotIn("sizeLimit", volume["emptyDir"])
        self.assertEqual(
            job["metadata"]["name"], "mammaprint-e620-h1-attention-fixed-a40-20261211-r2"
        )


class E621PantherAblationTest(unittest.TestCase):
    def test_panther_blocks_and_nested_block_ridge_match_exact_concat(self) -> None:
        rng = np.random.default_rng(11)
        samples = rng.normal(size=(160, 24)).astype(np.float32)
        models = fit_prototype_models(samples, proto_counts=(4,), pca_dim=8, seed=11)
        blocks = panther_blocks(samples[:20], models[4], include_sd=True, random_seed=42)
        self.assertEqual(blocks["pi"].shape, (4,))
        self.assertEqual(blocks["shift"].shape, (4 * 24,))
        self.assertEqual(blocks["sd"].shape, (4 * 24,))
        self.assertEqual(blocks["random_shift"].shape, (4 * 24,))
        self.assertTrue(np.isfinite(blocks["sd"]).all())
        self.assertFalse(np.allclose(blocks["shift"], blocks["random_shift"]))

        # Verify Gram decomposition matches E619 concat_mean predictions exactly.
        bags = [samples[i : i + 10] for i in range(0, 120, 10)]
        means = np.stack([b.mean(axis=0) for b in bags]).astype(np.float64)
        pis = np.stack([panther_blocks(b, models[4])["pi"] for b in bags]).astype(np.float64)
        shifts = np.stack([panther_blocks(b, models[4])["shift"] for b in bags]).astype(np.float64)
        concat = np.concatenate([means, pis, shifts], axis=1)
        target = rng.normal(size=12)
        fit_idx = np.arange(10)
        held_idx = np.array([10, 11])
        direct = score_fold_matrix(concat, target, fit_idx, held_idx)
        via_gram = block_gram_predictions(
            means @ means.T,
            pis @ pis.T + shifts @ shifts.T,
            target,
            fit_idx,
            held_idx,
            w_proto=1.0,
            alpha=1.0,
        )
        np.testing.assert_allclose(via_gram, direct, atol=1e-11)

        families = np.array([f"fam_{i}" for i in range(12)])
        folds = np.array([i % 3 for i in range(12)])
        tuned_preds, hp = nested_block_tuned_predictions(
            means @ means.T,
            pis @ pis.T + shifts @ shifts.T,
            target,
            families,
            folds,
            fit_idx,
            held_idx,
            weights=(0.5, 1.0),
            alphas=np.array([0.5, 1.0]),
        )
        self.assertEqual(tuned_preds.shape, (2,))
        self.assertTrue(np.isfinite(tuned_preds).all())
        self.assertIn(hp["w_proto"], (0.5, 1.0))

    def test_e621_manifest_renders_with_policy_compliance(self) -> None:
        job = render_e621()
        _assert_cluster_policy(self, job)
        self.assertEqual(
            job["metadata"]["name"], "mammaprint-e621-h1-panther-ablation-20261211"
        )


if __name__ == "__main__":
    unittest.main()
