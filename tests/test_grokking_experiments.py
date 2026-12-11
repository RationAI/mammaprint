"""Unit tests for E622 (Omnigrok probe), E623 (E620 anti-grokking), and grokking diagnostics."""

from __future__ import annotations

import base64
import functools
import gzip
import json
import re
import subprocess
import tempfile
import unittest
from pathlib import Path

import lightning.pytorch as pl
import numpy as np
import pyarrow as pa
import pyarrow.parquet as pq
import torch
from hydra import compose, initialize_config_dir
from hydra.utils import instantiate
from torch.utils.data import DataLoader, Dataset

from ml.data.datamodule import mil_collate
from ml.models.aggregators import AttentionMIL
from ml.models.attention_diagnostics import AttentionValidationDiagnostics
from ml.models.encoders import IdentityEncoder
from ml.models.heads import LinearHead, MLPHead
from ml.models.module import MammaprintModule
from scripts.ml.render_e622_h1_omnigrok_probe_job import (
    REMOTE_BASE as E622_BASE,
    render as render_e622,
)
from scripts.ml.render_e623_h1_attention_antigrok_job import (
    ARMS as E623_ARMS,
    REMOTE_BASE as E623_BASE,
    render as render_e623,
)
from scripts.ml.run_e622_h1_omnigrok_probe import (
    ArmSpec,
    BatchedParallelMLP,
    _bag_mean,
    build_grid,
    run_probe,
)


ROOT = Path(__file__).resolve().parents[1]
CONFIGS = ROOT / "configs"


class _SyntheticMILDataset(Dataset):
    def __init__(self, n_slides: int, n_tiles: int, dim: int, seed: int) -> None:
        g = torch.Generator().manual_seed(seed)
        self.bags = [torch.randn(n_tiles, dim, generator=g) for _ in range(n_slides)]
        self.labels = [torch.randn(1, generator=g) * 0.3 for _ in range(n_slides)]

    def __len__(self) -> int:
        return len(self.bags)

    def __getitem__(self, idx: int):
        return self.bags[idx], self.labels[idx], {"slide_id": f"slide_{idx}"}


def _assert_cluster_policy(case: unittest.TestCase, job: dict) -> None:
    """Verify AGENTS.md cluster job policy: no deadlines, no ephemeral-storage, no scratch sizeLimit."""
    spec = job["spec"]
    pod_spec = spec["template"]["spec"]
    case.assertNotIn("activeDeadlineSeconds", spec)
    case.assertNotIn("activeDeadlineSeconds", pod_spec)
    for container in pod_spec["containers"]:
        resources = container.get("resources", {})
        case.assertEqual(resources["requests"], resources["limits"])
        for bucket in ("requests", "limits"):
            case.assertNotIn("ephemeral-storage", resources.get(bucket, {}))
    for volume in pod_spec.get("volumes", []):
        if volume["name"] == "scratch":
            case.assertNotIn("sizeLimit", volume["emptyDir"])


def _assert_overlay_applies_cleanly(
    case: unittest.TestCase,
    job: dict,
    base_commit: str,
    expected_paths: tuple[str, ...],
) -> None:
    """Verify the base64+gzip git patch embedded in the Job script applies cleanly and carries expected files."""
    script = job["spec"]["template"]["spec"]["containers"][0]["command"][2]
    match = re.search(r"printf '%s' ([A-Za-z0-9+/=]+) \| base64 --decode", script)
    case.assertIsNotNone(match, "Expected embedded base64 overlay in Job script")
    assert match is not None
    patch = gzip.decompress(base64.b64decode(match.group(1)))
    patch_text = patch.decode("utf-8", "replace")
    for rel_path in expected_paths:
        case.assertIn(
            f"b/{rel_path}",
            patch_text,
            f"Expected {rel_path} inside committed overlay patch",
        )
    with tempfile.TemporaryDirectory(prefix="overlay-check-") as tmpdir:
        worktree = Path(tmpdir) / "repo"
        subprocess.run(
            ["git", "worktree", "add", "--detach", str(worktree), base_commit],
            cwd=ROOT,
            check=True,
            stdout=subprocess.DEVNULL,
            stderr=subprocess.DEVNULL,
        )
        try:
            res = subprocess.run(
                ["git", "apply", "--check", "-"],
                cwd=worktree,
                input=patch,
                capture_output=True,
            )
            case.assertEqual(
                res.returncode,
                0,
                f"git apply --check failed: {res.stderr.decode('utf-8', 'replace')}",
            )
        finally:
            subprocess.run(
                ["git", "worktree", "remove", "--force", str(worktree)],
                cwd=ROOT,
                check=True,
                stdout=subprocess.DEVNULL,
                stderr=subprocess.DEVNULL,
            )


class GrokkingDiagnosticsTest(unittest.TestCase):
    def test_mlp_head_weight_init_gain_scales_norms(self) -> None:
        torch.manual_seed(0)
        small = MLPHead(in_dim=32, hidden_dim=16, dropout=0.0, weight_init_gain=0.01)
        torch.manual_seed(0)
        large = MLPHead(in_dim=32, hidden_dim=16, dropout=0.0, weight_init_gain=3.0)
        ratio = float(
            (large.net[1].weight.detach().norm() / small.net[1].weight.detach().norm()).item()
        )
        self.assertAlmostEqual(ratio, 300.0, places=3)
        with self.assertRaises(ValueError):
            MLPHead(in_dim=32, weight_init_gain=0.0)

    def test_module_and_attention_diagnostics_during_fit_and_validate(self) -> None:
        torch.manual_seed(0)
        dim = 16
        module = MammaprintModule(
            encoder=IdentityEncoder(dim),
            aggregator=AttentionMIL(
                dim, attention_dim=8, standardize_logits=True, logit_scale=5.0
            ),
            head=LinearHead(dim, out_dim=1, dropout=0.0, weight_init_gain=0.01),
            loss=torch.nn.MSELoss(),
            optimizer=functools.partial(torch.optim.AdamW, lr=1e-3, weight_decay=1e-2),
            aggregator_weight_decay=0.0,
            aggregator_lr_scale=5.0,
            log_grokking_diagnostics=True,
        )
        train_loader = DataLoader(
            _SyntheticMILDataset(8, 25, dim, seed=1), batch_size=4, collate_fn=mil_collate
        )
        val_loader = DataLoader(
            _SyntheticMILDataset(4, 25, dim, seed=2), batch_size=1, collate_fn=mil_collate
        )
        diag_cb = AttentionValidationDiagnostics(
            seed=0, min_tiles=20, random_repeats=4, log_during_fit=True
        )
        trainer = pl.Trainer(
            max_epochs=2,
            accelerator="cpu",
            devices=1,
            logger=False,
            enable_checkpointing=False,
            enable_progress_bar=False,
            enable_model_summary=False,
            callbacks=[diag_cb],
        )
        trainer.fit(module, train_dataloaders=train_loader, val_dataloaders=val_loader)
        metrics = trainer.callback_metrics
        for key in (
            "norm/encoder",
            "norm/aggregator",
            "norm/head",
            "norm/total",
            "train/grad_norm_total",
            "diag/val_minus_train_loss",
            "valid/attention_effective_tile_fraction",
            "valid/attention_top_decile_mass",
        ):
            self.assertIn(key, metrics, f"Missing logged fit metric: {key}")
            self.assertTrue(torch.isfinite(metrics[key]).all())

        val_results = trainer.validate(module, dataloaders=val_loader, verbose=False)[0]
        self.assertIn("valid/attention_faithfulness", val_results)
        self.assertIn("valid/attention_effective_tile_fraction", val_results)


class E622OmnigrokProbeTest(unittest.TestCase):
    def test_grid_has_32_arms(self) -> None:
        arms = build_grid()
        self.assertEqual(len(arms), 32)
        self.assertEqual(len({a.name for a in arms}), 32)

    def test_batched_parallel_mlp_matches_pytorch_adamw(self) -> None:
        torch.manual_seed(7)
        x = torch.randn(12, 16)
        y = torch.randn(12)
        arms = [
            ArmSpec(0, "a0", init_scale=0.1, weight_decay=0.0, dropout=0.0),
            ArmSpec(1, "a1", init_scale=1.5, weight_decay=0.1, dropout=0.0),
        ]
        batched = BatchedParallelMLP(
            arms=arms,
            in_dim=16,
            hidden_dim=8,
            lr=1e-2,
            seed=42,
            device=torch.device("cpu"),
        )

        refs = []
        opts = []
        for k, arm in enumerate(arms):
            ref = MLPHead(in_dim=16, hidden_dim=8, dropout=0.0)
            with torch.no_grad():
                ref.net[1].weight.copy_(batched.w1[k])
                ref.net[1].bias.copy_(batched.b1[k, 0])
                ref.net[4].weight.copy_(batched.w2[k])
                ref.net[4].bias.copy_(batched.b2[k, 0])
            refs.append(ref)
            opts.append(
                torch.optim.AdamW(ref.parameters(), lr=1e-2, weight_decay=arm.weight_decay)
            )

        for _ in range(5):
            preds_b = batched.forward(x, training=True)
            loss_b = (preds_b - y.unsqueeze(0)).square().mean(dim=1).sum()
            loss_b.backward()
            batched.adamw_step()

            for k, (ref, opt) in enumerate(zip(refs, opts, strict=True)):
                opt.zero_grad()
                pred_r = ref(x).squeeze(-1)
                loss_r = (pred_r - y).square().mean()
                loss_r.backward()
                opt.step()

        with torch.no_grad():
            final_b = batched.forward(x, training=False)
            for k, ref in enumerate(refs):
                final_r = ref(x).squeeze(-1)
                torch.testing.assert_close(final_b[k], final_r, atol=1e-5, rtol=1e-5)

    def test_run_probe_end_to_end_cpu(self) -> None:
        rng = np.random.default_rng(0)
        x_tr = rng.normal(size=(40, 16)).astype(np.float32)
        w_true = rng.normal(size=(16,)).astype(np.float32) * 0.2
        y_tr = (x_tr @ w_true + rng.normal(scale=0.05, size=40)).astype(np.float32)
        x_va = rng.normal(size=(20, 16)).astype(np.float32)
        y_va = (x_va @ w_true + rng.normal(scale=0.05, size=20)).astype(np.float32)
        arms = build_grid(init_scales=(0.1, 1.0), weight_decays=(0.0, 1e-1), dropouts=(0.0, 0.5))
        summary = run_probe(
            x_tr,
            y_tr,
            x_va,
            y_va,
            arms=arms,
            hidden_dim=16,
            epochs=10,
            batch_size=16,
            lr=1e-3,
            seed=0,
            device=torch.device("cpu"),
        )
        self.assertEqual(summary["num_parallel_arms"], 8)
        self.assertEqual(len(summary["arms"]), 8)
        self.assertTrue(np.isfinite(summary["ridge_anchor"]["val_auroc"]))
        for arm in summary["arms"]:
            self.assertTrue(np.isfinite(arm["final_train_mse"]))
            self.assertTrue(np.isfinite(arm["final_val_mse"]))
            self.assertGreater(len(arm["sampled_curve"]), 0)

    def test_bag_mean_zero_copy_arrow_matches_float64_mean(self) -> None:
        rng = np.random.default_rng(17)
        # > 4096 rows forces multiple iter_batches slices with non-zero offsets.
        emb = rng.normal(loc=0.25, scale=1.5, size=(5000, 32)).astype(np.float32)
        expected = emb.astype(np.float64).mean(axis=0).astype(np.float32)
        flat = pa.array(emb.reshape(-1), type=pa.float32())
        with tempfile.TemporaryDirectory() as tmp:
            p_fixed = Path(tmp) / "fixed.parquet"
            pq.write_table(
                pa.table({"embedding": pa.FixedSizeListArray.from_arrays(flat, 32)}),
                p_fixed,
            )
            p_var = Path(tmp) / "var.parquet"
            offsets = pa.array(np.arange(0, 5001 * 32, 32, dtype=np.int32))
            pq.write_table(
                pa.table({"embedding": pa.ListArray.from_arrays(offsets, flat)}),
                p_var,
            )
            np.testing.assert_allclose(_bag_mean(p_fixed), expected, rtol=1e-6, atol=1e-6)
            np.testing.assert_allclose(_bag_mean(p_var), expected, rtol=1e-6, atol=1e-6)

    def test_e622_manifest_policy_and_overlay(self) -> None:
        job = render_e622()
        _assert_cluster_policy(self, job)
        self.assertEqual(
            job["metadata"]["name"], "mammaprint-e622-h1-omnigrok-probe-mig10-20261211-r3"
        )
        script = job["spec"]["template"]["spec"]["containers"][0]["command"][2]
        self.assertIn("train_dir.txt", script)
        self.assertIn('--train-dir "${TRAIN_DIR}"', script)
        res = job["spec"]["template"]["spec"]["containers"][0]["resources"]["requests"]
        self.assertEqual(res["nvidia.com/mig-1g.10gb"], "1")
        _assert_overlay_applies_cleanly(
            self,
            job,
            E622_BASE,
            expected_paths=("scripts/ml/run_e622_h1_omnigrok_probe.py",),
        )
        match = re.search(r"printf '%s' ([A-Za-z0-9+/=]+) \| base64 --decode", script)
        assert match is not None
        patch_text = gzip.decompress(base64.b64decode(match.group(1))).decode("utf-8", "replace")
        self.assertIn(".flatten().to_numpy", patch_text)
        self.assertNotIn("to_pylist()", patch_text)
        committed = json.loads(
            (ROOT / "outputs/experiment-overview/evidence/e622-h1-omnigrok-probe-r3.job.json").read_text(
                encoding="utf-8"
            )
        )
        self.assertEqual(job, committed)


class E623AntigrokAttentionTest(unittest.TestCase):
    def test_all_three_e623_arms_compose_and_instantiate(self) -> None:
        expected_sched = {
            "control_300ep": "ConstantLR",
            "antigrok_head_reg": "CosineAnnealingLR",
            "grok_probe_high_wd": "ConstantLR",
        }
        expected_drop = {
            "control_300ep": 0.0,
            "antigrok_head_reg": 0.5,
            "grok_probe_high_wd": 0.0,
        }
        for name, overrides in E623_ARMS:
            with initialize_config_dir(config_dir=str(CONFIGS), version_base=None):
                cfg = compose(
                    config_name="ml",
                    overrides=[
                        "+experiment=ml/train_mil_h1_l1_residual90_attention_antigrok",
                        "seed=0",
                        *overrides,
                        f"metadata.run_name=E623 {name} seed 0",
                        "dataset.levels.1.uris.train=/tmp",
                        "dataset.levels.1.uris.val=/tmp",
                        "datamodule.num_workers=0",
                        "~datamodule.test",
                        "trainer.accelerator=gpu",
                        "trainer.devices=1",
                        "+trainer.default_root_dir=/tmp/run",
                        "+trainer.callbacks.model_checkpoint.dirpath=/tmp/run/checkpoints",
                    ],
                )
            mod = instantiate(cfg.ml)
            opt_cfg = mod.configure_optimizers()
            self.assertTrue(mod.log_grokking_diagnostics)
            self.assertEqual(cfg.trainer.max_epochs, 300)
            self.assertTrue(cfg.trainer.callbacks.attention_diagnostics.log_during_fit)
            self.assertEqual(cfg.trainer.default_root_dir, "/tmp/run")
            self.assertAlmostEqual(mod.head.dropout.p, expected_drop[name])
            self.assertEqual(
                type(opt_cfg["lr_scheduler"]["scheduler"]).__name__, expected_sched[name]
            )

    def test_e623_manifest_policy_and_overlay(self) -> None:
        job = render_e623()
        _assert_cluster_policy(self, job)
        self.assertEqual(
            job["metadata"]["name"], "mammaprint-e623-h1-attention-antigrok-a40-20261211-r2"
        )
        pod = job["spec"]["template"]["spec"]
        script = pod["containers"][0]["command"][2]
        self.assertIn("train_dir.txt", script)
        self.assertIn('+trainer.default_root_dir="${RUN_DIR}"', script)
        self.assertIn('+trainer.callbacks.model_checkpoint.dirpath="${RUN_DIR}/checkpoints"', script)
        self.assertEqual(pod["nodeSelector"]["nvidia.com/gpu.product"], "NVIDIA-A40")
        self.assertEqual(pod["containers"][0]["resources"]["requests"]["nvidia.com/gpu"], "1")
        self.assertEqual(pod["containers"][0]["resources"]["requests"]["cpu"], "12")
        _assert_overlay_applies_cleanly(
            self,
            job,
            E623_BASE,
            expected_paths=(
                "ml/models/module.py",
                "ml/models/attention_diagnostics.py",
                "ml/models/heads/mlp.py",
                "configs/ml/lr_scheduler/constant.yaml",
                "configs/experiment/ml/train_mil_h1_l1_residual90_attention_antigrok.yaml",
            ),
        )


if __name__ == "__main__":
    unittest.main()
