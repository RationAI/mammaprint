"""Unit tests for E624 (ABMIL anti-grokking), E625 (TransMIL+PPEG), and E626 (Prov-GigaPath LP-FT)."""

from __future__ import annotations

import base64
import csv
import gzip
import json
import re
import subprocess
import tempfile
import unittest
from pathlib import Path

import numpy as np
import pyarrow as pa
import pyarrow.parquet as pq
import torch
from torch import Tensor, nn

from ml.models.aggregators.transmil_ppeg import (
    Lookahead,
    NystromAttention,
    RealGridPPEG,
    TransMILPPEG,
)
from ml.models.encoders import TileProjector
from scripts.ml.grokking_fold_utils import (
    convert_parquet_dir_to_memmap,
    detect_grokking,
    load_fold_partitions,
    read_bag_embeddings,
)
from scripts.ml.render_e624_h1_abmil_antigrok_job import (
    REMOTE_BASE as E624_BASE,
    render as render_e624,
)
from scripts.ml.render_e625_h1_transmil_antigrok_job import (
    REMOTE_BASE as E625_BASE,
    render as render_e625,
)
from scripts.ml.render_e626_gigapath_longnet_antigrok_job import (
    REMOTE_BASE as E626_BASE,
    render as render_e626,
)
from scripts.ml.run_e624_h1_abmil_antigrok_diag import (
    ARM_CONFIGS as E624_ARMS,
    run_arm as run_e624_arm,
)
from scripts.ml.run_e625_h1_transmil_antigrok_diag import (
    ARM_CONFIGS as E625_ARMS,
    run_arm as run_e625_arm,
)
from scripts.ml.run_e626_gigapath_longnet_antigrok_diag import (
    ARM_CONFIGS as E626_ARMS,
    build_layer_decay_param_groups,
    compute_backbone_drift,
    l2_sp_penalty,
    rescale_coords_to_gigapath,
    run_arm as run_e626_arm,
    snapshot_backbone_weights,
)


ROOT = Path(__file__).resolve().parents[1]


def _write_synthetic_dataset(root: Path, dim: int = 16) -> tuple[Path, Path, Path, Path]:
    """Create a small realistic Parquet bag dataset with roster.csv and data_mapping.csv."""
    rng = np.random.default_rng(123)
    train_dir = root / "train"
    val_dir = root / "val"
    train_dir.mkdir()
    val_dir.mkdir()

    roster_rows: list[dict[str, str | int]] = []
    mapping_rows: list[dict[str, str | float]] = []

    # 20 training slides across 5 folds (4 slides per fold, two sharing a family suffix to test purging).
    for idx in range(20):
        sid = f"S_TR_{idx:02d}"
        fold = (idx % 5) + 1
        rec = f"REC{idx:03d}" if idx != 1 else "REC000_B"  # Shares canonical family REC000 with idx=0? Put same fold!
        if idx == 1:
            fold = 1  # Keep same fold as idx=0 so roster family invariant holds.
        score = float((1.0 if idx % 2 == 0 else -1.0) * (0.2 + 0.15 * (idx % 3)))
        n_tiles = 24
        emb = rng.normal(loc=score * 0.5, scale=0.4, size=(n_tiles, dim)).astype(np.float32)
        xs = (np.arange(n_tiles) % 6) * 224
        ys = (np.arange(n_tiles) // 6) * 224
        table = pa.table(
            {
                "x": pa.array(xs, type=pa.int64()),
                "y": pa.array(ys, type=pa.int64()),
                "embedding": pa.array(emb.tolist(), type=pa.list_(pa.float32(), dim)),
            }
        )
        pq.write_table(table, train_dir / f"{sid}.parquet")
        roster_rows.append({"slide_id": sid, "split": "train", "record_num": rec, "fold": fold})
        mapping_rows.append(
            {
                "path": f"/slides/{sid}.mrxs",
                "split": "train",
                "mammaprint_index": score,
                "type": "a luminal" if score >= 0 else "b luminal",
            }
        )

    for idx in range(6):
        sid = f"S_VA_{idx:02d}"
        score = float(0.35 if idx % 2 == 0 else -0.45)
        n_tiles = 24
        emb = rng.normal(loc=score * 0.5, scale=0.4, size=(n_tiles, dim)).astype(np.float32)
        xs = (np.arange(n_tiles) % 6) * 224
        ys = (np.arange(n_tiles) // 6) * 224
        table = pa.table(
            {
                "x": pa.array(xs, type=pa.int64()),
                "y": pa.array(ys, type=pa.int64()),
                "embedding": pa.array(emb.tolist(), type=pa.list_(pa.float32(), dim)),
            }
        )
        pq.write_table(table, val_dir / f"{sid}.parquet")
        roster_rows.append({"slide_id": sid, "split": "val", "record_num": f"VREC{idx:03d}", "fold": 0})
        mapping_rows.append(
            {
                "path": f"/slides/{sid}.mrxs",
                "split": "val",
                "mammaprint_index": score,
                "type": "a luminal" if score >= 0 else "b luminal",
            }
        )

    roster_path = root / "roster.csv"
    with roster_path.open("w", newline="", encoding="utf-8") as fh:
        writer = csv.DictWriter(fh, fieldnames=["slide_id", "split", "record_num", "fold"])
        writer.writeheader()
        writer.writerows(roster_rows)

    mapping_path = root / "data_mapping.csv"
    with mapping_path.open("w", newline="", encoding="utf-8") as fh:
        writer = csv.DictWriter(
            fh, fieldnames=["path", "split", "mammaprint_index", "type"]
        )
        writer.writeheader()
        writer.writerows(mapping_rows)

    return train_dir, val_dir, roster_path, mapping_path


def _assert_cluster_policy(case: unittest.TestCase, job: dict) -> None:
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
    script = job["spec"]["template"]["spec"]["containers"][0]["command"][2]
    match = re.search(r"printf '%s' ([A-Za-z0-9+/=]+) \| base64 --decode", script)
    case.assertIsNotNone(match, "Expected embedded base64 overlay in Job script")
    assert match is not None
    patch = gzip.decompress(base64.b64decode(match.group(1)))
    patch_text = patch.decode("utf-8", "replace")
    for rel_path in expected_paths:
        case.assertIn(f"b/{rel_path}", patch_text)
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


class _MockLongNetEncoder(nn.Module):
    """Lightweight LongNet-shaped slide encoder for CPU unit testing of E626."""

    def __init__(self, in_dim: int, embed_dim: int = 16) -> None:
        super().__init__()
        self.patch_embed = nn.Linear(in_dim, embed_dim)
        self.layers = nn.ModuleList(
            [nn.Linear(embed_dim, embed_dim), nn.Linear(embed_dim, embed_dim)]
        )
        self.norm = nn.LayerNorm(embed_dim)

    def forward(self, x: Tensor, coords: Tensor) -> list[Tensor]:
        # x: (1, N, D), coords: (1, N, 2)
        h = torch.relu(self.patch_embed(x))
        for layer in self.layers:
            h = h + torch.relu(layer(h))
        return [self.norm(h.mean(dim=1))]


class SharedFoldAndGrokkingUtilsTest(unittest.TestCase):
    def test_fold_partitions_have_zero_family_leakage(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            train_dir, val_dir, roster_path, mapping_path = _write_synthetic_dataset(
                Path(tmp)
            )
            parts = load_fold_partitions(
                train_dir=train_dir,
                val_dir=val_dir,
                roster_path=roster_path,
                roster_sha256=None,
                data_mapping_path=mapping_path,
                mapping_sha256=None,
                outer_fold=1,
                inner_val_fraction=0.20,
            )
            f_fit = {e.family for e in parts.inner_fit}
            f_ival = {e.family for e in parts.inner_val}
            f_assess = {e.family for e in parts.outer_assess}
            self.assertFalse(f_fit & f_ival)
            self.assertFalse(f_fit & f_assess)
            self.assertFalse(f_ival & f_assess)
            self.assertEqual(len(parts.archived_val), 6)

    def test_detect_grokking_distinguishes_grok_from_normal(self) -> None:
        # Synthetic grokking: memorizes at epoch 5, val drops sharply at epoch 40 as norm falls.
        train_mse = [0.2] * 5 + [0.001] * 45
        val_mse = [0.15] * 35 + [0.05] * 15
        val_auc = [0.60] * 35 + [0.85] * 15
        norm = [10.0] * 10 + [10.0 - 0.1 * i for i in range(40)]
        grok = detect_grokking(train_mse, val_mse, val_auc, norm)
        self.assertTrue(grok["grokking_detected"])
        self.assertEqual(grok["memorization_epoch"], 5)

        # Normal learning: no memorization plateau.
        normal = detect_grokking([0.10] * 50, [0.11] * 50, [0.80] * 50, [5.0] * 50)
        self.assertFalse(normal["grokking_detected"])

    def test_zero_copy_arrow_and_memmap_cache_parity(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            train_dir, val_dir, roster_path, mapping_path = _write_synthetic_dataset(root)
            mm_train = root / "mm_train"
            mm_val = root / "mm_val"
            n_tr = convert_parquet_dir_to_memmap(
                train_dir, mm_train, include_coords=True, sort_raster=True, workers=2
            )
            n_va = convert_parquet_dir_to_memmap(
                val_dir, mm_val, include_coords=True, sort_raster=True, workers=2
            )
            self.assertEqual(n_tr, 20)
            self.assertEqual(n_va, 6)

            pq_parts = load_fold_partitions(
                train_dir=train_dir,
                val_dir=val_dir,
                roster_path=roster_path,
                roster_sha256=None,
                data_mapping_path=mapping_path,
                mapping_sha256=None,
                outer_fold=1,
                inner_val_fraction=0.20,
            )
            mm_parts = load_fold_partitions(
                train_dir=mm_train,
                val_dir=mm_val,
                roster_path=roster_path,
                roster_sha256=None,
                data_mapping_path=mapping_path,
                mapping_sha256=None,
                outer_fold=1,
                inner_val_fraction=0.20,
            )
            self.assertEqual(
                [e.slide_id for e in pq_parts.inner_fit],
                [e.slide_id for e in mm_parts.inner_fit],
            )
            for pq_e, mm_e in zip(pq_parts.inner_fit[:3], mm_parts.inner_fit[:3], strict=True):
                self.assertTrue(mm_e.path.name.endswith(".emb.npy"))
                emb_pq, c_pq = read_bag_embeddings(pq_e.path, need_coords=True)
                emb_mm, c_mm = read_bag_embeddings(mm_e.path, need_coords=True)
                assert c_pq is not None and c_mm is not None
                order = np.lexsort((c_pq[:, 0], c_pq[:, 1]))
                np.testing.assert_array_equal(emb_mm, emb_pq[order])
                np.testing.assert_array_equal(c_mm, c_pq[order])

            # E624 and E625 must produce identical results on memmap vs parquet without warnings.
            s_e624_pq = run_e624_arm(
                pq_parts,
                E624_ARMS["e624_antigrok_512_repl_cos"],
                epochs=2,
                train_tile_cap=16,
                grad_accum_slides=4,
                proj_dim=12,
                attention_dim=8,
                seed=0,
                device=torch.device("cpu"),
                workers=1,
            )
            s_e624_mm = run_e624_arm(
                mm_parts,
                E624_ARMS["e624_antigrok_512_repl_cos"],
                epochs=2,
                train_tile_cap=16,
                grad_accum_slides=4,
                proj_dim=12,
                attention_dim=8,
                seed=0,
                device=torch.device("cpu"),
                workers=1,
            )
            self.assertAlmostEqual(
                s_e624_pq["final_train_mse"], s_e624_mm["final_train_mse"], places=6
            )
            self.assertAlmostEqual(
                s_e624_pq["outer_assess_metrics"]["mse"],
                s_e624_mm["outer_assess_metrics"]["mse"],
                places=6,
            )

            s_e625_pq = run_e625_arm(
                pq_parts,
                E625_ARMS["e625_antigrok_adamw_ppeg"],
                epochs=2,
                embed_dim=16,
                num_heads=4,
                num_landmarks=8,
                seed=0,
                device=torch.device("cpu"),
            )
            s_e625_mm = run_e625_arm(
                mm_parts,
                E625_ARMS["e625_antigrok_adamw_ppeg"],
                epochs=2,
                embed_dim=16,
                num_heads=4,
                num_landmarks=8,
                seed=0,
                device=torch.device("cpu"),
            )
            self.assertAlmostEqual(
                s_e625_pq["final_train_mse"], s_e625_mm["final_train_mse"], places=6
            )
            self.assertAlmostEqual(
                s_e625_pq["outer_assess_metrics"]["mse"],
                s_e625_mm["outer_assess_metrics"]["mse"],
                places=6,
            )


class E624ABMILAntigrokTest(unittest.TestCase):
    def test_tile_projector_init_gain_and_layernorm(self) -> None:
        torch.manual_seed(0)
        p_small = TileProjector(32, 16, dropout=0.0, hidden_dim=16, use_layernorm=True, weight_init_gain=0.1)
        torch.manual_seed(0)
        p_large = TileProjector(32, 16, dropout=0.0, hidden_dim=16, use_layernorm=True, weight_init_gain=1.0)
        ratio = float(
            (p_large.projection.weight.detach().norm() / p_small.projection.weight.detach().norm()).item()
        )
        self.assertAlmostEqual(ratio, 10.0, places=3)
        with self.assertRaises(ValueError):
            TileProjector(32, 16, dropout=0.0, weight_init_gain=0.0)

    def test_e624_run_arm_end_to_end_cpu(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            train_dir, val_dir, roster_path, mapping_path = _write_synthetic_dataset(root)
            parts = load_fold_partitions(
                train_dir=train_dir,
                val_dir=val_dir,
                roster_path=roster_path,
                roster_sha256=None,
                data_mapping_path=mapping_path,
                mapping_sha256=None,
                outer_fold=1,
                inner_val_fraction=0.20,
            )
            for arm_name in ("e609_baseline_512", "e624_antigrok_512_repl_cos"):
                traj = root / f"{arm_name}.jsonl"
                summary = run_e624_arm(
                    parts,
                    E624_ARMS[arm_name],
                    epochs=2,
                    train_tile_cap=16,
                    grad_accum_slides=4,
                    proj_dim=12,
                    attention_dim=8,
                    seed=0,
                    device=torch.device("cpu"),
                    trajectory_jsonl=traj,
                    workers=1,
                )
                self.assertTrue(np.isfinite(summary["final_train_mse"]))
                self.assertTrue(np.isfinite(summary["outer_assess_metrics"]["mse"]))
                self.assertIn("attention_faithfulness", summary["outer_assess_metrics"])
                lines = traj.read_text(encoding="utf-8").strip().splitlines()
                self.assertEqual(len(lines), 2)
                row0 = json.loads(lines[0])
                self.assertIn("norm_encoder", row0)
                self.assertIn("attention_ess_frac", row0)

    def test_e624_manifest_policy_and_overlay(self) -> None:
        job = render_e624()
        _assert_cluster_policy(self, job)
        self.assertEqual(job["metadata"]["name"], "mammaprint-e624-h1-abmil-antigrok-mig10-20261211-r4")
        pod = job["spec"]["template"]["spec"]
        script = pod["containers"][0]["command"][2]
        self.assertIn("train_dir.txt", script)
        self.assertIn("--convert-parquet-dir", script)
        self.assertIn("/scratch/memmap-embeddings/train", script)
        self.assertIn('--train-dir "${TRAIN_DIR}"', script)
        self.assertNotIn("nodeSelector", pod)
        reqs = pod["containers"][0]["resources"]["requests"]
        self.assertEqual(reqs["nvidia.com/mig-1g.10gb"], "1")
        self.assertNotIn("nvidia.com/gpu", reqs)
        self.assertEqual(reqs["cpu"], "8")
        self.assertEqual(reqs["memory"], "36Gi")
        env_by_name = {e["name"]: e for e in pod["containers"][0]["env"]}
        self.assertEqual(
            env_by_name["PYTORCH_CUDA_ALLOC_CONF"]["value"],
            "expandable_segments:True",
        )
        _assert_overlay_applies_cleanly(
            self,
            job,
            E624_BASE,
            expected_paths=(
                "ml/models/encoders/tile_projector.py",
                "scripts/ml/grokking_fold_utils.py",
                "scripts/ml/run_e624_h1_abmil_antigrok_diag.py",
            ),
        )
        match = re.search(r"printf '%s' ([A-Za-z0-9+/=]+) \| base64 --decode", script)
        assert match is not None
        patch_text = gzip.decompress(base64.b64decode(match.group(1))).decode("utf-8", "replace")
        self.assertIn("convert_parquet_dir_to_memmap", patch_text)
        self.assertNotIn("to_pylist()", patch_text)
        committed = json.loads(
            (ROOT / "outputs/experiment-overview/evidence/e624-h1-abmil-antigrok-mig10-r4.job.json").read_text(
                encoding="utf-8"
            )
        )
        self.assertEqual(job, committed)


class E625TransMILPPEGTest(unittest.TestCase):
    def test_nystrom_attention_short_and_long_sequences(self) -> None:
        attn = NystromAttention(dim=32, heads=4, num_landmarks=16)
        for seq_len in (8, 50):
            x = torch.randn(1, seq_len, 32, requires_grad=True)
            out = attn(x)
            self.assertEqual(out.shape, (1, seq_len, 32))
            self.assertTrue(torch.isfinite(out).all())
            out.sum().backward()
            self.assertTrue(torch.isfinite(x.grad).all())

    def test_real_grid_ppeg_modes_and_edge_cases(self) -> None:
        tokens = torch.randn(1, 10, 16)
        coords = torch.tensor(
            [[(i % 3) * 224.0, (i // 3) * 224.0] for i in range(9)], dtype=torch.float32
        )
        ppeg_id = RealGridPPEG(dim=16, mode="identity")
        torch.testing.assert_close(ppeg_id(tokens, coords), tokens)

        ppeg_real = RealGridPPEG(dim=16, mode="real_grid")
        out_real = ppeg_real(tokens, coords)
        self.assertEqual(out_real.shape, tokens.shape)
        torch.testing.assert_close(out_real[:, :1], tokens[:, :1])

        # Single-tile bag edge case
        out_one = ppeg_real(torch.randn(1, 2, 16), torch.tensor([[100.0, 200.0]]))
        self.assertEqual(out_one.shape, (1, 2, 16))
        self.assertTrue(torch.isfinite(out_one).all())

    def test_lookahead_wrapper_syncs_slow_weights(self) -> None:
        lin = nn.Linear(4, 1)
        opt = Lookahead(torch.optim.RAdam(lin.parameters(), lr=1e-2), k=2, alpha=0.5)
        w0 = lin.weight.detach().clone()
        for _ in range(2):
            opt.zero_grad()
            loss = lin(torch.ones(2, 4)).square().mean()
            loss.backward()
            opt.step()
        self.assertFalse(torch.allclose(lin.weight.detach(), w0))

    def test_e625_run_arm_end_to_end_cpu(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            train_dir, val_dir, roster_path, mapping_path = _write_synthetic_dataset(root)
            parts = load_fold_partitions(
                train_dir=train_dir,
                val_dir=val_dir,
                roster_path=roster_path,
                roster_sha256=None,
                data_mapping_path=mapping_path,
                mapping_sha256=None,
                outer_fold=1,
                inner_val_fraction=0.20,
            )
            for arm_name in (
                "e610_baseline_lookahead_ppeg",
                "e625_antigrok_adamw_ppeg",
                "e625_antigrok_adamw_nope",
            ):
                traj = root / f"{arm_name}.jsonl"
                summary = run_e625_arm(
                    parts,
                    E625_ARMS[arm_name],
                    epochs=2,
                    embed_dim=16,
                    num_heads=4,
                    num_landmarks=8,
                    seed=0,
                    device=torch.device("cpu"),
                    trajectory_jsonl=traj,
                )
                self.assertTrue(np.isfinite(summary["final_train_mse"]))
                self.assertIn("scale_gate_pass", summary["outer_assess_metrics"])
                lines = traj.read_text(encoding="utf-8").strip().splitlines()
                self.assertEqual(len(lines), 2)

    def test_e625_manifest_policy_and_overlay(self) -> None:
        job = render_e625()
        _assert_cluster_policy(self, job)
        self.assertEqual(job["metadata"]["name"], "mammaprint-e625-h1-transmil-antigrok-mig10-20261211-r4")
        pod = job["spec"]["template"]["spec"]
        script = pod["containers"][0]["command"][2]
        self.assertIn("train_dir.txt", script)
        self.assertIn("--convert-parquet-dir", script)
        self.assertIn("--include-coords", script)
        self.assertIn("--sort-raster", script)
        self.assertIn("/scratch/memmap-embeddings/train", script)
        self.assertIn('--train-dir "${TRAIN_DIR}"', script)
        self.assertNotIn("nodeSelector", pod)
        reqs = pod["containers"][0]["resources"]["requests"]
        self.assertEqual(reqs["nvidia.com/mig-1g.10gb"], "1")
        self.assertNotIn("nvidia.com/gpu", reqs)
        self.assertEqual(reqs["cpu"], "8")
        self.assertEqual(reqs["memory"], "36Gi")
        env_by_name = {e["name"]: e for e in pod["containers"][0]["env"]}
        self.assertEqual(
            env_by_name["PYTORCH_CUDA_ALLOC_CONF"]["value"],
            "expandable_segments:True",
        )
        _assert_overlay_applies_cleanly(
            self,
            job,
            E625_BASE,
            expected_paths=(
                "ml/models/aggregators/transmil_ppeg.py",
                "scripts/ml/grokking_fold_utils.py",
                "scripts/ml/run_e625_h1_transmil_antigrok_diag.py",
            ),
        )
        match = re.search(r"printf '%s' ([A-Za-z0-9+/=]+) \| base64 --decode", script)
        assert match is not None
        patch_text = gzip.decompress(base64.b64decode(match.group(1))).decode("utf-8", "replace")
        self.assertIn("convert_parquet_dir_to_memmap", patch_text)
        self.assertNotIn("to_pylist()", patch_text)
        committed = json.loads(
            (ROOT / "outputs/experiment-overview/evidence/e625-h1-transmil-antigrok-mig10-r4.job.json").read_text(
                encoding="utf-8"
            )
        )
        self.assertEqual(job, committed)


class E626ProvGigaPathLPFTTest(unittest.TestCase):
    def test_coord_rescaling_and_drift_utilities(self) -> None:
        coords = np.array([[224.0, 448.0]], dtype=np.float32)
        rescaled = rescale_coords_to_gigapath(coords)
        np.testing.assert_allclose(rescaled, np.array([[256.0, 512.0]], dtype=np.float32))

        enc = _MockLongNetEncoder(in_dim=16, embed_dim=16)
        head = nn.Linear(16, 1)
        groups = build_layer_decay_param_groups(
            enc, head, base_lr=1e-4, weight_decay=0.05, layer_decay=0.85, num_layers=2
        )
        self.assertGreater(len(groups), 1)

        w0 = snapshot_backbone_weights(enc)
        d0, _ = compute_backbone_drift(enc, w0)
        self.assertAlmostEqual(d0, 0.0, places=7)
        with torch.no_grad():
            enc.layers[0].weight.add_(0.1)
        d1, blocks = compute_backbone_drift(enc, w0)
        self.assertGreater(d1, 0.0)
        self.assertIn("layer_0", blocks)
        self.assertGreater(float(l2_sp_penalty(enc, w0).item()), 0.0)

    def test_e626_lpft_two_stage_drift_and_metrics_cpu(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            train_dir, val_dir, roster_path, mapping_path = _write_synthetic_dataset(root)
            parts = load_fold_partitions(
                train_dir=train_dir,
                val_dir=val_dir,
                roster_path=roster_path,
                roster_sha256=None,
                data_mapping_path=mapping_path,
                mapping_sha256=None,
                outer_fold=1,
                inner_val_fraction=0.20,
            )
            traj = root / "e626_lpft.jsonl"
            arm = E626_ARMS["e626_lpft_antigrok"]
            # Use 6 epochs (5 LP + 1 FT) to verify exact Stage 1 zero-drift -> Stage 2 non-zero drift!
            summary = run_e626_arm(
                parts,
                arm,
                epochs=6,
                grad_accum_slides=4,
                seed=0,
                device=torch.device("cpu"),
                use_amp=False,
                trajectory_jsonl=traj,
                encoder_factory=lambda in_d, dp: (_MockLongNetEncoder(in_d, 16), 16),
            )
            rows = [json.loads(line) for line in traj.read_text(encoding="utf-8").splitlines()]
            self.assertEqual(len(rows), 6)
            self.assertEqual(rows[0]["stage"], "lp")
            self.assertAlmostEqual(rows[4]["backbone_drift_l2"], 0.0, places=7)
            self.assertEqual(rows[5]["stage"], "ft")
            self.assertGreater(rows[5]["backbone_drift_l2"], 0.0)
            self.assertIsNotNone(summary["outer_assess_blind_epoch5_ckpt"])
            self.assertTrue(np.isfinite(summary["outer_assess_best_inner_ckpt"]["mse"]))

    def test_e626_renderer_refuses_missing_i06_card_and_validates_template(self) -> None:
        from scripts.ml.prov_gigapath_longnet import (
            GIGAPATH_CODE_COMMIT,
            GIGAPATH_HF_REVISION,
        )

        # Must refuse by default while E573 (I06) dataset card holds <run_id> placeholders.
        with self.assertRaises(ValueError):
            render_e626()

        # Placeholder draft succeeds, marks submission-blocked, uses per-job HF secret & pinned gigapath.
        job = render_e626(allow_placeholder=True)
        _assert_cluster_policy(self, job)
        ann = job["metadata"]["annotations"]
        self.assertEqual(
            ann["mammaprint.rationai.org/submission-blocked"],
            "unpublished-e573-prov-gigapath-uris",
        )
        self.assertEqual(ann["mammaprint.rationai.org/input-cards-published"], "false")
        self.assertEqual(ann["mammaprint.rationai.org/input-card-layout"], "sharded")
        self.assertEqual(ann["mammaprint.rationai.org/gigapath-code-commit"], GIGAPATH_CODE_COMMIT)
        self.assertIn(GIGAPATH_HF_REVISION, ann["mammaprint.rationai.org/encoder"])

        pod = job["spec"]["template"]["spec"]
        self.assertEqual(pod["nodeSelector"]["nvidia.com/gpu.product"], "NVIDIA-A40")
        self.assertEqual(pod["containers"][0]["resources"]["requests"]["nvidia.com/gpu"], "1")
        self.assertEqual(pod["containers"][0]["resources"]["requests"]["cpu"], "12")
        env_by_name = {e["name"]: e for e in pod["containers"][0]["env"]}
        self.assertEqual(
            env_by_name["HF_TOKEN"]["valueFrom"]["secretKeyRef"]["name"],
            f"{job['metadata']['name']}-hf",
        )
        script = pod["containers"][0]["command"][2]
        self.assertIn(GIGAPATH_CODE_COMMIT, script)
        self.assertNotIn("torchscale==0.3.0", script)
        self.assertIn("--weights-path", script)

        _assert_overlay_applies_cleanly(
            self,
            job,
            E626_BASE,
            expected_paths=(
                "scripts/ml/grokking_fold_utils.py",
                "scripts/ml/prov_gigapath_longnet.py",
                "scripts/ml/run_e626_gigapath_longnet_antigrok_diag.py",
            ),
        )

        # Committed draft manifest matches live renderer byte-for-byte.
        committed = json.loads(
            (
                ROOT
                / "outputs/experiment-overview/evidence/e626-gigapath-longnet-antigrok.job.json"
            ).read_text(encoding="utf-8")
        )
        self.assertEqual(job, committed)

        # With a valid published sharded E573 card OR split card, render_e626() succeeds without allow_placeholder.
        with tempfile.TemporaryDirectory() as tmp:
            sharded_card = Path(tmp) / "sharded.yaml"
            sharded_card.write_text(
                "shard_runs:\n"
                "  0: 0123456789abcdef0123456789abcdef\n"
                "  1: 1123456789abcdef0123456789abcdef\n"
                "  2: 2123456789abcdef0123456789abcdef\n"
                "  3: 3123456789abcdef0123456789abcdef\n",
                encoding="utf-8",
            )
            pub_sharded = render_e626(card_path=sharded_card, allow_placeholder=False)
            self.assertNotIn(
                "mammaprint.rationai.org/submission-blocked",
                pub_sharded["metadata"]["annotations"],
            )
            self.assertEqual(
                pub_sharded["metadata"]["annotations"][
                    "mammaprint.rationai.org/input-card-layout"
                ],
                "sharded",
            )

            split_card = Path(tmp) / "split.yaml"
            split_card.write_text(
                "uris:\n"
                "  train: mlflow-artifacts:/3/0123456789abcdef0123456789abcdef/artifacts/train\n"
                "  val: mlflow-artifacts:/3/0123456789abcdef0123456789abcdef/artifacts/val\n",
                encoding="utf-8",
            )
            pub_split = render_e626(card_path=split_card, allow_placeholder=False)
            self.assertNotIn(
                "mammaprint.rationai.org/submission-blocked",
                pub_split["metadata"]["annotations"],
            )
            self.assertEqual(
                pub_split["metadata"]["annotations"][
                    "mammaprint.rationai.org/input-card-layout"
                ],
                "split",
            )

    def test_e626_extracts_layer_11_cls_when_all_layer_embed_supported(self) -> None:
        from scripts.ml.run_e626_gigapath_longnet_antigrok_diag import (
            _forward_cls,
            _supports_all_layer_embed,
        )

        class _MultiLayerLongNet(nn.Module):
            def forward(
                self, x: Tensor, coords: Tensor, all_layer_embed: bool = False
            ) -> list[Tensor]:
                assert all_layer_embed is True
                return [torch.full((1, 8), float(i)) for i in range(13)]

        enc = _MultiLayerLongNet()
        self.assertTrue(_supports_all_layer_embed(enc))
        out = _forward_cls(
            enc,
            torch.zeros(1, 4, 16),
            torch.zeros(1, 4, 2),
            use_all_layer_embed=True,
        )
        torch.testing.assert_close(out, torch.full((1, 8), 11.0))


if __name__ == "__main__":
    unittest.main()
