"""Unit tests for the Prov-GigaPath E573 (I06) and E579 (I12) pipeline and LongNet utilities."""

from __future__ import annotations

import base64
import csv
import gzip
import hashlib
import json
import shutil
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

import numpy as np
import pyarrow as pa
import pyarrow.parquet as pq
import torch
from torch import Tensor, nn

from preprocessing.slide_statistics import file_digest, write_json
from scripts.ml.fit_magnification_mask_screen import stratified_record_draws
from scripts.ml.prov_gigapath_longnet import (
    GIGAPATH_CODE_COMMIT,
    GIGAPATH_HF_REVISION,
    build_prov_gigapath_slide_encoder,
    rescale_coords_to_gigapath,
    resolve_gigapath_tile_card,
    sdpa_lse_flash_attn_func,
)
from scripts.ml.render_e573_prov_gigapath_embed_jobs import (
    REVISION as E573_REVISION,
    render as render_e573_embed_all,
)
from scripts.ml.render_e573_prov_gigapath_ridge_job import (
    render as render_e573_ridge,
)
from scripts.ml.render_e579_prov_gigapath_slide_job import (
    render as render_e579_slide,
)
from scripts.ml.render_magnification_mask_screen_jobs import PAYLOAD_ENV
from scripts.ml.run_e563_h1_residual90_ridge import (
    COHORTS,
    DRAWS,
    SEED,
    draw_digest,
    score_cohorts,
)
from scripts.ml.run_e573_prov_gigapath_embed import (
    WIDTH as TILE_WIDTH,
    check_layout,
    coordinate_parity,
)
from scripts.ml.run_e573_prov_gigapath_ridge import (
    coordinate_digests,
    refuse_unpublished,
)
from scripts.ml.run_e579_prov_gigapath_slide_embed_and_ridge import (
    run as run_e579,
)


ROOT = Path(__file__).resolve().parents[1]


def _assert_cluster_policy(case: unittest.TestCase, job: dict) -> None:
    spec = job["spec"]
    pod_spec = spec["template"]["spec"]
    case.assertEqual(spec["backoffLimit"], 0)
    case.assertNotIn("activeDeadlineSeconds", spec)
    case.assertNotIn("activeDeadlineSeconds", pod_spec)
    case.assertFalse(pod_spec["automountServiceAccountToken"])
    case.assertTrue(pod_spec["securityContext"]["runAsNonRoot"])
    for container in pod_spec["containers"]:
        resources = container.get("resources", {})
        case.assertEqual(resources["requests"], resources["limits"])
        for bucket in ("requests", "limits"):
            case.assertNotIn("ephemeral-storage", resources.get(bucket, {}))
        case.assertFalse(container["securityContext"]["allowPrivilegeEscalation"])
        env_by_name = {item["name"]: item for item in container.get("env", [])}
        if "HF_TOKEN" in env_by_name:
            secret_name = env_by_name["HF_TOKEN"]["valueFrom"]["secretKeyRef"]["name"]
            case.assertEqual(secret_name, f"{job['metadata']['name']}-hf")
            case.assertLessEqual(len(secret_name), 63)
        if PAYLOAD_ENV in env_by_name:
            raw = base64.b64decode(env_by_name[PAYLOAD_ENV]["value"], validate=True)
            sha = job["metadata"]["annotations"][
                "mammaprint.rationai.org/source-payload-sha256"
            ]
            case.assertEqual(hashlib.sha256(raw).hexdigest(), sha)
            files = json.loads(gzip.decompress(raw))
            case.assertTrue(
                "screen-config.json" in files or "e573-config.json" in files,
                f"Expected packaged config JSON in {sorted(files)}",
            )
    for volume in pod_spec.get("volumes", []):
        if volume["name"] == "scratch":
            case.assertNotIn("sizeLimit", volume["emptyDir"])


class ProvGigaPathLongNetUtilitiesTest(unittest.TestCase):
    def test_rescale_coords_exact_rounding_and_bounds_check(self) -> None:
        # Exact multiples of 224 must land on exact multiples of 256 so floor(c/256) == grid idx.
        grid_idx = np.arange(0, 999, 111, dtype=np.int64)
        coords_224 = np.stack([grid_idx * 224, grid_idx * 224], axis=1)
        rescaled = rescale_coords_to_gigapath(coords_224)
        self.assertEqual(rescaled.dtype, np.float32)
        np.testing.assert_array_equal(
            np.floor(rescaled / 256.0).astype(np.int64),
            np.stack([grid_idx, grid_idx], axis=1),
        )
        # Negative and out-of-range (>= 1000 * 224 = 224000) coordinates must fail fast.
        with self.assertRaises(ValueError):
            rescale_coords_to_gigapath(np.array([[-224, 0]], dtype=np.int64))
        with self.assertRaises(ValueError):
            rescale_coords_to_gigapath(np.array([[224000, 0]], dtype=np.int64))

    def test_sdpa_lse_flash_attn_func_matches_reference_and_backprops(self) -> None:
        torch.manual_seed(42)
        for is_causal in (False, True):
            q = torch.randn(2, 17, 4, 32, dtype=torch.float32, requires_grad=True)
            k = torch.randn(2, 17, 4, 32, dtype=torch.float32, requires_grad=True)
            v = torch.randn(2, 17, 4, 32, dtype=torch.float32, requires_grad=True)
            out, lse = sdpa_lse_flash_attn_func(q, k, v, is_causal=is_causal)
            self.assertEqual(out.shape, (2, 17, 4, 32))
            self.assertEqual(lse.shape, (2, 4, 17))

            scale = 32**-0.5
            qt, kt, vt = q.transpose(1, 2), k.transpose(1, 2), v.transpose(1, 2)
            logits = torch.matmul(qt, kt.transpose(-2, -1)) * scale
            if is_causal:
                mask = torch.triu(torch.ones((17, 17), dtype=torch.bool), diagonal=1)
                logits = logits.masked_fill(mask, float("-inf"))
            ref_lse = torch.logsumexp(logits, dim=-1)
            ref_out = torch.matmul(torch.softmax(logits, dim=-1), vt).transpose(1, 2)
            torch.testing.assert_close(out, ref_out, atol=1e-5, rtol=1e-5)
            torch.testing.assert_close(lse, ref_lse, atol=1e-5, rtol=1e-5)

            loss = out.square().mean() + lse.mean()
            loss.backward()
            self.assertTrue(torch.isfinite(q.grad).all())
            self.assertTrue(torch.isfinite(k.grad).all())
            self.assertTrue(torch.isfinite(v.grad).all())

    def test_build_slide_encoder_strict_state_dict_allows_only_pos_embed_missing(self) -> None:
        class _DummyLongNet(nn.Module):
            embed_dim = 768

            def __init__(self) -> None:
                super().__init__()
                self.register_buffer("pos_embed", torch.zeros(1, 4, 768), persistent=True)
                self.proj = nn.Linear(16, 768)

        with tempfile.TemporaryDirectory() as tmp:
            good_ckpt = Path(tmp) / "good.pth"
            bad_ckpt = Path(tmp) / "bad.pth"
            ref = _DummyLongNet()
            sd = {k: v for k, v in ref.state_dict().items() if k != "pos_embed"}
            torch.save({"model": sd}, good_ckpt)
            torch.save({"model": {**sd, "unexpected_key": torch.zeros(1)}}, bad_ckpt)

            with (
                patch("scripts.ml.prov_gigapath_longnet.install_pytorch_flash_attn_shim"),
                patch("timm.create_model", side_effect=lambda *a, **kw: _DummyLongNet()),
            ):
                model, dim = build_prov_gigapath_slide_encoder(weights_path=good_ckpt)
                self.assertEqual(dim, 768)
                self.assertIsInstance(model, _DummyLongNet)
                with self.assertRaises(ValueError):
                    build_prov_gigapath_slide_encoder(weights_path=bad_ckpt)

    def test_resolve_gigapath_tile_card_sharded_and_split(self) -> None:
        published = resolve_gigapath_tile_card(root=ROOT, allow_placeholder=False)
        self.assertFalse(published["pending"])
        self.assertEqual(published["layout"], "sharded")
        self.assertEqual(len(published["shards"]), 4)
        for uri in published["shards"].values():
            self.assertNotIn("<run_id>", uri)

        with tempfile.TemporaryDirectory() as tmp:
            draft_card = Path(tmp) / "l1.yaml"
            draft_card.write_text(
                'shard_runs:\n  "0": "<run_id>"\n  "1": "a"\n  "2": "b"\n  "3": "c"\n',
                encoding="utf-8",
            )
            with self.assertRaises(ValueError):
                resolve_gigapath_tile_card(
                    root=ROOT, card_path=draft_card, allow_placeholder=False
                )
            draft = resolve_gigapath_tile_card(
                root=ROOT, card_path=draft_card, allow_placeholder=True
            )
            self.assertTrue(draft["pending"])
            self.assertEqual(draft["layout"], "sharded")
            self.assertEqual(len(draft["shards"]), 4)


class E573ManifestAndGateTest(unittest.TestCase):
    def test_e573_embed_4shard_manifest_policy_and_committed_parity(self) -> None:
        manifest = render_e573_embed_all()
        self.assertEqual(manifest["kind"], "List")
        self.assertEqual(len(manifest["items"]), 4)
        for idx, job in enumerate(manifest["items"]):
            _assert_cluster_policy(self, job)
            self.assertEqual(
                job["metadata"]["name"],
                f"mammaprint-e573-gigapath-embed-s{idx:02d}-20261211",
            )
            ann = job["metadata"]["annotations"]
            self.assertEqual(
                ann["mammaprint.rationai.org/encoder"],
                f"prov-gigapath/prov-gigapath@{E573_REVISION}",
            )
            self.assertEqual(ann["mammaprint.rationai.org/shard"], f"{idx}/4")
            pod = job["spec"]["template"]["spec"]
            self.assertEqual(pod["nodeSelector"]["nvidia.com/gpu.product"], "NVIDIA-A40")
            self.assertEqual(pod["containers"][0]["resources"]["requests"]["nvidia.com/gpu"], "1")
            self.assertEqual(pod["containers"][0]["resources"]["requests"]["cpu"], "12")
            self.assertEqual(pod["containers"][0]["resources"]["requests"]["memory"], "48Gi")

        committed = json.loads(
            (
                ROOT
                / "outputs/experiment-overview/evidence/e573-prov-gigapath-embed.jobs.json"
            ).read_text(encoding="utf-8")
        )
        self.assertEqual(manifest, committed)

    def test_e573_ridge_manifest_refuses_unpublished_and_matches_committed(self) -> None:
        job = render_e573_ridge(require_published=True)
        _assert_cluster_policy(self, job)
        ann = job["metadata"]["annotations"]
        self.assertEqual(ann["mammaprint.rationai.org/input-cards-published"], "true")
        self.assertNotIn("mammaprint.rationai.org/submission-blocked", ann)
        pod = job["spec"]["template"]["spec"]
        self.assertEqual(pod["nodeSelector"]["kubernetes.io/arch"], "amd64")
        self.assertTrue(pod["containers"][0]["securityContext"]["readOnlyRootFilesystem"])
        self.assertEqual(pod["containers"][0]["resources"]["requests"]["cpu"], "4")
        self.assertEqual(pod["containers"][0]["resources"]["requests"]["memory"], "8Gi")

        committed = json.loads(
            (
                ROOT
                / "outputs/experiment-overview/evidence/e573-prov-gigapath-ridge.job.json"
            ).read_text(encoding="utf-8")
        )
        self.assertEqual(job, committed)

        with tempfile.TemporaryDirectory() as tmp:
            fake_card = (
                Path(tmp)
                / "configs/data/embedded/cancer_mask_5_qc_residual90_prov_gigapath/l1.yaml"
            )
            fake_card.parent.mkdir(parents=True)
            fake_card.write_text(
                'shard_runs:\n  "0": "<run_id>"\n  "1": "a"\n  "2": "b"\n  "3": "c"\n',
                encoding="utf-8",
            )
            with self.assertRaises(ValueError):
                render_e573_ridge(require_published=True, root=Path(tmp))
            draft = render_e573_ridge(require_published=False, root=Path(tmp))
            self.assertEqual(
                draft["metadata"]["annotations"]["mammaprint.rationai.org/submission-blocked"],
                "unpublished-e573-prov-gigapath-card",
            )

    def test_e573_layout_and_coordinate_parity_gate(self) -> None:
        good_mod = SimpleNamespace(
            has_class_token=True,
            patch_embed=SimpleNamespace(grid_size=(14, 14)),
            embed_dim=TILE_WIDTH,
            num_classes=0,
            head=nn.Identity(),
            pretrained_cfg={"architecture": "vit_giant_patch14_dinov2"},
        )
        layout = check_layout(good_mod)
        self.assertEqual(layout["grid_size"], [14, 14])
        self.assertEqual(layout["embed_dim"], TILE_WIDTH)

        bad_mod = SimpleNamespace(**(vars(good_mod) | {"num_classes": 1000}))
        with self.assertRaises(ValueError):
            check_layout(bad_mod)

        xy = np.array([[0, 0], [224, 0], [224, 224]], dtype=np.int64)
        feats = np.ones((3, TILE_WIDTH), dtype=np.float32) * 0.5
        stored = pa.table(
            {
                "x": pa.array(xy[::-1, 0], type=pa.int64()),
                "y": pa.array(xy[::-1, 1], type=pa.int64()),
            }
        )
        gate = coordinate_parity(xy, feats, stored)
        self.assertTrue(gate["coordinates_match"])
        self.assertEqual(gate["tiles"], 3)

        # Mismatched coordinates or degenerate zero vectors must fail fast.
        with self.assertRaises(ValueError):
            coordinate_parity(xy + 224, feats, stored)
        with self.assertRaises(ValueError):
            coordinate_parity(xy, np.zeros_like(feats), stored)

        with self.assertRaises(ValueError):
            refuse_unpublished({"0": "mlflow-artifacts:/3/<run_id>/artifacts"})


class E579FrozenSlideEncoderAndRidgeTest(unittest.TestCase):
    def test_e579_manifest_refuses_unpublished_and_matches_committed(self) -> None:
        job = render_e579_slide(require_published=True)
        _assert_cluster_policy(self, job)
        ann = job["metadata"]["annotations"]
        self.assertEqual(ann["mammaprint.rationai.org/input-cards-published"], "true")
        self.assertNotIn("mammaprint.rationai.org/submission-blocked", ann)
        self.assertEqual(
            ann["mammaprint.rationai.org/encoder"],
            f"prov-gigapath/prov-gigapath@{GIGAPATH_HF_REVISION}",
        )
        self.assertEqual(
            ann["mammaprint.rationai.org/gigapath-code-commit"], GIGAPATH_CODE_COMMIT
        )
        pod = job["spec"]["template"]["spec"]
        self.assertEqual(pod["nodeSelector"]["nvidia.com/gpu.product"], "NVIDIA-A40")
        self.assertEqual(pod["containers"][0]["resources"]["requests"]["nvidia.com/gpu"], "1")
        self.assertEqual(pod["containers"][0]["resources"]["requests"]["cpu"], "8")
        self.assertEqual(pod["containers"][0]["resources"]["requests"]["memory"], "32Gi")
        script = pod["containers"][0]["args"][0]
        self.assertIn(GIGAPATH_CODE_COMMIT, script)
        self.assertIn("download_slide_encoder_weights", script)

        committed = json.loads(
            (
                ROOT
                / "outputs/experiment-overview/evidence/e579-prov-gigapath-slide.job.json"
            ).read_text(encoding="utf-8")
        )
        self.assertEqual(job, committed)

        with tempfile.TemporaryDirectory() as tmp:
            fake_card = (
                Path(tmp)
                / "configs/data/embedded/cancer_mask_5_qc_residual90_prov_gigapath/l1.yaml"
            )
            fake_card.parent.mkdir(parents=True)
            fake_card.write_text(
                'shard_runs:\n  "0": "<run_id>"\n  "1": "a"\n  "2": "b"\n  "3": "c"\n',
                encoding="utf-8",
            )
            with self.assertRaises(ValueError):
                render_e579_slide(require_published=True, root=Path(tmp))
            draft = render_e579_slide(require_published=False, root=Path(tmp))
            self.assertEqual(
                draft["metadata"]["annotations"]["mammaprint.rationai.org/submission-blocked"],
                "unpublished-e573-prov-gigapath-card",
            )

    def test_e579_end_to_end_synthetic_cpu_extract_publish_and_ridge(self) -> None:
        rng = np.random.default_rng(7)
        embed_dim = 16
        n_train, n_val = 20, 10
        n_total = n_train + n_val

        class _FakeFrozenLongNet(nn.Module):
            def __init__(self) -> None:
                super().__init__()
                self.proj = nn.Linear(TILE_WIDTH, embed_dim, bias=False)
                nn.init.normal_(self.proj.weight, std=0.05)

            def forward(
                self, x: Tensor, coords: Tensor, all_layer_embed: bool = False
            ) -> list[Tensor]:
                assert all_layer_embed is True
                base = self.proj(x.mean(dim=1)) + coords.mean(dim=1, keepdim=False)[:, :1] * 1e-5
                return [base * (1.0 + 0.05 * i) for i in range(13)]

        class _FakeMlflowClient:
            def __init__(self, store: Path) -> None:
                self.store = store
                self.run_id = "f" * 32
                self.logged: list[tuple[str, str]] = []
                self.status: str | None = None

            def create_run(self, experiment_id, tags=None, run_name=None):
                return SimpleNamespace(info=SimpleNamespace(run_id=self.run_id))

            def log_artifact(self, run_id, local_path, artifact_path=None):
                dest = self.store / (artifact_path or "")
                dest.mkdir(parents=True, exist_ok=True)
                shutil.copy2(local_path, dest / Path(local_path).name)
                self.logged.append((artifact_path or "", Path(local_path).name))

            def set_terminated(self, run_id, status="FINISHED"):
                self.status = status

        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            scratch = root / "scratch"
            scratch.mkdir()
            e563_dir = root / "e563"
            e563_dir.mkdir()
            mlflow_store = root / "mlflow"
            mlflow_store.mkdir()

            roster_rows = []
            mapping_rows = []
            ids = []
            splits = []
            targets = []
            folds = []
            families = []
            counts = []
            h1_features = np.empty((n_total, TILE_WIDTH), dtype=np.float32)
            xy_by_slide: dict[str, np.ndarray] = {}

            shard_dirs = {}
            shard_rows: dict[str, list[dict]] = {str(i): [] for i in range(4)}
            for i in range(4):
                sdir = root / f"shard_{i}"
                (sdir / "embeddings").mkdir(parents=True)
                (sdir / "metadata").mkdir(parents=True)
                shard_dirs[str(i)] = str(sdir)

            for idx in range(n_total):
                is_train = idx < n_train
                split = "train" if is_train else "val"
                sid = f"S_{split}_{idx:02d}"
                fold = ((idx % 5) + 1) if is_train else 0
                rec = f"FAM{idx:03d}"
                y_val = float((1.0 if idx % 2 == 0 else -1.0) * (0.35 + 0.1 * (idx % 3)))
                n_tiles = 6
                xy = np.array([[t * 224, (t % 2) * 224] for t in range(n_tiles)], dtype=np.int64)
                bag = rng.normal(loc=y_val * 0.6, scale=0.3, size=(n_tiles, TILE_WIDTH)).astype(
                    np.float32
                )
                h1_features[idx] = rng.normal(
                    loc=y_val * 0.4, scale=0.35, size=(TILE_WIDTH,)
                ).astype(np.float32)

                shard_key = str(idx % 4)
                pq_path = Path(shard_dirs[shard_key]) / "embeddings" / f"{sid}.parquet"
                pq.write_table(
                    pa.table(
                        {
                            "x": pa.array(xy[:, 0], type=pa.int64()),
                            "y": pa.array(xy[:, 1], type=pa.int64()),
                            "embedding": pa.FixedSizeListArray.from_arrays(
                                pa.array(bag.ravel()), TILE_WIDTH
                            ),
                        }
                    ),
                    pq_path,
                )
                shard_rows[shard_key].append(
                    {
                        "slide_id": sid,
                        "split": split,
                        "tiles": n_tiles,
                        "bytes": pq_path.stat().st_size,
                        "sha256": file_digest(pq_path),
                    }
                )
                ids.append(sid)
                splits.append(split)
                targets.append(y_val)
                folds.append(fold)
                families.append(rec)
                counts.append(n_tiles)
                xy_by_slide[sid] = xy[np.lexsort((xy[:, 1], xy[:, 0]))]
                roster_rows.append(
                    {"slide_id": sid, "split": split, "record_num": rec, "fold": fold}
                )
                mapping_rows.append(
                    {
                        "path": f"/slides/{sid}.mrxs",
                        "split": split,
                        "record_num": rec,
                        "mammaprint_index": y_val,
                        "type": "a luminal" if y_val >= 0 else "b luminal",
                    }
                )

            from scripts.ml.run_e573_prov_gigapath_ridge import (
                READOUT as E573_READOUT,
                SELECTION_DIGEST as E573_SELECTION_DIGEST,
                WORKFLOW as E573_WORKFLOW,
            )

            roster_path = root / "roster.csv"
            with roster_path.open("w", newline="", encoding="utf-8") as fh:
                w = csv.DictWriter(fh, fieldnames=["slide_id", "split", "record_num", "fold"])
                w.writeheader()
                w.writerows(roster_rows)
            mapping_path = root / "data_mapping.csv"
            with mapping_path.open("w", newline="", encoding="utf-8") as fh:
                w = csv.DictWriter(
                    fh,
                    fieldnames=["path", "split", "record_num", "mammaprint_index", "type"],
                )
                w.writeheader()
                w.writerows(mapping_rows)
            roster_sha = file_digest(roster_path)
            mapping_sha = file_digest(mapping_path)

            for shard_key, rows in shard_rows.items():
                rows[0]["coord_parity"] = {"coordinates_match": True, "tiles": rows[0]["tiles"]}
                write_json(
                    Path(shard_dirs[shard_key]) / "metadata" / "shard_manifest.json",
                    {
                        "tags": {
                            "workflow": E573_WORKFLOW,
                            "encoder_revision": GIGAPATH_HF_REVISION,
                            "readout": E573_READOUT,
                            "feature_dim": str(TILE_WIDTH),
                            "selection_digest": E573_SELECTION_DIGEST,
                            "roster_sha256": roster_sha,
                            "shard": shard_key,
                            "shards": "4",
                        },
                        "slides": rows,
                    },
                )

            ids_arr = np.array(ids)
            targets_arr = np.array(targets, dtype=np.float64)
            folds_arr = np.array(folds, dtype=np.int64)
            families_arr = np.array(families)
            train_idx = np.flatnonzero([s == "train" for s in splits])
            val_idx = np.flatnonzero([s == "val" for s in splits])
            counts_arr = np.array(counts, dtype=np.int64)

            e563_scores = score_cohorts(
                h1_features, targets_arr, families_arr, folds_arr, train_idx, val_idx
            )
            np.savez_compressed(
                e563_dir / "pooled-h1_residual90.private.npz",
                slide_ids=ids_arr,
                features=h1_features,
                counts=counts_arr,
            )
            np.savez_compressed(
                e563_dir / "predictions.private.npz",
                train_ids=ids_arr[train_idx],
                val_ids=ids_arr[val_idx],
                **{f"h1_residual90__{c}": e563_scores[c] for c in COHORTS},
            )
            witnesses = {}
            for cohort, idx_arr in zip(COHORTS, (train_idx, val_idx), strict=True):
                draws = stratified_record_draws(
                    targets_arr[idx_arr] >= 0, families_arr[idx_arr], DRAWS, SEED
                )
                witnesses[cohort] = {
                    "bootstrap_draw_sha256": draw_digest(draws),
                    "auroc": float(
                        __import__("sklearn.metrics").metrics.roc_auc_score(
                            targets_arr[idx_arr] >= 0, e563_scores[cohort]
                        )
                    ),
                    "index_mae": float(
                        np.mean(np.abs(e563_scores[cohort] - targets_arr[idx_arr]))
                    ),
                    "predictions_sha256": hashlib.sha256(
                        np.ascontiguousarray(e563_scores[cohort], dtype="<f8").tobytes()
                    ).hexdigest(),
                }
            write_json(
                e563_dir / "aggregate.json",
                {
                    "experiment": "E563",
                    "head_sha256": "deadbeef",
                    "cohorts": {
                        c: {
                            "bootstrap_draw_sha256": witnesses[c]["bootstrap_draw_sha256"],
                            "arm_metrics": {
                                "h1_residual90": {
                                    "auroc": witnesses[c]["auroc"],
                                    "index_mae": witnesses[c]["index_mae"],
                                }
                            },
                        }
                        for c in COHORTS
                    },
                },
            )
            write_json(
                e563_dir / "manifest.json",
                {
                    "experiment": "E563",
                    "head_sha256": "deadbeef",
                    "roster_sha256": roster_sha,
                    "mapping_sha256": mapping_sha,
                    "artifacts": {
                        p.name: file_digest(p)
                        for p in sorted(e563_dir.iterdir())
                        if p.name != "manifest.json"
                    },
                },
            )
            e563_manifest_sha = file_digest(e563_dir / "manifest.json")
            coord_witness = coordinate_digests(ids, splits, xy_by_slide)

            cfg = {
                "reference_roster": {"path": str(roster_path), "sha256": roster_sha},
                "data_mapping": {"path": str(mapping_path), "sha256": mapping_sha},
                "e563": {
                    "directory": str(e563_dir),
                    "manifest_sha256": e563_manifest_sha,
                    "head_sha256": "deadbeef",
                },
                "witnesses": witnesses,
                "coordinates": coord_witness,
                "embeddings": {
                    "card": "synthetic",
                    "card_sha256": "0" * 64,
                    "shards": shard_dirs,
                },
            }
            fake_client = _FakeMlflowClient(mlflow_store)
            out_dir = root / "e579_out"
            with (
                patch(
                    "scripts.ml.run_e579_prov_gigapath_slide_embed_and_ridge.refuse_unpublished"
                ),
                patch(
                    "scripts.ml.run_e573_prov_gigapath_ridge.ROSTER_SHA256", roster_sha
                ),
                patch(
                    "scripts.ml.run_e586_h1_fold_ensemble.ROSTER_SHA256", roster_sha
                ),
                patch(
                    "scripts.ml.run_e586_h1_fold_ensemble.MAPPING_SHA256", mapping_sha
                ),
                patch(
                    "scripts.ml.run_e586_h1_fold_ensemble.SPLIT_COUNTS",
                    {"train": n_train, "val": n_val},
                ),
                patch(
                    "scripts.ml.run_e579_prov_gigapath_slide_embed_and_ridge.SPLIT_COUNTS",
                    {"train": n_train, "val": n_val},
                ),
            ):
                agg = run_e579(
                    cfg,
                    out_dir,
                    scratch,
                    device="cpu",
                    use_amp=False,
                    client=fake_client,
                    encoder_factory=lambda dev: (_FakeFrozenLongNet().to(dev), embed_dim),
                )

            self.assertEqual(fake_client.status, "FINISHED")
            self.assertEqual(agg["experiment"], "E579")
            self.assertEqual(agg["mlflow_run_id"], "f" * 32)
            self.assertTrue((mlflow_store / "slide_embeddings" / "slide_embeddings.private.parquet").is_file())
            self.assertTrue((out_dir / "manifest.json").is_file())
            primary = agg["cohorts"][COHORTS[0]]
            self.assertIn("gigapath_layer11_cls_minus_e563", primary["contrasts"])
            self.assertIn("gigapath_layer11_cls_minus_gigapath_tile_mean", primary["contrasts"])
            self.assertIn("h1_plus_gigapath_layer11_cls_minus_e563", primary["contrasts"])
            self.assertIn("slide_cls_alone", primary["decisions"])
            self.assertIn("h1_concat_slide_cls", primary["decisions"])
            # Printed aggregate must contain zero slide identifiers.
            dumped = json.dumps(agg)
            for sid in ids:
                self.assertNotIn(sid, dumped)


if __name__ == "__main__":
    unittest.main()
