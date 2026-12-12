"""Orthogonality & zero-leakage stacking of E631/E635 Attention MIL with E636 PANTHER+FCOS (E641).

Loads the already-completed, persisted 5-fold x 3-seed prediction archives from:
- E631 anti-grokking gated ABMIL (`e631_antigrok_512_cos`, 15 fits)
- E635 IdentityEncoder + z-scored AttentionMIL (`e635_id_attn_head_reg` and
  `e635_id_attn_nominal`, 15 fits each)

Replays exact canonical E563 (`uniform`), E636 `panther_c24_epi`, and E636
`panther_c24_epi_plus_fcos_inter` on the identical H-optimus-1 L1 CM5 residual90
bags (verified to <= 1e-10 against committed witnesses), and tests pre-specified
zero-parameter blend weights `w_mil in (0.20, 0.35, 0.50)` so there is zero
cross-fold meta-learner leakage.

Runs CPU-only (zero GPU retraining required). Test split is never opened.
"""

from __future__ import annotations

import argparse
import hashlib
import json
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from time import perf_counter
from typing import Any

import numpy as np
from scipy.stats import spearmanr
from sklearn.decomposition import PCA
from sklearn.mixture import GaussianMixture
from threadpoolctl import threadpool_limits

from scripts.ml.e595_ridge_core import (
    DRAWS,
    POOL_WORKERS,
    SEED,
    TOL,
    WIDTH,
    arm_metrics,
    cross_validation,
    draw_digest,
    open_archives,
    paired_contrast,
    purged_indices,
    refuse_unpublished,
    score_cohorts,
)
from scripts.ml.fit_magnification_mask_screen import stratified_record_draws
from scripts.ml.panther_core import PCA_DIM, PROTO_SEED, load_dev_cohort
from scripts.ml.run_e628_h1_panther_epithelial_fcos import (
    COLUMNS,
    PARENT_TILES,
    RESIDUAL_COORDINATES,
    RESIDUAL_TILES,
    PrototypeModel,
    extract_clean_bag,
    fetch_fcos_densities,
    subsample_tiles,
    weighted_panther_proto_block,
)
from scripts.ml.run_e636_h1_panther_multiscale_epi_fcos import gram_ridge_with_fcos_modes


EXPERIMENT = "E641"
PANTHER_C = 24
OUTER_FOLDS = (1, 2, 3, 4, 5)
SEEDS = (0, 1, 2)
BLEND_WEIGHTS = (0.20, 0.35, 0.50)
MIL_SPECS = (
    ("e631_abmil", "e631_fits_dir", "e631_antigrok_512_cos"),
    ("e635_head_reg", "e635_fits_dir", "e635_id_attn_head_reg"),
    ("e635_nominal", "e635_fits_dir", "e635_id_attn_nominal"),
)


def _record_stage(scratch: Path, stage: str) -> None:
    scratch.mkdir(parents=True, exist_ok=True)
    (scratch / "e641.stage").write_text(stage, encoding="utf-8")


def load_saved_mil_arm(
    fit_dir: Path,
    arm_name: str,
    train_ids: np.ndarray,
    val_ids: np.ndarray,
    *,
    outer_folds: tuple[int, ...] = OUTER_FOLDS,
    seeds: tuple[int, ...] = SEEDS,
) -> tuple[np.ndarray, np.ndarray]:
    """Assemble persisted 5-fold x 3-seed MIL predictions aligned to ``train_ids`` and ``val_ids``."""
    train_pos = {str(sid): idx for idx, sid in enumerate(train_ids)}
    val_pos = {str(sid): idx for idx, sid in enumerate(val_ids)}
    if len(train_pos) != len(train_ids) or len(val_pos) != len(val_ids):
        raise ValueError("Duplicate slide IDs in cohort ordering")

    oof_seed_preds = np.full((len(seeds), len(train_ids)), np.nan, dtype=np.float64)
    val_fit_preds = np.full(
        (len(outer_folds) * len(seeds), len(val_ids)), np.nan, dtype=np.float64
    )

    fit_cursor = 0
    for fold in outer_folds:
        for s_idx, seed in enumerate(seeds):
            path = fit_dir / f"{arm_name}_f{fold}_s{seed}.npz"
            if not path.is_file():
                raise FileNotFoundError(f"Missing persisted MIL fit archive: {path}")
            with np.load(path, allow_pickle=False) as data:
                a_ids = [str(s) for s in data["assess_slide_ids"].tolist()]
                a_preds = np.asarray(data["assess_preds"], dtype=np.float64)
                v_ids = [str(s) for s in data["val_slide_ids"].tolist()]
                v_preds = np.asarray(data["val_preds"], dtype=np.float64)

            if len(a_ids) != len(a_preds) or len(v_ids) != len(v_preds):
                raise ValueError(f"Mismatched ID/prediction lengths in {path}")
            for sid, pred in zip(a_ids, a_preds, strict=True):
                if sid not in train_pos:
                    raise KeyError(f"Unexpected train slide ID in {path}")
                pos = train_pos[sid]
                if np.isfinite(oof_seed_preds[s_idx, pos]):
                    raise ValueError(f"Duplicate OOF prediction for seed {seed} in {path}")
                oof_seed_preds[s_idx, pos] = float(pred)

            if set(v_ids) != set(val_pos):
                raise ValueError(f"Validation slide roster mismatch in {path}")
            for sid, pred in zip(v_ids, v_preds, strict=True):
                val_fit_preds[fit_cursor, val_pos[sid]] = float(pred)
            fit_cursor += 1

    if not np.isfinite(oof_seed_preds).all():
        raise ValueError(f"Incomplete OOF predictions for {arm_name} under {fit_dir}")
    if not np.isfinite(val_fit_preds).all():
        raise ValueError(f"Incomplete val predictions for {arm_name} under {fit_dir}")

    return oof_seed_preds.mean(axis=0), val_fit_preds.mean(axis=0)


def fit_c24_prototype_model(
    samples: np.ndarray,
    *,
    components: int = PANTHER_C,
    pca_dim: int = PCA_DIM,
    seed: int = PROTO_SEED,
) -> PrototypeModel:
    """Fit E636-exact fold-honest PCA(64) + C=24 diagonal GMM."""
    n_samples, width = samples.shape
    dim = min(pca_dim, n_samples - 1, width)
    pca = PCA(n_components=dim, svd_solver="randomized", random_state=seed)
    projected = pca.fit_transform(samples.astype(np.float32, copy=False))
    gmm = GaussianMixture(
        n_components=components,
        covariance_type="diag",
        n_init=2,
        max_iter=150,
        reg_covar=1e-4,
        random_state=seed + components,
    )
    gmm.fit(projected)
    return PrototypeModel(pca=pca, gmm=gmm, components=components)


def _encode_fold_c24_epi(
    slide_indices: np.ndarray,
    ids: np.ndarray,
    splits: np.ndarray,
    archives: dict,
    model: PrototypeModel,
    scratch: Path,
) -> tuple[np.ndarray, float]:
    n = len(slide_indices)
    block = np.empty((n, model.components * (1 + WIDTH)), dtype=np.float32)

    def _encode_one(pos: int) -> tuple[int, np.ndarray, float]:
        g_idx = int(slide_indices[pos])
        slide = str(ids[g_idx])
        archive = archives[str(splits[g_idx])]
        vectors, w_epi, _, _, _ = extract_clean_bag(
            archive.table(slide, scratch, list(COLUMNS)), slide
        )
        proj = model.pca.transform(vectors.astype(np.float32, copy=False))
        resp = model.gmm.predict_proba(proj)
        row_block, eff_c = weighted_panther_proto_block(vectors, resp, w_epi)
        return pos, row_block, eff_c

    eff_sum = 0.0
    with ThreadPoolExecutor(max_workers=POOL_WORKERS) as pool:
        for pos, row_block, eff_c in pool.map(_encode_one, range(n)):
            block[pos] = row_block
            eff_sum += eff_c
    return block, eff_sum / float(n)


def build_locked_blends(
    scores: dict[str, np.ndarray],
    weights: tuple[float, ...] = BLEND_WEIGHTS,
) -> dict[str, np.ndarray]:
    """Construct zero-leakage pre-specified linear blends of PANTHER/FCOS and Attention MIL."""
    out = dict(scores)
    out["mil_ens"] = 0.5 * out["e631_abmil"] + 0.5 * out["e635_head_reg"]
    out["blend50_e563_e631_abmil"] = 0.5 * out["uniform"] + 0.5 * out["e631_abmil"]
    out["blend50_e563_e635_head_reg"] = 0.5 * out["uniform"] + 0.5 * out["e635_head_reg"]
    out["blend50_e563_mil_ens"] = 0.5 * out["uniform"] + 0.5 * out["mil_ens"]

    for base_key in ("panther_c24_epi", "panther_c24_epi_plus_fcos_inter"):
        for mil_key in ("e631_abmil", "e635_head_reg", "e635_nominal", "mil_ens"):
            for w in weights:
                pct = int(round(100 * w))
                name = f"{base_key}__plus_{pct}pct_{mil_key}"
                out[name] = (1.0 - w) * out[base_key] + w * out[mil_key]
    return out


def compute_prediction_correlations(
    scores: dict[str, np.ndarray],
    keys: tuple[str, ...] = (
        "uniform",
        "panther_c24_epi",
        "panther_c24_epi_plus_fcos_inter",
        "e631_abmil",
        "e635_head_reg",
        "e635_nominal",
        "mil_ens",
    ),
) -> dict[str, dict[str, float]]:
    """Pairwise Pearson and Spearman correlations across model families."""
    out: dict[str, dict[str, float]] = {}
    for i, a in enumerate(keys):
        for b in keys[i + 1 :]:
            pa = scores[a]
            pb = scores[b]
            pearson = float(np.corrcoef(pa, pb)[0, 1])
            spearman = float(spearmanr(pa, pb).statistic)
            out[f"{a}__vs__{b}"] = {"pearson": pearson, "spearman": spearman}
    return out


def summarize_cohort(
    cohort_name: str,
    target: np.ndarray,
    families: np.ndarray,
    scores: dict[str, np.ndarray],
    witnesses: dict[str, dict[str, float]],
    expected_draw_sha: str | None,
    *,
    draws_count: int = DRAWS,
    tol: float = TOL,
) -> dict[str, Any]:
    """Verify exact parent replays and compute paired family-bootstrap CIs."""
    draws = stratified_record_draws(families, target < 0.0, draws_count, SEED)
    digest = draw_digest(draws)
    if expected_draw_sha and digest != expected_draw_sha:
        raise ValueError(
            f"{cohort_name} bootstrap draw digest mismatch: {digest} != {expected_draw_sha}"
        )

    metrics = {arm: arm_metrics(target, pred) for arm, pred in sorted(scores.items())}
    replay_diffs: dict[str, dict[str, float]] = {}
    for arm, expected in witnesses.items():
        if arm not in metrics:
            raise KeyError(f"Missing witness arm {arm} in {cohort_name}")
        diffs = {
            metric: abs(metrics[arm][metric] - float(expected[metric]))
            for metric in ("auroc", "index_mae")
        }
        replay_diffs[arm] = diffs
        if max(diffs.values()) > tol:
            raise ValueError(
                f"{cohort_name} {arm} replay exceeded tolerance {tol}: {diffs}"
            )

    contrasts: dict[str, Any] = {}
    contrast_pairs: list[tuple[str, str, str]] = [
        ("blend50_e563_e631_abmil", "uniform", "canonical_e563_plus_e631_abmil"),
        ("blend50_e563_e635_head_reg", "uniform", "canonical_e563_plus_e635_head_reg"),
        ("blend50_e563_mil_ens", "uniform", "canonical_e563_plus_mil_ens"),
        ("panther_c24_epi", "uniform", "e636_panther_c24_epi_vs_e563"),
        ("panther_c24_epi_plus_fcos_inter", "uniform", "e636_sota_vs_e563"),
    ]
    for mil_key in ("e631_abmil", "e635_head_reg", "e635_nominal", "mil_ens"):
        for w in BLEND_WEIGHTS:
            pct = int(round(100 * w))
            emb_arm = f"panther_c24_epi__plus_{pct}pct_{mil_key}"
            sota_arm = f"panther_c24_epi_plus_fcos_inter__plus_{pct}pct_{mil_key}"
            contrast_pairs.append((emb_arm, "panther_c24_epi", "embed_only_increment"))
            contrast_pairs.append((emb_arm, "uniform", "embed_only_vs_e563"))
            contrast_pairs.append(
                (sota_arm, "panther_c24_epi_plus_fcos_inter", "sota_increment")
            )
            contrast_pairs.append((sota_arm, "uniform", "sota_plus_mil_vs_e563"))

    for cand, ref, role in contrast_pairs:
        delta = paired_contrast(target, scores[cand], scores[ref], draws)
        delta["role"] = role
        contrasts[f"{cand}_minus_{ref}"] = delta

    return {
        "slides": int(len(target)),
        "high_risk": int((target < 0.0).sum()),
        "bootstrap_draw_sha256": digest,
        "replay_max_abs_diff": replay_diffs,
        "correlations": compute_prediction_correlations(scores),
        "arm_metrics": metrics,
        "contrasts": contrasts,
    }


def run(config: dict[str, Any], scratch: Path) -> dict[str, Any]:
    started = perf_counter()
    _record_stage(scratch, "startup")
    refuse_unpublished({"h1_cm5_parent": config["archive"]})
    cohort = load_dev_cohort(config)
    ids = cohort.ids
    splits = cohort.splits
    folds = cohort.folds
    families = cohort.families
    target = cohort.target
    train = cohort.train_idx
    val = cohort.val_idx
    _record_stage(scratch, "cohort_loaded")

    # 1. Load persisted E631 and E635 fold x seed predictions first (fast fail on missing fits).
    oof_scores: dict[str, np.ndarray] = {}
    val_scores: dict[str, np.ndarray] = {}
    for key, dir_key, arm_name in MIL_SPECS:
        fit_dir = Path(config[dir_key])
        oof_p, val_p = load_saved_mil_arm(fit_dir, arm_name, ids[train], ids[val])
        oof_scores[key] = oof_p
        val_scores[key] = val_p
    _record_stage(scratch, "mil_predictions_loaded")

    # 2. Load FCOS mitotic densities (metadata-free E492 lock).
    train_density, val_density = fetch_fcos_densities(
        ids[train], ids[val], config["fcos"]
    )
    density = np.empty(len(ids), dtype=np.float64)
    density[train] = train_density
    density[val] = val_density
    log_density = np.log1p(density)
    _record_stage(scratch, "fcos_loaded")

    # 3. Open H-optimus-1 CM5 parent archive and verify inventory + residual90 coordinate digest.
    archives, receipts = open_archives(config["archive"], cohort.roster)
    if receipts != config["archive"]["inventory"]:
        raise ValueError("H1 CM5 parent archive inventory changed")

    def _pass1(
        slide: str,
    ) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, int]:
        archive = archives[cohort.roster[slide]["split"]]
        vectors, w_epi, _, clean_xy, n_parent = extract_clean_bag(
            archive.table(slide, scratch, list(COLUMNS)), slide
        )
        m_u = vectors.mean(axis=0, dtype=np.float64).astype(np.float32)
        m_e = np.average(vectors, axis=0, weights=w_epi).astype(np.float32)
        sample = subsample_tiles(vectors, slide)
        return m_u, m_e, sample, clean_xy, n_parent

    mean_uniform = np.empty((len(ids), WIDTH), dtype=np.float32)
    mean_epi = np.empty((len(ids), WIDTH), dtype=np.float32)
    samples_by_slide: list[np.ndarray] = []
    parent_counts = {"train": 0, "val": 0}
    clean_counts = {"train": 0, "val": 0}
    coord_hashes = {"train": hashlib.sha256(), "val": hashlib.sha256()}

    with ThreadPoolExecutor(max_workers=POOL_WORKERS) as pool:
        for idx, (m_u, m_e, sample, clean_xy, n_parent) in enumerate(
            pool.map(_pass1, [str(s) for s in ids])
        ):
            sp = str(splits[idx])
            mean_uniform[idx] = m_u
            mean_epi[idx] = m_e
            samples_by_slide.append(sample)
            parent_counts[sp] += n_parent
            clean_counts[sp] += len(clean_xy)
            coord_hashes[sp].update(np.asarray((len(clean_xy),), dtype="<i8").tobytes())
            coord_hashes[sp].update(
                np.ascontiguousarray(clean_xy, dtype="<i8").tobytes()
            )

    if config.get("verify_parent_counts", True):
        if parent_counts != PARENT_TILES or clean_counts != RESIDUAL_TILES:
            raise ValueError(f"Tile counts mismatch: {parent_counts}, {clean_counts}")
        observed_coords = {sp: h.hexdigest() for sp, h in coord_hashes.items()}
        if observed_coords != RESIDUAL_COORDINATES:
            raise ValueError(f"Residual90 coordinate digest mismatch: {observed_coords}")
    _record_stage(scratch, "pass1_complete")

    # 4. Exact canonical E563 replay + exact E636 panther_c24_epi & panther_c24_epi_plus_fcos_inter.
    u_scores = score_cohorts(mean_uniform, target, families, folds, train, val)
    oof_scores["uniform"] = u_scores["grouped_oof_1428"]
    val_scores["uniform"] = u_scores["validation_304"]

    gm_epi = mean_epi.astype(np.float64) @ mean_epi.astype(np.float64).T
    outer_splits = cross_validation(train, folds, families, target)
    val_fit = purged_indices(families, train, val)

    oof_panther = np.full(len(train), np.nan, dtype=np.float64)
    oof_sota = np.full(len(train), np.nan, dtype=np.float64)
    oof_eff_c: list[float] = []

    for fold_id, fit_idx, held_idx in outer_splits:
        _record_stage(scratch, f"oof_fold_{int(fold_id)}")
        fit_tiles = np.concatenate([samples_by_slide[int(i)] for i in fit_idx], axis=0)
        model = fit_c24_prototype_model(fit_tiles)
        block, eff_c = _encode_fold_c24_epi(
            train, ids, splits, archives, model, scratch
        )
        oof_eff_c.append(eff_c)
        g_proto = block.astype(np.float64) @ block.astype(np.float64).T
        pos = {int(g): i for i, g in enumerate(train)}
        fit_l = np.array([pos[int(g)] for g in fit_idx], dtype=np.int64)
        held_l = np.array([pos[int(g)] for g in held_idx], dtype=np.int64)
        gm_sub = gm_epi[np.ix_(train, train)]
        h1_p, _, sota_p, _ = gram_ridge_with_fcos_modes(
            gm_sub,
            g_proto,
            target[train],
            log_density[train],
            families[train],
            folds[train],
            fit_l,
            held_l,
        )
        held_pos = np.searchsorted(train, held_idx)
        oof_panther[held_pos] = h1_p
        oof_sota[held_pos] = sota_p

    oof_scores["panther_c24_epi"] = oof_panther
    oof_scores["panther_c24_epi_plus_fcos_inter"] = oof_sota

    _record_stage(scratch, "val_refit")
    val_fit_tiles = np.concatenate([samples_by_slide[int(i)] for i in val_fit], axis=0)
    val_model = fit_c24_prototype_model(val_fit_tiles)
    all_idx = np.concatenate([val_fit, val])
    val_block, val_eff_c = _encode_fold_c24_epi(
        all_idx, ids, splits, archives, val_model, scratch
    )
    g_val_proto = val_block.astype(np.float64) @ val_block.astype(np.float64).T
    pos = {int(g): i for i, g in enumerate(all_idx)}
    fit_l = np.array([pos[int(g)] for g in val_fit], dtype=np.int64)
    held_l = np.array([pos[int(g)] for g in val], dtype=np.int64)
    gm_sub = gm_epi[np.ix_(all_idx, all_idx)]
    val_panther, _, val_sota, _ = gram_ridge_with_fcos_modes(
        gm_sub,
        g_val_proto,
        target[all_idx],
        log_density[all_idx],
        families[all_idx],
        folds[all_idx],
        fit_l,
        held_l,
    )
    val_scores["panther_c24_epi"] = val_panther
    val_scores["panther_c24_epi_plus_fcos_inter"] = val_sota

    oof_all = build_locked_blends(oof_scores)
    val_all = build_locked_blends(val_scores)

    witness = config["witness"]
    cohorts_out = {
        "grouped_oof_1428": summarize_cohort(
            "grouped_oof_1428",
            target[train],
            families[train],
            oof_all,
            witness["grouped_oof_1428"]["arms"],
            witness["grouped_oof_1428"].get("bootstrap_draw_sha256"),
        ),
        "validation_304": summarize_cohort(
            "validation_304",
            target[val],
            families[val],
            val_all,
            witness["validation_304"]["arms"],
            witness["validation_304"].get("bootstrap_draw_sha256"),
        ),
    }
    _record_stage(scratch, "done")
    return {
        "experiment": EXPERIMENT,
        "primary_cohort": "grouped_oof_1428",
        "blend_weights": list(BLEND_WEIGHTS),
        "panther_components": PANTHER_C,
        "archive_inputs": receipts,
        "test_inputs": [],
        "mean_effective_prototypes_oof": float(np.mean(oof_eff_c)),
        "mean_effective_prototypes_val": float(val_eff_c),
        "cohorts": cohorts_out,
        "elapsed_seconds": round(perf_counter() - started, 2),
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, required=True)
    parser.add_argument("--scratch", type=Path, required=True)
    args = parser.parse_args()
    config = json.loads(args.config.read_text(encoding="utf-8"))
    with threadpool_limits(limits=1):
        result = run(config, args.scratch)
    print(json.dumps(result, indent=2, sort_keys=True))


if __name__ == "__main__":
    main()
