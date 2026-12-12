# E640 Preregistration — Partial Cross-Encoder Stacking: H-optimus-1 + Prov-GigaPath (+ Virchow2) on L1 CM5 Residual90

## Motivation
E638 showed `no_clear_gain` when stacking H-optimus-1 with same-family H-optimus-0 (`r = 0.9783`, 87.1% OOF error overlap) or Virchow2 (`r = 0.9592`, 82.9% OOF error overlap), and proved that fit-only PCA 256D/512D equal-weight concatenation significantly underperforms nested weighted multi-kernel ridge (`-0.00367` OOF / `-0.00825` val304).

All four E573 Prov-GigaPath (`ViT-g/14`, 1,536d, distinct pretraining corpus and ImageNet RGB normalization) A40 embedding shards are now Complete on Kubas, whereas Midnight-12k (E549) and Midnight-12k-SPECTRA (E550) remain actively running. E640 runs the partial H-optimus-1 + Prov-GigaPath (+ Virchow2) stacking experiment on CPU as soon as the E573 owner verifies and publishes shard 3 (`2bb0964fc9984413ad5fe1d568c50bb8`) to `configs/data/embedded/cancer_mask_5_qc_residual90_prov_gigapath/l1.yaml`, without waiting for E549/E550 (which remain queued for E639).

## Frozen Inputs & Cohort Locks
- **E563 baseline & Virchow2 control:** Read-only PVC mount of verified E563 pre-pooled Residual90 slide means (`manifest_sha256` pinned; exact replay `<= 1e-10` required on both `grouped_oof_1428` and `validation_304`).
- **Prov-GigaPath Residual90:** `configs/data/embedded/cancer_mask_5_qc_residual90_prov_gigapath/l1.yaml` (all 4 shards verified against `shard_manifest.json` per-slide SHA-256, tile counts, and E562 Residual90 coordinate digests: 4,132,220 train and 870,352 val tiles).
- **Primary cohort:** `grouped_oof_1428` (1,428 slides, 1,413 accession families, 5 original family-purged folds, 2,000 stratified family bootstrap draws, seed 20261205).
- **Descriptive secondary cohorts:** `validation_304`, `mrxs_fit_tiff_230` (E531), `accession_2025_581` (E526). Test split is never opened (`test_inputs: []`).

## Pre-Specified Arms
1. `h1_residual90` (E563 baseline replay)
2. `virchow2_residual90` (E563 control replay)
3. `prov_gigapath_residual90` (standalone Prov-GigaPath ridge)
4. `h1_gigapath_nested_kernel` (primary: nested 2-encoder weighted multi-kernel ridge over `(1-w, w)`, `w in {0, 0.10, 0.25, 0.50, 0.75, 1.0}`)
5. `h1_gigapath_score_stack` (nested OLS score-level stacker control)
6. `h1_gigapath_v2_nested_simplex_kernel` (3-encoder nested simplex kernel ridge, step 0.20)
7. `h1_gigapath_v2_score_stack` (3-encoder nested OLS score stacker)

## Pre-Specified Diagnostics & Go Rule
- Report paired family-bootstrap `dAUROC`, `dMAE`, wrong signs, strong high-risk misses (`index <= -0.30`), and pairwise error-overlap / score-correlation / oracle-union tables for `(H1, Prov-GigaPath)`, `(H1, Virchow2)`, and `(Prov-GigaPath, Virchow2)`.
- **Go rule:** Advance a stacker only if primary `grouped_oof_1428` `dAUROC >= +0.005` with 95% paired family-bootstrap CI strictly above zero, index MAE not worse, and no net increase in strong high-risk misses.

## Compute & Readiness
- **Compute:** CPU-only Kubas Job (`kubas-cluster/rationai-jobs-ns`), 4 CPU, 12 GiB RAM, ~3–4 minutes.
- **Status:** `prepared` and submission-ready now that all 4 E573 Prov-GigaPath shards are verified and published in `configs/data/embedded/cancer_mask_5_qc_residual90_prov_gigapath/l1.yaml` (commit `d6877d0d`). Not submitted to cluster.
