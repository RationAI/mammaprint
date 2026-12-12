# E639: Multi-encoder stacking of H-optimus-1 with Prov-GigaPath, Midnight-12k, and Midnight-12k-SPECTRA on L1 CM5 Residual90

## Motivation

Stacking Virchow2 onto H-optimus-1 failed ([E497](../index.html#E497), [E498](../index.html#E498), [E632](../index.html#E632)) because Virchow2 is weaker and shares 82.6% of H-optimus-1's sign errors. Three stronger/differently pretrained foundation encoders are currently being embedded on the exact frozen L1 CM5 Residual90 development tiles:

- **Prov-GigaPath** (ViT-g/14, 1,536d; [E573](../index.html#E573))
- **Midnight-12k** (DINOv2 ViT-G CLS+mean, 3,072d; [E549](../index.html#E549))
- **Midnight-12k-SPECTRA** (Midnight-12k + rank-32 SPECTRA LoRA, 3,072d; [E550](../index.html#E550))

This experiment evaluates each new encoder standalone, quantifies its exact pairwise error overlap and oracle union ceiling against H-optimus-1, and tests fold-honest pairwise and 4-encoder stacking via nested weighted kernel ridge, nested OLS score stacking, and fit-only PCA 256D/512D projected concatenation.

## Exact Unlock Conditions (Currently Blocked)

All three new-encoder dataset cards must be updated and committed with verified MLflow run IDs (no `<run_id>` placeholders):

1. **Prov-GigaPath (`configs/data/embedded/cancer_mask_5_qc_residual90_prov_gigapath/l1.yaml`)**: E573 shard 3 A40 job completes, `metadata/shard_manifest.json` and coordinate-parity gates pass, and shard `"3"` replaces `<run_id>`.
2. **Midnight-12k (`configs/data/embedded/cancer_mask_5_midnight_12k/l1.yaml`)**: E549 A40 job completes, step-5 split publication verifies `train` and `val` inventories with native `residual_overlap`, and `uris.train` / `uris.val` replace `<run_id>`.
3. **Midnight-12k-SPECTRA (`configs/data/embedded/cancer_mask_5_midnight_12k_spectra/l1.yaml`)**: E550 A40 job completes, step-5 split publication verifies `train` and `val` inventories with native `residual_overlap`, and `uris.train` / `uris.val` replace `<run_id>`.
4. Re-render `outputs/experiment-overview/evidence/e639-new-encoder-stacking.job.json` with `python3 -m scripts.ml.render_e639_new_encoder_stacking_job --require-published --write outputs/experiment-overview/evidence/e639-new-encoder-stacking.job.json` and obtain explicit submission approval.

## Arms, Controls, and Test-Leakage Guards

- Baseline: E563 H-optimus-1 L1 CM5 Residual90 ridge (`h1_residual90`), mounted from verified E563 PVC artifacts and replayed to `1e-10`. Virchow2 Residual90 (`virchow2_residual90`) is included as a published cross-family reference.
- Standalone new encoders: `prov_gigapath`, `midnight_12k`, `midnight_12k_spectra`.
- Pairwise stacking with H-optimus-1 (for each new encoder): nested two-kernel ridge, nested OLS score stacker, fit-only PCA 256D concat, fit-only PCA 512D concat.
- Multi-encoder joint stacking: 3-encoder simplex kernel ridges (`H1+GigaPath+Midnight12k`, `H1+GigaPath+MidnightSPECTRA`), 4-encoder simplex kernel ridge (`all4`), 4-encoder score stacker, 4-encoder 256D PCA concat.
- Pairwise error-overlap & oracle union tables for every encoder pair.
- Primary cohort: `grouped_oof_1428` (5 family-excluded folds); secondary descriptive cohorts: `validation_304`, `mrxs_fit_tiff_230`, `accession_2025_581`. Zero test inputs.

## Intended CPU Job (Safe Blocked Draft)

- **Job name:** `mammaprint-e639-new-encoder-stacking-20261212`
- **Target:** `kubas-cluster`, namespace `rationai-jobs-ns`
- **Resources:** 4 CPU, 12 GiB RAM (requests = limits; no ephemeral-storage, no scratch limit, no deadline)
- **Status:** `blocked` draft (`mammaprint.rationai.org/submission-blocked: "unpublished-new-encoder-cards:prov_gigapath,midnight_12k,midnight_12k_spectra"`). Worker refuses to run if submitted before unlock.
