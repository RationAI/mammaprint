# E551 Midnight-12k encoder swap against the frozen E503 H-optimus-1 ridge

Test whether Midnight-12k or Midnight-12k-SPECTRA embeddings of the same frozen L1 CM5 tiles beat the H-optimus-1 L1 CM5 mean ridge fixed in [E503](../index.html#E503). Only the embedding changes. Status: prepared offline, not submitted. Submission needs explicit approval.

## Prerequisites

Do not submit until [E549](../index.html#E549) (Midnight-12k) and [E550](../index.html#E550) (Midnight-12k-SPECTRA) have completed and their split publications are verified. Then replace the `<run_id>` placeholders in both data cards with the verified run IDs and re-render the manifest with `--require-published`, which refuses placeholder URIs. The worker also refuses them. Record the final manifest and source-payload SHA-256 in the register. The cards are [Midnight-12k](../../../configs/data/embedded/cancer_mask_5_midnight_12k/l1.yaml) and [Midnight-12k-SPECTRA](../../../configs/data/embedded/cancer_mask_5_midnight_12k_spectra/l1.yaml).

## Arms and recipe

Arms: Midnight-12k ridge and Midnight-12k-SPECTRA ridge, each against the H-optimus-1 ridge on the same slides. Every arm uses the E503 recipe: arithmetic mean of the 3,072-value tile vectors over the published L1 CM5 tiles (cap 3,000), fit-only centered-feature-energy normalization, normalized ridge α=1, unpenalized intercept, the original five family-excluded folds. Scoring reuses `dual_predictions` and `cross_validation` from the E90/E503 fitter. The H-optimus-1 means come from the pinned E90 pool (SHA-256 `d7590898…`), the same inputs E503 used.

Exploratory only: the equal-weight mean of the H-optimus-1 and Midnight scores, one per Midnight arm. It does not enter the advancement rule. E497 and E498 ensembles did not improve.

## Cohorts

1. Primary and selecting: grouped OOF over the 1,428 training slides in 1,413 normalized families, cohort `record_grouped_oof_v1`.
2. Secondary, retrospective: the 304-slide archived validation cohort, reused. Fit on training minus overlapping families (one family, as in E503).
3. Secondary: fit on the 1,198 MRXS training slides, score all 230 TIFF slides (the [E531](../index.html#E531) split).
4. Secondary: fit on the 751 accession-2023/2024 slides after family purge, score the 581 accession-2025 slides (the [E526](../index.html#E526) split).

The 308-slide test split is never opened. The worker lists only the train and validation archives. Cohorts 2 to 4 are descriptive and cannot rescue or veto a primary result.

## Checks that stop the Job before scoring a Midnight arm

- Pins for the roster, mapping and E90 pool and its receipt.
- The format, accession-year and MRXS/TIFF split digests, and row counts 1,198, 230, 751 and 581, match the E531 and E526 locks.
- The H-optimus-1 replay reproduces E503 grouped OOF AUROC 0.85795 and MAE 0.16015 and validation AUROC 0.85141 and MAE 0.18559 to 1e-9, and the E531 and E526 H-optimus-1 values to rounding (0.82365/0.18424 and 0.85460/0.17680).
- For each Midnight arm, per-slide tile counts and the ordered tile-coordinate digest equal the E90 pool manifest, so the tile set is exactly the one H-optimus-1 saw.
- Archive inventories list exactly the train and validation roster members, and every bag has float32 `embedding` width 3,072 plus integer `x` and `y`.

## Metrics and rule

Report AUROC, index MAE, wrong signs and strong high-risk misses (index ≤ −0.30 called low risk at the zero cutoff), with introduced and corrected counts and strong low-risk misses. Paired 95% intervals use 2,000 normalized-family resamples stratified by sign pattern, seed 20261206, with identical draws for every arm in a cohort.

An arm advances only if the primary cohort shows paired ΔAUROC ≥ +0.005 with the 95% lower bound above zero, and the paired index-MAE 95% upper bound is at or below zero (the E511 and E526 convention for "not worse"). A net rise in strong high-risk misses at the zero cutoff does not decide advancement but is flagged and reviewed before any further use. The two arms are judged separately with no multiplicity adjustment, so a single marginal pass is a lead, not a result. Selection uses the primary cohort only.

## Intended CPU Job

`mammaprint-e551-midnight-encoder-swap-20261208` targets `kubas-cluster` in `rationai-jobs-ns`, image `cerit.io/rationai/base@sha256:5f4e26b1…`. Four CPUs, 6 GiB, no GPU, parallelism 1, `backoffLimit` 0. It reads four project files read-only (roster, mapping, E90 pool and manifest) plus the Midnight train and validation bags through MLflow, and writes one new directory under `/mnt/projects/mammaprint/magnification-mask-screen/`. There are no ephemeral-storage requests or limits, no scratch size limit and no deadline. The output holds `aggregate.json`, pooled Midnight means, private per-slide predictions and a digest manifest.

Estimate 30 to 45 minutes. The comparable E503-family tile-cap Job read 26.5 GB of H-optimus-1 train bags in about six minutes (10:12:47 to 10:18:43 on 2026-12-07). Two Midnight arms read about 128 GB (3,072 against 1,536 values per tile; train and validation), roughly 29 minutes at that rate. Scoring adds under three minutes (E526 14 s, E531 20 s).

[Exact manifest](e551-midnight-encoder-swap.job.json) · [Worker](../../../scripts/ml/run_e551_midnight_encoder_swap.py) · [Renderer](../../../scripts/ml/render_e551_midnight_encoder_swap_job.py) · [Tests](../../../tests/test_e551_midnight_encoder_swap.py)

The committed manifest is a draft rendered against placeholder URIs. Replace it at final render.
