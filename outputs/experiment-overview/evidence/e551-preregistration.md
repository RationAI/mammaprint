# E551 Midnight-12k encoder comparison on L1 CM5 Residual90

Test whether Midnight-12k or Midnight-12k-SPECTRA improves on the [E563 H-optimus-1 ridge](../index.html#E563) when each encoder sees the same L1 CM5 Residual90 tile coordinates. The CPU job is a local draft pending verified Midnight split publication and submission approval.

## Prerequisites

Verify the split publications from [E549](../index.html#E549) and [E550](../index.html#E550) before updating the [Midnight-12k](../../../configs/data/embedded/cancer_mask_5_midnight_12k/l1.yaml) and [Midnight-12k-SPECTRA](../../../configs/data/embedded/cancer_mask_5_midnight_12k_spectra/l1.yaml) cards. Confirm that each card's train and validation archives cover the frozen development roster and that the Parquets carry native float64 `residual_overlap` scores. Re-render with `--require-published` and record the final manifest and source payload SHA-256 in the experiment register. Both the renderer in this mode and the worker require published train and validation URIs for both encoders.

## Arms and recipe

The Midnight arms read the frozen CM5 bags, retain tiles with native `residual_overlap > 0.90`, and average the 3,072-dimensional embeddings on each slide. The H-optimus-1 arm reads the verified E563 pool of 1,536-dimensional means. Every arm uses fit-only centered-feature-energy normalization, ridge α=1 with an unpenalized intercept, and the original family-excluded folds.

The equal-weight blend of H-optimus-1 and each Midnight score is exploratory. The encoder-swap advancement rule applies to each standalone Midnight arm.

## Cohorts

1. Select candidates using grouped out-of-fold predictions on 1,428 training slides from 1,413 normalized families (`record_grouped_oof_v1`).
2. Score the 304 reused validation slides after excluding the one overlapping training family.
3. Fit on 1,198 MRXS training slides and score 230 TIFF training slides in the [E531 format split](../index.html#E531).
4. Fit on 751 training slides from 2023–2024 and score 581 from 2025 in the [E526 accession split](../index.html#E526).

The validation and transport cohorts are descriptive. All input paths are limited to development data.

## Checks that stop the Job before scoring a Midnight arm

- The roster, mapping and E563 manifest match their pinned SHA-256 values. The manifest binds the H-optimus-1 pool by file checksum.
- H-optimus-1 reproduces the E563 grouped OOF AUROC of 0.85790 and index MAE of 0.16005 and the validation AUROC of 0.85063 and index MAE of 0.18579. The replay compares the full-precision values at tolerance `1e-10`.
- The transport partitions match the E531 and E526 format and year locks. Their H-optimus-1 reference metrics come from new fits on the E563 Residual90 features. The historical transport metrics used the original CM5 tiles.
- Each Midnight split contains exactly its frozen roster. Bag schemas have integer coordinates, native float64 residual scores and 3,072 float32 embedding values per tile.
- Retained counts match E563 on every slide. Each candidate also matches the ordered clean-coordinate digest from the [H1 and PARSE Residual90 audit](../index.html#MP-H1-PARSE-RESIDUAL90), which verified 4,132,220 training and 870,352 validation tiles.

## Metrics and rule

Report AUROC, index MAE, wrong signs and strong high-risk misses (index ≤ −0.30 called low risk at the zero cutoff), with introduced and corrected counts and strong low-risk misses. Paired 95% intervals use 2,000 normalized-family resamples stratified by sign pattern, seed 20261206, with identical draws for every arm in a cohort.

An arm advances if the primary cohort shows paired ΔAUROC ≥ +0.005 with the 95% lower bound above zero, and the paired index-MAE 95% upper bound is at or below zero. Review any net increase in strong high-risk misses before using the arm. Intervals are per comparison, with no adjustment for the two candidates.

## Intended CPU Job

`mammaprint-e551-midnight-residual90-20261210` targets `kubas-cluster` in `rationai-jobs-ns` and requests four CPUs and 6 GiB RAM. It reads the pinned roster, mapping and E563 pool and manifest from the project PVC. It reads the Midnight train and validation bags through MLflow and writes `aggregate.json`, private pooled means and predictions, and a digest manifest to a new directory under `/mnt/projects/mammaprint/magnification-mask-screen/`.

The prior estimate of 30–45 minutes assumes about 128 GB of compressed bag reads. Recheck that estimate after split publication, when archive sizes are known.

[Draft manifest](e551-midnight-encoder-swap.job.json) · [Worker](../../../scripts/ml/run_e551_midnight_encoder_swap.py) · [Renderer](../../../scripts/ml/render_e551_midnight_encoder_swap_job.py) · [Tests](../../../tests/test_e551_midnight_encoder_swap.py)
