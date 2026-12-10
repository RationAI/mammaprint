# E551 Midnight-12k encoder comparison on L1 CM5 Residual90

Test whether Midnight-12k or Midnight-12k-SPECTRA predicts the MammaPrint index better than the [E563 H-optimus-1 ridge](../index.html#E563) on identical tiles. The frozen L1 CM5 sample uses the higher-resolution L1 grid and cancer mask overlap greater than 0.50. Residual90 retains only tiles whose clean area exceeds 90%. The CPU job is a local draft pending verified Midnight train and validation archives and submission approval.

## Prerequisites

Verify that the train and validation archives from [E549](../index.html#E549) and [E550](../index.html#E550) match the pinned development roster and that the Parquets carry native float64 `residual_overlap` scores. Record the archive URIs in the [Midnight-12k](../../../configs/data/embedded/cancer_mask_5_midnight_12k/l1.yaml) and [Midnight-12k-SPECTRA](../../../configs/data/embedded/cancer_mask_5_midnight_12k_spectra/l1.yaml) cards. Use the job renderer's `--require-published` flag and record the SHA-256 of both the final job manifest and source payload in the experiment register.

## Arms and recipe

The Midnight arms read the frozen CM5 bags, retain tiles with native `residual_overlap > 0.90`, and average the 3,072-dimensional embeddings on each slide. The H-optimus-1 arm uses the 1,536-dimensional means that E563 pooled on those coordinates. Every arm fits ridge α=1 with an unpenalized intercept and normalizes by centered feature energy computed on the fit slides. The worker reuses the five folds in the E563 development roster. Each fold excludes slides from any accession family it assesses.

The exploratory blends average the paired slide-level index predictions from H-optimus-1 and each Midnight encoder. The advancement rule applies to each standalone Midnight arm.

## Cohorts

1. The primary cohort uses grouped out-of-fold predictions on 1,428 training slides from 1,413 normalized accession families (`record_grouped_oof_v1`).
2. Score the 304 archived validation slides. Exclude the overlapping family from the training fit.
3. For the [E531 format split](../index.html#E531), hold out 230 TIFF slides and fit on the 1,198 MRXS slides. Both groups come from the development training split.
4. For the [E526 accession split](../index.html#E526), fit on 751 training slides from 2023–2024 and score 581 from 2025. The remaining 96 slides are from 2026 and lie outside this comparison.

The validation and transport cohorts are descriptive. All input paths are limited to development data.

## Input and baseline checks

- Verify SHA-256 values for the roster, the slide-to-assay mapping and the E563 manifest. Use the manifest's checksum for the H-optimus-1 pool.
- H-optimus-1 reproduces the E563 grouped OOF AUROC of 0.85790 and index MAE of 0.16005 and the validation AUROC of 0.85063 and index MAE of 0.18579. The replay compares the full-precision values at tolerance `1e-10`.
- The format and year partitions match the E531 and E526 locks. Refit H-optimus-1 on the E563 Residual90 features for each partition.
- Each Midnight split contains exactly its frozen roster. Bag schemas have integer coordinates, native float64 residual scores and 3,072 float32 embedding values per tile.
- Match E563's retained count on every slide. Within each split, hash the per-slide sets of Residual90 tile coordinates in roster order and match the digest from the [H1 and PARSE Residual90 audit](../index.html#MP-H1-PARSE-RESIDUAL90). Expect 4,132,220 training and 870,352 validation tiles per encoder.

## Metrics and rule

Report AUROC and index MAE. Compare observed and predicted index signs, with zero assigned to low risk. A strong high-risk miss has an observed index ≤ −0.30 and a predicted index ≥ 0. A strong low-risk miss has an observed index ≥ +0.30 and a predicted index < 0. Count strong high-risk misses each candidate introduces or corrects relative to H-optimus-1. Paired 95% intervals use 2,000 family resamples stratified by observed sign pattern, seed 20261206, with identical draws for every arm in a cohort.

A Midnight arm is eligible for follow-up if it improves primary-cohort AUROC by at least 0.005 over H-optimus-1, with the paired 95% lower bound above zero, and the paired 95% upper bound for its change in index MAE is at or below zero. Review any increase in primary-cohort strong high-risk misses before using the arm. Intervals are per comparison, with no adjustment for the two candidates.

## Intended CPU Job

`mammaprint-e551-midnight-residual90-20261210` targets `kubas-cluster` in `rationai-jobs-ns` and requests four CPUs and 6 GiB RAM. It mounts the roster, mapping, E563 pool and E563 manifest as read-only project PVC inputs. It reads the Midnight train and validation bags through MLflow. The new owner-only directory under `/mnt/projects/mammaprint/magnification-mask-screen/` holds aggregate metrics, per-slide pools and scores, and their checksums.

Allow an estimated 30–45 minutes for about 128 GB of compressed bag reads and the ridge fits. Recheck the estimate once the published archive sizes are known.

[Draft manifest](e551-midnight-encoder-swap.job.json) · [Worker](../../../scripts/ml/run_e551_midnight_encoder_swap.py) · [Renderer](../../../scripts/ml/render_e551_midnight_encoder_swap_job.py) · [Tests](../../../tests/test_e551_midnight_encoder_swap.py)
