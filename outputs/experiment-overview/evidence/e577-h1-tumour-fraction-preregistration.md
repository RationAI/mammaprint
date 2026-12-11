# E577 H-optimus-1 ridge: slide tumour-fraction covariates

Status: awaiting approval. Nothing here has been run or submitted. Submitting the Job needs explicit approval of the exact manifest, target cluster and namespace. [E577 experiment](../index.html#E577)

[E563](../index.html#E563) froze the H-optimus-1 L1 CM5 residual90 ridge. E577 asks whether slide tumour cellularity adds index signal that the slide mean does not carry. The card names two covariates: a mask tumour fraction computed from the images, and the tumour-cell fraction that the assay lab recorded. This Job scores the mask fraction only. The lab fraction has no pinned source (see below), so its arms stay blocked until a pinned table is supplied.

## Recipe (held fixed)

Everything in the E563 recipe stays the same: slide mean of the H-optimus-1 L1 CM5 residual90 tile vectors (1,536 values), fit-only centered-feature-energy normalization, ridge α=1 with an unpenalized intercept, continuous-index target, the frozen roster, the original five family-excluded folds (`record_grouped_oof_v1`) and the E563 bootstrap draws. Splits come from `cross_validation` and `purged_indices`, the helpers E563 used.

## Covariates

**Mask tumour fraction (image-only, deployable).** For each development slide, the residual90 L2 CM5 tile count divided by the residual90 L2 tissue tile count. Both counts come from the published L2 Virchow2 residual90 bags ([CM5 card](../../../configs/data/embedded/cancer_mask_5_qc_residual90/l2.yaml), [tissue card](../../../configs/data/embedded/tissue_only_qc_residual90/l2.yaml)). The Job reads only the `x` and `y` columns and never the vectors. Both bags use one L2 tiling: 0.97 µm/px, 224-pixel tiles, stride 112.

Gates before any fit:

- Every CM5 coordinate of a slide must be a tissue coordinate of the same slide. One miss stops the Job, because the ratio would then mix two tiling geometries.
- Both counts must be positive and CM5 ≤ tissue, so the ratio lies in (0, 1].
- Cap check. A 3,000-tile cap would bias the ratio toward 1 on large slides. The L2 cards record no cap, the residual90 filter drops tiles without sampling, and the original L2 CM5 bags held 11,436,024 training rows (about 8,000 per slide, [MP-H1-L1-L2-TILE-BUDGET](../index.html#MP-H1-L1-L2-TILE-BUDGET)). The bags are therefore expected to be uncapped. The Job checks this anyway: if more than 1% of slides in either bag sit exactly at 3,000 tiles, it stops. It reports the per-split count quantiles and the number of slides at and above 3,000 for each bag.

The per-slide counts are saved on the protected volume as a [derived dataset](../../../configs/data/derived/e577_l2_residual90_tumour_fraction_counts.yaml), so a later run can reuse them instead of reading the bags again.

**Lab-recorded tumour-cell fraction (blocked).** [E141](../index.html#E141) and [E149](../index.html#E149) joined the assay workbook by exact assay identity through sealed local files. Those files are absent from this checkout and from the PVC, the workbooks are excluded from the repository, and no workbook digest is recorded anywhere in the register. [E590](../index.html#E590) found the same and left tumour-cell fraction blocked. The worker implements the lab arms but runs them only when the config names a table with a pinned SHA-256. Without one it reports the arm as blocked.

To unblock it, the user must supply a development-only UTF-8 CSV with exactly these columns:

| Column | Content |
| --- | --- |
| `slide_id` | Roster slide ID. One row for each of the 1,732 development slides, no others: test slides are refused. |
| `tumour_cell_fraction` | Recorded percent, 0 to 100. Blank when the workbook has no value. |
| `source_workbook` | Short label of the workbook the value came from (for example `2023-26` or `2025-supplemental`). |

Build it with the E141 exact assay-identity join, place it at `mammaprint/e577-inputs/lab-tumour-cell-fraction.private.csv` on the `projects-rw` claim, and pin its SHA-256. Then `python -m scripts.ml.render_e577_h1_tumour_fraction_job --lab-fraction-sha256 <sha> --counts-sha256 <counts sha from the first Job>` renders the follow-up Job `mammaprint-e577-h1-lab-tumour-fraction-20261211`, which reuses the saved counts.

## Model

Each candidate appends fit-standardised scalars to the energy-normalized embedding block of the E563 ridge. In dual form the kernel is `K/V + Z Zᵀ`, where `K/V` is the E563 kernel and `Z` holds the scalars centered and scaled by the mean and SD (ddof 0) of the fit rows. The same α=1 and unpenalized intercept apply. With the embedding block normalized to unit total energy per slide and n ≈ 1,140 fit slides, a unit-variance scalar is close to unpenalized. Median imputation of the lab fraction, the missing indicator and every standardisation are fitted on the fit rows of each head only. A scalar that is constant on the fit rows (for example a missing indicator with no missing values) gets weight zero. With no scalars the solver reproduces the E563 scores; the Job checks this to 1e-10 on both cohorts.

| Arm | Appended scalars | Status in this Job |
| --- | --- | --- |
| `mask_fraction` | mask tumour fraction | scored; the decision arm while the lab arm is blocked |
| `lab_fraction` | lab fraction (median-imputed), missing indicator | blocked |
| `mask_and_lab_fraction` | all three (the card's primary arm) | blocked |

## Cohorts and metrics

**Primary, grouped training OOF (1,428 slides, 1,413 families).** Each original fold is scored by a head fitted on the other four folds, purged of the held fold's families.

**Descriptive, reused validation (304 slides, 302 families, retrospective).** One head fitted on training minus the families that overlap validation, as in E563.

For each cohort and arm the Job reports AUROC for the assay sign (high risk is index < 0), index MAE, wrong signs, strong high-risk misses (index ≤ −0.30 scored ≥ 0) and strong low-risk flags (index ≥ +0.30 scored < 0). For each candidate against E563 it reports paired dAUROC and d index MAE with 95% intervals, the changes in wrong signs and strong-case counts, and the strong high-risk misses corrected and introduced. Intervals use 2,000 normalized-family resamples stratified by sign pattern with seed 20261205 (`stratified_record_draws`, `auc_draws`, `paired_contrast` from E563). The draw digests must equal the E563 values (`4f1e65da…` OOF, `4c42aa73…` validation).

Also reported: the fitted covariate coefficients for every fold head and the validation head (per fit SD and per unit, with the fit mean and SD); the mask fraction quantiles, its AUROC alone, and its Pearson correlation with the index and with the E563 residual. When the lab table is supplied, the Job also runs the card's leakage and deployability checks on both cohorts: missingness by recorded sign, by accession year and by source workbook; AUROC of the recorded fraction alone (recorded rows) and of the missing indicator alone; and the number of validation slides with a recorded fraction.

## Decision rule

The rule applies to the primary grouped OOF contrast against E563. A candidate is a go when both conditions hold:

1. dAUROC ≥ +0.005 and the 95% CI lower bound is above zero.
2. Index MAE is not worse: the upper bound of the paired 95% CI of d index MAE is ≤ 0, the register convention used by E586. The point estimate is reported but does not gate.

The card's primary arm is `mask_and_lab_fraction`. While the lab arm is blocked, the rule is applied to `mask_fraction`, the image-only arm, and the result is recorded as the decision for the deployable covariate only. The combined arm stays pending until the follow-up Job. The validation arm is descriptive and cannot pass the rule alone. Prior [MP-L2-CM5-COVERAGE](../index.html#MP-L2-CM5-COVERAGE) found no gain from a CM5-to-tissue fraction on the L2 Virchow2 parent mask, so a null result is the expected outcome.

## Inputs and digests

| Input | Source (`projects-rw` claim, read-only) | SHA-256 |
| --- | --- | --- |
| Roster | `mammaprint/magnification-mask-screen/20261204/report/roster.csv` | `04c81a814fb184efc20cfd995f8b88739e7d4bd14c09e9fb0f17e7bc14258a54` |
| Mapping | `mammaprint/data_mapping.csv` | `90cfde842a21ff21db9e1664295ce21fab1784c4afabb84f60337b07f8d7a286` |
| E563 `manifest.json` | `mammaprint/magnification-mask-screen/mammaprint-e563-h1-l1-cm5-residual90-ridge-20261210/` | `7486f55ac57a509cf1bbed48b7dbda5d92e5b8d4d5d8242aa0a289353e057d68` |
| E563 `pooled-h1_residual90.private.npz`, `predictions.private.npz`, `aggregate.json` | same directory | read from the verified manifest at run time |
| L2 CM5 residual90 bags | MLflow run `15d445fc8b854a77ae21c96666ce38b6`, `embeddings_train` and `embeddings_val` | card SHA-256 `161d2b2d…`; per-split inventory digests reported |
| L2 tissue residual90 bags | MLflow run `8a79b450d8244f888ae86b67af6c4d2c`, `embeddings_train` and `embeddings_val` | card SHA-256 `b14001cd…`; per-split inventory digests reported |

The manifest digest and the witnesses come from the committed [E563 aggregate](e563-h1-l1-cm5-residual90-ridge-aggregate-20261210.json) (SHA-256 `92d84dfb…`, head `e7ececb437c0beec…`). The Job stops if any E563 digest differs, if the manifest names a different roster, mapping or head, or if the saved aggregate's AUROC, MAE or draw digests differ from the committed witnesses.

**Replay gate (runs before any bag is read).** The Job refits E563 from the pooled means and must match its witnesses to 1e-10: grouped OOF AUROC 0.8579017264276227, MAE 0.16005236776139636; validation AUROC 0.8506276332363288, MAE 0.18579306730622977. Every saved E563 per-slide prediction must also be reproduced to 1e-10.

The test split is never opened. Only the train and validation archives of each L2 card are listed, the archive names are checked against the split, and the lab table may hold development slides only. The aggregate goes to stdout and to the output directory and holds no slide identifiers; the per-slide counts stay in `tile-counts.private.npz` on the protected volume.

## Intended CPU Job

`mammaprint-e577-h1-tumour-fraction-20261211`, cluster `kubas-cluster`, namespace `rationai-jobs-ns`, image `cerit.io/rationai/base@sha256:5f4e26b1…`. The Job uses 4 CPU and 8 GiB memory (requests equal limits), no GPU and `backoffLimit` 0. It sets no ephemeral-storage request or limit, no scratch `sizeLimit` and no deadline. Inputs are mounted read-only; the output goes to `/mnt/projects/mammaprint/magnification-mask-screen/mammaprint-e577-h1-tumour-fraction-20261211`. A plain `emptyDir` scratch holds the uv environment and the staged bags, at most eight at a time.

**Estimate.** The fit is small: on a laptop, scoring all arms on synthetic data of the real shape (1,732 × 1,536, 2,000 draws) took 4.5 s with peak RSS about 0.5 GB. The cost is reading the bags. MLflow serves whole files, so each Parquet is staged in full even though only `x` and `y` are read. From the recorded row counts (about 13.9 million CM5 and 18 million tissue residual90 rows on development slides, 2,560 float32 values each) this is roughly 300 to 350 GB of downloads, so expect 1 to 4 hours depending on MLflow throughput. A follow-up run that reuses the saved counts takes minutes.

[Job manifest](e577-h1-tumour-fraction.job.json) · [Worker](../../../scripts/ml/run_e577_h1_tumour_fraction.py) · [Renderer](../../../scripts/ml/render_e577_h1_tumour_fraction_job.py) · [Tests](../../../tests/test_e577_h1_tumour_fraction.py)
