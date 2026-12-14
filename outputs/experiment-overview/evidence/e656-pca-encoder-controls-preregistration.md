# E656 — Compare the H-optimus-1 and Virchow2 PCA stack with matched single-encoder projections

[E638](../index.html#E638) reported 0.83970 AUROC for the equal-weight 256-components-per-encoder stack on the 230 TIFF slides, compared with 0.82365 for full-rank H-optimus-1 and 0.83719 for full-rank Virchow2. E638 included H-optimus-1 PCA controls on grouped out-of-fold and archived validation, and left both single-encoder PCA controls unevaluated on the TIFF cohort. This follow-up compares those controls directly on the same held slides.

## Cohorts and fitting

- **Primary** — The original E638 MRXS-to-TIFF transfer partition, with 1,198 MRXS fitting slides after family exclusion and the same 230 TIFF assessment slides. This is a retrospective comparison on a reused cohort.
- **Secondary** — The original five grouped folds across 1,428 development-training slides and the reused 304-slide archived validation cohort. Purge overlapping accession families from every fit.
- Use the exact matched L1 CM5 Residual90 slide means from [E563](../index.html#E563), its published manifest and feature checksums, and the original roster and mapping. Fit centered, unwhitened PCA separately per encoder on fitting rows. Apply that basis to held rows. Normalize each feature block by its mean squared norm on fitting rows. Fit continuous-index ridge with alpha 1 and an unpenalized intercept. Give the two blocks equal weight in every stack. Use development inputs only.
- Replay the overlapping E638 arms to an absolute tolerance of 1e-10 on AUROC and index MAE. Require matching cohort sizes, family counts, and bootstrap draw digests before reporting paired results.

## Arms and interpretation

| Projection | H-optimus-1 alone | Virchow2 alone | Equal-weight stack |
|---|---|---|---|
| Full rank | Baseline | Baseline | Isolates adding PCA at fixed stack weights |
| 256 components per encoder | Primary comparator | Primary comparator | E638 transfer arm, 512 total components |
| 512 components per encoder | Matches the 256-per-encoder stack’s total width | Matches the 256-per-encoder stack’s total width | Rank sensitivity arm, 1,024 total components |

The two primary contrasts compare the 256-per-encoder stack directly against each 256-component standalone arm on TIFF. Report paired AUROC and continuous-index MAE differences with 95% intervals from the same 2,000 stratified accession-family bootstrap draws (seed 20261205). Report changes in wrong-sign calls and strong high-risk misses at zero, including misses corrected and introduced. Also report the paired width-matched contrasts, the 512-component contrasts, and the effect of PCA relative to each corresponding full-rank arm.

Evidence that the stack improves TIFF AUROC over both PCA controls requires both primary intervals to lie above zero. The width-matched controls show whether that advantage persists against the same total component count. The full-rank equal-weight arm isolates the effect of projecting the stack at fixed weights. All comparisons use previously examined development cohorts.

## Prepared workload

The [local manifest](e656-pca-encoder-controls.job.json) targets one CPU pod on Kubas in `rationai-jobs-ns`. It requests four CPUs and 8 GiB RAM. It reads the pinned E563 development pools, roster and mapping from `projects-rw` via read-only mounts and writes one aggregate report under the experiment’s output directory. Status is prepared pending explicit submission approval.
