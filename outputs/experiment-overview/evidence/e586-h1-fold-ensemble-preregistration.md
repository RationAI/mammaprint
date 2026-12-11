# E586 H-optimus-1 ridge: five-fold ensemble against the all-training refit

Status: awaiting approval. Nothing here has been run or submitted. Submitting the Job needs explicit approval of the exact manifest, target cluster and namespace. [E586 experiment](../index.html#E586)

[E563](../index.html#E563) froze the H-optimus-1 L1 CM5 residual90 ridge as a single refit on all training slides minus the families that overlap validation. [E507](../index.html#E507) and [E511](../index.html#E511) currently use that refit. E586 asks whether the mean of the grouped-fold ridge heads should be the locked model instead. The head is a deterministic linear ridge, so the fold mean is itself one linear model, and a small difference from the refit is expected.

## Recipe (held fixed)

Everything in the E563 recipe stays the same: slide mean of the residual90 tile vectors, fit-only centered-feature-energy normalization inside each fitted head, ridge α=1 with an unpenalized intercept, continuous-index target, the frozen roster, the original five family-excluded folds (`record_grouped_oof_v1`) and the E563 bootstrap draws. Every head is fitted with `dual_predictions`, and every split comes from `cross_validation` and `purged_indices`, the same helpers E563 used.

## Arms and contrasts

**Primary, grouped training OOF (1,428 slides, 1,413 families).** For each original outer fold k:

- *Refit (baseline):* one head fitted on the four outer-training folds, with fold-k families purged. This is the E563 grouped OOF score.
- *Fold ensemble (candidate):* the mean predicted index of four inner heads. `cross_validation` runs inside the outer fit partition, and each inner head is fitted on three of the four outer-training folds, purged of the families in the fold it leaves out.

Both arms are fitted only on outer-training data, so the contrast is paired and leak-free. Contrast: fold ensemble minus refit.

**Descriptive, reused validation (304 slides, 302 families, retrospective).**

- *Refit (baseline):* the E563 head fitted on training minus the families that overlap validation.
- *Fold ensemble (candidate):* the mean of the five original grouped-fold heads (the E563 OOF fit partitions). Families that overlap validation are dropped from every fold fit with `purged_indices` before validation is scored.

Contrast: fold ensemble minus refit.

## Metrics

For each cohort and arm the Job reports AUROC for the assay sign (high risk is index < 0), index MAE, wrong signs, strong high-risk misses (index ≤ −0.30 scored ≥ 0) and strong low-risk flags (index ≥ +0.30 scored < 0). For each contrast it reports paired dAUROC and d index MAE with 95% intervals, the changes in wrong signs, strong high-risk misses and strong low-risk flags, the counts of corrected and introduced strong high-risk misses, sign disagreements, and the Pearson and Spearman correlations and the maximum and mean absolute difference between ensemble and refit scores.

Single heads are reported as mean ± sample SD (ddof 1) of AUROC and index MAE. For the primary arm this covers the four inner heads within each outer fold, all 20 inner heads together, and the refit and ensemble metrics for each fold. For validation it covers the five fold heads. The Job also reports the number of overlap slides dropped from each validation fold fit and the fit sizes.

Paired intervals use 2,000 normalized-family resamples stratified by sign pattern with seed 20261205 (`stratified_record_draws`, `auc_draws` and `paired_contrast` from E563). The same draws are used for both arms. The Job checks the digests of the draws against the E563 values (`4f1e65da…` OOF, `4c42aa73…` validation).

## Decision rule

The rule applies to the primary grouped OOF contrast only. Adopt the fold ensemble when all three conditions hold:

1. dAUROC ≥ +0.005 and the 95% CI lower bound is above zero.
2. The upper bound of the paired d index MAE interval is ≤ 0.
3. Strong high-risk misses show no net rise. A net rise is flagged and blocks adoption.

The validation arm is descriptive. It informs the E507/E511 locked-model choice only together with the primary arm and cannot pass the rule alone. The worker prints the rule's components and the `adopt_fold_ensemble` flag.

## Inputs and digests

| Input | Source (`projects-rw` claim, read-only) | SHA-256 |
| --- | --- | --- |
| Roster | `mammaprint/magnification-mask-screen/20261204/report/roster.csv` | `04c81a814fb184efc20cfd995f8b88739e7d4bd14c09e9fb0f17e7bc14258a54` |
| Mapping | `mammaprint/data_mapping.csv` | `90cfde842a21ff21db9e1664295ce21fab1784c4afabb84f60337b07f8d7a286` |
| E563 `manifest.json` | `mammaprint/magnification-mask-screen/mammaprint-e563-h1-l1-cm5-residual90-ridge-20261210/` | `7486f55ac57a509cf1bbed48b7dbda5d92e5b8d4d5d8242aa0a289353e057d68` |
| E563 `pooled-h1_residual90.private.npz`, `predictions.private.npz`, `aggregate.json` | same directory | read from the verified manifest at run time |

The manifest digest and the witnesses come from the committed [E563 aggregate](e563-h1-l1-cm5-residual90-ridge-aggregate-20261210.json) (SHA-256 `92d84dfbcddb70ca9e0bc694ae9b18d449f200c6f301fbcc7b9da920a8f96c52`, head `e7ececb437c0beec…`). The per-artifact digests are recorded only in the E563 manifest on the PVC, so they cannot be checked offline. The Job stops if any digest differs, if the manifest names a different roster, mapping or head, or if the saved aggregate's AUROC, MAE or draw digests differ from the committed witnesses.

**Replay gate (runs before anything new is scored).** The Job refits E563 from the pooled means and must match its witnesses to 1e-10: grouped OOF AUROC 0.8579017264276227, MAE 0.16005236776139636; validation AUROC 0.8506276332363288, MAE 0.18579306730622977. Every saved E563 per-slide prediction must also be reproduced to 1e-10. The nested outer refit must equal the E563 OOF scores.

No embeddings are re-pooled. The test split is never opened: the Job mounts only the roster, the mapping and the four E563 development files. The aggregate goes to stdout and holds no slide identifiers. Worker stderr goes to a private scratch file.

## Intended CPU Job

`mammaprint-e586-h1-fold-ensemble-20261211`, cluster `kubas-cluster`, namespace `rationai-jobs-ns`, image `cerit.io/rationai/base@sha256:5f4e26b1…`. The Job uses 4 CPU and 4 GiB memory (requests equal limits), no GPU and `backoffLimit` 0. It sets no ephemeral-storage request or limit, no scratch `sizeLimit` and no deadline. The PVC is mounted read-only, with a plain `emptyDir` scratch for the uv environment. Nothing is written to the PVC.

**Estimate.** About 3 to 5 minutes, mostly building the uv environment. On a laptop the worker took 3.7 s with peak RSS about 0.5 GB on synthetic data of the real shape (1,732 × 1,536, 2,000 draws, 36 ridge solves). The Job reads under 20 MB: the pooled means are 1,732 × 1,536 float32, about 10.6 MB uncompressed.

[Job manifest](e586-h1-fold-ensemble.job.json) · [Worker](../../../scripts/ml/run_e586_h1_fold_ensemble.py) · [Renderer](../../../scripts/ml/render_e586_h1_fold_ensemble_job.py) · [Tests](../../../tests/test_e586_h1_fold_ensemble.py)
