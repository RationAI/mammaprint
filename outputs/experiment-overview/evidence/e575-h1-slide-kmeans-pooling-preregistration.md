# E575 H-optimus-1 residual90: equal-weight per-slide k-means centroids instead of the tile mean

Status: awaiting approval. Nothing here has been run or submitted. Submitting the Job needs explicit approval of the exact manifest, target cluster and namespace. [E575 experiment](../index.html#E575)

[E563](../index.html#E563) pools each slide as the mean of its residual90 tiles, so the most common tissue dominates. E575 asks whether giving every within-slide morphology cluster equal weight (SEQUOIA's per-slide K-means compression) or keeping 200 cluster-representative tiles (UNI's budget) changes the ridge. Only the pooling recipe is borrowed; no UNI or SEQUOIA weights or code are used.

**Relation to other pooling work.** [E508](../index.html#E508) fitted global fold-level clusters and added deviations or proportions to the mean. [E619](../index.html#E619) (completed) fitted fold-level PANTHER GMM prototypes and concatenated them with the mean (+0.0072 OOF AUROC). [E618](../index.html#E618) (completed) re-pooled the E563 head's tile scores with LSE_β. E575 is none of these: the clustering is per slide, label-free and fold-independent, and its output replaces the mean instead of being added to it. It does not duplicate E619.

## Recipe

Held fixed: encoder (H-optimus-1, 1,536 values), L1, CM5 residual90 tiles and their 3,000-tile source cap, fit-only centered-feature-energy normalization, ridge α=1 with an unpenalized intercept, continuous index target, roster, the five original family-excluded folds (`record_grouped_oof_v1`), the family-purged validation refit and the E563 bootstrap draws. Each new slide vector is scored with E563's own `score_cohorts`.

Per slide, independent of labels and folds:

- K = max(1, min(100, ⌊n_tiles / 5⌋)). Slides with fewer than 10 tiles get K = 1, which is the tile mean.
- scikit-learn 1.8 `KMeans` on the raw float32 tile vectors: k-means++ initialization, one initialization (`n_init=1`, the `"auto"` value for k-means++), Lloyd, `max_iter` 300, `tol` 1e-4, `random_state` from SHA-256 of `20261211:kmeans:<slide>`. Each k-means runs on one thread, which makes it bitwise repeatable.
- **Arm 1 `centroid_mean`:** the unweighted mean of the K `cluster_centers_`.
- **Arm 2 `representative_200`:** the mean of up to 200 real tiles. Round r takes every cluster's r-th closest tile to its own centroid. Within a round, closer tiles go first (ties by cluster label, then row), until 200 are taken. At K = 100 with at least two tiles per cluster this is 2 per centroid. Slides with at most 200 tiles keep every tile (unchanged from E563).
- **Control `random_200`:** the mean of a seeded random 200-tile subset (seed from `20261211:random:<slide>`). This is descriptive only.

## Contrasts and decision rule

Primary cohort: grouped training OOF (1,428 slides, 1,413 families). Reused validation (304 slides) is descriptive and scored by the family-purged all-training refit.

| Contrast | Role |
| --- | --- |
| `centroid_mean` − E563 | go rule (arm 1) |
| `representative_200` − E563 | go rule (arm 2, tile-budget test) |
| `representative_200` − `random_200` | descriptive: representative selection vs subsampling |
| `random_200` − E563 | descriptive |

Go rule, applied separately to each arm on the primary cohort (as in E586): dAUROC ≥ +0.005 with the 95% CI lower bound > 0, **and** the upper bound of the paired d index MAE CI ≤ 0, **and** no net rise in strong high-risk misses (index ≤ −0.30 scored ≥ 0; E563 has 25/246). Otherwise keep the E563 mean. For arm 2, a result within ±0.005 of E563 supports UNI's claim that 200 representative tiles lose nothing.

Reported per cohort and arm: AUROC for assay sign, index MAE, wrong signs, strong high-risk misses, strong low-risk flags. Per contrast: paired dAUROC and d index MAE with 95% CIs (2,000 normalized-family draws stratified by sign pattern, seed 20261205, digests checked against E563 `4f1e65da…` OOF and `4c42aa73…` validation), corrected and introduced strong high-risk misses and sign disagreements. Also reported: the K distribution (quantiles, K = 1 fallbacks, slides at K = 100), the number and share of slides with at most 200 tiles, and the median k-means iterations and the number that hit `max_iter`.

## Custody and replay gate

The Job mounts the E563 output root read-only and checks `manifest.json` against `7486f55ac57a509cf1bbed48b7dbda5d92e5b8d4d5d8242aa0a289353e057d68`. It checks that the manifest names head `e7ececb437c0beec755cdb82722dbdbed5d7a29f968868b8a75d68cc6928f16d`, the pinned roster and the pinned mapping. It then checks each of `reference-head.npz`, `pooled-h1_residual90.private.npz` and `predictions.private.npz` against its manifest digest. Before any bag is read, E563 is refitted from the stored slide means. Every stored grouped-OOF and validation score must replay to 1e-10, and so must the five recorded metrics (OOF AUROC 0.8579017264276227, MAE 0.16005236776139636; validation AUROC 0.8506276332363288, MAE 0.18579306730622977) and both draw digests. Every streamed bag must match its stored E563 tile count and float32 mean (relative 1e-6). The archive inventory must equal the E563 receipt. The test split is never listed or read. The aggregate holds no slide identifiers. Private per-slide vectors and scores stay on the protected volume.

## Intended CPU Job

`mammaprint-e575-h1-slide-kmeans-pooling-20261211`, cluster `kubas-cluster`, namespace `rationai-jobs-ns`, image `cerit.io/rationai/base@sha256:5f4e26b1…`, 4 CPU and 8 GiB memory (requests equal limits), no GPU, `backoffLimit` 0. No ephemeral-storage request or limit, no scratch `sizeLimit` and no deadline. It reads the E563 root and inputs read-only and the bags from MLflow. It writes `aggregate.json`, `manifest.json`, `pooled.private.npz` and `predictions.private.npz` to `/mnt/projects/mammaprint/magnification-mask-screen/mammaprint-e575-h1-slide-kmeans-pooling-20261211/`. Worker stderr goes to a private scratch file.

**Estimate.** One pass over the train and validation bags: 31.8 GB of Parquet (5.0 M tiles, about 31 GB as float32). E613 streamed the same bags in about 4 minutes on 4 CPU. K-means takes about 0.6 s per 3,000-tile slide on one laptop core (real shape, synthetic data, 18 iterations). Expect 1 to 3 s on a cluster core and more if real slides need more iterations, with 4 slides in parallel. Expected wall time is 20 to 40 minutes, with about 1 hour as the upper bound. Peak memory should stay under 2 GiB.

[Job manifest](e575-h1-slide-kmeans-pooling.job.json) · [Worker](../../../scripts/ml/run_e575_h1_slide_kmeans_pooling.py) · [Shared custody and streaming](../../../scripts/ml/h1_tile_bag_common.py) · [Renderer](../../../scripts/ml/render_e575_e576_e583_h1_tile_jobs.py) · [Tests](../../../tests/test_e575_e576_e583_h1_tile_pooling.py)
