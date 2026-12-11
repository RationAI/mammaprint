# E583 H-optimus-1 residual90: fold-fitted risk-prototype similarity features added to the ridge

Status: awaiting approval. Nothing here has been run or submitted. Submitting the Job needs explicit approval of the exact manifest, target cluster and namespace. [E583 experiment](../index.html#E583)

E583 appends four label-informed tile-similarity scalars, adapted from MI-SimpleShot and Deep-BCR, to the [E563](../index.html#E563) slide mean before the ridge. No UNI weights or Deep-BCR code are used.

**Relation to other work.** [E619](../index.html#E619) (completed, improved) used label-free fold-level GMM prototypes, concatenated with the mean. [E508](../index.html#E508) used label-free global clusters. E583's reference vectors are chosen by assay label, and its scalars summarize the extreme tiles (top-k) rather than bag composition, so it duplicates neither. E583 tests a different input to the slide ridge from E619's and can be run independently of it. A positive E583 result would not show that it adds anything on top of E619.

## Recipe

Each outer fit is one of the five original folds or the family-purged validation fit:

1. **Center.** The fit partition's tile mean is the count-weighted mean of the stored E563 slide means of its fit slides. Tiles are centered on it and L2-normalized.
2. **Prototypes.** The high-risk prototype is the slide-weighted mean of the per-slide mean normalized tile, over fit slides with index ≤ −0.30. The low-risk prototype is the same over fit slides with index ≥ +0.30. Both are unit-normalized, so the scores are cosine similarities.
3. **Scalars.** For each prototype, a slide gets the mean cosine similarity of its 5 and its 50 most similar tiles (all tiles if it has fewer), giving 4 values: `high_top5`, `high_top50`, `low_top5`, `low_top50`.
4. **Cross-fitting.** A fit slide gets prototypes built from the other inner family-grouped folds of the same outer fit, with the outer fit's center. The inner folds are the remaining original folds (`cross_validation`). An assessed slide (an outer-fold slide or a validation slide) gets prototypes from the whole outer fit. The center is label-free and includes the fit slide's own tiles; this is stated here, not hidden.
5. **Ridge.** The scalars are standardized on the fit slides (population SD). They are appended to the E563 slide mean scaled by its fit-only centered feature energy. The model is a ridge with α = 1 and an unpenalized intercept. With no scalars this is exactly the E563 head. The Job checks this mean-only path against every stored E563 score to 1e-10. Each standardized scalar carries unit energy, the same as the whole normalized 1,536-value mean block, so the scalars are barely shrunk. This follows the card literally.

Held fixed: H-optimus-1 tile vectors, the residual90 CM5 tile set, the slide-mean block and its normalization, ridge α = 1, the continuous index target, the roster, the five original outer folds and the E563 bootstrap draws.

**Departure noted.** The card says to refit validation prototypes "on all 1,428 training slides". Following the E563 validation convention, the validation fit drops the training families that overlap validation (`purged_indices`), as every validation score in E563 does.

## Contrasts and decision rule

| Arm − E563 | Role |
| --- | --- |
| `mean_plus_prototypes` (mean + 4 scalars) | **primary, go rule** |
| `mean_plus_top5` (mean + `high_top5`, `low_top5`) | descriptive |
| `mean_plus_top50` (mean + `high_top50`, `low_top50`) | descriptive |
| `prototypes_only` (ridge α = 1 on the 4 standardized scalars) | descriptive |

Go rule (primary grouped OOF only, as in E586): dAUROC ≥ +0.005 with the 95% CI lower bound > 0, **and** the upper bound of the paired d index MAE CI ≤ 0, **and** no net rise in strong high-risk misses (E563: 25/246). Validation (304) is descriptive.

Reported: the same metrics and paired contrasts as E575 (2,000 normalized-family draws, seed 20261205, draw digests checked). Per partition, the Job reports the number of high- and low-risk prototype slides and the fitted ridge weight on each standardized scalar for every arm. A leakage check reports, per scalar, the mean and SD and the univariate AUROC for assay sign, both on cross-fitted fit slides and on held-out slides. The Job also reports the mean fit-minus-held AUROC gap over the five outer folds. The private `scalars.private.npz` keeps the raw scalars per partition.

## Custody and replay gate

These checks are identical to E575, with shared code. The E563 manifest (`7486f55a…`), head (`e7ececb4…`) and artifact digests are verified. Stored scores, metrics and draw digests must replay to 1e-10 before any bag is read. Bags must match the stored counts and means. The test split is never read, and the aggregate holds no slide identifiers.

## Intended CPU Job

`mammaprint-e583-h1-risk-prototypes-20261211`, cluster `kubas-cluster`, namespace `rationai-jobs-ns`, 4 CPU and 8 GiB memory (requests equal limits), no GPU, `backoffLimit` 0. There is no ephemeral-storage request or limit, no scratch `sizeLimit` and no deadline. Outputs go to `/mnt/projects/mammaprint/magnification-mask-screen/mammaprint-e583-h1-risk-prototypes-20261211/`: `aggregate.json`, `manifest.json`, `predictions.private.npz` and `scalars.private.npz`.

**Estimate.** The Job makes two passes. Pass 1 reads the training bags (26.3 GB) and computes each fit slide's mean direction under up to 5 outer centers. Pass 2 reads all bags (31.8 GB) and computes up to 6 similarity contexts per slide, so it reads about 58 GB in total. Six contexts on a 3,000-tile slide take about 0.05 s on one laptop core. The direction store is 6 × 1,732 × 1,536 float64, about 128 MB. Expected wall time is 10 to 20 minutes, mostly streaming, with an upper bound of about 45 minutes. Peak memory should stay under 2 GiB.

[Job manifest](e583-h1-risk-prototypes.job.json) · [Worker](../../../scripts/ml/run_e583_h1_risk_prototypes.py) · [Shared custody and streaming](../../../scripts/ml/h1_tile_bag_common.py) · [Renderer](../../../scripts/ml/render_e575_e576_e583_h1_tile_jobs.py) · [Tests](../../../tests/test_e575_e576_e583_h1_tile_pooling.py)
