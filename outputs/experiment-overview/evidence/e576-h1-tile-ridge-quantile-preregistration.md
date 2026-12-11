# E576 H-optimus-1 residual90: tile-level ridge pooled at the upper risk quartile

Status: awaiting approval. Nothing here has been run or submitted. Submitting the Job needs explicit approval of the exact manifest, target cluster and namespace. [E576 experiment](../index.html#E576)

E576 asks whether a ridge fitted on individual tiles, with each tile labelled by its slide's index, beats the [E563](../index.html#E563) slide-mean ridge. The tile scores are pooled at an upper risk quantile, the DeepGrade rule. Three contrasts separate the training change from the pooling change.

**Relation to [E618](../index.html#E618) (completed, no clear gain).** E618 kept the E563 head, which was fitted on slide means, and re-pooled its linear tile scores with LSE_β. Negative β softly up-weights high-risk tiles. Its scores were not recalibrated, so MAE rose for every β ≠ 0. E576 differs in three ways. It trains a new head on tiles. It pools with hard quantiles. It affine-calibrates every pooled score on inner out-of-fold slides before MAE is computed. E618's null result is prior evidence against the pooling component, but the two experiments do not duplicate each other. [E619](../index.html#E619) (prototype pooling into a slide ridge) does not overlap.

## Recipe

**Tile ridge.** Up to 512 tiles per training slide are drawn at random (seed from SHA-256 of `20261211:fit:<slide>`, independent of outcome; about 0.73 M tiles). Each sampled tile is weighted 1/n per slide and labelled with the slide's index. The ridge, with an unpenalized intercept, minimizes Σ_s (1/n_s) Σ_i (y_s − b − w·x_i)² + α·v·|w|². Here v is the centered feature energy of the fit slides' stored E563 means, the E563 fit-only normalization. At α = 1 and one tile per slide this is exactly the E563 head (tested). The worker sums each slide's first and second tile moments over blocks of slides with the same fit-set membership. Every fit is therefore exact without holding the tiles.

**Nested α.** The grid is `fit_optimus_l1_benchmark.ALPHAS` (0.01, 0.1, 1, 10, 100). Inside each outer fit, the inner folds are the remaining original folds (`cross_validation`, family-purged): four inner folds per outer fold and five for the validation fit. α is chosen by inner-OOF AUROC of the mean-pooled tile score, with ties going to the larger α (the `select_alpha` rule). The card did not name a selection metric. The tile ridge is chosen once per outer fit and shared by every pooling rule.

**Scoring and pooling.** Every tile of every bag is scored. All pools are in predicted-index units, where high risk is negative:

- `q75_high_risk` (**primary**): the 75th percentile of the tile high-risk score (−index), which equals the 25th percentile of predicted index (NumPy linear interpolation).
- `mean`, `median`, `q75_index` (the literal 75th percentile of predicted index), and `top10_high_risk` (the mean of the ⌈0.1 n⌉ lowest predicted indices).

**Calibration.** For each outer fit, each pool is mapped onto the index by least squares on the inner-OOF pooled scores at the chosen α. The map is then applied to the held-out pooled scores. `tile_mean_raw` is the uncalibrated mean of tile predictions, the ridge's own output.

**Training-only reference.** `slide_mean_nested` is the E563 slide-mean ridge with the same α grid, the same inner folds and `select_alpha`.

Held fixed: H-optimus-1 L1 CM5 residual90 tiles and their 3,000-tile cap, the 1,428-slide roster, the five original family-excluded outer folds, the family-purged validation fit and the E563 bootstrap draws.

## Contrasts and decision rule

| Contrast | Role |
| --- | --- |
| `tile_q75_high_risk` − E563 | **primary, go rule** |
| `tile_mean_raw` − `slide_mean_nested` | training-only change (card comparison 2) |
| `slide_mean_nested` − E563 | nested α alone |
| `tile_mean_raw` − E563 | descriptive |
| `tile_{q75_high_risk, median, q75_index, top10_high_risk}` − `tile_mean` (calibrated) | pooling-only change (card comparison 3); secondary pools are descriptive and cannot replace the primary |
| `tile_mean` − `tile_mean_raw` | calibration effect, descriptive |

Go rule (primary grouped OOF only, as in E586): dAUROC ≥ +0.005 with the 95% CI lower bound > 0, **and** the upper bound of the paired d index MAE CI ≤ 0, **and** no net rise in strong high-risk misses (E563: 25/246). The reused validation cohort is descriptive.

Reported: the metrics and paired contrasts listed in the E575 preregistration (2,000 normalized-family draws, seed 20261205, draw digests checked against E563). Per partition the Job also reports the chosen tile and slide α, inner AUROC for each α, and the calibration intercept and slope of each pool. It also reports the number of sampled fit tiles.

## Custody and replay gate

These checks are identical to E575 and share the same code (`h1_tile_bag_common.py`). The E563 manifest (`7486f55a…`), head (`e7ececb4…`) and artifact digests are verified. Every stored E563 score, the recorded metrics and the draw digests must replay to 1e-10 before any bag is read. Every bag must match its stored E563 count and float32 mean. The archive inventory must equal the E563 receipt. No test split is read, and the aggregate holds no slide identifiers.

## Intended CPU Job

`mammaprint-e576-h1-tile-ridge-quantile-20261211`, cluster `kubas-cluster`, namespace `rationai-jobs-ns`, 4 CPU and 8 GiB memory (requests equal limits), no GPU, `backoffLimit` 0. There is no ephemeral-storage request or limit, no scratch `sizeLimit` and no deadline. Outputs go to `/mnt/projects/mammaprint/magnification-mask-screen/mammaprint-e576-h1-tile-ridge-quantile-20261211/`: `aggregate.json`, `manifest.json`, `predictions.private.npz` and `heads.npz` (31 heads × 5 α).

**Estimate.** The Job makes two passes. Pass 1 reads the training bags (26.3 GB of Parquet) for tile moments. Pass 2 reads all bags (31.8 GB) for tile scoring, so it reads about 58 GB in total. Compute is small. On one laptop core, each slide's moments take about 0.01 s and its tile scoring for 30 head columns about 0.005 s. Each of the 31 eigendecompositions (1,536²) takes about 0.2 s. Moment blocks take about 19 MB each, with roughly 10 blocks. Expected wall time is 10 to 20 minutes, mostly streaming, with an upper bound of about 45 minutes. Peak memory should stay under 2 GiB.

[Job manifest](e576-h1-tile-ridge-quantile.job.json) · [Worker](../../../scripts/ml/run_e576_h1_tile_ridge_quantile.py) · [Shared custody and streaming](../../../scripts/ml/h1_tile_bag_common.py) · [Renderer](../../../scripts/ml/render_e575_e576_e583_h1_tile_jobs.py) · [Tests](../../../tests/test_e575_e576_e583_h1_tile_pooling.py)
