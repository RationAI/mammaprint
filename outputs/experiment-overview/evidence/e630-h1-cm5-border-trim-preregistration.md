# E630 H-optimus-1 ridge: choose the CM5 border-trimming depth inside the training folds

Status: prepared, not run or submitted. Submitting the Job needs explicit approval of the exact manifest, target cluster and namespace. [E630 experiment](../index.html#E630)

[E597](../index.html#E597) removed the residual90 tiles that a 3×3 binary opening of the full L1 CM5 lattice drops (9.2% of training tiles). Against [E563](../index.html#E563) it gained grouped OOF dAUROC +0.0019 [+0.0005, +0.0035] and beat count-matched random removal, below the +0.005 margin. The opening mostly trims CM5 borders and thin regions. E630 asks whether a deeper trim helps more, with the depth chosen inside the training folds so that the comparison with E563 stays honest. Embeddings are not recomputed: tiles are removed from the E563 bags in memory and the unchanged E563 ridge is refitted.

## Lattice and custody from E597

The lattice, its custody and the outer-edge overlap are those of the [E597 preregistration](e597-h1-isolated-tiles-preregistration.md), and the worker imports the E597 code for them. Neighbourhoods come from the full uncapped L1 CM5 tiler on the even-position 224 px lattice of the frozen selection, never from the 3,000-tile capped bags. The edge distance uses the L1 tissue tiler (200 µm, hole-filled, descriptive only). The tiler label columns are never requested, and rows of non-development slides are dropped batch by batch.

E630 adds three checks that use the finished E597 run ([aggregate](e597-h1-isolated-tiles-aggregate-20261211.json)):

- **Tiler files.** The byte sizes and SHA-256 of both tilers' `slides.parquet` and `tiles.parquet` must equal the E597 receipts (CM5 `tiles.parquet` `791c5a10…`, tissue `tiles.parquet` `ac1d6d64…`).
- **Removal counts, label-blind.** Per split, the residual90 tile count, the edge-tile count and the histogram of bag tiles by CM5 neighbour count must equal E597. The 3×3 opening must remove the same number of tiles from the same number of slides, with the same fallbacks and edge removals. The `k of 8` rules must remove, before fallback, exactly the tiles the E597 histogram puts below `k`.
- **3×3-opening metrics, after the E563 replay.** The fixed 3×3-opening arm must reproduce the E597 `opened` AUROC and index MAE on both cohorts to 1e-10.

## Candidate rules

Each rule acts on the boolean CM5 image of a slide, with cells outside the slide as background. A bag tile is kept if its lattice cell survives.

| Rule | Keeps a CM5 cell if | E597 training removal |
| --- | --- | --- |
| `none` | always (E563) | 0 |
| `opening_3x3` | it survives a 3×3 binary opening (E597 primary) | 9.2% |
| `neighbours_3_of_8` | at least 3 of its 8 neighbours are CM5 | 1.6% |
| `neighbours_5_of_8` | at least 5 of 8 | 6.7% |
| `neighbours_7_of_8` | at least 7 of 8 | 18.1% |
| `neighbours_8_of_8` | all 8 (one 3×3 erosion step) | 27.7% |
| `opening_5x5` | it survives a 5×5 binary opening | not measured |
| `erosion_3x3_twice` | it survives two 3×3 erosion steps (a 5×5 erosion) | not measured |

The `k of 8` fractions follow from the E597 neighbour-count histogram. They count tiles before fallback.

- **Fallback.** If a rule would remove every residual90 tile of a slide, that slide keeps its full bag under that rule. Fallbacks are counted per rule and split.
- **Random controls.** For every rule and slide, 10 random removals of the same number of residual90 tiles as the rule removed after fallback. Seeds come from SHA-256 of `E630:20261211:<rule>:<slide>:<k>`, so they differ from the E597 controls. All controls are pooled label-blind. Only those of rules that the nested selection chooses are scored.
- Every arm is a uniform mean of the kept tile vectors. A slide that an arm leaves unchanged uses the saved E563 mean exactly.

## Rule gate (label-blind)

After pooling and before any label is read, a rule is dropped if it removes more than 50% of training residual90 tiles (after fallback) or needs the fallback on more than 5% of training slides (more than 71 of 1,428). Dropped rules and their reasons are reported. They are not scored and cannot be chosen. The surviving rules, with `none`, are ordered from mildest to strongest by their training removal fraction. This order is fixed before labels and used for tie-breaking. If no rule other than `none` survives, the Job stops and reports the calibration without reading labels.

## Order of work

1. **Custody, no labels.** E563 manifest `7486f55a…`, its head, artifacts and committed witnesses, as in E597. Then come the selection manifest, both tilers and the tiler receipt check.
2. **Label-blind pooling.** One pass over the E563 H1 residual90 train and validation bags. It checks the inventories, the coordinate digests (4,132,220 training and 870,352 validation tiles) and the re-pooled full means against the saved E563 means (≤ 1e-6). Then it builds all 78 arms: `none`, 7 rules and 70 random controls.
3. **E597 removal check and rule gate**, both label-blind.
4. **Labels and the E563 replay.** The mapping is read only now. E563 grouped OOF and validation scores must match the recorded witnesses and every saved prediction to 1e-10 before any new arm is scored.
5. **E597 reproduction.** The fixed 3×3-opening arm must match the E597 metrics (see above).
6. **Fixed rules.** Each surviving rule is fitted with the E563 recipe: uniform slide mean, fit-only centered-feature-energy normalization, ridge α=1 with an unpenalized intercept, the five original family-excluded folds for grouped OOF, and training minus the families that overlap validation for the validation refit.
7. **Nested selection.** There are six selection scopes: the training set of each of the five outer folds (after the E563 family purge), and the validation fit set (all training slides minus the families that overlap validation, 1,427 slides in E597). Within each scope, an inner 5-fold split assigns whole families to folds. It is label-stratified and the order is fixed: families are sorted by the sign of their mean index, then by SHA-256 of `E630:20261205:<scope>:<family>`, and dealt to folds 1-5 in turn. For each surviving rule, inner-OOF scores come from the α=1 normalized ridge fitted on the other four inner folds. The rule with the highest inner-OOF AUROC is chosen. Rules within 0.001 of the best go to the mildest of them. The nested OOF score of a slide in outer fold f is the score of its fixed-rule model for the rule chosen in fold f. The fixed-rule model was fitted on exactly that fold's training set. The nested validation score is that of the rule chosen on the validation fit set.
8. **Nested random control.** For each k = 1…10, the outer fold f slides take the score of random control k of the rule chosen in fold f, and the validation slides take random control k of the rule chosen for validation. Where `none` is chosen, the control is E563.

## Reported numbers

- **Removal (both splits, every rule, label-blind).** Removed tiles before and after fallback, the removed fraction, slides with any removal, slides losing over half their bag, emptied slides (fallback count and fraction), per-slide quantiles of removed count and fraction, the share of the full CM5 lattice removed, removed edge tiles, and the share of removed tiles within 200 µm of the outer tissue edge. Per-slide counts go only to the private `selection.private.npz`.
- **Selection.** For each scope, the inner-OOF AUROC of every surviving rule and the chosen rule, plus how often each rule is chosen across the five outer folds.
- **Primary (each cohort).** Metrics of the nested arm: AUROC, index MAE, wrong signs, strong high-risk misses (index ≤ −0.30 scored ≥ 0; 25 in E563 grouped OOF) and strong low-risk flags. Nested minus E563: paired dAUROC and d index MAE with 95% intervals, the change in misses and flags, corrected and introduced misses, sign disagreements and score correlation. Nested minus the mean of the 10 nested random controls, paired per draw, with the mean absolute score shift from E563 for both.
- **Descriptive (each cohort).** Every surviving fixed rule against E563, and every surviving fixed rule (and `none`) against the 3×3 opening. Each comparison has paired intervals and a two-sided bootstrap p-value, (1 + the smaller count of draws on either side of zero) × 2 / 2,001, capped at 1. P-values are Holm-adjusted across rules, separately for dAUROC and d index MAE, for each baseline and cohort. These fixed-rule results cannot pass the go rule, because no fixed rule was chosen inside the folds.

Intervals use the E563 sign-stratified family bootstrap: 2,000 draws, seed 20261205, checked against the recorded draw digests (`4f1e65da…` grouped OOF, `4c42aa73…` validation).

## Decision rule

Applied to the nested arm on grouped training OOF (1,428 slides, 1,413 families). It is a go only if all four hold:

1. dAUROC versus E563 ≥ +0.005.
2. The 95% CI lower bound of that dAUROC is above zero.
3. The upper bound of the paired d index MAE interval is ≤ 0.
4. The 95% CI lower bound of dAUROC versus the nested random-control mean is above zero.

A net rise in strong high-risk misses is flagged but does not block. The 304-slide validation cohort is retrospective and descriptive and cannot pass the go rule alone. The 308-slide test split is never opened. Prior: E597 suggests the attainable gain is small, so a null result is likely.

## Departures and choices not fixed by the card

- **Inherited from E597.** CM5 membership includes the tiler's tissue and QC gates. Edge overlap at L1 uses the tissue-only tiler. The E563 replay follows the label-blind gate.
- **Inner folds.** The card asks for family-grouped 5-fold CV. E630 also stratifies the families by label sign and fixes their order by a hash (step 7). Earlier nested fits in this repository reuse the remaining original folds, which would give only four inner folds inside an outer fold.
- **"Milder rule".** This is the rule with the smaller removal fraction over all 1,428 training slides, after fallback. The order is fixed before labels.
- **Gate measure.** As in E597, the 50% limit applies to tiles removed after fallback. Emptied slides are limited by the 5% fallback limit.
- **Calibration stop** when no rule other than `none` survives the gate.
- **Extra custody.** The tiler file digests are pinned to the E597 receipts, and E597's removal counts and 3×3-opening metrics must be reproduced.
- **No new dataset.** Tile selections are computed in memory and not published. Only per-slide counts are written, privately.

## Inputs and digests

| Input | Source | SHA-256 / identity |
| --- | --- | --- |
| Roster | `projects-rw`: `mammaprint/magnification-mask-screen/20261204/report/roster.csv` | `04c81a814fb184efc20cfd995f8b88739e7d4bd14c09e9fb0f17e7bc14258a54` |
| Mapping (labels, read in step 4 only) | `projects-rw`: `mammaprint/data_mapping.csv` | `90cfde842a21ff21db9e1664295ce21fab1784c4afabb84f60337b07f8d7a286` |
| E563 `manifest.json`, `pooled-h1_residual90.private.npz`, `predictions.private.npz`, `aggregate.json` | `projects-rw`: `mammaprint/magnification-mask-screen/mammaprint-e563-h1-l1-cm5-residual90-ridge-20261210/` | manifest `7486f55a…`; the others are read from the verified manifest |
| H1 residual90 train and validation bags | [E562 card](../../../configs/data/embedded/cancer_mask_5_qc_residual90_h_optimus_1/l1.yaml), run `bd07838770304918a3571ed7151b8dc5` | E563 inventories `d172caa7…` (train), `09817467…` (validation) |
| Frozen L1 CM5 selection manifest | `mlflow-artifacts:/3/6d2c5bc4b2de4f2b9ef5987a163f2518/artifacts/selection/manifest.json` | file `5c38b300…`, digest `aa2737f2…` |
| L1 CM5 tiler | run `7651a68400f6484db36d3626b1d64e83` ([card](../../../configs/data/tiled/cancer_mask_5/l1.yaml)) | `tiles.parquet` 206,568,226 bytes `791c5a10…`; `slides.parquet` 170,840 bytes `a0e8814c…` |
| L1 tissue tiler | run `43602e9f922d46f18dc06910b66a3be1` ([card](../../../configs/data/tiled/tissue_only/l1.yaml)) | `tiles.parquet` 224,268,033 bytes `ac1d6d64…`; `slides.parquet` 169,245 bytes `584454b5…` |
| E597 witness | committed [E597 aggregate](e597-h1-isolated-tiles-aggregate-20261211.json) | its SHA-256 is in the `e597-aggregate-sha256` annotation |

The E563 manifest digest, head and witnesses come from the committed [E563 aggregate](e563-h1-l1-cm5-residual90-ridge-aggregate-20261210.json). The coordinate witness comes from the committed [residual90 custody aggregate](h1-parse-residual90-aggregate-20261210.json).

## Intended CPU Job

`mammaprint-e630-h1-cm5-border-trim-20261211`, cluster `kubas-cluster`, namespace `rationai-jobs-ns`, with the E597 image and settings. The Job uses 4 CPU and 16 GiB memory (requests equal limits), no GPU and `backoffLimit` 0. It sets no ephemeral-storage request or limit, no scratch `sizeLimit` and no deadline. The roster, mapping and four E563 files are mounted read-only. The output goes to a new directory, `mammaprint/magnification-mask-screen/mammaprint-e630-h1-cm5-border-trim-20261211/`, holding `aggregate.json`, `manifest.json`, `selection.private.npz` and, if scored, `predictions.private.npz`. The worker's stderr goes to a private sibling file.

**Payload.** As in E597, the shared E563 import chain fills most of the standard payload variable. The E597 and E630 worker sources travel together, gzip-compressed, in a second variable, `MAMMAPRINT_E630_WORKERS` (about 22 KiB). Its SHA-256 is pinned in the command and in the `worker-payload-sha256` annotation. The renderer refuses either variable above 120 KiB. A test decodes the variable and checks that it reproduces both committed workers byte for byte.

**Estimate.** E597 took 241 s with the same inputs and 16 GiB. On a laptop at the real shape, E630 adds about 0.06 s per 3,000-tile slide for 78 arms. The 7 fixed-rule refits take about 4 s, the nested selection (6 scopes × 8 rules × 5 inner fits) about 12 s, and about 5 s per chosen rule for its 10 random controls. Expect 5-10 minutes. Memory stays at 16 GiB: the 78 pooled matrices add about 0.8 GB to the E597 footprint. E597's peak memory was not recorded.

[Job manifest](e630-h1-cm5-border-trim.job.json) · [Worker](../../../scripts/ml/run_e630_h1_cm5_border_trim.py) · [Renderer](../../../scripts/ml/render_e630_h1_cm5_border_trim_job.py) · [Tests](../../../tests/test_e630_h1_cm5_border_trim.py)
