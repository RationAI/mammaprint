# E597 H-optimus-1 ridge: remove isolated CM5 tiles before mean pooling

Status: prepared, not run or submitted. Submitting the Job needs explicit approval of the exact manifest, target cluster and namespace. [E597 experiment](../index.html#E597)

[E563](../index.html#E563) pools every H-optimus-1 L1 CM5 residual90 tile into the slide mean. E597 asks whether CM5 tiles with no CM5 support around them add noise to that mean. Each L1 tile is one pixel of a binary CM5 image on the 224 px lattice. Tiles flagged by a morphological rule are removed from the residual90 bag in memory, and the unchanged E563 ridge is refitted. No embeddings are recomputed.

## CM5 lattice

The bags are a random subsample: the source selection kept at most 3,000 tiles per slide (seed 42), and most slides hit the cap. Neighbourhoods therefore come from the full, uncapped CM5 membership and not from the bag.

- **Source.** The L1 cancer-mask tiler artifact `mlflow-artifacts:/3/7651a68400f6484db36d3626b1d64e83/artifacts/mou_1_224_cancer_mask` ([card](../../../configs/data/tiled/cancer_mask_5/l1.yaml)). It holds every L1 tile on the 112 px source grid that passed the production gates: tissue > 0.25, blur > 0.5, folding > 0.1, residual > 0.5 and mean cancer probability > 0.5. CM5 membership in E597 therefore means "a tile of this tiler". The capped selection was sampled from the same tiles.
- **Lattice.** The frozen selection (`selection/manifest.json` of run `6d2c5bc4b2de4f2b9ef5987a163f2518`) kept only even source-grid positions on both axes, relative to each slide's recorded grid origin. E597 uses the same rule, so lattice cell `(i, j)` is the tile at `origin + 224 · (i, j)`. Bag tiles lie on this lattice by construction.
- **Custody.** The selection manifest must match its pinned SHA-256 (`5c38b300…`) and digest (`aa2737f2…`), record level 1, cap 3,000, seed 42, phase `[0, 0]`, and name the tiler URI above as its source. For every one of the 1,732 development slides, the tiler must hold exactly the recorded number of source tiles (`source_tile_count`) and exactly the recorded number of lattice cells (`grid_count`). Every tile must have cancer overlap > 0.5 and lie on the source grid. Every residual90 bag coordinate must be a lattice member. Any failure stops the Job.
- **Labels and test slides.** The tiler file also holds test slides and two label columns (`mammaprint_index`, `type`). The worker requests only `slide_id`, `x`, `y` and `cancer_overlap`, refuses any request for a label column, and drops rows of non-development slides batch by batch. It records only their count.

## Removal rules

The CM5 lattice of a slide becomes a boolean image with a background margin. Cells outside the slide count as background.

- **Primary, `opened`.** Remove bag tiles that do not survive a 3×3 binary opening (erosion, then dilation, with a 3×3 square). At L1 a surviving tile must lie inside some fully CM5 3×3 block (about 326 µm per side at 0.485 µm/px). The rule removes singletons, one- and two-tile strands, and cluster corners and rims that no full block covers.
- **Secondary, `connected`.** Remove bag tiles with no 8-connected CM5 neighbour on the full lattice. Strands and rims stay.
- **Fallback.** If a rule would remove every residual90 tile of a slide, that slide keeps its full residual90 bag. Fallbacks are counted per rule and split.
- **Count-matched random control.** For each rule and slide, 10 random removals of the same number of residual90 tiles as the rule removed (after fallback). Seeds come from SHA-256 of `E597:20261211:<rule>:<slide>:<k>`. Slides with no removal keep their full bag in every control.

Every arm is a uniform mean of the kept tile vectors. Slides that an arm leaves unchanged use the saved E563 mean exactly, so arms differ from the baseline only on slides that lose tiles.

## Outer-edge overlap (descriptive)

The card asks how far the removed tiles coincide with the outer-edge tiles dropped in [E555](../index.html#E555), [E556](../index.html#E556) and [E559](../index.html#E559). As in E555, the outer-edge distance is the Euclidean distance from a tile cell to the nearest cell outside the hole-filled tissue-and-QC lattice. Edge tiles are those within 200 µm. One 224 px step at L1 is about 105-109 µm, so these are the outermost ring of cells (distance 1 or √2 cells). E555 measured this on the L2 threshold-scan tiling. At L1 E597 uses the tissue-only tiler `mlflow-artifacts:/3/43602e9f922d46f18dc06910b66a3be1/artifacts/mou_1_224_tissue` ([card](../../../configs/data/tiled/tissue_only/l1.yaml)). It takes the same even-position lattice from that tiler and adds the CM5 cells to it. A slide whose tissue-tiler entry is missing, duplicated, or has a different stride or grid origin is reported as unavailable and left out of the edge counts. The overlap never changes any arm.

## Order of work

1. **Custody, no labels.** The E563 manifest must match `7486f55ac57a509cf1bbed48b7dbda5d92e5b8d4d5d8242aa0a289353e057d68`. The manifest must name the pinned roster, mapping and head (`e7ececb4…`). The pooled means, saved predictions and aggregate must match the manifest. The saved aggregate must match the committed witnesses, and the saved files must be in roster order. Then come the selection manifest and both tilers, as above.
2. **Label-blind selection.** One pass over the E563 H1 residual90 train and validation bags. It checks the bag inventories against E563, the per-split coordinate digests against the residual90 witness (4,132,220 training and 870,352 validation tiles), and the re-pooled full-bag means against the saved E563 means (≤ 1e-6, the same block-wise float64 accumulation as E563). It builds every arm's mean and the removal counts.
3. **Removal gate (label-blind).** The Job stops and reports the calibration without reading any label if the primary rule removes more than 25% of training residual90 tiles or falls back on more than 5% of training slides (71 of 1,428). Past either limit the arm would change the mask too much to count as removing isolated tiles.
4. **Labels and the E563 replay.** The mapping is read only now. E563 grouped OOF and validation scores are refitted from the saved pooled means and must match the recorded AUROC and MAE witnesses and every saved per-slide prediction to 1e-10 (grouped OOF AUROC 0.8579017264276227, MAE 0.16005236776139636; validation AUROC 0.8506276332363288, MAE 0.18579306730622977). No new arm is scored before this passes. Unlike E586, the replay follows the label-blind gate, so that the gate's decision cannot depend on labels.
5. **Arms.** Each of the 22 new arms (2 rules plus 2 × 10 random controls) is fitted with the E563 recipe: uniform slide mean, fit-only centered-feature-energy normalization, ridge α=1 with an unpenalized intercept, the five original family-excluded folds for grouped OOF, and training minus the families that overlap validation for the validation refit.

## Reported numbers

**Removal (both splits, both rules, label-blind).** Residual90 tiles, removed tiles and fraction, slides with any removal, slides losing over half their bag, fallback slides, quantiles of the per-slide removed count and removed fraction, the fraction of the full CM5 lattice the rule removes, a histogram of bag tiles by CM5 neighbour count (0-8), edge tiles, removed edge tiles, slides with edge geometry, and CM5 cells outside the tissue lattice. Per-slide counts are saved only to the private `selection.private.npz`.

**Metrics (each cohort).** AUROC for the assay sign, index MAE, wrong signs, strong high-risk misses (index ≤ −0.30 scored ≥ 0) and strong low-risk flags for the full, `opened` and `connected` arms. The mean AUROC and MAE of each rule's random controls and their per-draw strong high-risk miss counts.

**Contrasts (each cohort, each rule).**

- *Rule minus E563:* paired dAUROC and d index MAE with 95% intervals, changes in wrong signs, strong high-risk misses and strong low-risk flags, corrected and introduced strong high-risk misses, sign disagreements and score correlation.
- *Rule minus random mean:* dAUROC and d index MAE against the mean of the 10 count-matched random arms, paired per bootstrap draw, plus the mean absolute score shift from E563 for the rule and for the random drops (the E555/E559 comparison).

Intervals use the E563 sign-stratified family bootstrap: 2,000 draws, seed 20261205, checked against the recorded draw digests (`4f1e65da…` grouped OOF, `4c42aa73…` validation).

## Decision rule

Applied separately to each rule on grouped training OOF (1,428 slides, 1,413 families). A rule is a go only if all four conditions hold:

1. dAUROC versus E563 ≥ +0.005.
2. The 95% CI lower bound of that dAUROC is above zero.
3. The upper bound of the paired d index MAE interval is ≤ 0.
4. The rule beats its count-matched random control: the 95% CI lower bound of dAUROC versus the random mean is above zero.

A net rise in strong high-risk misses is flagged, as the card specifies, but does not block. The reused 304-slide validation cohort is retrospective and descriptive. It cannot rescue or veto the grouped OOF result. The 308-slide test split is never opened.

## Departures from the card

- **CM5 membership includes the tiler's tissue and QC gates.** The card says "cancer > 0.5". The only full-lattice source, the production tiler, also gates tissue, blur, folding and residual, and so did the selection the bags came from. A CM5 tile that failed a QC gate counts as background in the image.
- **Edge overlap at L1 uses the tissue-only tiler** instead of the L2 threshold scan of E555 (see above).
- **Label-blind removal gate.** The card has no gate. Following the [E584](../index.html#E584) calibration stop, E597 adds the 25% / 5% stop before any label is read.
- **Replay after the gate.** See step 4.
- **No new dataset.** The opened tile lists are not published as an artifact, so no dataset card is created. Only per-slide counts are written, privately, to the output directory.

## Inputs and digests

| Input | Source | SHA-256 / identity |
| --- | --- | --- |
| Roster | `projects-rw`: `mammaprint/magnification-mask-screen/20261204/report/roster.csv` | `04c81a814fb184efc20cfd995f8b88739e7d4bd14c09e9fb0f17e7bc14258a54` |
| Mapping (labels, read in step 4 only) | `projects-rw`: `mammaprint/data_mapping.csv` | `90cfde842a21ff21db9e1664295ce21fab1784c4afabb84f60337b07f8d7a286` |
| E563 `manifest.json` and `pooled-h1_residual90.private.npz`, `predictions.private.npz`, `aggregate.json` | `projects-rw`: `mammaprint/magnification-mask-screen/mammaprint-e563-h1-l1-cm5-residual90-ridge-20261210/` | manifest `7486f55a…`; the others are read from the verified manifest |
| H1 residual90 train and validation bags | [E562 card](../../../configs/data/embedded/cancer_mask_5_qc_residual90_h_optimus_1/l1.yaml), run `bd07838770304918a3571ed7151b8dc5` | E563 inventories `d172caa7…` (train), `09817467…` (validation) |
| Frozen L1 CM5 selection manifest | `mlflow-artifacts:/3/6d2c5bc4b2de4f2b9ef5987a163f2518/artifacts/selection/manifest.json` | file `5c38b300b83646240d56c2de61ddc2d8971624566c65e6961af3fc505f955f5b`, digest `aa2737f2baa1a0377d6fd77a8c368a94ade287b5bbe14ddf3e40663500c5224d` |
| L1 CM5 tiler (`slides.parquet`, `tiles.parquet`) | run `7651a68400f6484db36d3626b1d64e83` | bound to the selection by URI and per-slide counts; byte sizes and SHA-256 are recorded at run time |
| L1 tissue tiler (`slides.parquet`, `tiles.parquet`) | run `43602e9f922d46f18dc06910b66a3be1` | descriptive only; byte sizes and SHA-256 are recorded at run time |

The manifest digest, head and witnesses come from the committed [E563 aggregate](e563-h1-l1-cm5-residual90-ridge-aggregate-20261210.json) (`92d84dfb…`). The coordinate witness comes from the committed [residual90 custody aggregate](h1-parse-residual90-aggregate-20261210.json). Neither tiler file has a committed digest. Their sizes are not known offline.

## Intended CPU Job

`mammaprint-e597-h1-isolated-tiles-20261211`, cluster `kubas-cluster`, namespace `rationai-jobs-ns`, image `cerit.io/rationai/base@sha256:5f4e26b1…`. The Job uses 4 CPU and 16 GiB memory (requests equal limits), no GPU and `backoffLimit` 0. It sets no ephemeral-storage request or limit, no scratch `sizeLimit` and no deadline. The roster, mapping and four E563 files are mounted read-only. The output goes to a new directory `mammaprint/magnification-mask-screen/mammaprint-e597-h1-isolated-tiles-20261211/` (`aggregate.json`, `manifest.json`, `selection.private.npz` and, if scored, `predictions.private.npz`). The worker's stderr goes to a private sibling file, `mammaprint-e597-h1-isolated-tiles-20261211.private.stderr`. A plain `emptyDir` scratch holds the uv environment and the staged MLflow files.

**Payload.** The shared E563 import chain fills most of the standard 120 KiB payload variable, so the E597 worker source travels gzip-compressed in a second variable, `MAMMAPRINT_E597_WORKER` (about 14 KiB). Its SHA-256 is pinned in the command and in the `worker-payload-sha256` annotation. The renderer refuses either variable above 120 KiB. A test decodes the variable and checks that it reproduces the committed worker byte for byte.

**Estimate.** About 20-45 minutes, dominated by staging the E563 bags (about 31.8 GB, as in the E584 refit) and the two tiler files (sizes unknown). Compute is small: on a laptop one 3,000-tile slide took about 0.03 s for all 23 arms, the 23 ridge refits about 18 s and the bootstrap summary about 2 s per cohort at the real shape (1,732 × 1,536). Peak memory is dominated by the per-slide lattice arrays of the tissue tiler (a few GB at most) and the 23 pooled matrices (about 245 MB).

[Job manifest](e597-h1-isolated-tiles.job.json) · [Worker](../../../scripts/ml/run_e597_h1_isolated_tiles.py) · [Renderer](../../../scripts/ml/render_e597_h1_isolated_tiles_job.py) · [Tests](../../../tests/test_e597_h1_isolated_tiles.py)
