# E562 and E563 H-optimus-1 L1 CM5 residual90 dataset and ridge baseline

Status: awaiting approval. Nothing here has been run or submitted. Submission of each Job needs explicit approval of its exact manifest, target cluster and namespace. E563 depends on E562 publishing.

[E561](../index.html#E561) makes residual90 the baseline tile selection from 2026-12-10: keep only tiles whose residual clean area exceeds 0.90, which removes ink-marked and artefact tiles that can leak the label. There is no H-optimus-1 card for it. E562 builds that dataset from the existing H-optimus-1 vectors (no encoder, no GPU). E563 fits the [E503](../index.html#E503) recipe on it, which becomes the H-optimus-1 baseline for later work (E551, E553, E511, E507).

## E562 dataset

**Inputs.** All three are read from MLflow experiment 3 and pinned by URI in the manifest.

- H-optimus-1 L1 CM5 whole archive, card [`cancer_mask_5_h_optimus_1/l1.yaml`](../../../configs/data/embedded/cancer_mask_5_h_optimus_1/l1.yaml): 5,929,095 tiles over 2,040 slides, cap 3,000, seed 42, encoder revision `73eae556…`.
- Score table: the saved `residual_overlap` column in the scored Virchow2 L1 CM5 whole archive (card [`cancer_mask_5/l1.yaml`](../../../configs/data/embedded/cancer_mask_5/l1.yaml), same coordinates as the H-optimus-1 bags). Each of its bags carries tissue, blur, folding, residual, cancer and epithelium scores for every tile.
- Reference counts: the Virchow2 residual90 L1 whole archive ([card](../../../configs/data/embedded/cancer_mask_5_qc_residual90/l1.yaml), MLflow run `00d04333…`).
- Split map: the pinned `data_mapping.csv` (SHA-256 `90cfde84…`), the map the existing splits came from.

**Rule.** Keep a tile when `residual_overlap > 0.90`, strictly greater. This is the `preprocessing.filter_embeddings` convention (equality rejected; scores are clean-area fractions) and the card says "> 0.90". The worker imports `_threshold_mask` and `_load_split_map` from that module and mirrors its one-to-one coordinate join. The vectors are copied unchanged in their original row order. The original producing command for the Virchow2 card is not in the repository, so the rule is confirmed by the per-slide check below rather than by replaying that command.

**Checks that stop the Job.** The Job fails before the run is marked finished if any holds:

1. the scored parent and H-optimus-1 coordinate sets differ for any slide, or the totals differ from 2,040 slides and 5,929,095 tiles;
2. for any slide, the kept coordinate set differs from the coordinate set of the Virchow2 residual90 bag (this includes the per-slide count);
3. an H-optimus-1 vector is not a non-null float32 list of width 1,536;
4. the residual score column is not finite floats within [0, 1];
5. the published inventory of `embeddings` and each split directory differs from the files written.

**Empty bags.** A slide with no kept tile is published as an empty bag only when the Virchow2 card also holds an empty bag. A slide with no card bag and no kept tile is not published. Both counts are printed. E563 refuses an empty bag, so a nonzero count has to be settled before E563 is approved.

**Publication.** One MLflow run in experiment 3 with `cancer_mask_5_h_optimus_1_qc_residual90/embeddings` and `…/embeddings_{train,val,test}`, the layout of the Virchow2 card, plus `metadata/filter_manifest.json` and `metadata/slide_counts.json`. The test split is materialized only for card parity and is never pooled or scored; [E507](../index.html#E507) reserves it. The card [`cancer_mask_5_qc_residual90_h_optimus_1/l1.yaml`](../../../configs/data/embedded/cancer_mask_5_qc_residual90_h_optimus_1/l1.yaml) holds `<run_id>` placeholders until the run and its inventories are verified.

**Printed result.** Aggregate JSON only, with no slide identifiers: totals per split, kept fraction, tiles exactly at 0.90 (to show the effect of `>` against `>=`), the score dtype, the empty-bag counts and the run ID.

## E563 baseline fit

**Recipe (E503, unchanged).** Arithmetic mean of the raw tile vectors per slide, fit-only centered-feature-energy normalization, ridge α=1, unpenalized intercept. Grouped training OOF over the 1,428 training slides (1,413 families) with the original five family-excluded folds (`record_grouped_oof_v1`). The reused 304-slide archived validation is scored by a head fitted on the training slides minus overlapping families. It is retrospective. The test split is never opened: the worker lists only the train and validation archives and refuses any URI that names a test split or holds a placeholder.

**Parity gate (runs first).** Replay the recipe on the parent H-optimus-1 E90 pool (SHA-256 `d7590898…`) and require the recorded E503 values to 1e-10: grouped OOF AUROC 0.8579548472775564, MAE 0.16015360937131612; validation AUROC 0.8514094601051123, MAE 0.18558715074420337. Nothing is pooled before this passes.

**Further checks.** The H-optimus-1 and Virchow2 residual90 bags must have equal per-slide tile counts and equal ordered coordinate digests, no slide may have more residual90 tiles than its parent, and no bag may be empty. The affine head must reproduce the dual scores to 1e-10.

**Arms.**

1. **H-optimus-1 residual90 ridge: the new baseline.** Grouped OOF and validation as above.
2. **Paired contrast against E503 (parent CM5), both cohorts.** Descriptive only. E561 says the parent is not a selectable alternative, so this does not choose between them.
3. **Virchow2 residual90 L1 ridge, same recipe, as an encoder reference.** Paired H-optimus-1 minus Virchow2 on residual90, both cohorts. It uses the [Virchow2 residual90 card](../../../configs/data/embedded/cancer_mask_5_qc_residual90/l1.yaml). The α=100 Virchow2 residual90 ridge in [E85](../index.html#E85) is a different recipe and is not reused.

Two context contrasts come from the same scores at no extra cost: Virchow2 residual90 minus Virchow2 parent, and H-optimus-1 parent minus Virchow2 parent. They show whether the encoder gap moves under residual90.

**Metrics.** AUROC for assay sign (high risk is index < 0), index MAE, wrong signs, strong high-risk misses (index ≤ −0.30 with score ≥ 0), strong low-risk flags at zero (index ≥ +0.30 with score < 0). Paired 95% intervals use 2,000 normalized-family resamples stratified by sign pattern, seed 20261205 (the E90 and E503 benchmark seed, `stratified_record_draws`), with identical draws for every arm in a cohort. Intervals are descriptive. No advancement rule applies, since the point is to fix a baseline.

**Frozen head.** The all-training-slide head (weights and intercept) is written to a new owner-only directory under `/mnt/projects/mammaprint/magnification-mask-screen/` with its SHA-256, which the Job prints. Pooled means, per-slide predictions and a digest manifest sit in the same directory. Nothing per-slide leaves it. Later experiments re-base on this head and pool.

## Intended CPU Jobs

Both target `kubas-cluster`, namespace `rationai-jobs-ns`, image `cerit.io/rationai/base@sha256:5f4e26b1…`, no GPU, `backoffLimit` 0. Neither sets ephemeral-storage requests or limits, a scratch size limit or a deadline. Scratch is a plain `emptyDir` for staged bags.

| Job | CPU | Memory | Reads | Writes |
| --- | --- | --- | --- | --- |
| `mammaprint-e562-h1-l1-cm5-residual90-filter-20261210` | 4 | 8 GiB | H-optimus-1 bags (about 34 GiB), Virchow2 parent bags (about 61 GB downloaded whole, three columns read), Virchow2 residual90 bags (about 58 GB), mapping | MLflow run in experiment 3 (about 34 GiB, uploaded to `embeddings` and to the split directory), state under `…/20261210-e562-…` |
| `mammaprint-e563-h1-l1-cm5-residual90-ridge-20261210` | 4 | 6 GiB | roster, mapping, E90 pool and receipt read-only, H-optimus-1 and Virchow2 residual90 train and validation bags (about 80 GB) | one new directory under `…/magnification-mask-screen/` |

**Estimates.** E562 about 1 to 1.5 hours, E563 about 20 to 35 minutes. The comparable H-optimus-1 tile-cap Job read 26.5 GB of train bags in about six minutes, roughly 73 MB/s. E562 moves about 155 GB in and 68 GB out, which is 35 minutes of reads at that rate plus uploads, and E563 reads about 80 GB, about 18 minutes, plus pooling and scoring (E551 estimated under three minutes of scoring). The upload rate is unmeasured, so the E562 estimate is the weakest.

The committed E563 manifest is a draft rendered against placeholder URIs. After E562 is verified: update the card with the published run ID, commit it, re-render with `--require-published` and register the final manifest and payload SHA-256. The E562 manifest is final unless an input URI changes.

[E562 manifest](e562-h1-l1-cm5-residual90-filter.job.json) · [E563 manifest](e563-h1-l1-cm5-residual90-ridge.job.json) · [E562 worker](../../../scripts/preprocessing/filter_e562_h1_l1_cm5_residual90.py) · [E562 renderer](../../../scripts/preprocessing/render_e562_h1_residual90_filter_job.py) · [E563 worker](../../../scripts/ml/run_e563_h1_residual90_ridge.py) · [E563 renderer](../../../scripts/ml/render_e563_h1_residual90_ridge_job.py) · [Tests](../../../tests/test_e562_e563_residual90.py)
