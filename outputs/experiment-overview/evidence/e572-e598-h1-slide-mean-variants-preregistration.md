# E572-E598 H-optimus-1 slide-mean variants: six cards against the E563 ridge

Status: prepared, not submitted. Nothing here has been run. Submitting the Job needs explicit approval of the exact manifest, target cluster and namespace.

Cards: [E572](../index.html#E572) (half-bag training rows), [E578](../index.html#E578) (Virchow2 CLS only), [E581](../index.html#E581) (nested elastic net), [E582](../index.html#E582) (bagged ridge), [E594](../index.html#E594) (index extremes only), [E598](../index.html#E598) (drop slides with fewer than 100 tiles).

Each card changes one thing in the [E563](../index.html#E563) baseline: H-optimus-1 L1 CM5 residual90 slide means, fit-only centered-feature-energy normalization, ridge α=1 with an unpenalized intercept, continuous index target, the frozen roster, the original five family-excluded folds (`record_grouped_oof_v1`) and the E563 bootstrap draws. E578 changes the encoder arm instead and uses the Virchow2 residual90 arm of E563 as its baseline. One worker in one Job runs all six cards. Each card gets its own section in the aggregate and its own decision.

## Shared gates and evaluation

**Custody.** The E563 manifest must match its pinned SHA-256 (`7486f55a…`, from the committed [E563 aggregate](e563-h1-l1-cm5-residual90-ridge-aggregate-20261210.json), file SHA-256 `92d84dfb…`). Every E563 file read must match the digest in that manifest, and the saved E563 aggregate must agree with the committed witnesses (AUROC, MAE and draw digests).

**Replay gate (before anything new is scored).** E563 is refitted from the saved pooled means of both encoder arms. AUROC, MAE and every saved per-slide score must match to 1e-10. H-optimus-1: grouped OOF AUROC 0.8579017264276227, MAE 0.16005236776139636; validation AUROC 0.8506276332363288, MAE 0.18579306730622977. Virchow2 (for E578): OOF 0.841876936697654 / 0.16817482892974162, validation 0.8263475654780003 / 0.19118910614381962.

**Bag pass (E572 only).** The worker lists the published H1 residual90 train and validation archives and checks them against the E563 inventory receipts (members, bytes, inventory digest). Each bag is read once. Its tile count must equal the saved E563 count. Its full mean, accumulated as E563 did, must equal the saved mean to 1e-6. Held-out slides are always scored on the saved E563 means. The test archive is never named.

**Cohorts.** Primary: grouped training OOF, 1,428 slides in 1,413 families. Every arm is fitted inside the five E563 outer fit partitions (family purge included). Descriptive: the reused 304-slide validation cohort, scored by a head fitted on training minus the families that overlap validation (the E563 validation fit). Where a card says "all training slides" for validation, this is the fit used, so validation stays paired with E563. The 308-slide test split is never opened.

**Metrics and contrasts.** For each arm and cohort the worker reports AUROC for the assay sign (high risk is index < 0), index MAE, wrong signs, strong high-risk misses (index ≤ −0.30 scored ≥ 0) and strong low-risk flags (index ≥ +0.30 scored < 0). Each contrast reports paired dAUROC and d index MAE with 95% intervals from the E563 normalized-family draws (2,000, seed 20261205, digests `4f1e65da…` OOF and `4c42aa73…` validation, checked at run time). It also reports changes in wrong signs and strong cases, corrected and introduced strong high-risk misses, and sign disagreements.

**Go rule (primary grouped OOF only):** dAUROC ≥ +0.005, the 95% CI lower bound above zero, and the upper bound of the paired d index MAE interval ≤ 0 (MAE not worse). A net rise in strong high-risk misses is flagged in every card but does not block. Validation is descriptive and cannot pass or veto a card.

## Arms and decision rules per card

### E572: half-bag training rows

Each training slide contributes 16 rows. Each row is the mean of a random subset of the slide's residual90 tiles, with the label repeated and row weight 1/16. Subsets come from a SHA-256-keyed PCG64 stream per (seed, kind, slide). The primary kind takes ⌊n/2⌋ tiles (at least 1). The exploratory kind takes 64 tiles (all when fewer). The head is a weighted ridge with α=1 and penalty α × the centered feature energy of the full-tile training means on the fit partition, so the identical-row limit is E563 exactly (tested). Held-out slides are scored on their full-tile mean. There are three augmentation seeds: 20261211, 20261212 and 20261213.

- Arms: `half_seed{s}` (primary), `tiles64_seed{s}` (exploratory), the seed-mean score of each kind, and `half_seed{s}_subset_scored`: the mean prediction over 16 half-bag means of the held-out slide (secondary consistency check, no decision).
- Decision: **go** if every primary seed passes the go rule against E563. The 64-tile arm is reported with the same rule but labelled exploratory, and a pass there alone does not meet the go rule. The subset-scored check reports paired contrasts and score agreement (Pearson, Spearman, mean absolute difference) against its primary seed.
- Departure: the penalty uses the energy of the full-tile means, not of the augmented rows, so α keeps the E563 meaning.

### E578: Virchow2 CLS only

The worker reads the E563 Virchow2 residual90 slide means (2,560 values) from the saved E563 output and replays them. The CLS-only arm keeps columns 1-1,280. These are the mean of the tile CLS tokens, because `preprocessing/tile_encoders.py` builds each tile vector as `cat([output[:, 0], output[:, 5:].mean(1)])`. The E563 ridge recipe is applied unchanged.

- Contrasts: CLS − CLS plus mean patch (decision), CLS − E563 H1 (descriptive), CLS plus mean patch − E563 H1 (context).
- Decision: **go** if CLS-only passes the go rule against CLS plus mean patch.
- Departure: the card asks to re-encode sampled tiles with the pinned revision to confirm the column order. That needs the gated Virchow2 weights and a GPU, so it is not in this CPU Job. The order rests on the wrapper code above and the E88 wrapper parity check. A re-encoding check can be added as a separate GPU Job if wanted.

### E581: nested elastic net

Slide means are standardized per feature on each outer fit partition. Inner CV uses 5 family-grouped folds inside the fit partition (families shuffled with seed 20261211 and dealt round-robin). scikit-learn 1.8.0 `ElasticNetCV` chooses l1_ratio from {0.1, 0.5, 0.9} and alpha from a 50-value log path per l1_ratio, from alpha_max down to 1e-3 alpha_max (path computed on the outer fit partition). The criterion is the lowest mean inner MSE. The model is then refitted on the full outer fit partition. max_iter is 5,000, and convergence warnings are counted per fold.

- Arms: `elastic_net` (candidate) and `l2_nested_standardized`, a pure-L2 control on the same standardized features and inner folds. The control is a normalized ridge on the standardized means, with α from 50 log-spaced values in [1e-3, 1e3] chosen by the same inner MSE. It replaces the l1_ratio = 0 limit, for which `ElasticNetCV` has no alpha path.
- Reported per fold: selected alpha, alpha/alpha_max, l1_ratio, nonzero coefficients, inner MSE, warnings and the L2 control's α. The Jaccard overlap of selected features across the five OOF folds is also reported.
- Contrasts: elastic net − E563 (decision), elastic net − L2 control, L2 control − E563.
- Decision: **go** if the elastic net passes the go rule against E563.

### E582: bagged ridge

For each fit partition, 50 normalized ridge fits are averaged. Each fit uses a family bootstrap (all fit families drawn with replacement, all slides of a drawn family kept, repeats as integer weights) and α drawn log-uniform in [0.3, 30]. Draws come from `numpy.random.default_rng([bag seed, partition index])`. The kernel normalization is the centered feature energy of the partition's full fit set, held fixed across bag members. The weighted kernel ridge equals E563 at unit weights and equals row duplication at integer weights (tested). The primary bag seed is 20261211. Four more bag seeds (20261212-20261215) measure the seed spread.

- Arms: `bag_seed20261211` (primary), `bootstrap_alpha1` (the same bootstraps with α=1), `alpha_draws_no_bootstrap` (the same α draws with unit weights).
- Descriptive: AUROC and MAE against ensemble size (1, 5, 10, 25, 50 members), the spread across the 5 bag seeds (SD and range), the median, quartiles and range of the drawn α values, and validation.
- Decision: **go** if the primary bag passes the go rule against E563.

### E594: index extremes only

Each fit partition keeps only slides with |index| ≥ 0.30, with energy recomputed on them, α=1 and the continuous target. Every held-out slide is scored. The size-matched control draws the same number of fit slides at random from the same partition, with 5 seeds (20261211-20261215, `default_rng([seed, partition index])`). The validation fit uses the extremes of training minus the overlapping families.

- Contrasts: extremes − E563 (decision), each random control − E563, extremes − each random control.
- Descriptive: AUROC and MAE inside the |index| < 0.30 band for every arm.
- Decision: **go** if the extremes arm passes the go rule against E563.

### E598: minimum tile count

Tile counts are the saved E563 residual90 counts. Step 1 is a census of training and validation slides below 50, 100, 200 and 500 tiles, by sign, by file format (mrxs or tiff, from the mapping path) and, for training, by fold.

- **Stop rule:** if fewer than 10 training slides have fewer than 100 tiles, only the census is reported (`stopped: true`).
- Otherwise, each fit partition drops slides below the threshold from the fit rows, with energy recomputed on the kept rows, α=1. All slides are still scored. Thresholds 50, 200 and 500 are descriptive sensitivity arms. Validation uses training minus the overlapping families minus the low-count slides and scores all 304 slides.
- Strata (100-tile arm): paired metrics on the slides with at least 100 tiles, with draws for that stratum (`stratified_record_draws`, seed 20261205). For the low-count slides only counts and errors are reported (MAE, wrong signs, strong high-risk misses).
- Decision: **go** only for the 100-tile arm, by the go rule against E563, with a net rise in strong high-risk misses flagged.
- Departures: the card asks for counts by "specimen format". The mapping holds the slide file format (mrxs or tiff), which the register uses as its format variable, and has no biopsy or resection field, so the census uses file format. The census and stop rule run inside the Job rather than as a separate step, because they need only the saved E563 counts.

## Aggregate layout

The Job prints one JSON object to stdout:

- top level: `experiments`, `baseline`, `paired_family_bootstrap_draws`, `paired_family_bootstrap_seed`, `e563_inputs` (verified digests), `test_inputs` (empty), `e563_replay` (per encoder arm and cohort), `archive_inputs` and `bag_custody` (tile counts, mean differences, one-tile slides), `elapsed_seconds`;
- `cards.<ID>` for each card: its parameters, `per_partition` (fit sizes and selections per outer fold and the validation fit), `cohorts.<grouped_oof_1428 | validation_304>.arm_metrics.<arm>` and `.contrasts.<candidate>_minus_<baseline>`, card-specific descriptive blocks (for example `ensemble_size_curve`, `middle_band`, `census`, `strata`, `subset_scoring_agreement`), one or more `decision*` blocks with each rule component and `go`, and `elapsed_seconds`.

No slide identifiers are printed. Worker stderr goes to a private scratch file.

## Inputs and digests

| Input | Source (`projects-rw` claim, read-only) | SHA-256 |
| --- | --- | --- |
| Roster | `mammaprint/magnification-mask-screen/20261204/report/roster.csv` | `04c81a814fb184efc20cfd995f8b88739e7d4bd14c09e9fb0f17e7bc14258a54` |
| Mapping | `mammaprint/data_mapping.csv` | `90cfde842a21ff21db9e1664295ce21fab1784c4afabb84f60337b07f8d7a286` |
| E563 `manifest.json` | `mammaprint/magnification-mask-screen/mammaprint-e563-h1-l1-cm5-residual90-ridge-20261210/` | `7486f55ac57a509cf1bbed48b7dbda5d92e5b8d4d5d8242aa0a289353e057d68` |
| E563 `pooled-h1_residual90.private.npz`, `pooled-virchow2_residual90.private.npz`, `predictions.private.npz`, `aggregate.json` | same directory | read from the verified manifest at run time |
| H1 residual90 bags (E572) | MLflow run `bd07838770304918a3571ed7151b8dc5`, `embeddings_train` and `embeddings_val` from the [H-optimus-1 residual90 card](../../../configs/data/embedded/cancer_mask_5_qc_residual90_h_optimus_1/l1.yaml) | inventory digests `d172caa7…` (1,428 members, 26.3 GB) and `09817467…` (304 members, 5.5 GB) |

The per-artifact digests are stored only in the E563 manifest on the PVC, so they cannot be checked offline. No new dataset card is needed, because the per-slide summaries exist only in Job memory and are not published.

## Intended CPU Job

`mammaprint-e572-e598-h1-slide-mean-variants-20261211` targets cluster `kubas-cluster`, namespace `rationai-jobs-ns`, image `cerit.io/rationai/base@sha256:5f4e26b1…`, with no GPU and `backoffLimit` 0. It requests 4 CPU and 8 GiB, with requests equal to limits. No ephemeral-storage request or limit, no scratch `sizeLimit` and no deadline are set. The PVC is mounted read-only with a plain `emptyDir` scratch, and nothing is written to the PVC. The Job needs only the completed E563 output and the published H1 residual90 card.

It reads 31.8 GB of H1 bags from MLflow (staged on scratch one bag at a time) and about 60 MB from the PVC. The estimate is 30-60 minutes. On synthetic data of the real shape, E572 took 9 s after streaming, E578 1 s, E594 3 s, E598 4 s and E582 26 s, with peak memory about 4 GB. Streaming should take 5-15 minutes; E563 streamed 84 GB in 345 s. E581 is the slow arm: one l1_ratio over one partition took 25 s, and the full nested search should take several minutes up to about 30 minutes.

The worker payload carries only the modules the worker imports, about 58 KB base64 against the 120 KiB limit, which the renderer asserts. The E85 package plus the E563 worker would not fit, so the worker repeats the small E563 helpers (fold plan, dual ridge, metrics, paired contrast, archive listing). The tests check these against the originals, and the replay gate checks them at run time.

[Job manifest](e572-e598-h1-slide-mean-variants.job.json) · [Worker](../../../scripts/ml/run_e572_e598_h1_slide_mean_variants.py) · [Renderer](../../../scripts/ml/render_e572_e598_h1_slide_mean_variants_job.py) · [Tests](../../../tests/test_e572_e598_slide_mean_variants.py)
