# E595, E596 and E612: H-optimus-1 L1 tissue residual90 context beside the E563 CM5 mean

Status: awaiting approval. Nothing here has been run or submitted. Each Job needs explicit approval of its exact manifest, target cluster (`kubas-cluster`) and namespace (`rationai-jobs-ns`). The fit Job depends on the dataset Job, and E612 also depends on a band table that has no producer yet. Experiments: [E595](../index.html#E595), [E596](../index.html#E596), [E612](../index.html#E612).

All three cards keep the [E563](../index.html#E563) CM5 residual90 slide mean and add or swap in a mean over H-optimus-1 L1 tissue tiles. No H-optimus-1 residual90 tissue dataset exists, so the first Job builds it the way [E562](../index.html#E562) built the CM5 one.

## Job 1: H-optimus-1 L1 tissue residual90 dataset

**Inputs** (MLflow experiment 3, pinned by URI in the manifest):

- H-optimus-1 L1 tissue whole archive, card [`tissue_only_h_optimus_1/l1.yaml`](../../../configs/data/embedded/tissue_only_h_optimus_1/l1.yaml): 6,047,856 tiles over 2,042 slides, cap 3,000, seed 42, encoder revision `73eae556…`.
- Scores: the saved `residual_overlap` column of the scored Virchow2 L1 tissue whole archive, card [`tissue_only/l1.yaml`](../../../configs/data/embedded/tissue_only/l1.yaml), on the same coordinates. MP-L15-RESIDUAL90-MASK-THRESHOLD-GRID read these embedded scores from the same run's train and validation bags (`scores.mode: embedded`).
- Split map: the pinned `data_mapping.csv` (SHA-256 `90cfde84…`).

**Rule.** Keep a tile when `residual_overlap > 0.90`, strictly greater, the E562 rule. The vectors are copied unchanged in their original row order, and each bag keeps the E562 layout (`x`, `y`, `embedding`).

**Checks that stop the Job:**

1. For any slide, the H-optimus-1 and scored Virchow2 coordinate sets differ. Full equality is required before any tile is filtered.
2. An H-optimus-1 vector is not a non-null float32 list of width 1,536.
3. A residual score is not a finite float in [0, 1].
4. An H-optimus-1 bag carries its own `residual_overlap` column and it differs from the Virchow2 score by more than 1e-6 on any coordinate. The number of slides checked this way is reported.
5. The archives disagree with each other or the mapping, the totals differ from 2,042 slides and 6,047,856 tiles, or a published inventory differs from the files written.

**Departure from E562.** No Virchow2 residual90 L1 tissue card exists, so the kept set is not compared with a reference card. Checks 1 and 4 replace that comparison.

**Empty bags.** Every slide is published. A slide that keeps no tile gets an empty bag with the same schema, and these are counted. The fit worker handles empty bags explicitly (see below).

**Publication.** One MLflow run with `tissue_only_h_optimus_1_qc_residual90/embeddings` and `…/embeddings_{train,val,test}`, plus `metadata/filter_manifest.json` and `metadata/slide_counts.json`. The test split is filtered for card parity only and is never pooled or scored. The new card [`tissue_only_qc_residual90_h_optimus_1/l1.yaml`](../../../configs/data/embedded/tissue_only_qc_residual90_h_optimus_1/l1.yaml) keeps `<run_id>` placeholders until the run and its inventories are verified. The printed aggregate has no slide identifiers. It holds totals per split, kept fraction, tiles exactly at 0.90, kept-count quantiles, the number of slides at or below 423 kept tiles (5 mm² at the nominal tile area) and the run ID.

**Job.** `mammaprint-e595-h1-l1-tissue-residual90-filter-20261211`: 4 CPU, 8 GiB (requests equal limits), no GPU, `backoffLimit` 0, no ephemeral-storage request, no scratch `sizeLimit`, no deadline. The study directory is mounted read-only. Resumable state goes to `/mnt/projects/mammaprint/magnification-mask-screen/mammaprint-e595-h1-l1-tissue-residual90-filter-20261211`. Estimated 20 to 40 minutes. E562 took 15 minutes for a comparable archive, and this Job downloads about 37 GB of H-optimus-1 bags and the larger Virchow2 tissue bags. The encoded payload is 30 KB. [Manifest](e595-h1-l1-tissue-residual90-filter.job.json)

## Job 2: fit worker for E595, E596 and E612

**Custody and replay gate (runs first).** The worker uses the E586 checks, copied into [`e595_ridge_core.py`](../../../scripts/ml/e595_ridge_core.py) because the E563 import chain alone nearly fills the 120 KiB payload (E586's payload is 115 KB). The E563 manifest must match `7486f55a…`. Every E563 artifact must match its manifest digest, and the saved aggregate must match the committed witnesses. E563 grouped OOF and validation scores are then refitted from the pooled CM5 means. AUROC (0.8579017264276227 and 0.8506276332363288), index MAE and every saved per-slide prediction must match to 1e-10. No tissue bag is read before this passes. Tests check that every copied helper gives the same results as its original.

**Pooling.** The tissue residual90 train and validation bags (1,428 and 304 roster slides) are mean-pooled with float64 accumulation in roster order. The worker refuses `<run_id>` or test URIs. Per-cohort coordinate digests and tile-count summaries are reported.

**Empty blocks.** When a block (tissue mean, band mean) is empty for some slides, those rows are filled with the mean of the present rows of the current fit partition, and an absence indicator column is appended. Imputation therefore never uses assessed rows. In E596 a slide with an empty tissue bag is never routed.

**Shared recipe.** Gram-matrix dual ridge with fit-only centered-feature-energy normalization (`dual_predictions`), the original five family-excluded folds, and validation scored by a refit on training minus overlapping families. Nested arms choose ridge α from {0.1, 1, 10, 100} (and d for E612) by pooled inner grouped-OOF AUROC inside each outer fit partition. Inner folds are the original folds inside the outer fit. Ties go to the larger α, then the smaller d. Paired contrasts use the E563 sign-stratified family bootstrap draws (2,000, seed 20261205), checked against the recorded digests.

**Go rule** (grouped OOF against E563): dAUROC ≥ +0.005 with 95% CI lower bound > 0, index MAE upper bound ≤ 0, and no net rise in strong high-risk misses (index ≤ −0.30 scored ≥ 0). Validation is descriptive.

### E595: append the tissue mean

Arms: E563 (replayed); CM5 mean with nested α (control that separates the α change); CM5 ⊕ tissue mean (3,072 values) with nested α (**primary**); tissue mean alone with nested α (descriptive). Contrasts: primary − E563 (go rule), CM5 nested − E563, primary − CM5 nested, tissue − E563. Reported: α per outer fold and for validation, and the L2 norm of the primal ridge weights on the CM5 and tissue halves.

**Departure.** The card does not fix an α grid. The worker uses E612's {0.1, 1, 10, 100}. Normalization is E563's single fit-only energy scalar on the concatenated vector, not a per-block scale.

### E596: route small-tissue slides

Triggers, fixed before labels are read:

- **Primary.** Residual90 tissue area < 5 mm², where area = tissue residual90 tile count × (224 × 0.485 µm)² = count × 0.01180 mm². This routes slides with 423 or fewer tiles.
- **Secondary.** Fewer than 100 CM5 residual90 tiles (E563 counts).

For each trigger, the pre-check reports the number of routed slides, their sign split, index quantiles and E563 errors, and the oracle ceiling: the AUROC gain from setting only routed-slide scores to their best values. If the grouped-OOF ceiling is below +0.005, that trigger is recorded as descriptive and nothing is fitted for it. Otherwise:

- **Routed arm.** Routed slides use the tissue mean and the rest the CM5 mean, with one E563 α = 1 refit per outer fold.
- **Separate-head sensitivity.** Routed slides are scored by an α = 1 ridge fitted on tissue means of all outer-training slides, and unrouted slides keep the E563 score. The mean signed score shift on routed slides is reported.
- **Random-route control.** Route the same number of randomly chosen eligible unrouted slides per cohort, with ten fixed seeds (20261211–20261220).

Paired metrics are reported on all slides and on the routed subset. The secondary trigger cannot pass unless the primary passes.

**Departure.** The card asks for area at each slide's verified resolution. The fit worker has no per-slide mpp, so it uses the nominal L1 0.485 µm/px. It reports how many slides would cross 5 mm² at the finest realized scale (0.468 µm/px, 455 tiles).

### E612: peri-epithelial stroma band

Arms: E563; CM5 nested α; CM5 ⊕ band mean ⊕ missing-band indicator with (d, α) nested over d ∈ {50, 100, 200} µm (**primary**); and the same with a count-matched control branch. The control draws, for each slide and d, as many non-CM5 residual90 tissue tiles as the band holds, uniformly without replacement, with the seed derived from SHA-256 of `20261212:<slide>:<d>`. Contrasts: band − E563 (go rule), band − CM5 nested (go rule), band − control (the gain is attributed to location only if the CI lower bound is above 0), control − E563. Reported: chosen d and α per fold, and per-cohort band tile counts and empty-band shares for each d.

The band rule and table schema are in the card [`e612_h1_l1_tissue_residual90_peri_epithelial_band.yaml`](../../../configs/data/derived/e612_h1_l1_tissue_residual90_peri_epithelial_band.yaml). A band tile is a residual90 tissue tile that is not CM5 (`cancer_overlap ≤ 0.5`) and whose centre lies in tissue, outside the epithelium mask and outside CM5 support. Its centre must also lie within d µm of an 8-connected epithelium component of at least 797 µm². The masks are `/mnt/projects/mammaprint/epithelium_onnx_masks` (the source of the saved `epithelium_overlap`), the tissue masks (MLflow run `1d67612f…`) and the cancer heatmaps (MLflow run `70b1c915…`). The worker joins the table on the exact per-slide coordinate set and stops on any mismatch.

**Blocker.** No Job produces the band table yet. The mask rasters' level, pixel size and value encoding have not been audited in this repository. Until the band card is published, the renderer leaves E612 out (`studies: E595, E596`) and mounts no band files.

### Fit Job

`mammaprint-e595-e596-e612-h1-tissue-residual90-20261211`: 4 CPU, 8 GiB (requests equal limits), no GPU, `backoffLimit` 0, no ephemeral-storage request, no scratch `sizeLimit`, no deadline. It mounts read-only the roster, the mapping and the four E563 files. When published, it also mounts the two band tables read-only. Its only writable mount is `/fit-output`. The output directory `/mnt/projects/mammaprint/magnification-mask-screen/mammaprint-e595-e596-e612-h1-tissue-residual90-20261211` receives `aggregate.json`, `manifest.json`, `pooled-tissue-residual90.private.npz` and `predictions.private.npz`. Only the aggregate may leave the volume. Worker stderr goes to private scratch. The encoded payload is 58 KB (limit 120 KiB).

**Estimate.** Pooling reads about 31 GB of development tissue bags, an estimated 5 to 10 minutes judging by E563. The fits are about 400 eigen-solves on matrices of at most 1,428 × 1,428, a few minutes. With the uv environment, the total is 15 to 30 minutes.

**Draft.** The committed manifest is rendered against the placeholder card. The worker refuses it, and `--require-published` refuses to render it. After the dataset run is verified and the card updated, re-render with `uv run --frozen python -m scripts.ml.render_e595_e596_e612_h1_tissue_residual90_job --require-published --write outputs/experiment-overview/evidence/e595-e596-e612-h1-tissue-residual90.job.json` and update the test expectation.

[Fit manifest (draft)](e595-e596-e612-h1-tissue-residual90.job.json) · [Fit worker](../../../scripts/ml/run_e595_e596_e612_h1_tissue_residual90.py) · [Fit renderer](../../../scripts/ml/render_e595_e596_e612_h1_tissue_residual90_job.py) · [Dataset worker](../../../scripts/preprocessing/filter_e595_h1_l1_tissue_residual90.py) · [Dataset renderer](../../../scripts/preprocessing/render_e595_h1_tissue_residual90_filter_job.py)
