# E613 exact E563 tile contributions reviewed by clustered pathologist concepts

E563 is a normalized α=1 ridge on the mean of the H-optimus-1 L1 CM5 residual90 tile vectors. Its score is therefore an exact sum of per-tile terms. E613 computes those terms for every development tile, groups tiles with a label-blind H-optimus-1 dictionary, and has a blinded pathologist rate fixed panels of the tiles that push the score hardest. The review is interpretive. The model is not changed and no arm is selected. [E613 experiment](../index.html#E613) · [E563 baseline](../index.html#E563) · [Residual90 bags](../index.html#E562)

## Contributions

For a partition head with fit-partition center m, weights w and dual intercept b, a slide with tiles h_1 … h_n scores b + Σ_k c_k with c_k = (h_k − m)·w / n. The E563 normalization is one scalar, the centered feature energy of the fit partition, so w = X_fitᵀα / energy. The per-feature s_j in the card formula is this single scalar. The effect e_k = (h_k − m)·w is the same term without the 1/n factor.

Each training slide is explained by the E563 fold head that excluded its family. Each validation slide is explained by the E563 validation head, which was refitted on training minus the families shared with validation. The worker refits all six heads from E563's stored float32 slide means. Before it reads any tile, it requires that:

- the E563 `manifest.json` has SHA-256 `7486f55a…7d68` and names head `e7ececb4…f16d`, and every E563 file it reads matches the manifest;
- every stored grouped OOF and validation score is replayed within 1e-10, and the stored scores reproduce the E563 metrics (OOF AUROC 0.85790, MAE 0.16005, 25 strong high-risk misses) and bootstrap-draw digests;
- the refitted all-training head reproduces `reference-head.npz` on the training means within 1e-10.

While streaming the bags, the worker recomputes each slide mean in E563's float64 block order. The mean must match the stored float32 mean and tile count. Two further gates apply: the tile terms plus b must equal the head on the float64 mean within 1e-10, and the head on the stored float32 mean must equal the E563 score within 1e-10. E563 scored the float32 mean, so the tile sum reproduces the E563 score only up to float32 pooling. That difference is reported and must stay below 1e-5. Per-split tile totals must equal the pinned 4,132,220 and 870,352. The coordinate digest is compared with the E565 witness and reported.

## Dictionary and cluster statistics

The card asked for Leiden clustering of the pooled top-100 tiles on a fixed kNN graph. The repository has no Leiden implementation, so E613 uses a k-means dictionary instead. The labels stay label-blind and are fixed before any image is viewed:

- Sample: 400 training slides ranked by SHA-256 of seed 20261211 and slide, and from each the 500 tiles ranked by SHA-256 of seed, slide and coordinates. No validation tiles, labels or scores are used.
- Fit: scikit-learn 1.8.0 MiniBatchKMeans with 16 clusters, `random_state` 20261211, batch 4,096, `n_init` 5 and at most 100 epochs. Clusters are renumbered by descending sample size.
- Assignment: every train and validation tile goes to its nearest centroid by squared Euclidean distance. Ties go to the lower index.

Per cohort and cluster, the worker reports:

- tile share, mean tile effect and share of absolute contribution;
- mean signed contribution per slide, overall, by assay risk (index < 0 vs ≥ 0) and by predicted risk;
- enrichment among each slide's top 100 tiles by |contribution|, overall and among index-lowering and index-raising top tiles.

Cluster-drop importance removes a cluster's tiles from every bag and rescores the bag with the same frozen head. A bag left empty takes the head intercept. The worker reports the mean index shift for assay high-risk and low-risk slides, paired ΔAUROC and ΔMAE against E563 with the E563 family bootstrap (2,000 draws, seed 20261205), and the change in strong high-risk misses. Validation results are descriptive.

## Fixed review selection

The selection is frozen from the stored scores and contributions before any pixel is read. It uses grouped training OOF only. The validation and test splits contribute no panels.

1. Slides: the 50 most negative and the 50 most positive E563 OOF predictions, one slide per family, plus every strong high-risk miss (assay index ≤ −0.30, prediction ≥ 0; 25 in E563, gated). Miss slides and their families are left out of both extreme lists. Ties break by seeded slide hash.
2. Panels: within a slide's top 100 tiles, each cluster is summed. Predicted-high slides get panels for the two clusters with the most negative sums (index-lowering, high-risk direction). Predicted-low slides and misses get panels for the two most positive (low-risk direction).
3. Tiles: a panel shows up to four tiles, one per stratum of the cluster's top tiles ranked by |contribution|, chosen by seeded coordinate hash.
4. Controls: each predicted-high or predicted-low slide with a panel also gets one control panel. It holds tiles drawn by seeded hash from the whole slide outside its shown tiles, matched in count to the slide's first panel.
5. Codes: panel codes are `P` plus ten hex digits of a seeded hash. Tile letters follow a seeded order unrelated to contribution. The reader-1 sheet lists panels by code. The reader-2 sheet holds a seeded 20% of each role (round half to even) in a separate seeded order.

Expected size: up to 100 high-risk-direction, 100 low-risk-direction, 50 miss and 100 control panels. That is at most 350 panels, 1,400 tiles and 2,800 images over 125 training slides, and the second reader rates about 70 panels.

## Pathologist protocol

- Readers: two breast pathologists who did not take part in model development, E430, E456 or E469. Reader 1 rates every panel. Reader 2 independently rates the 20% subset, without seeing reader 1's sheet.
- Packet: one folder per panel. For each tile there is the exact footprint at full scanner resolution (about 112 × 112 µm, level 0) and a 3 × 3 tile context at about 0.49 µm/px with the tile outlined. `README.md`, `concept-dictionary.json` and `tile-scale.json` are included. The packet holds no slide identifiers, roles, clusters, predictions, assay values or contributions.
- Blinding: readers are told only that panels come from different slides chosen by a fixed rule. The role table (`custody/panel-roles.csv`) and the private key (`custody/panel-key.private.csv`, `custody/review-selection.private.json`) stay with the custodian on the protected volume and are not opened until both sheets are returned.
- Form: rate each panel as a whole with exactly one allowed value per item.
  - Gradability: gradable, limited or ungradable.
  - Nuclear atypia: 1, 2, 3 or not assessable (Nottingham pleomorphism).
  - Tubule formation: > 75%, 10–75%, < 10% or not assessable.
  - Mitoses seen: yes or no.
  - Tumour cell arrangement: loose, dense or not assessable.
  - Yes or no items: lobular or discohesive growth; DCIS; adjacent normal ducts or lobules; fibrosis or stroma ≥ 30% of tissue; stromal TILs ≥ 10% of stroma; necrosis; fat ≥ 10%; artefact or ink ≥ 10% of any tile.
  - A free-text note.
- Procedure: read in sheet order in one or more sittings. Do not skip, reorder or rename panels, and do not consult anyone. Return the CSV unchanged in format. Each reader records the total time spent.
- Lock: the custodian records the SHA-256 of each returned sheet before opening the role table. The analysis reads only the locked sheets.
- Effort: at about 1–2 minutes per panel, reader 1 needs 6–12 hours for 350 panels and reader 2 needs 1.2–2.3 hours for 70 panels, plus about 30 minutes each to read the instructions.

## Ratings analysis

`scripts/ml/analyze_e613_concept_ratings.py` reads the role table, the locked sheets and the contributions `aggregate.json`. Ungradable panels are excluded. Not-assessable answers are reported but left out of the tests. Each feature gets one Pearson chi-square test without continuity correction on its assessable categories. Empty rows and columns are dropped, and a table smaller than 2 × 2 is reported as untestable and left out of its family. Cells with expected counts below 5 are flagged. Each family uses Benjamini-Hochberg at q < 0.05:

1. Primary: high-risk-direction vs low-risk-direction vs control panels, one test per feature (12 features).
2. Pairwise: high vs control, low vs control and high vs low per feature.
3. Misses: miss panels vs control and vs low-risk-direction per feature (descriptive).
4. Clusters: for each cluster with at least 5 gradable directional panels, its panels vs control panels per feature. BH runs across all cluster × feature tests.

Positive control: atypia 3, tubules < 10% and mitoses seen each count as retrieved when they are more frequent in high-risk-direction than in low-risk-direction panels with pairwise q < 0.05. Reader agreement is reported as Cohen's κ per item on the overlap. Atypia and tubules also get quadratic-weighted κ on pairs both readers could assess.

A concept becomes a candidate feature for a separate card only if it is enriched in a cluster at q < 0.05 and dropping that cluster moves the grouped OOF mean index of assay high-risk and low-risk slides in opposite directions. That later card applies the go rule (ΔAUROC ≥ +0.005 with the CI lower bound above zero and index MAE not worse). Cluster drops are not selectable model arms.

## Not prepared here

The card also asks for tile-weighted nucleus morphometry and E487-detector mitotic counts of the shown tiles. Neither is prepared. The E487 FCOS run covers training slides only, at L0 on 1,024-pixel fields. Mapping its detections onto the shown tiles, or running E218 MuTILs, needs its own Job. HoVer-Net PanNuke weights are CC BY-NC-SA and stay out of scope.

## Submission scope

Two CPU Jobs on Kubas (`kubas-cluster`), namespace `rationai-jobs-ns`, run in order. Each needs explicit approval. Neither sets ephemeral-storage requests or limits, scratch size limits or deadlines.

1. `mammaprint-e613-h1-concept-contributions-20261211`: 4 CPU and 16 GiB, requests equal to limits. It reads the pinned roster and mapping, the E563 output root (read-only) and about 39 GB of H1 residual90 train and validation bags (about 7 GB for the dictionary sample, then 31.8 GB for the full pass). It writes to `/mnt/projects/mammaprint/magnification-mask-screen/mammaprint-e613-h1-concept-contributions-20261211`. [Job manifest](e613-h1-concept-contributions.job.json) · [Worker](../../../scripts/ml/run_e613_h1_concept_contributions.py) · [Renderer](../../../scripts/ml/render_e613_h1_concept_contributions_job.py) · [Dataset card](../../../configs/data/derived/e613_h1_l1_cm5_residual90_tile_contributions.yaml)
2. `mammaprint-e613-h1-concept-review-packet-20261211`: 4 CPU and 8 GiB. It reads the contributions output (read-only), the pinned L1 CM5 selection manifest and frozen tile tables from MLflow run `6d2c5bc4…2518` (digest `aa2737f2…224d`), and the native WSIs (read-only). It writes to `/mnt/projects/mammaprint/magnification-mask-screen/mammaprint-e613-h1-concept-review-packet-20261211`. The committed manifest is a draft whose worker refuses to run. Re-render it with `--contributions-manifest-sha256` set to the verified Job 1 manifest digest before asking for approval. [Job manifest](e613-h1-concept-review-packet.job.json) · [Worker](../../../scripts/ml/run_e613_h1_concept_review_packet.py) · [Renderer](../../../scripts/ml/render_e613_h1_concept_review_packet_job.py)

Only the train and validation archives are listed or read. The aggregates printed to stdout and written to `aggregate.json` hold no slide identifiers. [Ratings analysis](../../../scripts/ml/analyze_e613_concept_ratings.py) · [Tests](../../../tests/test_e613_h1_concept_review.py)
