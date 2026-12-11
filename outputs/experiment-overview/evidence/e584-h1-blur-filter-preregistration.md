# E584 Laplacian-variance focus filter on H-optimus-1 L1 CM5 residual90

Status: awaiting approval. Nothing here has been run or submitted. Each Job needs explicit approval of its exact manifest, target cluster and namespace. Stage 2 depends on stage 1 having published and been verified.

[E584](../index.html#E584) asks whether dropping low-sharpness tiles from the residual90 bags improves the [E563](../index.html#E563) H-optimus-1 mean-pool ridge. E563 is the reference: grouped OOF AUROC 0.8579017264276227 and index MAE 0.16005236776139636 over 1,428 slides; reused validation AUROC 0.8506276332363288 and MAE 0.18579306730622977 over 304 slides.

Earlier blur work points to a small or null effect. The tiling already drops tiles with PIQE blur clean area at or below 0.5. Tightening blur, folding and residual to 0.90 each (uniform90) lost validation AUROC on Virchow2 ([E85](../index.html#E85), [E86](../index.html#E86)). Retained PIQE summaries gave no gain as ridge covariates ([E477](../index.html#E477), [E480](../index.html#E480), [E543](../index.html#E543)). [E365](../index.html#E365) found that Laplacian variance ordered 0 of 8 accepted–declined quality pairs on six Lyon cores, and both declined fields had higher variance than every accepted one. The floor is therefore fixed from our own training-tile distribution without labels, not copied from the literature, and the filter is compared with count-matched random removals.

## Stage 1: per-tile Laplacian-variance dataset

**Card.** [`configs/data/features/laplacian_variance_l1_cm5_residual90.yaml`](../../../configs/data/features/laplacian_variance_l1_cm5_residual90.yaml). It holds `<run_id>` placeholders for the eight shard runs until they finish and are verified.

**Tiles.** The frozen L1 CM5 selection (MLflow run `6d2c5bc4…`, `selection/manifest.json` SHA-256 `5c38b300…`, manifest digest `aa2737f2…`, cap 3,000, seed 42), restricted to `residual_overlap > 0.90` (the [E562](../index.html#E562) rule). This yields exactly the tiles of the E563 bags: 4,132,220 training and 870,352 validation tiles.

**Test split.** Never opened. The worker reads only the pinned roster (1,428 train, 304 val, SHA-256 `04c81a81…`), cuts the manifest to its shard before any per-slide work, and extracts only that shard's tile tables from `selection/frozen.tar.gz`. Test slides are neither opened nor scored. Stage 1 never reads the mapping or any label.

**Pixels.** Each tile is read with OpenSlide (`openslide-python` 1.4.3, `openslide-bin` 4.0.1.2) at the slide's recorded level and stored level-1 coordinate. Tiles are 224 × 224 and composited on opaque white, the `ratiopath` `read_tile` convention used for the embeddings. Source paths must lie under `/mnt/data/MOU/breast/mammaprint` or `/mnt/projects/quality_control/resampled_mammaprint`. If the selection recorded a source file size and mtime, they are checked.

**Features.** `laplacian_variance` is the population variance of `cv2.Laplacian(gray, cv2.CV_64F, ksize=1)` (4-neighbour kernel, reflect-101 border) on the 8-bit OpenCV grayscale. `gray_mean` is the mean of the same grayscale tile, kept as a brightness and stain diagnostic. Both are computed in NumPy. A unit test requires exact equality with OpenCV 4.13 for the grayscale and the Laplacian. The test caught that OpenCV 4 uses 15-bit BT.601 weights (9798, 19235, 3735), not the 14-bit set.

**Checks that stop a shard.** The manifest file hash or digest differs from the pin. A shard slide is missing from the selection, or its split, geometry or source root is unexpected. A tile table differs from its selection digest. A development slide has no residual90 tile. A tile read fails or returns the wrong shape. A feature is nonfinite. The published inventory differs from the journal.

**Publication.** Shard *k* takes `sorted(roster)[k::8]` (about 216 slides and 625,000 tiles). Each shard creates its own MLflow run in experiment 3 (tag `workflow=e584-l1-cm5-residual90-laplacian-variance`). The run holds `scores/<slide_id>.parquet` (`x`, `y`, `laplacian_variance`, `gray_mean`, sorted by x then y) and `metadata/shard_manifest.json`, which records per slide the split, source format, tile count, coordinate SHA-256 and file SHA-256. Progress is journaled under `/mnt/projects/mammaprint/magnification-mask-screen/20261211-e584-h1-laplacian-scores/shard-NN/`, so an interrupted shard resumes in the same run. The printed aggregate holds per-split counts, Laplacian quantiles, source-format counts and timings. It contains no slide identifiers.

## Stage 2: filter, re-pool and refit

The order is fixed. The calibration and every arm's tile selection are frozen before any label is read.

**1. Label-blind calibration.** Read all 1,732 score tables. Check each against its shard manifest (file SHA-256 and tile count). Require that the shards are disjoint and cover the roster exactly. Check that the per-split coordinate digest equals the residual90 witness (`1519444c…` with 4,132,220 tiles for train, `23538b4d…` with 870,352 for val). Then:

- **Absolute floor.** *F* is the 5th percentile (NumPy linear) of the pooled training residual90 tile variances, clipped to [300, 500]. That interval is the literature range at about 20x (P29 uses 300; P16, P17 and P32 use 500). The floor is applied unchanged to validation.
- **Per-slide relative cut.** Each slide drops its lowest ⌊0.10 n⌋ tiles by variance, with ties broken by x and then y.
- **Primary filter.** Remove the union of the relative cut and every tile with variance strictly below *F*. A slide that would lose every tile keeps its full E563 bag, and the number of such slides is reported. The smallest training bag has 437 tiles, so the relative cut alone never empties a bag.
- **Count-matched controls.** For each slide, five uniform random removals of the same number of tiles, seeded by SHA-256 of `E584:20261211:<slide>:<k>`.
- **Stop rule.** If the floor alone would remove more than 20% of training tiles beyond the relative cut, the run stops here. It reports the calibration and reads no label. A floor that removes that much would test a different question and needs a new preregistration.

The calibration, its per-split and per-format coverage, and the SHA-256 of all selection masks are printed before pooling starts.

**2. Pooling.** The E563 H-optimus-1 residual90 train and validation archives are read once. Their inventories must equal the E563 receipts. Each bag's coordinates must equal its scored coordinates. Arms are the slide mean of the kept tile vectors: `full` (E563), `filtered`, and `random_1` to `random_5`. The stored vectors are not re-embedded and no tile is added back.

**3. Labels, replay gate, scoring.** Only now is the mapping read. The `full` arm is fitted with the E563 recipe: normalized ridge α=1, the original five family-excluded folds for grouped OOF, and a family-purged training fit for validation. It must reproduce the recorded E563 AUROC and index MAE to 1e-10 on both cohorts. Otherwise the Job fails before any other arm is scored. Then the other six arms are fitted with the same recipe.

**Metrics.** AUROC for assay sign (high risk is index < 0), index MAE, wrong signs, strong high-risk misses (index ≤ −0.30 predicted ≥ 0), and strong low-risk flags. Paired 95% intervals use 2,000 normalized-family resamples stratified by sign pattern, seed 20261205, with the same draws for every arm in a cohort. The contrasts are:

- `filtered − full`, primary, with strong high-risk misses corrected and introduced;
- `filtered − mean(random_1..5)`, where each draw averages the five control AUROCs and MAEs;
- `full − mean(random_1..5)`, descriptive, for the count effect alone.

**Go rule (grouped OOF only).** Adopt the filter only if all of the following hold:

1. `filtered − full` ΔAUROC ≥ +0.005;
2. its 95% interval lies above 0;
3. ΔMAE ≤ 0;
4. strong high-risk misses do not increase;
5. the 95% interval of `filtered − mean(random)` ΔAUROC lies above 0.

Otherwise residual90 stays unchanged. Validation deltas and the per-format coverage (tiles and slides affected, below-floor counts, fallbacks and variance quantiles for MRXS and TIFF) are descriptive only.

**Outputs.** A new owner-only directory, `/mnt/projects/mammaprint/magnification-mask-screen/mammaprint-e584-h1-blur-filter-20261211/`, holds `aggregate.json` (no slide identifiers), `selection.private.npz` (per-slide kept counts per arm), `predictions.private.npz` and a digest `manifest.json`. No filtered bag is published. The arms are pooled in memory from the E563 bags and the stage-1 scores, so the filtered selection can be reconstructed from these two inputs and the fixed rule.

**Not in this preregistration.** The secondary FocusLiteNN |z| > 2 arm from the card is not prepared. Its weights are under the Prosperity Public License 3.0.0 (non-commercial), and its 0.25 µm/px training scale would first need revalidation at L1. It needs its own Job and approval. There is no sweep over floors or fractions.

## Intended CPU Jobs

All Jobs target `kubas-cluster`, namespace `rationai-jobs-ns`, image `cerit.io/rationai/base@sha256:5f4e26b1…`, node arch amd64. None uses a GPU, and `backoffLimit` is 0. No Job sets ephemeral-storage requests or limits, a scratch `sizeLimit` or a deadline. Scratch is a plain `emptyDir`, the root filesystem is read-only, and requests equal limits.

| Job | Pods | CPU / memory each | Reads | Writes |
| --- | --- | --- | --- | --- |
| `mammaprint-e584-laplacian-s00-20261211` … `-s07-` | 8 | 8 / 12 GiB | roster (read-only), selection manifest and `frozen.tar.gz` from MLflow, WSI pixels from `data-ro` at `/mnt/data` and the resampled TIFFs (read-only subPath of `projects-rw`) | 8 MLflow runs in experiment 3, state under `…/20261211-e584-h1-laplacian-scores/shard-NN/` |
| `mammaprint-e584-h1-blur-filter-20261211` | 1 | 4 / 8 GiB | roster and mapping (read-only), H1 residual90 train and validation bags (about 31.8 GB, the E563 inventory), stage-1 score tables | one new directory under `…/magnification-mask-screen/` |

**Estimates.** Local measurements used the worker's own `score_slide` on an Apple M5 Pro, reading a synthetic 256-px-tiled JPEG pyramidal TIFF through OpenSlide 4.0.1.2 at level 1:

- one process: 1.77 ms per tile (1.30 ms read and composite, 0.46 ms grayscale and Laplacian);
- eight spawn processes: 2,870 tiles/s, startup included.

At that rate one shard takes about 4 minutes and all 5.0 million tiles about 29 core-minutes. On Kubas the real MRXS and TIFF slides are read cold from network storage, so a 3 to 10 times slowdown is assumed. That gives about 11 to 36 minutes of scoring per shard, plus a few minutes for dependencies and the selection download. The eight shards run in parallel, so stage 1 should finish in about 15 to 45 minutes of wall time (64 CPUs and 96 GiB in total). Slide reads are estimated at 75 to 200 GB of compressed JPEG data (about 15 to 40 kB per tile across touched source tiles). Outputs are about 100 to 150 MB of Parquet in MLflow, plus a copy in the state directories. Stage 2 reads the same 32 GB as [E566](../index.html#E566), which finished in 3 minutes 40 seconds, plus about 150 MB of scores. Seven arms instead of three add under a minute of fitting and bootstraps, so stage 2 should take about 5 to 10 minutes and write a few MB.

**After stage 1.** Verify the eight runs and their inventories, write their run IDs into the card, commit it and the experiment record, re-render stage 2 with `--require-published`, and register the final manifest SHA-256. The committed stage-2 manifest is a draft that the worker refuses while the card holds placeholders.

## Unverified inputs

- Slide paths come from the frozen selection manifest. Per [`docs/optimus-embeddings.md`](../../../docs/optimus-embeddings.md), they lie under `/mnt/data/MOU/breast/mammaprint` and `/mnt/projects/quality_control/resampled_mammaprint`. The worker refuses any other root, for example `/mnt/data/Public`, which is not mounted.
- `openslide-bin` 4.0.1.2 on this image was used by the CM5 follow-up audit Job renderer, but this exact combination has not run in the pod.
- The size and SHA-256 of `selection/frozen.tar.gz` are not pinned. The pinned manifest and the per-slide selection digests cover its contents.
- The process pool uses `spawn` semaphores in `/dev/shm`. This assumes the runtime's default tmpfs is writable with a read-only root filesystem.
- Kubas read throughput and MLflow upload rate are not measured.
- The stage-2 payload is 117,740 of the 122,880 bytes allowed in one environment variable.

[Stage-1 manifests](e584-h1-laplacian-scores.jobs.json) · [Stage-2 draft manifest](e584-h1-blur-filter.job.json) · [Stage-1 worker](../../../scripts/ml/run_e584_h1_laplacian_scores.py) · [Stage-1 renderer](../../../scripts/ml/render_e584_h1_laplacian_score_jobs.py) · [Stage-2 worker](../../../scripts/ml/run_e584_h1_blur_filter.py) · [Stage-2 renderer](../../../scripts/ml/render_e584_h1_blur_filter_job.py) · [Tests](../../../tests/test_e584_h1_blur_filter.py)
