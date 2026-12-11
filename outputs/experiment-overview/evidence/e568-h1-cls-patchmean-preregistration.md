# E568 H-optimus-1 tile readout: CLS plus mean patch token against CLS alone

Status: prepared, not submitted. Nothing here has been run. Submitting any Job needs explicit approval of the exact manifests, target cluster (`kubas-cluster`) and namespace (`rationai-jobs-ns`). [E568 experiment](../index.html#E568)

[E563](../index.html#E563) reads each H-optimus-1 tile as its 1,536-value CLS token, the timm pooled output. Virchow2 and Midnight vectors here are CLS concatenated with the mean patch token, so every encoder comparison so far also changed the readout. E568 changes only the readout: the same encoder revision, the same residual90 tiles, the same pooling, ridge and folds.

## Stage 1: embedding (4 GPU Jobs)

**Tiles.** The frozen L1 CM5 selection (MLflow run `6d2c5bc4b2de4f2b9ef5987a163f2518`, digest `aa2737f2…5224d`, cap 3,000, seed 42, 224 px at stride 224), restricted to `residual_overlap > 0.90` as in [E562](../index.html#E562). Only the 1,732 development slides are embedded: 4,132,220 training tiles (1,428 slides) and 870,352 validation tiles (304 slides). The test split is never listed, extracted or read. The selection code is the E584 stage-1 code, reused unchanged: it checks the manifest file SHA-256 and digest, cuts the manifest to the shard before any tile table is extracted, and checks every tile table against its selection digest.

**Pixels.** The residual90 rows are written as a filtered frozen selection on scratch, and tiles are read by the production reader `preprocessing.resolution_embeddings.ResolutionTiles` (ratiopath `read_tile` at the stored level-1 coordinates), as in the original H-optimus-1 production.

**Encoder.** `bioptimus/H-optimus-1` at revision `73eae5560d9850d978f7289a1585a91a90dd7cf1`, loaded through the production `preprocessing.tile_encoders.HOptimus` (timm, `init_values=1e-5`, `dynamic_img_size=False`), H-optimus RGB mean and std, FP32 with TF32 off, batch 64. Licence: CC BY-NC-ND 4.0, unchanged from E563; the new vectors inherit it.

**Readout.** `concat(norm(tokens)[:, 0], norm(tokens)[:, 5:261].mean(1))`: values 0-1,535 are the CLS token and values 1,536-3,071 are the mean of the 256 patch tokens after the final norm. The four register tokens are excluded.

**Token layout check.** In timm 1.0.26 (`uv.lock`), `vit_giant_patch14_reg4_dinov2` builds the sequence as `[CLS, 4 registers, patches]` (`_pos_embed`), with `num_prefix_tokens = 5`, `global_pool='token'`, identity `fc_norm` and `head`, and the final norm applied in `forward_features`. A weight-free meta-device build at 224 px gives a 16 x 16 grid and a `(N, 261, 1536)` token tensor (`tests/test_e568_h1_cls_patchmean.py`). timm's default image size for this architecture is 518 (37 x 37); H-optimus-1 runs at 224, which the existing wrapper enforces. The hub config of the gated revision was not downloaded, so at run time the worker checks `pretrained_cfg['architecture']`, the 1 + 4 + 16 x 16 layout, the pooling and the identity head on the loaded model before embedding. On the first batch it also requires the CLS half to equal the model's own pooled output (`forward_head`) bit for bit, so the CLS half is the E562 readout by construction.

**Parity gate (tile level).** Each shard embeds its first two slides in a separate first pass. For every tile of those slides the CLS half is compared with the stored E562 H-optimus-1 residual90 vector at the same coordinate. The shard stops, before any tile of another slide is read, unless every tile's relative L2 error ‖new − stored‖ / ‖stored‖ is at most 1e-3. The stored vectors came from an A40 FP32 run of the same revision in batches that included non-residual90 tiles, so bitwise equality is not expected. Kernel and batch-shape differences in FP32 are of the order of 1e-6 relative. A wrong normalization, crop, token or revision gives errors of order 0.1 or more. 1e-3 separates the two. The gate covers 8 slides and about 23,000 tiles in total.

**Output.** One MLflow run per shard in experiment 3 (tag `workflow=e568-l1-cm5-residual90-h1-cls-patchmean`) with `embeddings/<slide>.parquet` (`x`, `y`, `embedding` as fixed-size list<float32>[3072], residual90 tiles in frozen-selection order) and `metadata/shard_manifest.json` (per-slide split, tile counts, coordinate and file SHA-256, parity results). Progress is journaled on the project volume under `/mnt/projects/mammaprint/magnification-mask-screen/<job-name>/`, so a replacement Job with the same name resumes in the same run. Local Parquet files are deleted after upload. Size: 5,002,572 tiles x 3,072 x 4 bytes = 61.5 GB (57.2 GiB) of float32 before Parquet overhead.

**Dataset card.** `configs/data/embedded/cancer_mask_5_qc_residual90_h_optimus_1_cls_patchmean/l1.yaml` with `<run_id>` placeholders for the four shard runs. Replace them only after each shard has finished and its manifest has been checked.

**Resources.** Four Jobs `mammaprint-e568-h1-clsmean-s00-20261211` … `-s03-20261211` (`e568-h1-cls-patchmean-embed.jobs.json`). Each requests one A40 (`nvidia.com/gpu.product: NVIDIA-A40`), 16 CPU and 64 GiB memory (requests equal limits), a 12 GiB memory-backed `/dev/shm` for the spawn DataLoader workers, and an unbounded node-local scratch volume. There is no ephemeral-storage request, no scratch size limit and no deadline, and `backoffLimit` is 0. Mounts: `data-ro` at `/mnt/data` (read-only), the resampled slides on `projects-rw` (read-only subPath), the roster (read-only) and the output root. Environment: a clone of `RationAI/mammaprint` at `857b0cd8` (on GitHub; its `pyproject.toml` and `uv.lock` equal this branch's), `uv sync --frozen`, then a checksummed payload (worker, E584 selection code and the repository modules they import) written over the checkout. Image `cerit.io/rationai/base@sha256:5f4e26b1…44ef`.

**Runtime.** Midnight-12k (also a ViT-g/14, 257 tokens against H-optimus-1's 261) has run at about 25 tiles/s on one A40 at FP32 in [E549](../index.html#E549): 532 slides in 16.9 h. At that rate each shard of about 1.25 million tiles needs about 14 h of embedding plus under 1 h of setup and model download, and the four shards need about 56 A40 GPU-hours in total (range about 45-60 h, depending on A40 contention and read speed). With four A40s free the stage takes about 15 h wall time. A single A40 would take about 2.5 days.

**Hugging Face access.** H-optimus-1 is gated. Each Job reads `HF_TOKEN` from a dedicated Secret `<job-name>-hf`. The shared `huggingface-secret` was denied for H-optimus in November, so create each Secret at submission with `scripts/preprocessing/hf_job_auth.py` (`submit_with_local_token`, `--encoder h_optimus_1`), as for the H-optimus-1 L2 shards. The secret is never written to the manifest.

## Stage 2: ridge comparison (1 CPU Job)

`mammaprint-e568-h1-clsmean-ridge-20261211` (`e568-h1-cls-patchmean-ridge.job.json`), 4 CPU and 8 GiB memory. It reads the saved E563 output directory read-only and the four shard runs from MLflow, and writes `/mnt/projects/mammaprint/magnification-mask-screen/mammaprint-e568-h1-clsmean-ridge-20261211/`. The committed manifest is a draft: while the card holds `<run_id>` placeholders the worker refuses the shard URIs before reading anything. Re-render with `--require-published` once the card holds verified run IDs; the render then fails if any placeholder remains. Expected runtime under 1 h, mostly downloading about 62 GB.

Order of work, each step a gate for the next:

1. **E563 replay.** The E563 manifest, artifacts and committed witnesses are checked as in E586, and E563 grouped OOF and validation scores are refitted from the saved pooled CLS means. AUROC, index MAE and every saved prediction must match to 1e-10.
2. **Custody of the new vectors.** Every shard manifest must carry the pinned workflow, revision, readout, width, selection and roster, and a passed tile-level parity record. The shards must cover the 1,732 development slides exactly once. Every file must match its manifest digest. Per-slide tile counts must equal the E563 pooled counts, and the per-split coordinate digests must equal the E562 residual90 witness (`h1-parse-residual90-aggregate-20261210.json`: 4,132,220 and 870,352 tiles).
3. **CLS parity witness.** The CLS half of each new slide mean must lie within a relative L2 error of 1e-3 of the saved E563 slide mean. The CLS-only ridge refitted from the new run must reproduce every saved E563 grouped OOF and validation prediction within 5e-3 on the index scale, where the strong-case margin is 0.30 and the go-rule unit is 0.005 AUROC. The AUROC and MAE differences are reported. Nothing new is scored before this passes.

Arms (recipe fixed: slide mean, fit-only centered-feature-energy normalization, unpenalized intercept, original five family-excluded folds, validation head fitted on training minus overlapping families):

- **Primary, grouped OOF (1,428 slides).** CLS + patch mean (3,072) at α = 1 against E563 (the replayed scores).
- **Secondary, grouped OOF.** Both readouts choose α from {1, 10, 100} by inner family-grouped AUROC (original folds inside each outer fit partition; ties go to the larger α). The chosen α per outer fold is reported. This arm supports the primary arm and cannot pass the go rule by itself.
- **Diagnostic, grouped OOF.** Patch mean alone (1,536) at α = 1 against E563.
- **Descriptive, reused validation (304 slides).** CLS + patch mean and patch mean alone against E563. It cannot rescue or veto the primary result.
- **Control.** CLS-only from the new run against E563, reported in both cohorts.

Metrics and contrasts follow E563 and E586: AUROC of the assay sign, index MAE, wrong signs, strong high-risk misses (index ≤ −0.30 scored ≥ 0) and strong low-risk flags. Each contrast reports paired dAUROC and d index MAE with 95% intervals from the E563 sign-stratified family bootstrap (2,000 draws, seed 20261205, draw digests checked against the E563 witnesses), together with corrected and introduced strong high-risk misses, sign disagreements and score agreement.

**Go rule (primary contrast only).** dAUROC ≥ +0.005 with the lower 95% bound above 0, and the upper 95% bound of d index MAE ≤ 0. A net rise in strong high-risk misses is flagged and reported, not vetoed.

## Departures from the card

- Only the development slides are embedded. The card asked for the frozen selection "as in E549", which also embedded the test split for card parity. The test split is never opened here, which saves about 15% of the GPU time.
- The residual90 filter is applied before embedding instead of afterwards. The kept coordinates and counts are still checked against the E562 card.
- The card estimated one A40 Job of about 69 h. The work is split into four A40 shards of about 14 h each, about 56 GPU-hours in total, using the E584 shard and journal pattern.
- The new vectors live in four shard runs, not in train, validation and test split artifacts. Training configs that expect `uris.train` and `uris.val` would need a publication step first. The ridge Job reads the shard runs directly.
- The card asked that the CLS half reproduce the stored vectors "within float tolerance". This plan sets that tolerance: relative L2 ≤ 1e-3 per tile and per slide mean, and ≤ 5e-3 on ridge scores.

## Scope

No labels are read in stage 1. The test split is never opened in either stage. The aggregates hold no slide identifiers; the pooled vectors and predictions stay on the protected volume.
