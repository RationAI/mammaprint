# E552: PARSE predicted gene expression on L1 CM5 tiles

Status: prepared, not submitted. Submitting either Job needs explicit approval for that exact manifest. Cluster target: context `kubas-cluster`, namespace `rationai-jobs-ns`. Both manifests were rendered in draft mode from the working tree; re-render them with `--source-commit <commit>` after the code is committed and approve the re-rendered files.

## Purpose

Predict expression of a small gene subset for every tile of the frozen L1 CM5 selection used for the H-optimus-1 production ([OPTIMUS-L1-EMBEDDING-PRODUCTION](../index.html#OPTIMUS-L1-EMBEDDING-PRODUCTION)), then pool the predictions per slide. A later experiment scores the pooled values against the MammaPrint index. This record covers feature production only. It defines no fit and no score.

## Inputs

- Selection: MLflow run `6d2c5bc4b2de4f2b9ef5987a163f2518`, digest `aa2737f2baa1a0377d6fd77a8c368a94ade287b5bbe14ddf3e40663500c5224d`, `cancer_mask_5`, cap 3,000 per slide, seed 42, one shard. The worker reuses `reembed_l1_dataset._source` (digest and per-slide tile-table validation) and `resolution_embeddings.ResolutionTiles` (the tile reader of the H-optimus-1 production), so coordinates and read path are identical.
- Expected: 5,929,095 tiles across 2,040 slides (1,428 train, 304 validation, 308 test bags).
- Tiles: 224 x 224 at the L1 grid (0.485 µm/px), read from the original slides on the read-only data and project mounts.

## Model pins

| Item | Value |
| --- | --- |
| Model | `xusinuo/PARSE`, MIT, ungated, built on KEEP (`Astaxanthin/KEEP`, MIT) |
| Hugging Face revision | `9597738d37bda77c615034ce8873b4332be4aa3c` (last modified 30 November 2026) |
| `model.safetensors` | SHA-256 `8413ba5f4441efcb8d065c40dc0ec52260f1aebd7b70a10f9426c23b842f5d45`, 1,243,358,668 bytes, 358 float32 tensors |
| `gene_embeddings.pt` | SHA-256 `f578c83417bb6a0a90b65a5a368c8419aa27a48c507c41f9324aa5e8e66d695c`, 46,410,372 bytes, 15,032 genes |
| GitHub `MAGIC-AI4Med/PARSE` | `769aa79fdfb1fda854e9421f52d36ddee93462cd` (reviewed; `model.py` identical to the Hugging Face copy) |
| Image | `cerit.io/rationai/base@sha256:5f4e26b1664ad124b32cdadae2cfb6bd46e966dabeed28ef80884108c3e144ef` |

The worker downloads only the two artifacts above (plus 16 example PNGs for a sanity check), each pinned by revision and checked against its SHA-256 and byte size before use. It does not read `parse.pt` (a pickle checkpoint) or `protein_head.pt`.

### Architecture and conventions (from the repository, not measured here)

KEEP-derived ViT-L/16 (timm `vit_large_patch16_224`, `init_values=1e-5`, 224 px, 1,024-d) -> two-layer visual head to 768-d -> L2 normalisation -> residual adapter (768-3072-768, LayerNorm) -> 768-d embedding. For each gene the 768-d tile embedding is concatenated with that gene's cached, L2-normalised 768-d vector and passed through a 1536-768-256-1 MLP. Gene vectors are looked up in `gene_embeddings.pt`; the release exposes no text encoder. The model card states predictions are on the processed target scale (QC-normalised log1p counts from Visium-type spatial transcriptomics), not raw counts.

Preprocessing: resize to 224 (bicubic), centre crop 224, ImageNet mean and std. For 224 px tiles resize and crop are identities, so tiles are normalised on the GPU without resampling. The reference runs encoder and heads under fp16 autocast on CUDA; the worker does the same (`fp16-autocast`).

### Resolution

PARSE does not state a training magnification or µm/px in the model card, GitHub README, notebooks, demo configs or KEEP's card. Its example inputs are 224 x 224 PNG patches and its documented route for whole-slide images is Trident tiling. L1 (224 px at 0.485 µm/px, about 20x) matches the common 20x convention and needs no resizing. That match is an assumption, not a documented fact; the pilot cannot verify it either. If a later check suggests another scale, run a separate level rather than resizing L1 tiles.

### Remote-code review (revision `9597738d…`)

`config.json` `auto_map` points to `modeling_parse.py` and `configuration_parse.py`, which import `model.py` with relative imports. Reviewed blobs (git SHA-1): `modeling_parse.py` `36921447552c770d269037e3db7c4186b3971a00`, `configuration_parse.py` `aa4118ecca74316cd77659e83bb454405793ae77`, `model.py` `61b28c095627bfc64a44051c23a742a5e6254ba3`, `config.json` `8004a632bf337785ae3ebc4d7eeb44332c9c9943`; also read `example.py`.

- No network calls, subprocess or shell use, `eval`/`exec`, dynamic imports or environment access in the model files. `example.py` and the GitHub `download_assets.py` call `hf_hub_download`; the model files do not.
- `AutoModel.from_pretrained` builds the timm ViT with `pretrained=False`: KEEP or any text encoder is not fetched at load time. Weights come only from `model.safetensors`.
- `PARSE.load_checkpoint` calls `torch.load(..., weights_only=False)` (pickle) on `parse.pt`. It runs only when a checkpoint path is passed, which the `AutoModel` route does not do. `load_gene_embeddings` uses `weights_only=True`. The GitHub TCGA notebook loads `gene_embeddings.pt` with `weights_only=False`.
- `model.py` imports `h5py` at module level; `h5py` and `transformers` are absent from `uv.lock` (and `huggingface-hub` 1.8.0 in the lock conflicts with `transformers` 4.57.6, which requires `huggingface-hub<1.0`).

Decision: the worker does not run the remote code. `preprocessing/parse_expression.py` copies the 4-module architecture (about 60 lines), loads `model.safetensors` strictly into it (`parse.` prefix stripped, missing and unexpected keys are errors) and loads gene vectors with `weights_only=True`. A unit test checks the architecture's 358 tensor names and shapes against the safetensors header read from the pinned revision. This needs no new dependency. Numerical agreement with the official code is not verified (see Risks).

## Gene subset

`configs/data/features/parse_gene_subset.tsv` (66 genes, versioned, sources and mapping in its header):

- 70-gene profile: Bioconductor genefu (`bhklab/genefu` `9c9b66d1…`, `inst/extdata/veer2002_sig_gene70.csv`), the 70 Agilent probes of van 't Veer et al., Nature 2002. 56 probes carry an Entrez ID (52 genes). Five more were resolved from their GenBank/RefSeq accession on 8 December 2026 (ESM1, FLT1, PALM2AKAP2, EBF4 via KIAA1442, SERF1A). Nine probes (Rosetta contigs and one EST) cannot be mapped. Old symbols were converted to current symbols through Entrez Gene IDs (for example WISP1 to CCN4, KNTC2 to NDC80, C16orf61 to CMC2). 57 genes result; 56 are in PARSE's 15,032-gene vocabulary. MTDH is the only mapped gene that is absent. So 60 of the 70 probes (56 genes) are covered.
- Proliferation: the eleven PAM50 proliferation genes (Nielsen et al., Clin Cancer Res 2010; Parker et al., J Clin Oncol 2009). NDC80 is already in the profile; ten genes are added. The metagene is the mean over the eleven slide-level `mean_<SYMBOL>` values and is computed by the scorer.
- Caveat: this is the 2002 research profile, not the commercial MammaPrint list of Glas et al. (2006), which was not available in machine-readable form. The two overlap but are not identical. SERF1A (paralogous copies) and EBF4 (accession-based) are the least certain mappings. The proliferation list was entered from the published signature and not machine-checked.

## Outputs

One new MLflow run in experiment 3 (`workflow=l1-parse-expression`), layout:

- `expression/<slide_id>.parquet`: `slide_id`, `x`, `y` (the frozen tile coordinates) and one float16 column per gene symbol.
- `pooled/slide_expression.parquet`: one row per nonempty slide with exactly `slide_id`, `n_tiles`, `mean_<SYMBOL>` and `q90_<SYMBOL>` for each of the 66 genes (132 statistic columns, float64). `mean` is the arithmetic mean and `q90` the 90th percentile with linear interpolation (numpy default) of the float32 predictions over all of the slide's selected tiles. This schema is the contract with the scorer.
- `pooled/slide_splits.parquet`: `slide_id`, `split`, `n_tiles`. The split lives here so the contracted table stays exactly as specified.
- `complete/<slide_id>.json` receipts (selection digest, tile count, Parquet SHA-256, gene order, pooled values), `metadata/{run.json,inventory.json,parse_gene_subset.tsv}`, `selection/manifest.json`, `attempts/*.json` (timings, failures, the sanity check).

Size: per tile 2 x 8 B coordinates + 66 x 2 B = 148 B before the constant `slide_id`; 5,929,095 x 148 B = 877 MB (0.82 GiB) before Parquet overhead and compression. The pooled table is 2,040 x 134 columns x about 8 B = about 2.2 MB; receipts add about 10 MB. Scratch holds only the Hugging Face cache (1.3 GB), the selection archive and one transient slide at a time.

The dataset card is `configs/data/features/parse_expression_l1_cm5.yaml` with `<run_id>` placeholders; replace them only after the run and its artifacts are verified.

## Jobs

| | Pilot | Production |
| --- | --- | --- |
| Name | `mammaprint-e552-parse-expression-l1-cm5-pilot-a40` | `mammaprint-e552-parse-expression-l1-cm5-a40` |
| Manifest | [`e552-parse-expression-l1-cm5-pilot-a40.job.json`](e552-parse-expression-l1-cm5-pilot-a40.job.json) | [`e552-parse-expression-l1-cm5-a40.job.json`](e552-parse-expression-l1-cm5-a40.job.json) |
| Scope | 16 evenly spaced train and validation slides (about 46,500 tiles), run tagged `smoke=true`, never the test split | all 2,040 slides, 5,929,095 tiles, one shard as in the H-optimus-1 production |
| Hardware | one A40, 24 CPU, 64 GiB, 12 GiB memory-backed `/dev/shm`, unbounded scratch | same |
| Limits | no ephemeral-storage setting, no scratch size limit, no deadline, `backoffLimit` 0 | same |
| Batch, workers | 256 tiles, 8 loader workers | same |

Run the pilot first. Approve the production Job only after the pilot's tiles per second, sanity check and parquet contents have been reviewed. Resume a stopped production Job with `--run-id <run>` and a new approval.

### Runtime estimate

No H-optimus-1 L1 wall-clock is recorded in the repository. The only recorded rate for a comparable embedding is 43.78 tiles/s for Virchow2 (ViT-H/14, FP32) on the L2 stain-and-rotation production (MP-L2-STAIN-ROTATION-EMBED); the E549 plan uses about 24 tiles/s for the ViT-g/14 H-optimus-1 at FP32. PARSE's ViT-L/16 at 224 px has about 0.3 B parameters and 197 tokens against about 1.1 B and 257 for H-optimus-1, so roughly 4.8 times fewer FLOPs, and runs in FP16 on tensor cores rather than FP32. If the GPU alone limited it, throughput would be near 400 tiles/s (about 4 h). Reading tiles from the slides will then limit it and has not been measured for L1. Planning range: 100 to 400 tiles/s, which is 4 to 16 h; the pessimistic floor of 24 tiles/s would be 69 h. The pilot measures the real rate.

### Authentication and risks

- Hugging Face: none. Both PARSE artifacts are public, so the manifest has no `HF_TOKEN`. Downloads go through the cluster HTTPS proxy as for other Jobs. MLflow uses the in-cluster service. The `gitlab-deploy-token` Secret is the one the other Jobs use for `uv sync`.
- Draft provenance: the manifests overlay the worker and gene subset from the working tree on the pushed base commit `e86923d6223a5b88ad9efcc9bd3da9db31fbbfd2`, with every file's SHA-256 checked in the pod. Helper modules come from the local commit named in the manifest annotation.
- Numerics versus the official code are unverified: timm 1.0.26 stands in for the 0.9.16 pinned in PARSE's `requirements.txt`, and fp16 autocast is used as in the reference. The worker's sanity check compares its GPU normalisation with the official PIL path on 16 released PNGs and logs the maximum prediction difference; it does not compare with PARSE's own library code.
- Predictions are on an unspecified-resolution, Visium-trained target scale and may have little slide-level signal at 20x tiles from this cohort; that is for the scoring experiment to decide.

## Checks after completion

1. The inventory reports 5,929,095 tiles across 2,040 nonempty slides, zero failures and no missing or unexpected slides; per-split tile counts equal those of the H-optimus-1 CM5 run `82ac4250c48a47dd936bafc836f30bb4` (1,428 train, 304 validation, 308 test bags).
2. For every slide the stored `x`, `y` equal the frozen selection tables, in order, and `n_tiles` equals the H-optimus-1 tile count. Compare a sample of at least the 16 development slots used for the H-optimus audit and all slide counts.
3. No NaN or infinite value in any per-tile column or in `slide_expression.parquet`; float16 columns have no infinities. Report each gene's global min, median and max.
4. Gene coverage: all 66 columns exist in every per-tile file and in the pooled table, in the order of `parse_gene_subset.tsv`. The pooled table has exactly `slide_id`, `n_tiles`, 66 `mean_` and 66 `q90_` columns.
5. Recompute the pooled values of at least five slides from their per-tile files; they must agree with the table to float16 rounding (about 1e-3 relative).
6. `metadata/run.json` shows the pinned revision, both SHA-256 values, the gene list, `fp16-autocast` and the Job's runtime ID. Review the `sanity` entry in the attempt report.
7. Spot-check about 20 tiles against PARSE's official `AutoModel` route on CPU in a separate, approved environment before relying on the values.

## Scope

The test partition (308 bags) is produced only so the published card has the same shape as the H-optimus-1 cards. Nothing here may score, fit on or select with it. E507 reserves it. The scorer must read `pooled/slide_splits.parquet` and ignore `split == test`.
