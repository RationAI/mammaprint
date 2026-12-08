# E549 and E550: Midnight-12k and Midnight-12k-SPECTRA L1 CM5 embeddings

Status: prepared, not submitted. Submitting either Job needs explicit approval for that exact manifest. Cluster target: context `kubas-cluster`, namespace `rationai-jobs-ns`.

## Purpose

Re-embed the exact frozen L1 CM5 selection used for the H-optimus-1 production ([OPTIMUS-L1-EMBEDDING-PRODUCTION](../index.html#OPTIMUS-L1-EMBEDDING-PRODUCTION)) with two further encoders so a later comparison can vary only the encoder. This preregistration covers embedding production only. It defines no model fit and no score.

## Inputs

- Selection: MLflow run `6d2c5bc4b2de4f2b9ef5987a163f2518`, digest `aa2737f2baa1a0377d6fd77a8c368a94ade287b5bbe14ddf3e40663500c5224d`, `cancer_mask_5` (cancer > 0.5), cap 3,000 tiles per slide, seed 42, one shard. The worker refuses a different digest or any changed tile table.
- Expected: 5,929,095 tiles across 2,040 slides, identical to H-optimus-1 CM5 (run `82ac4250c48a47dd936bafc836f30bb4`). Frozen split roster: 1,428 train, 304 validation, 308 test bags.
- Tiles: 224 x 224 at the L1 stride-224 grid, read from the original slides on the read-only data and project mounts.

## Encoders and pins

| | E549 | E550 |
| --- | --- | --- |
| Model | `kaiko-ai/midnight` (Midnight-12k, MIT, ungated) | `medarc/Midnight-12k-SPECTRA` (MIT, ungated) |
| HF revision | `adc6b15679c981cce6f9b018bbad09d16eeeda9f` | `49d0fe82391949964e7248abc0596a50b57a9247` |
| Encoder name | `midnight_12k` | `midnight_12k_spectra` |

Both revisions were read from `https://huggingface.co/api/models/<model>` on 8 December 2026. Both repositories hold a single `model.safetensors` and a `Dinov2Model` `config.json` (hidden size 1536, 40 layers, SwiGLU, patch 14). Midnight-12k-SPECTRA is the Midnight-12k weights with a rank-32 LoRA merged in (`provenance.json`: `base_revision` `adc6b156...`, `W <- W + 2 * (B @ A)`, float32), so its base is exactly the E549 revision.

Loading: `transformers.AutoModel.from_pretrained(model_id, revision=<sha>)`. The repository lockfile does not include `transformers`, so each Job runs the worker as `uv run --frozen --with transformers==4.57.6 ...` (the version the SPECTRA card tests). Image: `cerit.io/rationai/base@sha256:5f4e26b1664ad124b32cdadae2cfb6bd46e966dabeed28ef80884108c3e144ef`. Weights are fetched from Hugging Face at run time.

Input: 224 x 224 RGB, mean and std (0.5, 0.5, 0.5), FP32 (TF32 off, as for the H-optimus runs), no resizing or crop at 224. Batch size 64, 8 workers.

## Output

Per encoder, a new MLflow run in experiment 3 with the existing layout (`selection/`, `embeddings/`, `complete/`, `metadata/l1_inventory.json`). Each vector is 3,072 floats: CLS token (features 0-1535) followed by the mean of the 256 patch tokens (features 1536-3071) from the model's final layer-normed output. This is the model card's classification embedding. Storing both halves keeps three downstream views (CLS, mean, concatenation) available without a second multi-day GPU pass, at twice the H-optimus-1 storage: 5,929,095 x 3,072 x 4 bytes = 72.9 GB (67.9 GiB) of float32 per encoder before Parquet overhead, against 33.9 GiB for the 1,536-wide H-optimus-1 output.

The dataset cards `configs/data/embedded/cancer_mask_5_midnight_12k/l1.yaml` and `configs/data/embedded/cancer_mask_5_midnight_12k_spectra/l1.yaml` carry `<run_id>` placeholders until the output and split runs are verified.

## Resources and runtime

One Job per encoder, one shard, one A40, 24 CPU, 96 GiB memory (request equals limit), 12 GiB memory-backed `/dev/shm`, an unbounded node-local scratch volume, and no ephemeral-storage request or limit and no execution deadline. The 96 GiB figure follows the H-optimus-1 L2 resume Jobs that were OOMKilled at 64 GiB. Estimate: about 24 tiles/s per A40 for a ViT-g/14 at FP32 (the uncapped H-optimus-1 L2 shards advanced 84 slides in 2.5 h, then 153 slides in 4.7 h, over four A40s), so about 69 h per Job, running concurrently. No H-optimus-1 L1 wall-clock is recorded in the repository; treat 37 to 69 h as the range. The worker resumes from the same MLflow run with `--run-id` if a pod stops.

Both manifests are rendered offline from source commit `b5d0fd18e45bba87475ae92980f47e8aa3e329ea` (the encoder code). Manifest SHA-256: E549 `624e40797e6668c47c2f4366da2ae1851b2165d9bb09faad2b47bfd683b419f7`, E550 `63db9b314ab8a09c95d261cbca2b92ebccbc99488d25d1fad614260c50b33e62`. The local render used a stand-in for the `kube_jobs` launcher package reproducing the storage and GPU blocks of earlier submitted manifests; re-render in the submission environment and confirm the manifest is unchanged before submitting.

## Checks after completion

1. The run reports 5,929,095 tiles across 2,040 nonempty slides, with zero failures, and the per-split tile counts equal those of the H-optimus-1 CM5 run.
2. Ordered `x`, `y` coordinates match the H-optimus-1 CM5 archive on a sampled set of slides (at least the 16 development slots used for the H-optimus audit), and every slide's tile count matches.
3. All vectors have width 3,072 and are finite. `metadata/encoder.json` shows the pinned model ID, revision, `midnight-rgb-fp32-v1` normalization and the Job's runtime ID.
4. On a handful of stored tiles, recompute the embedding on CPU with the model card recipe and the same revision, and confirm agreement within FP32 tolerance.
5. Publish train, validation and test partitions with the byte-preserving splitter and the original mapping. Replace the placeholders in both cards only after each URI is verified.

## Scope

The test partition (308 bags) is embedded only so the published cards match the H-optimus cards. Nothing here may score, fit on or select with it. E507 reserves the test split.
