# Re-embed existing tiles with H-optimus

Use `h_optimus_0` or `h_optimus_1` to read the existing tile coordinates from the original WSIs. There is no re-tiling or change to the split assignment. Both models return 1,536 features per tile. Their normalization differs from Virchow2; the encoder selection applies the correct RGB mean and standard deviation automatically.

## Prerequisites and source identity

Run on the pinned project checkout with `uv sync --frozen`, CUDA for embedding, native OpenSlide, access to the original WSI paths, and the intended MLflow endpoint configured through `MLFLOW_TRACKING_URI`. Authenticate through an authorized Hugging Face cache or injected `HF_TOKEN`; accept the relevant model's access conditions. H-optimus-0 is Apache-2.0; H-optimus-1 has non-commercial research terms. See the official [H0](https://huggingface.co/bioptimus/H-optimus-0) and [H1](https://huggingface.co/bioptimus/H-optimus-1) model cards.

Set `OPTIMUS_SHA` to the 40-character Hugging Face commit of the selected model, not a Git revision from this repository. Use the same model and SHA throughout a dataset. Both models expect 224 x 224 RGB tiles near 0.5 microns/pixel. The configured L1 scale is 0.485 microns/pixel; inspect realized slide geometry before a run. L2 at 0.97 microns/pixel is a different scale experiment, not equivalent input. No resizing or new tile sampling is silently applied.

The commands below are workload commands for an existing authorized environment. For a cluster, verify the actual context and namespace against the approved target and obtain explicit approval for each job submission. These instructions do not authorize submission. Keep the existing Virchow2-only A40 launcher and missing-only tissue-reuse workflow on Virchow2.

## Whole existing tiled artifact

The original entry point uses the raw tiled card's `raw_uris.all`, including every recorded tile. Replace the encoder selection with `h_optimus_1` for H1. Set `OPTIMUS_SHA` before running; 64 is an initial batch size to measure rather than a validated hardware setting.

```bash
uv run --frozen python -m preprocessing.embeddings \
  +experiment=preprocessing/embeddings/cancer_mask/l1 \
  preprocessing/tile_encoder=h_optimus_0 \
  tile_encoder.revision="$OPTIMUS_SHA" \
  dataloader.batch_size=64
```

The default Optimus output is `<project_path>/embeddings/<dataset.name>/<encoder>/<revision>/`. Each slide remains `<full-slide-stem>.parquet` with `x`, `y`, and `embedding`. `metadata/encoder.json` records the model, revision, normalization, feature dimension and tiled source. MLflow receives that metadata and the embedding directory. A different input or encoder cannot reuse that output directory. Old untagged Parquets require a fresh output directory. Writes are atomic, and any failed slide makes the run fail after logging available artifacts. This basic route reads one slide at a time; the resumable worker below is preferable for a large frozen selection.

## Existing frozen L1 selection

Reuse the exact full `selection/manifest.json` and `selection/tiles/*.parquet` from the reference L1 run, including its coordinate order, mask scores and shard assignments. Restore the published `selection/frozen.tar.gz` to a local or shared read-only input root if necessary. Use a full selection, never the missing-only selection from a Virchow2 tissue-reuse run: those omitted coordinates also need Optimus features.

Set `OPTIMUS_SELECTION` to the manifest, `OPTIMUS_OUTPUT` to a new output root dedicated to this encoder/revision, `OPTIMUS_RUNTIME` to the pinned image plus code identity, and `OPTIMUS_SHARD` to one of the manifest's existing zero-based shards. Inspect the workload offline first:

```bash
uv run --frozen python -m preprocessing.resolution_embeddings \
  --manifest "$OPTIMUS_SELECTION" --output "$OPTIMUS_OUTPUT" \
  --encoder h_optimus_0 --encoder-revision "$OPTIMUS_SHA" \
  --runtime-id "$OPTIMUS_RUNTIME" --shard "$OPTIMUS_SHARD" \
  --batch-size 64 --workers 8 --dry-run
```

The dry run loads no model weights and writes no output. Check its source digest, selected slide/tile counts, model ID, 1,536-dimensional output, normalization and destination. Remove `--dry-run` to execute only within an authorized allocation. The worker preserves the frozen selection and its extra score columns. It validates feature shape, finite values, completion checksums and encoder identity on resume. All shards share one production root and settings. Use a separate MLflow run for each encoder if using `--mlflow-run-id`; that mode requires one production shard and releases local embedding files after upload.

For a bounded train/validation pilot, the existing profile helper accepts the same encoder selection and defaults to printing commands:

```bash
uv run --frozen python -m scripts.preprocessing.run_resolution_embeddings pilot \
  --manifest "$OPTIMUS_SELECTION" --output "$OPTIMUS_OUTPUT" \
  --encoder h_optimus_0 --encoder-revision "$OPTIMUS_SHA" \
  --runtime-id "$OPTIMUS_RUNTIME" --series optimus-fp32 \
  --batch-size 64 --workers 8 --slides "$OPTIMUS_PILOT_SLIDE"
```

Add `--execute` only inside an authorized allocation. Compare sustained tiles/sec, memory and loader/writer waits before choosing the full-run batch. FP32 remains the default. BF16 requires a matching FP32/BF16 pilot and the worker's existing production opt-in. Precision comparisons reject mismatched encoder identities.

## Verify, split and train

Confirm every expected nonempty slide completed, the original slide names and ordered coordinates match, vectors are finite and 1,536-wide, and the source split mapping is unchanged. Check model output against the official inference recipe on a small fixed tile sample before interpreting performance. Mocked local checks do not establish real GPU parity or throughput.

For local production files, split the `production/embeddings` directory with the existing splitter. For the basic entry point, pass its logged embeddings URI. For direct MLflow storage, use that run's `embeddings` artifact URI.

```bash
uv run --frozen python -m preprocessing.split_dataset --kind embedded \
  --uri "$OPTIMUS_EMBEDDINGS_URI" --name l1_cancer_mask_h_optimus_0_embed \
  --data-mapping "$OPTIMUS_MAPPING"
```

Use the original mapping CSV. Record the returned train/val/test artifact URIs in a separate embedded data card; do not replace Virchow2 cards. Linear experiments need `feature_dim=1536`; ABMIL needs `ml.encoder.in_dim=1536` while retaining the desired projector output width. The specialized `preprocessing.resolution_data` L1/L2 comparison and historical L2 augmentation workflow remain Virchow2-only; their historical L2 control is not an Optimus control.

## Failure diagnosis and recovery

For Hugging Face access errors, check model-specific authorization and the selected model's revision. For CUDA OOM, reduce the batch size; for worker/shared-memory errors, reduce workers or prefetch and inspect `/dev/shm`. Check WSI mounts and companion files when tiles cannot be read. Inspect `attempts/` and the completion inventory before resuming a failed shard with identical source, model, precision and runtime. Different settings require a new output root and, for direct MLflow, a new run. Preserve existing Virchow2 outputs for rollback; remove only expendable scratch after retaining the run metadata and verification evidence.

## Local verification

On 2026-11-28, all 56 preprocessing tests passed, including mocked H0/H1 inference, normalization, coordinate and dimension checks, local/MLflow resume isolation, and the historical Virchow2 metadata contract. Ruff lint/format checks, both Optimus Hydra CLI configurations (`--cfg job --resolve`), worker/helper CLI checks and the skill validator passed. Independent review found a historical resume incompatibility, which was fixed and independently rechecked with a legacy resume fixture; no material findings remained.

The regression suite used temporary test dependencies rather than changes to the repository lockfile:

```bash
uv run --no-sync --with pytest --with openslide-bin python -c \
  'import preprocessing; import pytest; raise SystemExit(pytest.main(["--import-mode=importlib", "tests/preprocessing", "-q"]))'
```

Preloading the repository package avoids its existing name collision with `tests/preprocessing`. These checks used mocked encoders and WSI reads; no model weights, actual GPU inference, remote jobs or cluster submissions were run. Real-model parity, performance and hardware sizing remain to be measured in a separately authorized pilot.
