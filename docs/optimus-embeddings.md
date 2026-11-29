# Re-embed existing tiles with H-optimus

Use `h_optimus_0` or `h_optimus_1` to read the existing tile coordinates from the original WSIs. There is no re-tiling or change to the split assignment. Both models return 1,536 features per tile. Their normalization differs from Virchow2; the encoder selection applies the correct RGB mean and standard deviation automatically.

## Prerequisites and source identity

Run on the pinned project checkout with `uv sync --frozen`, CUDA for embedding, native OpenSlide, access to the original WSI paths, and the intended MLflow endpoint configured through `MLFLOW_TRACKING_URI`. Authenticate through an authorized Hugging Face cache or injected `HF_TOKEN`; accept the relevant model's access conditions. H-optimus-0 is Apache-2.0; H-optimus-1 has non-commercial research terms. See the official [H0](https://huggingface.co/bioptimus/H-optimus-0) and [H1](https://huggingface.co/bioptimus/H-optimus-1) model cards.

Set `OPTIMUS_SHA` to the 40-character Hugging Face commit of the selected model, not a Git revision from this repository. Use the same model and SHA throughout a dataset. Both models expect 224 x 224 RGB tiles near 0.5 microns/pixel. The configured L1 scale is 0.485 microns/pixel; inspect realized slide geometry before a run. L2 at 0.97 microns/pixel is a different scale experiment, not equivalent input. No resizing or new tile sampling is silently applied.

For a cluster, verify the actual context and namespace against the approved target and obtain explicit approval for each exact job submission. These instructions do not authorize submission. The A40 launcher supports the frozen Optimus route below as well as its historical Virchow2 mode. Keep the missing-only tissue-reuse workflow on Virchow2.

## Four A40 jobs over the existing frozen samples

Use `scripts/preprocessing/run_l1_dataset_a40.py` to render one job for each encoder/dataset pair. The new `preprocessing.reembed_l1_dataset` worker downloads and validates the completed source run's full frozen archive, preserves all coordinates and mask scores, and creates a separate MLflow output run. Its `--dry-run` mode reads and validates the source without creating an MLflow run; the renderer defaults to printing JSON without contacting the cluster.

The source manifests were checked read-only against MLflow on 2026-11-28:

| Dataset | Frozen source run | Selection digest | Tiles / nonempty slides |
| --- | --- | --- | ---: |
| `cancer_mask_5` | `6d2c5bc4b2de4f2b9ef5987a163f2518` | `aa2737f2baa1a0377d6fd77a8c368a94ade287b5bbe14ddf3e40663500c5224d` | 5,929,095 / 2,040 |
| `tissue_only` | `cfbae6145c974e289b4c9f9793e41a99` | `8063de9f4958357eb9e05ebd31449595dcf699962b932759be440d09a2e9c72d` | 6,047,856 / 2,042 |

Both source runs are FINISHED in experiment 3. Their full selections use cap 3,000, seed 42, one shard and zero missing mask scores. The realized physical scales range from about 0.468 to 0.486 microns/pixel. The source paths include both `/mnt/data/MOU/breast/mammaprint` and `/mnt/projects/quality_control/resampled_mammaprint`; the launcher mounts DATA and PROJECTS read-only.

The model revisions resolved from Hugging Face are H0 `c0891d98f28e4c6554bae192a6ddd71751e0c03b` and H1 `73eae5560d9850d978f7289a1585a91a90dd7cf1`. Access is gated per model and has not been verified with the cluster credential. The manifest references `huggingface-secret` without extracting it locally. If model loading fails with an access error, the job reports failure in its new output run; do not change the source run or retry until access is resolved.

For an exported token on the submitting machine, use the local-token mode below instead of the default cluster credential. The later access checks recorded below found that the default cluster credential was valid for Virchow2 but denied Optimus.

### Use the token exported in the submitting terminal

Pass `--hf-token-env HF_TOKEN` to the launcher. It reads that exact variable from the local terminal process and checks the selected model's access before creating any cluster resource. If the variable is missing or access is denied, submission stops; it never falls back to a cached login or the old cluster Secret. A terminal variable exported after an agent process started is not necessarily visible inside that existing agent process, so run this command in the terminal where the token is exported.

On `--submit`, the helper `scripts/preprocessing/hf_job_auth.py` creates an immutable Secret named `<job-name>-hf` in the explicitly selected namespace, then creates the Job with an `HF_TOKEN` reference to that Secret. The token is sent through the Kubernetes API in memory, not placed in command arguments, printed Job JSON, Git or local files. It does not modify the shared `huggingface-secret`. The helper links the new Secret to the Job so it is garbage-collected when the Job is deleted. Your Kubernetes account must be allowed to create Jobs and Secrets and patch Secret metadata in the chosen namespace.

Run these commands from the repository on the submitting machine, with `HF_TOKEN` already exported. This submits H0 cancer and tissue jobs on A40 with the same frozen samples, model revision, image, FP32 and batch settings:

```bash
bash <<'SH'
set -euo pipefail
: "${HF_TOKEN:?Export HF_TOKEN in this terminal first}"
OPTIMUS_CODE=$(git rev-parse HEAD)
OPTIMUS_STAMP=$(date +%Y%m%d-%H%M%S)
while read -r label dataset source digest; do
  uv run --no-sync python -m scripts.preprocessing.run_l1_dataset_a40 \
    --source-commit "$OPTIMUS_CODE" \
    --context kubas-cluster --namespace rationai-jobs-ns \
    --job-name "mammaprint-h0-${label}-a40-${OPTIMUS_STAMP}" \
    --gpu A40 --encoder h_optimus_0 \
    --encoder-revision c0891d98f28e4c6554bae192a6ddd71751e0c03b \
    --dataset "$dataset" --selection-run-id "$source" --selection-digest "$digest" \
    --image cerit.io/rationai/base@sha256:5f4e26b1664ad124b32cdadae2cfb6bd46e966dabeed28ef80884108c3e144ef \
    --batch-size 64 --workers 8 --hf-token-env HF_TOKEN --submit
done <<'DATASETS'
cancer cancer_mask_5 6d2c5bc4b2de4f2b9ef5987a163f2518 aa2737f2baa1a0377d6fd77a8c368a94ade287b5bbe14ddf3e40663500c5224d
tissue tissue_only cfbae6145c974e289b4c9f9793e41a99 8063de9f4958357eb9e05ebd31449595dcf699962b932759be440d09a2e9c72d
DATASETS
SH
```

For local access verification alone, omit all cluster options:

```bash
uv run --no-sync python -m scripts.preprocessing.check_hf_model_access \
  --models bioptimus/H-optimus-0
```

To inspect Job JSON, omit `--submit`; the local-token renderer prints only the dedicated Secret reference and creates nothing. Execute the launcher with `--submit` afterward rather than submitting that JSON directly, because the credential Secret must also be created. Reuse the same job name between inspection and submission. Existing cluster-secret mode remains available with `--hf-secret-name NAME` and is mutually exclusive with `--hf-token-env`.

If Secret creation fails, no Job is created and API error bodies are suppressed. If Job creation is unconfirmed after a network/API error, the helper keeps the Secret because the Job may already exist: inspect the exact job name before retrying or removing its credential. If setting the cleanup owner reference fails, the Job remains submitted and the helper prints only the Secret name; delete that Secret manually after the Job has stopped. Never delete a credential used by a running Job.

Local-token submission was verified with 23 mocked authentication/renderer/API tests, Ruff checks, Bash syntax checks and independent review. Tests cover exact environment selection, no fallback, no cluster writes on denied access, dedicated Secret routing, ownership metadata and suppression of plaintext/base64 credentials in API errors and DEBUG response logs. The real exported token was not tested because this agent process had no `HF_TOKEN`; no real Secrets or Jobs were created during these checks.

For example, render H0 cancer with the completed local source commit. Substitute the second dataset's source identity and/or the H1 model identity for the remaining three jobs:

```bash
uv run --no-sync python -m scripts.preprocessing.run_l1_dataset_a40 \
  --source-commit "$OPTIMUS_CODE_SHA" \
  --context kubas-cluster --namespace rationai-jobs-ns \
  --job-name mammaprint-l1-h0-cancer-a40 \
  --encoder h_optimus_0 \
  --encoder-revision c0891d98f28e4c6554bae192a6ddd71751e0c03b \
  --dataset cancer_mask_5 \
  --selection-run-id 6d2c5bc4b2de4f2b9ef5987a163f2518 \
  --selection-digest aa2737f2baa1a0377d6fd77a8c368a94ade287b5bbe14ddf3e40663500c5224d \
  --image cerit.io/rationai/base@sha256:5f4e26b1664ad124b32cdadae2cfb6bd46e966dabeed28ef80884108c3e144ef \
  --batch-size 64 --workers 8 > mammaprint-l1-h0-cancer-a40.json
```

Each job requests one full A40, 24 CPUs, 64 GiB RAM, 40 GiB ephemeral storage, 12 GiB shared memory and 32 GiB scratch. Batch 64 and FP32 are conservative starting settings, not measured Optimus throughput. Four jobs mean up to four A40s, 96 CPUs and 256 GiB RAM concurrently; total work is 23,953,902 tiles. Feature vectors alone occupy about 137.1 GiB across the four outputs before Parquet overhead and compression. GPU hours remain unmeasured. The jobs perform embedding only, including the existing test coordinates; they do not fit models or score test labels.

Inspect the exact JSON, pinned code/model/selection identities, mounts, resource requests and secret references. After approval of those exact four manifests, submit each with `kubectl --context kubas-cluster --namespace rationai-jobs-ns create -f <manifest.json>`. Use `job logs <job-name>` to observe startup and record each new MLflow run ID. Expect the existing `selection/`, `embeddings/`, `complete/`, and `metadata/l1_inventory.json` layout. To resume, confirm the previous pod stopped, render a new job name with the same inputs, runtime, image and model SHA plus `--run-id <output-run>`, and obtain approval for the replacement submission. The worker uses fresh pod-local scratch and reuses only matching uploaded receipts. Source selections and original Virchow2 outputs are read-only and provide rollback; retain the output runs and failure inventories until reviewed.

### H100 replacements and utilization

The same renderer accepts `--gpu H100`. Use a distinct name such as `mammaprint-l1-h1-cancer-h100`; keep the existing model revision, frozen source identity and pinned image. The installed `kube_jobs.resolve_gpu("H100")` requests one whole GPU with selector `NVIDIA-H100-NVL`, and the bootstrap verifies that the allocated device is an H100. CPU, RAM, scratch and batch settings remain explicit; the resource library does not auto-tune them or guarantee GPU utilization. Current Optimus defaults remain batch 64, eight workers and FP32. Use the existing bounded profile helper and measured loader/GPU/writer timings to tune throughput; do not silently change precision for a hardware migration.

Before replacement, inspect the original pods and errors. Stop only the approved originals, verify they have stopped, then submit the reviewed H100 manifests after the required approval. Different GPU/device provenance prevents resuming an A40 run on H100 under the current exact settings check; use a separate output run and retain the original failure evidence. If migration fails, the preserved A40 manifest can be submitted under a new name after approval. This is a restart, not a transfer of work between devices.

The first A40 attempts on 2026-11-28 reached model loading but H0 and H1 returned Hugging Face `GatedRepoError` / HTTP 403: the configured account was not authorized. Zero tiles were embedded in the checked failed runs. Resolve model access before resubmitting; changing GPU hardware cannot fix this. The local example launcher contains only a token placeholder, while deployed jobs obtain `HF_TOKEN` from the `huggingface-secret` reference. Do not print credential values; reading a cluster credential for diagnosis requires explicit authorization.

### Verify model-specific access

Run `scripts/preprocessing/check_hf_model_access.py` before another expensive embedding attempt. It uses local Hugging Face authentication by default. When the user explicitly authorizes using a named cluster credential, supply the exact context, namespace and secret name; the script keeps the credential in memory, authenticates only to Hugging Face and prints no credential values. It returns zero only when authentication and every requested model-access check succeeds. No cluster jobs or Hugging Face settings are changed.

```bash
uv run --no-sync python -m scripts.preprocessing.check_hf_model_access \
  --context kubas-cluster --namespace rationai-jobs-ns \
  --secret-name huggingface-secret \
  --models paige-ai/Virchow2 bioptimus/H-optimus-0 bioptimus/H-optimus-1
```

On 2026-11-29, following explicit user authorization to find and use the existing credential, this check authenticated successfully as `Jurge`. Virchow2 access succeeded; H-optimus-0 and H-optimus-1 both returned 403. The successful historical L1 tissue job and the failed H0 retries all referenced `huggingface-secret` key `token`. Searches of registered worktrees, additional local embedding/run files and relevant Git history found no literal alternative token. A valid credential for the earlier embedder therefore did not establish Optimus authorization. Grant the identified account access to the intended model and ensure its token has appropriate repository permissions, then rerun the check. Do not print tokens or store them in scripts, manifests or logs.

Four mocked checker tests passed, covering explicit cluster targeting, model-specific denial and suppression of credential values in both success and failure reports. Ruff, skill validation and independent review passed. The real checker reproduced the result above with a `read`-role token; its nonzero exit was the expected result for denied Optimus access. No model weights were downloaded and no new GPU jobs were submitted during this investigation.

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

The four-job launcher and frozen-source worker subsequently passed 71 preprocessing/renderer tests, Ruff checks, Bash syntax checks, CLI checks and independent code review. Read-only `preprocessing.reembed_l1_dataset --dry-run` calls downloaded both real selection archives and validated every tile-table digest, reproducing the counts above without creating MLflow runs or cluster jobs. These source checks do not verify current WSI bytes, model-weight access or GPU inference.
