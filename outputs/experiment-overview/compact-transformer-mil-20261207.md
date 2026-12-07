# L2 CM5 compact transformer pilot

The pilot asks whether learned-query pooling improves continuous MammaPrint index prediction and whether mixing the pooled queries adds a further gain. It reuses the frozen Virchow2 L2 CM5 embeddings and the original training and archived validation splits. The archived validation cohort has been reused for development, so this is a screening comparison.

| Arm | Slide pooling | Comparison |
|---|---|---|
| `mean` | Mean of the projected tiles | Primary matched baseline |
| `gated` | Gated attention over the projected tiles | Learned-pooling baseline |
| `query` | Eight learned queries attend to the projected tile bag | Compare with mean and gated |
| `contextual` | The same query pooling, followed by one transformer block over the eight queries | Compare with query |

All arms use seeds 0, 1, and 2, the same 2,560-to-256 projection, scalar regression head, MSE, and AdamW at `1.5e-4`. The loader uses the seed for the slide order and the random sample of up to 1,024 tiles per training slide. Validation uses the complete bag. One slide is processed at a time with four-slide gradient accumulation. Training has a 30-epoch ceiling, early stopping after eight checks without lower validation MAE, and a checkpoint at minimum validation MAE. The archived test split is outside the job scope.

## Submission

The [renderer](../../scripts/ml/render_compact_transformer_mil_job.py) prepares one Job named `mp-l2-cm5-compact-transformer-20261207` for context `kubas-cluster` and namespace `rationai-jobs-ns`. The twelve fits are queued by seed. Up to five run at once on one `nvidia.com/mig-2g.24gb` slice. The worker stages the train and validation embedding artifacts once and writes checkpoints, logs, and the runner receipt under `/mnt/projects/mammaprint/training-batches/compact-transformer-20261207`. The manifest requests 16 CPUs, 48 GiB RAM and 192 GiB ephemeral storage with a 120-hour deadline.

The [memory estimator](../../scripts/ml/training_batch_memory.md) budgets 1.75 GiB per compact fit, or 8.75 GiB for five. A previous 24 GB MIG allocation exposed 21.625 GiB. Five-way peak memory and throughput will come from the runner telemetry.

Kubas accepted the [approved five-fit manifest](evidence/mp-l2-cm5-compact-transformer-20261207.json) at 13:40:04 UTC on 7 December 2026. Its SHA-256 is `d9c9df4e195ea04bfaf8830025e2506019a6d18e0a23a4e5d514c3029f2cb82a`. [Live Job](https://rancher.cloud.trusted.e-infra.cz/k8s/clusters/c-m-lr2wzbk8/apis/batch/v1/namespaces/rationai-jobs-ns/jobs/mp-l2-cm5-compact-transformer-20261207)

The [submission script](../../scripts/ml/submit_compact_transformer_mil_job.py) verified the digest and target when the Job was created.

```sh
python3 scripts/ml/submit_compact_transformer_mil_job.py \
  outputs/experiment-overview/evidence/mp-l2-cm5-compact-transformer-20261207.json \
  --approved-sha256 d9c9df4e195ea04bfaf8830025e2506019a6d18e0a23a4e5d514c3029f2cb82a
```

## Read the results

The [comparison script](../../scripts/ml/compare_compact_transformer_mil.py) uses the Job's durable `status.json` and its matching MLflow histories. It defaults to the project tracking server and accepts `--tracking-uri` for another endpoint.

```sh
uv run --no-sync python -m scripts.ml.compare_compact_transformer_mil \
  --status /path/to/runner/status.json --output /path/to/compact-mil-summary.json
```

The report uses the first minimum validation MAE and pairs the same seeds across arms. Look at training MAE and validation prediction spread and R² before ranking candidates. R² above zero means the model beats the validation-mean constant on squared error. The report also includes sign AUROC, Spearman correlation, and the number of cases with an index at or below −0.30 predicted at or above zero.

For orientation, the [frozen L2 CM5 ridge](index.html#REF-L2-CM5) reached **0.82943 AUROC and 0.18882 MAE** on the archived 304-slide validation cohort. The [previous projected mean and gated runs](index.html#MP-L2-ABMIL-PROJECTION) reached 0.82493 / 0.18798 and 0.82170 / 0.18558, respectively. Use the newly trained mean and gated arms to judge the model under the pilot's training recipe.

Advance query pooling if it improves mean AUROC and MAE over both matched pooling controls without increasing the mean strong high-risk miss count. Apply the same rule to the contextual arm against query pooling before attributing a gain to the extra block. Examine consistency across seeds. Confirm a promising result on the original family-excluded development folds before treating it as a model improvement.
