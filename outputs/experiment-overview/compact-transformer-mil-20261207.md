# L2 CM5 compact transformer pilot

The pilot asks whether learned-query pooling improves continuous MammaPrint index prediction and whether mixing the pooled queries adds a further gain. It reuses the frozen Virchow2 L2 CM5 embeddings and the original training and archived validation splits. The archived validation cohort has been reused for development, so this is a screening comparison.

| Arm | Slide pooling | Comparison |
|---|---|---|
| `mean` | Mean of the projected tiles | Primary matched baseline |
| `gated` | Gated attention over the projected tiles | Learned-pooling baseline |
| `query` | Eight learned queries attend to the projected tile bag | Compare with mean and gated |
| `contextual` | The same query pooling, followed by one transformer block over the eight queries | Compare with query |

All arms use seeds 0, 1, and 2, the same 2,560-to-256 projection, scalar regression head, MSE, and AdamW at `1.5e-4`. The loader uses the seed for the slide order and the random sample of up to 1,024 tiles per training slide. Validation uses the complete bag. One slide is processed at a time with four-slide gradient accumulation. Training has a 30-epoch ceiling, early stopping after eight checks without lower validation MAE, and a checkpoint at minimum validation MAE. The archived test split is outside the job scope.

## Approval

The [renderer](../../scripts/ml/render_compact_transformer_mil_job.py) prepares one Job named `mp-l2-cm5-compact-transformer-20261207` for context `kubas-cluster` and namespace `rationai-jobs-ns`. The twelve fits are queued by seed. Up to two run at once on one 10 GB A100 MIG slice. The worker stages the train and validation embedding artifacts once and writes checkpoints, logs, and the runner receipt under `/mnt/projects/mammaprint/training-batches/compact-transformer-20261207`. The manifest identifies the exact image digest, GPU and host resources, and committed source.

The [memory estimator](../../scripts/ml/training_batch_memory.md) budgets 1.75 GiB per compact fit. Two fit within the estimated memory budget at 3.50 GiB combined. A prior projected mean pair peaked at 2.45 GiB combined. The 120-hour deadline allows for the historical L2 training rate of about 16 minutes per epoch and uncertainty in how shared I/O affects it.

The [reviewed two-fit manifest](evidence/mp-l2-cm5-compact-transformer-20261207.json) has SHA-256 `b4b66e2749c443472c7cc93a91f6ff6d61926071391eff39be0d96742a2d4133` and supersedes the serial proposal. Use the [submission script](../../scripts/ml/submit_compact_transformer_mil_job.py) only after approval for those exact bytes. From a shell with a configured Kubas context, run:

```sh
python3 scripts/ml/submit_compact_transformer_mil_job.py \
  outputs/experiment-overview/evidence/mp-l2-cm5-compact-transformer-20261207.json \
  --approved-sha256 b4b66e2749c443472c7cc93a91f6ff6d61926071391eff39be0d96742a2d4133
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
