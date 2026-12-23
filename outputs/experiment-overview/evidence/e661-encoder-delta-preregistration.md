# E661: Train H-optimus-1 on the MammaPrint index

Every model in the register reads frozen tile embeddings. E608 and E626 trained slide encoders, but on top of frozen tiles. E661 updates the tile encoder itself, with the continuous index as the only label.

## Model

The prediction starts at the [E563](../index.html#E563) ridge score and adds the change that encoder training causes:

`prediction = E563 score + w · mean over K tiles of (adapted CLS − frozen CLS)`

`w` is the E563 ridge weight vector, held fixed. The stored E563 mean already covers up to 3,000 tiles, so the sampled tiles only have to estimate a change. With an untrained adapter the change is exactly zero and the prediction is the E563 score.

The adapter is rank-8 LoRA on the attention `qkv` and output projections of the last 8 of 40 blocks (589,824 trainable values). The first 32 blocks stay frozen.

| Setting | Value |
|---|---|
| Tiles per slide | 32 random residual90 tiles per epoch in training, 64 fixed for epoch selection, 256 fixed for scoring |
| Optimizer | AdamW, learning rate 1e-4, weight decay 0.01, 8 slides per step, 8 epochs, half-epoch warmup, cosine decay |
| Loss | Squared error on the index |
| Precision | bfloat16 autocast |

## Leakage controls

- A ridge scored on its own fitting slides hides the errors the encoder should learn. Each training slide is therefore scored by a ridge that excludes its original fold and accession family.
- 10% of the accession families in the fitting folds choose the epoch. Epoch 0, which leaves the encoder unchanged, is a candidate.
- The held fold is scored once, after the epoch is chosen.
- The `shuffled` arm permutes the training residuals across slides on fold 1. It should show no gain.
- The first batch checks that the split forward pass reproduces the unmodified encoder.

## Stages and rules

1. **Pilot**: fold 1, `lora`. Continue only if the chosen epoch is above 0 and the correlation between the predicted change and the E563 residual on the held fold is at least 0.08. The job prints this as `continue`. About 94% of pilots pass if the true correlation is 0.17, and 9% pass if there is no effect.
2. **Remaining folds**: folds 2 to 5, plus the shuffled control on fold 1.
3. **Aggregate**: all 1,428 out-of-fold training slides, then the archived validation slides scored with the average change from the five folds.

In a simulation with Gaussian errors, a new signal needed a correlation of about 0.17 with the E563 residual to add 0.005 AUROC.

**Go** if the paired out-of-fold AUROC gain is at least 0.005 with its 95% interval above 0, and the upper bound of the index MAE change is at most 0. Report any rise in strong high-risk misses. The 304 validation slides have been reused, so they are descriptive. If the shuffled control reaches a correlation of 0.08, treat the result as a leak until explained.

**Amendment, 2026-12-22, after the pilot and before any other fold finished.** The pilot's change correlated with the residual at 0.189 but had an SD of only 0.008 index units. In the simulation, adding such a change unscaled gives about 0.002 AUROC, and the best scale, about 5 times larger, gives about 0.005. The aggregate therefore multiplies the change of each fold by one nonnegative least-squares factor fitted on the other four folds, and the go rule applies to this scaled prediction. Validation uses one factor from all training slides. The unscaled result is still reported. The encoder training is unchanged. Fold 1 informed this amendment, so the aggregate also reports folds 2 to 5 alone.

E563 is the comparator because its weights define the model. A pass would lead to a separate experiment that rebuilds the C16 PANTHER and mitotic-density model (E636) on the adapted encoder.

## Jobs

Target `kubas-cluster`, namespace `rationai-jobs-ns`. The pilot completed on 2026-12-22 in 1 h 58 min at 67 tiles/s and passed its gate ([result](e661-lora-fold1-result-20261222.json)). The second manifest was submitted on 2026-12-22, and fold 2 has completed ([result](e661-lora-fold2-result-20261222.json)). The aggregate has not been submitted. The times below were estimated before the pilot.

| Manifest | Jobs | Resources per job | Estimated time |
|---|---|---|---|
| [e661-1-pilot.jobs.json](e661-1-pilot.jobs.json) | 1 | 1 A40, 16 CPU, 64 GiB | 4 to 8 h |
| [e661-2-remaining-folds.jobs.json](e661-2-remaining-folds.jobs.json) | 5 | 1 A40, 16 CPU, 64 GiB | 4 to 8 h |
| [e661-3-aggregate.jobs.json](e661-3-aggregate.jobs.json) | 1 | 4 CPU, 8 GiB | minutes |

The upper estimate uses 25 tiles/s, the full-precision A40 speed measured for a ViT-g/14 encoder in E549. The lower one assumes bfloat16 doubles it, which has not been measured. The pilot reports its real speed.

```bash
export KUBECONFIG=~/.kube/config.yaml   # if kubas-cluster is not in your default kubeconfig
export HF_TOKEN=...   # a token with access to bioptimus/H-optimus-1
uv run --frozen --with kubernetes==36.0.3 python -m scripts.ml.submit_prepared_jobs outputs/experiment-overview/evidence/e661-1-pilot.jobs.json            # dry run
uv run --frozen --with kubernetes==36.0.3 python -m scripts.ml.submit_prepared_jobs outputs/experiment-overview/evidence/e661-1-pilot.jobs.json --submit
```

## Limits

- An interrupted fold restarts from the beginning. Delete the stopped Job, which also removes its Secret, and submit the same manifest again.
- H-optimus-1 weights are CC BY-NC-ND 4.0. The adapter stays on the protected project volume and is not published.
- Offline tests cover the partitions, the adapter, real TIFF reading and a small end-to-end run that recovers a planted pixel signal. The real encoder has not been trained on a GPU yet.
