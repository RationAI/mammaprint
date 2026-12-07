# H1 compact pooling and held-out mitosis

The H1 compact pooling Job runs the same four arms and three seeds on one MIG 1g.10gb with five fit slots. The detector production Job uses the frozen FCOS-x101 checkpoint, original CM5 selection, and native-resolution field sampling. It processes 304 validation and 308 test slides sequentially on one A40 and publishes one MLflow run per split.

## H1 pooling submission

After approval for the exact H1 manifest, use the existing digest-checked submitter from a shell configured for Kubas.

The manifest omits explicit ephemeral-storage requests and limits and the Job deadline. Its pod-local scratch volume stages embeddings.

```bash
python3 scripts/ml/submit_compact_transformer_mil_job.py --h1-cm5 \
  outputs/experiment-overview/evidence/mp-h1-l1-cm5-compact-transformer-20261207.json \
  --approved-sha256 c00d8c697cbf2c82689be212c72cee4460a9f16cee6d748b7e8a3b7b9f3e9a9d
```

## Detector submission

The [combined Job](mp-fcos-x101-cm5-val-test-20261207.json) targets `kubas-cluster` / `rationai-jobs-ns`. It requests one A40, 10 CPUs and 32 GiB RAM. It has no explicit ephemeral-storage request or limit, scratch-disk size cap or execution deadline. It attempts both splits and reports failure if either split fails. Obtain approval for this exact manifest before submitting it.

```bash
cd outputs/experiment-overview/evidence
printf '%s  %s\n' 84880dc82a6c97cbb2905ccf949015c8c75285a85426aaab81e7c3fd83bbbb74 mp-fcos-x101-cm5-val-test-20261207.json | shasum -a 256 -c - &&
  kubectl --context kubas-cluster -n rationai-jobs-ns create -f mp-fcos-x101-cm5-val-test-20261207.json
```

## Assemble the split features

In the authorized data environment, identify the two successful MLflow run IDs. Run the verification from the repository root with the usual MLflow tracking environment. It checks each full roster and finite density. After publishing and verifying the split summaries, fill in the held-out card URIs.

```bash
uv run --no-sync python -m scripts.preprocessing.merge_mitosis_heldout \
  --split val --runs "$VAL_RUN" --output /protected/output/val-summary.parquet
uv run --no-sync python -m scripts.preprocessing.merge_mitosis_heldout \
  --split test --runs "$TEST_RUN" --output /protected/output/test-summary.parquet
```

## Compare attention and density in the development folds

The comparison uses the sealed E492 training-only input bundle and the original family-held folds. For each preselected seed, generate one compact prediction for each outer held case and inner cross-fitted compact scores for each outer fit partition. Train and select checkpoints within the exact corresponding family-excluded fit partition. Seal an NPZ with `ids` and `folds` in E492 row order, `outer` as one OOF prediction vector, and `inner` as five rows indexed by outer fold with NaNs outside that fold's fit partition. No grouped compact score bundle exists yet. The archived H1 Job does not generate one.

```bash
uv run --no-sync python -m scripts.ml.compare_h1_compact_mitosis \
  --e492-config "$E492_CONFIG" --compact-scores "$COMPACT_NPZ" \
  --compact-sha256 "$COMPACT_SHA256" --output "$AGGREGATE_JSON"
```

The report compares four stackers and tests whether adding compact attention to mean plus density improves AUROC and MAE while preserving strong high-risk calls. The detector feature Jobs do not open assay labels or evaluate model performance.
