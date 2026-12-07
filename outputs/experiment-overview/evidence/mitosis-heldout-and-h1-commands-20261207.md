# H1 compact pooling and held-out mitosis

The H1 compact pooling Job runs the same four arms and three seeds on one MIG 1g.10gb with five fit slots. The detector production Jobs use the frozen FCOS-x101 checkpoint, original CM5 selection, and native-resolution field sampling. Validation and test are separate Jobs with eight indexed shards and at most two A40 pods per Job. They read images and cancer heatmaps and publish feature artifacts to MLflow. The expected rosters contain 304 validation and 308 test slides.

## H1 pooling submission

After approval for the exact H1 manifest, use the existing digest-checked submitter from a shell configured for Kubas.

The manifest omits explicit ephemeral-storage requests and limits and the Job deadline. Its pod-local scratch volume stages embeddings.

```bash
python3 scripts/ml/submit_compact_transformer_mil_job.py --h1-cm5 \
  outputs/experiment-overview/evidence/mp-h1-l1-cm5-compact-transformer-20261207.json \
  --approved-sha256 c00d8c697cbf2c82689be212c72cee4460a9f16cee6d748b7e8a3b7b9f3e9a9d
```

## Detector submissions

The two [validation](mp-fcos-x101-cm5-val-20261207.json) and [test](mp-fcos-x101-cm5-test-20261207.json) Jobs target `kubas-cluster` / `rationai-jobs-ns`. Each pod requests one A40, 10 CPUs, 32 GiB RAM and 30 GiB ephemeral storage. Obtain separate approval for each exact manifest before running its command.

```bash
cd outputs/experiment-overview/evidence
printf '%s  %s\n' f0ac84da4cd83d126be25a579baf9c085c025dc53897f14fabbde175898bc72a mp-fcos-x101-cm5-val-20261207.json | shasum -a 256 -c - &&
  kubectl --context kubas-cluster -n rationai-jobs-ns create -f mp-fcos-x101-cm5-val-20261207.json
```

```bash
cd outputs/experiment-overview/evidence
printf '%s  %s\n' 794466217f17646ef5ae0e5c20305c005f5d5e35d3933517261b9d3c671cfa3e mp-fcos-x101-cm5-test-20261207.json | shasum -a 256 -c - &&
  kubectl --context kubas-cluster -n rationai-jobs-ns create -f mp-fcos-x101-cm5-test-20261207.json
```

## Assemble the split features

In the authorized data environment, collect the eight successful MLflow run IDs for each Job in shard index order. Run the merge from the repository root with the usual MLflow tracking environment. The merge verifies the split, successful shard coverage and finite density. After publishing and verifying the merged artifacts, fill in the held-out card URIs.

```bash
uv run --no-sync python -m scripts.preprocessing.merge_mitosis_heldout \
  --split val --runs "${val_runs[@]}" --output /protected/output/val-summary.parquet
uv run --no-sync python -m scripts.preprocessing.merge_mitosis_heldout \
  --split test --runs "${test_runs[@]}" --output /protected/output/test-summary.parquet
```

## Compare attention and density in the development folds

The comparison uses the sealed E492 training-only input bundle and the original family-held folds. For each preselected seed, generate one compact prediction for each outer held case and inner cross-fitted compact scores for each outer fit partition. Train and select checkpoints within the exact corresponding family-excluded fit partition. Seal an NPZ with `ids` and `folds` in E492 row order, `outer` as one OOF prediction vector, and `inner` as five rows indexed by outer fold with NaNs outside that fold's fit partition. No grouped compact score bundle exists yet. The archived H1 Job does not generate one.

```bash
uv run --no-sync python -m scripts.ml.compare_h1_compact_mitosis \
  --e492-config "$E492_CONFIG" --compact-scores "$COMPACT_NPZ" \
  --compact-sha256 "$COMPACT_SHA256" --output "$AGGREGATE_JSON"
```

The report compares four stackers and tests whether adding compact attention to mean plus density improves AUROC and MAE while preserving strong high-risk calls. The detector feature Jobs do not open assay labels or evaluate model performance.
