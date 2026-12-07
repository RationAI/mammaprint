# H-optimus-1 L1/L2 CM5 tile-budget readiness

At 13:11 UTC on 7 December 2026, a read-only Kubas query showed s0, s1, s2 and s3-r1 each with one active, ready pod and no completion condition. The job identities match the 12:32 UTC status report, which counted 545 of 2,042 slide Parquets and zero receipts. The later query checked Job status. Scoring remains blocked until all four completion receipts are verified. [Upstream production record](../index.html#OPTIMUS-L2-TISSUE-UNCAPPED) · [Job and encoder metadata](h1-l2-uncapped-status-20261207.json)

## Comparison arms

| Arm | Vectors averaged on each slide |
| --- | --- |
| L1 CM5 at up to 3,000 | All rows from the pinned H-optimus-1 L1 CM5 bags, which were capped before publication. |
| L2 CM5 at up to 3,000 | H-optimus-1 vectors at the original L2 CM5 coordinates. For bags above the cap, sort by `(x, y)` and sample 3,000 without replacement using the SHA-256 seed derived from `42:<slide stem>`. |
| L2 CM5 uncapped | H-optimus-1 vectors at every original L2 CM5 coordinate. |

The upstream tissue archive supplies vectors for both L2 arms. L1 tiles use 0.485 µm/px and stride 224 pixels. L2 tiles use 0.97 µm/px and stride 112 pixels. Both have a 224-pixel extent, so the common ceiling can yield different tissue coverage and realized tile counts. Comparing the two L2 arms holds the coordinate set fixed and tests the effect of the cap.

All three fits use mean-pooled 1,536-dimensional vectors and normalized ridge α=1 on the same 1,428 original training slides and 1,413 normalized accession families. The five stored out-of-fold partitions exclude held families from fitting. The full 2,042-slide roster is used for upstream inventory verification. The scorer limits embedding reads and assay values used in the fit to the original training slides. It verifies the checksum of the full protected mapping file and emits aggregate metrics and receipt hashes. [Scorer](../../../scripts/ml/run_h1_l2_tile_budget.py) · [L1 reference](../index.html#E503)

## Input locks

| Input | Check |
| --- | --- |
| Protected E90 roster (`MP_ORIGINAL_ROSTER`) | SHA-256 `04c81a814fb184efc20cfd995f8b88739e7d4bd14c09e9fb0f17e7bc14258a54`. |
| Protected original mapping (`MP_ORIGINAL_MAPPING`) | SHA-256 `90cfde842a21ff21db9e1664295ce21fab1784c4afabb84f60337b07f8d7a286`. |
| [Published L1 H-optimus-1 CM5 bags](../../../configs/data/embedded/cancer_mask_5_h_optimus_1/l1.yaml) | Use `uris.train`. The 1,428-member inventory SHA-256 is `b3ae5a0c018a553d476ee37264ff95e05374c5d700ee24f3ded88eb5adf16e7f`. |
| [Original L2 CM5 coordinates](../../../configs/data/embedded/cancer_mask_5/l2.yaml) | Use the `x` and `y` columns from the `uris.train` archive. The inventory includes exactly 1,428 original training members and one extra listed member outside the original roster. SHA-256 `fcb9fa3066807588aaf190f6466254d99bbeeb89df3c3b973bb6262a87fb3e2c`. |
| [H-optimus-1 L2 tissue](../../../configs/data/embedded/tissue_only_h_optimus_1/l2.yaml) | Use the shared directory named by the receipts. Source tiles must match `raw_uris.all` from the [frozen L2 tissue tile card](../../../configs/data/tiled/tissue_only/l2.yaml). Verify revision `73eae5560d9850d978f7289a1585a91a90dd7cf1`, FP32 and 1,536 features. The observed `metadata/encoder.json` SHA-256 is `dd5fdd265b2cfe616ba427843a1cdbd05aa6735c08eb62c56935296ad125b066`. |

The worktree defines the [roster and mapping pins](../../../scripts/ml/render_l1_cm5_encoder_fusion_job.py), [L1 inventory lock](../../../scripts/ml/run_h1_l1_cap_ridge.py) and [original L2 CM5 inventory lock](../../../scripts/ml/audit_e509_p1_pairing.py). This review used those definitions and the aggregate upstream metadata.

## Verify the four receipts before scoring

```bash
kubectl --context kubas-cluster -n rationai-jobs-ns get jobs \
  mammaprint-h1-l2-tissue-uncapped-a40-s0 \
  mammaprint-h1-l2-tissue-uncapped-a40-s1 \
  mammaprint-h1-l2-tissue-uncapped-a40-s2 \
  mammaprint-h1-l2-tissue-uncapped-a40-s3-r1 \
  -o 'custom-columns=JOB:.metadata.name,UID:.metadata.uid,ACTIVE:.status.active,SUCCEEDED:.status.succeeded,CONDITIONS:.status.conditions[*].type'
```

1. Match the four successful Jobs and finished MLflow runs to the production record. Compare each uploaded `shards/shard-N-of-4.json` byte for byte with the shared receipt, then record hashes and counts. Use shard 3's retry as the current run.
2. Resolve `H1_L2_TISSUE_DIR` from the receipts and verify its `metadata/encoder.json` against the pins. Call the scorer's `verify_shards` with the original training stems to check four receipts, shard indices and hash assignment, empty failure lists, disjoint membership, one reported output directory, 2,042 total stems, the training subset and equality with the shared Parquet listing.
3. Check the receipt union against the exact 2,042 source stems from the pinned `slides.parquet` (`path` column only) and verify that the shared Parquets are regular, nonempty files. The scorer checks the receipt count and training subset. This independent source comparison verifies the identities of the remaining slides.

`run()` checks the mapping hash and parses the training assay targets before it verifies the shared receipts. Use `verify_shards` or the GPU monitor's verified metadata for label-free preflight. Synthetic checks passed for a complete 2,042-slide inventory and rejected absent or invalid receipts. The gate runs before opening feature archives or fitting. The CPU run uses the verified shared directory, so split publication can proceed independently.

## CPU command and output checks

Use the reviewed source and frozen dependencies in an approved CPU allocation with read-only project inputs, MLflow read access, private scratch and a protected results directory. The worker caps BLAS at four threads and reads one slide at a time. L1 and original L2 CM5 contribute up to 144.54 GB of compressed MLflow reads before retries. Reading only coordinates from an original L2 CM5 Parquet still stages the full file. Size memory using the largest L2 bag because the coordinate join loads a full slide's tissue vectors.

```bash
uv run --frozen python -m scripts.ml.run_h1_l2_tile_budget \
  --roster "${MP_ORIGINAL_ROSTER:?}" --mapping "${MP_ORIGINAL_MAPPING:?}" \
  --l2-tissue "${H1_L2_TISSUE_DIR:?}" --scratch "${MP_SCRATCH:?}" \
  --output "${MP_RESULTS:?}/h1-l2-tile-budget.json"
```

Use an existing output parent and a fresh output filename. Confirm exact L2 CM5 coordinate coverage and finite values on the original training slides, 4,156,719 L1 rows and 11,436,024 uncapped L2 CM5 rows. The capped L2 count is the sum of `min(3,000, count)` over the same L2 CM5 bags. Require E90 parity on L1 grouped OOF AUROC and MAE within `1e-10` and exact parity on wrong signs. Check all three paired contrasts, 95% AUROC and index MAE intervals from 2,000 stratified whole-family bootstrap draws, and strong high-risk misses at an assay index of −0.30 or lower. Verify the report hash against the saved output and the receipt hashes against preflight before recording results.
