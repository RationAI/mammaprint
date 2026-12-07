# Next MammaPrint comparisons

## 2. H-optimus-1 tile budget and resolution

The L1 1,000-vs-3,000 tile comparison completed on Kubas on 7 December and reproduced the 3,000-tile E90 reference. Both caps used the same deterministic, coordinate-ordered sampling rule, normalized ridge α=1 and family-excluded folds over the original 1,428 training slides. The paired AUROC and index MAE intervals and directional strong high-risk misses are in the [verified aggregate](evidence/h1-l1-cm5-tile-cap-result-20261207.json).

At 13:11 UTC on 7 December, Kubas reported shards 0, 1, 2 and the shard 3 retry active and ready. The CPU comparison needs all four completion receipts verified against the shared Parquets and the original source roster. Follow the [shard receipt checks](evidence/h1-l1-l2-tile-budget-readiness-20261207.md#verify-the-four-receipts-before-scoring). This read-only command checks the four Jobs on Kubas.

```bash
kubectl --context kubas-cluster -n rationai-jobs-ns get jobs \
  mammaprint-h1-l2-tissue-uncapped-a40-s0 mammaprint-h1-l2-tissue-uncapped-a40-s1 \
  mammaprint-h1-l2-tissue-uncapped-a40-s2 mammaprint-h1-l2-tissue-uncapped-a40-s3-r1
```

After verifying all four receipts, run the three-arm comparison in an approved CPU allocation with project and MLflow read access. Set `H1_L2_TISSUE_DIR` to the shared output named by the receipts. Set `MP_ORIGINAL_ROSTER` and `MP_ORIGINAL_MAPPING` to the frozen E90 roster and original mapping, and use existing private directories for `MP_SCRATCH` and `MP_RESULTS`.

```bash
uv run --frozen python -m scripts.ml.run_h1_l2_tile_budget \
  --roster "${MP_ORIGINAL_ROSTER:?}" --mapping "${MP_ORIGINAL_MAPPING:?}" \
  --l2-tissue "${H1_L2_TISSUE_DIR:?}" --scratch "${MP_SCRATCH:?}" \
  --output "${MP_RESULTS:?}/h1-l2-tile-budget.json"
```

The worker selects H-optimus-1 vectors at the original L2 CM5 coordinates. Comparing L1 and L2 under the 3,000-tile cap tests the change in tiling under a common ceiling. Comparing capped and uncapped L2 tests the effect of adding tiles within L2. Tissue area and realized tile counts can differ between L1 and L2 even under the same cap. The aggregate reports tile totals and all three paired contrasts for the original 1,428 training slides. The scorer uses the shared bags, so MLflow split publication can proceed separately.

## 3. E511 independent comparison

E511 is blocked on controlled access and cohort qualification. TJMUCH-MP requires institutional access to both NGDC deposits, OMIX008755 for the assay workbook and OMIX012519 for the H&E archives. Have the data custodian verify assay-to-patient-to-slide linkage and disjointness from every original project split. Before feature generation, verify native pixel pitch, the pyramid transforms and mask registration. Freeze the one-slide-per-patient rule and the common feature-ready roster before accessing assay outcomes. [Access and readiness audit](evidence/e511-tjmuch-readiness-20261207.json)

Recover the original protected freeze and verify its recorded manifest and head-bundle SHA-256 digests before scoring. The freeze location and digest remain unverified in this checkout. Keep the three frozen heads and compare raw L2 CM5 with the H-optimus-1 stacker, then compare the stacker with and without density. The detector uses the in-tumor count at score `>0.548` per successfully sampled cancer mm². The scorer applies `log1p` to this density.

When these gates pass, run the two phases in an approved environment with an existing protected output directory. Set `E511_FREEZE` to the original directory containing `manifest.json` and `three-arm-heads.npz`. The label-free feature NPZ contains `ids` (Unicode opaque IDs), `l2` and `h1` (raw CM5 means with 2,560 and 1,536 columns), `formats` (Unicode), `years` (integer accession years) and `density` (untransformed counts per mm²). The sealed score bundle contains case-level predictions and belongs in the protected directory.

```bash
uv run --frozen python -m scripts.ml.run_e511_independent score \
  --freeze "${E511_FREEZE:?}" --freeze-sha256 "${E511_FREEZE_SHA256:?}" \
  --features "${E511_FEATURES:?}" --features-sha256 "${E511_FEATURES_SHA256:?}" \
  --output "${E511_RESULTS:?}/sealed-scores.npz"
```

Record the score SHA-256 printed by the scorer before the custodian joins outcomes. The outcome NPZ contains `ids` and the signed commercial assay index as `target`. Keep the frozen definition of high risk as index < 0 and audit exact zero separately because the TJMUCH-MP publication groups zero as high risk. The evaluator matches the sealed roster by opaque ID and writes aggregate metrics.

```bash
uv run --frozen python -m scripts.ml.run_e511_independent evaluate \
  --scores "${E511_RESULTS:?}/sealed-scores.npz" --scores-sha256 "${E511_SCORES_SHA256:?}" \
  --outcomes "${E511_OUTCOMES:?}" --outcomes-sha256 "${E511_OUTCOMES_SHA256:?}" \
  --output "${E511_RESULTS:?}/aggregate.json"
```

Report paired ΔAUROC and ΔMAE, results at the frozen cutoffs, and results at matched coverage. To advance a contrast, ΔAUROC must be at least +0.005 with the paired interval above zero. Among patients with index ≤ −0.30, the difference in miss rates and its one-sided 95% upper bound must both be at or below zero. E511 uses independently linked cases.

## 4. E509 larger-window regional pooling

Use the 1,428 original L2 training slide pairs. Compare the raw L2 CM5 ridge with 4-, 8- and 12-step region features, within-slide spatial shuffles and the within-scale K=8 tile-cluster control. Fit PCA, cluster dictionaries, tile scoring heads and any downstream selection inside the original family-excluded partitions. [Full coordinate audit](evidence/e509-full-coordinate-audit-20261207.json)

From the repository root, run the region statistics and pairing tests.

```bash
uv run --frozen --with pytest python -m pytest -q \
  tests/test_p1_region_statistics.py tests/test_audit_e509_p1_pairing.py
```

The Kubas Job `mammaprint-e509-spatial-fit-20261207` in `rationai-jobs-ns` was active at 12:49 UTC on 7 December. [Job status and deployed source receipt](evidence/e509-spatial-fit-running-20261207.json)

Advance a feature block when its nested partial Spearman ρ against the L2 residual reaches 0.20 and exceeds its matched within-slide shuffle. Stop if all three blocks are below 0.15 and none exceeds its shuffle. A selected policy must improve AUROC over the raw L2 CM5 ridge by at least 0.005 with its paired interval above zero, reduce index MAE, and at least match the E36 score stack on both metrics.
