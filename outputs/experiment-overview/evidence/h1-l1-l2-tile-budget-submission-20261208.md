# H-optimus-1 L1/L2 CM5 tile-budget submission review

Blocked before manifest approval. The existing shard 2 Job `mammaprint-h1-l2-tissue-uncapped-a40-s2`, UID `1d0c3d8f-cd4c-4a89-aed8-f66addabd3db`, has one failed pod. The owned container terminated `OOMKilled` with exit 137 at 08:08:07 UTC on 8 December 2026. A read-only Kubas query showed shard 0, shard 1 and shard 3 retry ready. The four verified successful shard receipts are unavailable. [Producer](../index.html#OPTIMUS-L2-TISSUE-UNCAPPED)

## Intended CPU job

| Item | Scope |
|---|---|
| Target | `kubas-cluster` / `rationai-jobs-ns`. Proposed name `mammaprint-h1-l1-l2-tile-budget-20261208`. |
| Comparator | Published H-optimus-1 L1 CM5 at up to 3,000 tiles, L2 CM5 at up to 3,000, and uncapped L2 CM5. Use deterministic cap sampling, 1,536-wide mean embeddings and normalized ridge α=1 for all three arms. |
| Cohort | 1,428 original training slides, 1,413 normalized families and the same five family-excluded folds. Validation and test feature values stay outside the fit. |
| Allocation | Four CPUs for the scorer’s existing BLAS cap. RAM and the final Job manifest await sizing from the largest completed training bag. Keep pod-local scratch without explicit ephemeral storage resources, disk size cap or execution deadline. |
| Inputs and outputs | Read-only original roster and mapping, exact E90/E492/E508/E503 source witnesses, E537 geometry via the two E538-verified tiler files, and the shared tissue archive with four verified receipts. Persist aggregate metrics and input hashes only. |

## Checks before approval

Verify the shared receipts against the successful Job identities, finished MLflow receipts and the frozen 2,042-stem roster. Confirm every shared Parquet exists. Derive and verify canonical E537 coordinate hashes from the exact production tiler inputs, then reproduce E90 aggregate and E503 rowwise L1 results before decoding H1 L2 vectors. The E538 result verifies tiler custody and geometry parity. It does not establish H1 extraction completion or scorer memory on the final inventory. E537 geometry can be transported without reopening the original Virchow2 embedding archive.

After the receipts and memory sizing are available, render the exact CPU manifest for approval. The scorer reports paired AUROC and MAE with whole-family bootstrap intervals, tile counts, and strong high-risk misses. [Scoring protocol](h1-l1-l2-tile-budget-readiness-20261207.md) · [E537 route and exact witnesses](h1-l1-l2-tile-budget-e537-route-20261207.md) · [E538 geometry parity](../index.html#E538)
