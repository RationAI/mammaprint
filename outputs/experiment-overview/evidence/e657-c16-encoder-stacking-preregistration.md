# E657 — Full-rank and PCA encoder stacks for the C16 PANTHER model

The validation-selected [E636](../index.html#E636) configuration combines H-optimus-1, epithelial-weighted C16 PANTHER, and the FCOS mitotic-density interaction. It reached 0.86975 grouped out-of-fold AUROC and 0.86331 archived validation AUROC. [E632](../index.html#E632) tested Virchow2 with C24 PANTHER and linear FCOS and found no clear gain over H-optimus-1. [E656](../index.html#E656) found that full-rank stacking accounted for most of the TIFF AUROC gain at the slide-mean stage. E657 tests the combination at the C16 stage.

## Matched model arms

| Slide representation | H-optimus-1 only | Virchow2 only | 50:50 stack |
|---|---|---|---|
| Full-rank epithelial mean and C16 PANTHER | E636 replay and primary comparator | Encoder control | Primary challenger |
| Same representation with 256 slide PCA components per encoder | Projection control | Projection control | PCA challenger |

Fit the two C16 tile codebooks separately on the same deterministic tile subsamples from each fitting set. Retain the original E636 tile PCA64 and diagonal mixture settings, the aligned L1 CM5 Residual90 coordinates, and the E636 epithelial overlap weights. Take weights from the pinned H-optimus-1 parent bags and attach them to Virchow2 by exact tile-coordinate equality. Combine complete slide-level blocks after pooling. Scale both encoder blocks by centered energy in the fit partition and use 50:50 weights for both stacks.

Fit the additional, unwhitened slide PCA separately per encoder on the outer fitting slides. Fit the alpha-1 ridge and the same FCOS interaction for every arm with the pinned density inputs. Estimate the FCOS coefficients with family-grouped inner out-of-fold ridge scores, holding the outer-fit representation fixed as in E636. The same outer-fit representation rule applies to the extra slide PCA. Each assessed fold remains outside its entire model fit.

## Evaluation

- **Primary** — Full-rank stack versus full-rank H-optimus-1 on the original five grouped folds across 1,428 development-training slides. Consider advancement only if paired AUROC improves by at least 0.005 with a 95% interval wholly above zero, index MAE does not increase, and strong high-risk misses do not increase.
- **Secondary** — Compare the PCA stack directly with the full-rank stack and the two PCA controls. Report all prespecified contrasts on grouped OOF, reused validation (304 slides), and the locked E656 transfer partition (1,198 MRXS fitting slides, 230 TIFF assessment slides). Use accession-family-purged fits in all cohorts and the original 2,000 paired family-bootstrap draws. Report AUROC, index MAE, and wrong signs and strong high-risk misses at zero. The test archives are excluded.
- Reconstruct the E636 full-rank H-optimus-1 arm on grouped OOF and validation. Require matching AUROC and sign-based metrics to 1e-10, and use the E649 bounds of 1e-6 for index MAE and 1e-4 for FCOS interaction coefficients. Verify the matched development archive inventories, residual tile witnesses and paired bootstrap digests.

## Prepared workload

The [local manifest](e657-c16-encoder-stacking.job.json) targets one CPU pod on Kubas in `rationai-jobs-ns`, with 4 CPUs and 16 GiB RAM. It uses the node from the bounded E649 replay to reduce numerical drift. It reads the pinned development archives, roster, labels, and FCOS feature receipts, and reports aggregate metrics to stdout. The paired bags are streamed in two passes and kept in scratch only while reading them. The workload is prepared pending explicit submission approval.

## Retry

The approved first attempt scored all partitions and exited at verification before publishing metrics. Its log exposes the stage only. The [prepared retry](e657-c16-encoder-stacking-r1.job.json) verifies the cohort counts and bootstrap draws before reading the tile archives. It reports the archived replay status, metric differences, and per-fold coefficient differences alongside the contrasts against the concurrently fit H-optimus-1 arm. If the replay falls outside the original bounds, the paired results are diagnostic and the stack is ineligible for advancement. The retry uses the same inputs, fit procedure, model arms, and resources.
