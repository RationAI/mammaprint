# E590 H1 residual90 errors by stratum

E563 fixed the H-optimus-1 L1 CM5 residual90 normalized α=1 ridge as the H1 baseline. Its grouped OOF results are AUROC 0.8579, index MAE 0.1601, 333 wrong signs, 25/246 strong high-risk misses and 13/187 strong low-risk flags. On reused validation they are AUROC 0.8506 and MAE 0.1858. E590 reports these errors in prespecified strata and tests whether they differ between strata. It refits nothing and reads no embeddings. [E590 experiment](../index.html#E590) · [E563 experiment](../index.html#E563) · [E563 aggregate](e563-h1-l1-cm5-residual90-ridge-aggregate-20261210.json)

## Inputs and verification

The Job reads the saved E563 outputs from `mammaprint/magnification-mask-screen/mammaprint-e563-h1-l1-cm5-residual90-ridge-20261210/` on the `projects-rw` claim, mounted read-only. It also reads the pinned development roster (SHA-256 `04c81a81…`) and mapping (SHA-256 `90cfde84…`). The steps run in this order, and any failure stops the Job:

1. `manifest.json` must match the recorded E563 manifest SHA-256 `7486f55ac57a509cf1bbed48b7dbda5d92e5b8d4d5d8242aa0a289353e057d68`. The manifest must bind this roster, this mapping and the frozen head (`e7ececb4…`).
2. `predictions.private.npz` and `pooled-h1_residual90.private.npz` must match the SHA-256 values listed in that manifest. The prediction IDs must be in roster order. The pool's `slide_ids` must equal the roster, and its `counts` must be positive and at most 3,000. The per-slide `counts` must sum to the recorded 5,002,572 residual90 tiles. The pool's `features` are not read.
3. The worker recomputes the full E563 cohort report (`report` in the E563 worker) from the saved scores of all four E563 arms. It must match the recorded aggregate to 1e-10 on both cohorts. The check covers every arm metric, every paired contrast with its CI and the bootstrap draw digest. Counts must match exactly.

## Strata, fixed before outcomes are read

Each stratum uses only label-free fields and is assigned before the index labels are loaded. The output records the SHA-256 of each stratum assignment array.

- **Residual90 CM5 tile-count tertile.** Source: `counts` in the E563 pool, bound by the manifest digest. The cut points c1 and c2 are the 1/3 and 2/3 quantiles (NumPy linear interpolation) of the 1,428 training counts. The tertiles are t1 (count ≤ c1), t2 (c1 < count ≤ c2) and t3 (count > c2). Validation slides use the training cut points.
- **File format (MRXS or TIFF).** This uses the E506 derivation: the extension of the slide path in the pinned mapping, required to sit under the E492 format root for that extension. The training array must reproduce the E492 lock (`format_array_sha256` `baa15ae8…`, 1,198 MRXS and 230 TIFF). [E492 lock](e492-training-source-lock-20261206.json)
- **Accession year.** This is the year prefix of the normalized family, checked against the E492 `accession_year_array_sha256` `0cfdc29f…` (2023/2024/2025/2026 = 266/485/581/96). It is used only as an adjustment block, never as a reported factor.

Test-split rows of the mapping are skipped before their path is read. If any validation path falls outside the E492 roots, validation format is reported as unresolved and its descriptive rows are omitted.

### Blocked factors

Three of the card's five factors have no source that can be pinned with a path and a digest in this Job:

| Factor | Why it is blocked | Unblock with |
| --- | --- | --- |
| Tumour-cell fraction (< 30% vs ≥ 30%, missing as its own row) | E141 and E149 joined the local 2023–26 assay workbook through sealed private files. The E149 code pins the E141 source script (`cb4de519…`) and receipt (`96fc439a…`), but no workbook digest is recorded, and neither the workbook nor the join is in this checkout or at a known PVC path. | A training-only, de-identified fraction table on the PVC with a recorded SHA-256 and a join-coverage receipt. |
| Recorded grade (G1/G2/G3, 618 graded training slides) | The E489 recorded-grade join is a sealed local file with no recorded digest. E544 lists it as still to be located. | The same treatment as tumour-cell fraction, with the 30/454/134 grade counts as a witness. |
| Blur burden tertile within format | The I17 slide metric is not registered. The E473 retained PIQE proxy has a recorded digest (E480 CSV `6eb192b2…`), but it exists only as an E543 in-Job reconstruction from the original tiler output and is not persisted at any path. | Register and compute I17, or persist the E543 reconstruction to the PVC under its recorded digest. |

The blocked factors stay in the multiplicity family, so the Holm correction uses m = 5 even though only two factors are tested now.

## Measurements

For every stratum, the worker reports the E563 `arm_metrics`: AUROC for the assay sign, index MAE, wrong signs, strong high-risk misses (index ≤ −0.30 called low) and strong low-risk flags (index ≥ +0.30 called high), with eligibility counts. It also reports the wrong-sign rate and the two strong-case rates. Each of these five metrics gets a 95% CI. The worker also reports stratum-minus-rest dAUROC and dMAE with paired 95% CIs. All intervals reuse E563's 2,000 sign-stratified normalized-family draws (seed 20261205). A draw is restricted to the stratum's rows and to the remaining rows, and both restrictions keep their multiplicities. Draws in which a stratum lacks a class are counted and excluded.

Any stratum with fewer than 20 slides, or whose complement has fewer than 20, is suppressed, as is a stratum with only one recorded sign. These rules keep every reported stratum too coarse to identify a slide. The aggregate contains no slide identifiers.

## Heterogeneity and flagging

The test uses the primary cohort only: grouped training OOF, 1,428 slides, 1,413 families. Within each tested factor, the statistic is Σ_s (n_s/N)·(m_s − m_pooled)², computed separately for AUROC and for MAE. The null distribution comes from 2,000 permutations with seed 20261205. Families are the exchangeable unit. A family swaps stratum labels only with another family of the same size, so all of a family's slides move together. p = (1 + #{T_perm ≥ T_obs}) / 2,001. Holm adjusts across the five prespecified factors, separately for AUROC and for MAE.

A stratum is flagged for a metric only if two conditions hold. Its stratum-minus-rest CI for that metric must exclude zero, and the factor's Holm-adjusted p for that metric must be below 0.05. E590 is descriptive and makes no go decision. A fix aimed at a flagged stratum must be registered separately and must pass the standard go rule against E563.

The secondary analysis repeats the tile-count permutation test within format × accession-year blocks: a family swaps only with families whose slides share its block pattern. The card asks for this adjustment on tumour-cell fraction and blur. Both are blocked, so it is run on tile count, which may be format-confounded. It is reported without Holm adjustment and is not used for flags.

The reused 304-slide validation cohort in 302 families is reported descriptively for tile-count tertile (with training cut points) and for format. Validation gets no permutation tests and no flags. The 308-slide test split is never opened.

## Submission scope

The submission scope is one CPU Job, `mammaprint-e590-h1-error-strata-20261211`, on Kubas (`kubas-cluster`), namespace `rationai-jobs-ns`. It requests and limits 2 CPUs and 4 GiB RAM and uses no GPU. The Job sets no ephemeral-storage request or limit, no scratch size limit and no deadline. It reads five files from the `projects-rw` claim, mounted read-only: the roster, the mapping, and the three E563 artifacts. Scratch holds only the uv cache and the private stderr. It writes nothing to the PVC and emits aggregate JSON to stdout. A full-size synthetic run of the worker (1,732 slides, 2,000 draws and 2,000 permutations) took about 5 s with a 270 MB peak, so wall time should be dominated by the uv environment setup, roughly 2–5 minutes. Submission requires explicit approval. [Job manifest](e590-h1-error-strata.job.json) · [Worker](../../../scripts/ml/run_e590_h1_error_strata.py) · [Renderer](../../../scripts/ml/render_e590_h1_error_strata_job.py) · [Tests](../../../tests/test_e590_h1_error_strata.py)
