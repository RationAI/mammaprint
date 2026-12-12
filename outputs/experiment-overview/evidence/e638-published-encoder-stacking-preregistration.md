# E638: Cross-encoder stacking and PCA-projection ablation on published L1 CM5 Residual90 encoders

## Motivation

Prior stacking of H-optimus-1 with Virchow2 at score level ([E497](../index.html#E497)), two-kernel feature level ([E498](../index.html#E498)), and PANTHER C=24 level ([E632](../index.html#E632)) did not improve over H-optimus-1 alone because Virchow2 is 0.016 AUROC weaker and shares 82.6% of H-optimus-1's sign errors. Two questions remain open on the already-published L1 CM5 encoders before the new encoders ([E549](../index.html#E549), [E550](../index.html#E550), [E573](../index.html#E573)) finish:

1. Does projecting each encoder to a lower dimension (fit-only PCA to 256D or 512D) before concatenating outperform full-rank energy-normalized weighted kernel ridge?
2. Does H-optimus-0 (published in [E90](../index.html#E90), never evaluated on Residual90 or stacked with H-optimus-1/Virchow2) have lower error overlap or add complementary signal in a 2- or 3-encoder stack?

## Inputs and Test-Leakage Controls

- **H-optimus-1 Residual90** (`configs/data/embedded/cancer_mask_5_qc_residual90_h_optimus_1/l1.yaml`): mounted read-only from the verified E563 pooled artifact (`pooled-h1_residual90.private.npz`, bound to `e563` `manifest_sha256`), replayed to `1e-10` tolerance.
- **Virchow2 Residual90** (`configs/data/embedded/cancer_mask_5_qc_residual90/l1.yaml`): mounted read-only from the verified E563 pooled artifact (`pooled-virchow2_residual90.private.npz`), replayed to `1e-10` tolerance.
- **H-optimus-0** (`configs/data/embedded/cancer_mask_5_h_optimus_0/l1.yaml`): published development `train` and `val` MLflow splits streamed and filtered in memory to `residual_overlap > 0.90`, with per-slide tile counts and per-split coordinate SHA-256 verified against the E562/E563 residual90 witness (4,132,220 train and 870,352 val tiles).
- **Zero test access**: only development `train` (1,428 slides, 1,413 families) and `val` (304 slides) splits are listed; test URIs and `<run_id>` placeholders are refused.

## Arms and Controls

Primary selection cohort: `record_grouped_oof_v1` (1,428 slides, 5 original folds with normalized accession-family exclusion). Descriptive secondary cohorts: `validation_304` (overlapping families excluded from fit), `mrxs_fit_tiff_230` (E531), `accession_2025_581` (E526).

- Standalone controls: `h1_residual90` (E563 baseline), `virchow2_residual90`, `h0_residual90`.
- Single-encoder projection controls: `h1_pca256_only`, `h1_pca512_only` (fit-only PCA).
- H1 + Virchow2: `h1_v2_nested_kernel` (inner-fold weight selection), `h1_v2_pca256_equal_concat`, `h1_v2_pca512_equal_concat`, `h1_v2_score_stack`.
- H1 + H0: `h1_h0_nested_kernel`, `h1_h0_pca256_equal_concat`.
- 3-encoder stack: `h1_h0_v2_nested_simplex_kernel`, `h1_h0_v2_score_stack`.
- Pairwise error-overlap & oracle union tables: `(h1, v2)`, `(h1, h0)`, `(h0, v2)`.

## Advancement Rule

Paired normalized-family bootstrap (2,000 draws, seed `20261205`). Advance an arm over E563 only if primary `grouped_oof_1428` paired $\Delta\text{AUROC} \ge +0.005$ with 95% CI lower bound $> 0$ and paired $\Delta\text{MAE}$ 95% CI upper bound $\le 0$. Any net increase in strong high-risk misses ($\text{index} \le -0.30$ called low risk at zero) is flagged.

## Intended CPU Job

- **Job name:** `mammaprint-e638-published-encoder-stacking-20261212`
- **Target:** `kubas-cluster`, namespace `rationai-jobs-ns`
- **Resources:** 4 CPU, 12 GiB RAM (requests = limits; no ephemeral-storage, no scratch limit, no deadline)
- **Status:** Submission-ready (`prepared`); not submitted.
