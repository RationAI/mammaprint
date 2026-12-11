# E629 Preregistration — FCOS Mitotic Density Improvements on E563 (Group A3, A4, A2-L1)

- **Date:** 2026-12-11
- **Experiment ID:** `E629`
- **Baseline:** `E563` (`H-optimus-1 L1 CM5 residual90` mean-pooled, fit-only centered-feature-energy normalized ridge, `alpha = 1.0`)
- **Primary cohort:** Original 5-fold family-grouped training OOF (`1,428` slides in `1,413` families, `record_grouped_oof_v1`).
- **Descriptive secondary cohort:** Archived validation (`304` slides in `302` families; plus `303`-slide family-disjoint subset).
- **Test split:** Never listed, referenced or opened. The test FCOS run (`3a6ae288…`) is explicitly rejected by the worker.
- **Metadata policy:** No acquisition metadata (`format` or `year`) in any stacker arm, following `E542` and `E554`.

## Questions and Hypotheses

1. **Baseline on residual90 (`E563 + original FCOS`):** Establish the exact nested linear add-on gain of the existing FCOS CM5 mitotic density (`sample` fields, ~9.7 mm²) on top of `E563` without acquisition covariates.
2. **Area-scaling saturation & unused block fields (Group A3a/b):** Empirically measure nested ΔAUROC, ΔMAE, and `r(log1p(d_budget), log1p(d_all))` across cancer-area budgets `2.5, 5.0, 7.5, 9.7` mm² (from `sample` fields, 5 seeded draws) and `2.5, 5.0, 7.5, 10.0, 12.5, 15.5` mm² (from `sample + 3 seeded 6×6 blocks`, already stored in MLflow). Test whether adding the unused ~6 mm² of block fields (`all_fields_linear`), `block_max_density` hotspot, upper-tail field density (`p90`, `max`), or field-prevalence fractions (`frac_fields_ge1`, `frac_fields_ge2`) beats the original `sample_linear` density.
3. **E613 H1-contribution co-localization (Group A3b):** Join FCOS fields onto `E613` per-tile H1 ridge contributions (`tile-contributions.private.parquet`, exact L1→L0 coordinate box overlap) to measure whether mitotic density is enriched on H1 high-risk-pushing tiles (`effect < 0`) vs low-risk tiles (`effect >= 0`), and whether high-risk-aligned or top-100-aligned mitotic density outperforms whole-tumour density.
4. **L1-sharpness focus filtering & calibration (Group A2-L1):** Join FCOS fields onto already-published `E584` L1 Laplacian-variance tile scores (`configs/data/features/laplacian_variance_l1_cm5_residual90.yaml`) to test dropping the lowest-sharpness 10% or 20% fields per slide (from both numerator and denominator), a fit-fold-only absolute sharpness floor (5th percentile clipped to `[300, 500]`), sharpness-weighted density, and sharpness-calibrated density (`log1p(d) + log1p(sharpness) + interaction`).
5. **Asymmetric & interaction fusion (Group A4):** Test whether replacing linear `w · log1p(d)` with an interaction term (`h1 × z`), one-sided high-density hinges (`max(0, log1p(d) - median_fit)` or `max(0, log1p(d) - q75_fit)`), Gaussian uncertainty gating (`exp(-(h1 / 0.15532)^2) · z`, using the frozen `E490` low-confidence cutoff), or combined uncertainty-gated + Q75 hinge eliminates the `E504`/`E548` directional strong high-risk miss penalty (`index <= -0.30` called `>= 0`) while retaining or increasing ΔAUROC.

## Replay Gate and Go Criteria

- **Gate 0 (Replay):** Refitted `E563` OOF and validation predictions from `pooled-h1_residual90.private.npz` must match stored `predictions.private.npz` and the recorded `E563` aggregate witness (`AUROC 0.8579017264276227`, `MAE 0.16005236776139636`, `25` strong high-risk misses) within `1e-10`, and every slide's FCOS `fields.parquet` + `detections.parquet` must reproduce `summary.parquet` `positives` and `cancer_mm2` exactly.
- **Primary decision rule (per candidate arm on grouped OOF):**
  - Paired family bootstrap (`2,000` draws, seed `20261205`) ΔAUROC vs `E563` `>= +0.005` with 95% CI lower bound `> 0`,
  - Index MAE not worse (`ΔMAE <= 0`),
  - Strong high-risk misses (`index <= -0.30` called `>= 0`) **not increased** (`<= 25` on OOF, `introduced <= corrected`),
  - Report matched `662/1428` answer coverage agreement and missed strong high-risk count alongside descriptive validation (`304` and family-disjoint `303`).

## Artifacts and Lineage

- **Worker:** `scripts/ml/run_e629_fcos_group_a_analysis.py`
- **Renderer:** `scripts/ml/render_e629_fcos_group_a_job.py`
- **Job manifest:** `outputs/experiment-overview/evidence/e629-fcos-group-a-analysis.job.json`
- **Cluster target:** `kubas-cluster`, namespace `rationai-jobs-ns`, 4 CPU / 12 GiB RAM (requests == limits, no ephemeral-storage limit, no scratch sizeLimit, no deadline).
