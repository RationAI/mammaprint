# E574 Preregistration — Epithelium-Restricted, Dust/Contour/Residual90-Filtered FCOS Density & Exact L0 Focus Filtering on E563

- **Date:** 2026-12-11
- **Experiment ID:** `E574` (implements Group A1 + exact L0 Group A2)
- **Feature dataset card:** `configs/data/features/mitosis_fcos_x101_p24_filtered.yaml` (committed with `<run_id>` placeholders prior to Stage 1 run)
- **Baseline:** `E563` (`H-optimus-1 L1 CM5 residual90` ridge, `alpha = 1.0`, grouped OOF `AUROC 0.85790`, `MAE 0.16005`, `25` strong high-risk misses)
- **Primary cohort:** Original 5-fold family-grouped training OOF (`1,428` slides, `1,413` families).
- **Secondary descriptive cohort:** Reused archived validation (`304` slides, `302` families; plus `303`-slide family-disjoint sensitivity).
- **Test split:** Never listed, referenced or opened.
- **Metadata policy:** No acquisition metadata (`format` or `year`) in any stacker arm, following `E542` and `E554`.

## Two-Stage Pipeline & Human Precision Gate

### Stage 1 — Sharded Label-Blind Candidate Filtering & L0 Sharpness (8 CPU Jobs)
- **Worker:** `scripts/ml/run_e574_fcos_p24_filter_shards.py`
- **Renderer / Manifest:** `scripts/ml/render_e574_fcos_p24_filter_jobs.py` → `outputs/experiment-overview/evidence/e574-fcos-p24-filter-shards.jobs.json`
- **Resources:** 8 shards × (8 CPU, 12 GiB RAM, requests == limits, no ephemeral-storage limits, no scratch sizeLimit, no deadline), `kubas-cluster`, namespace `rationai-jobs-ns`.
- **Operations per slide (no detector rerun, no labels):**
  1. Verify original FCOS `fields.parquet` + `detections.parquet` reproduce `summary.parquet` `positives` and `cancer_mm2` exactly.
  2. Open WSI at native L0 (`FreshReader` reopen-on-decode-error pattern from `E613`), frozen CM5 cancer heatmap, production residual QC mask (`ResidualArtifactsAndCoverage_coverage_mask_<tiff>`), and production epithelium heatmap (`epithelium_onnx_masks/<tiff>`), checking aspect ratio (`<= 0.02`) and physical-pitch fallback explicitly.
  3. On every readable FCOS field (`sample` and `block`): measure `residual_clean_fraction` (fields with `<= 0.90` leave both numerator and denominator), `clean_cancer_mm2`, `epi_gt127_clean_cancer_mm2` (`p > 0.5`), `epi_nonzero_clean_cancer_mm2`, and exact L0 Laplacian variance (`laplacian_variance_l0`, `gray_mean_l0`, BT.601 ksize-1 parity with `E584`).
  4. On every stored candidate (`score >= 0.2`): extract centered `30 × 30 px` L0 RGB ROI and record P24 carbon-dust RGB sums (`roi_mean_rgb_sum > 40` and `otsu_fg_mean_rgb_sum > 40`), Otsu largest dark-object contour area (`>= 3 px`), residual-clean center (`== 0`), and epithelium overlap (`p > 0.5` and `!= 0`).
  5. Export a deterministic blinded subset of `128 × 128 px` L0 crops stratified across `kept_all`, `dropped_epithelium_only`, `dropped_dust_or_contour`, and `dropped_residual` for the mandatory human precision gate.

### Mandatory Precision Gate (Between Stage 1 and Stage 2)
- **Tool:** `scripts/ml/build_e574_precision_review_html.py`
- Render the standalone blinded HTML review packet (up to 50 crops per bucket, fully blinded order and IDs) and score human ratings (`mitosis`, `non_mitosis`, `unsure`).
- **Gate requirement:** `kept_all` human precision must exceed dropped-candidate precision (`one-sided Fisher p < 0.05`) before unlocking Stage 2 submission.

### Stage 2 — Nested E563 Evaluation & Ablations (1 CPU Job, Draft Until Published)
- **Worker:** `scripts/ml/run_e574_p24_mitosis_eval.py`
- **Renderer / Draft Manifest:** `scripts/ml/render_e574_p24_mitosis_eval_job.py` → `outputs/experiment-overview/evidence/e574-p24-mitosis-eval.job.json` (draft with `input-cards-published: "false"`; re-render with `--require-published` after Stage-1 verification and precision gate).
- **Arms evaluated in nested 5-fold grouped OOF (and descriptive validation):**
  1. `e563_baseline` (exact replay gate `<= 1e-10`)
  2. `fcos_unfiltered` (attribution control: original FCOS CM5 density)
  3. `fcos_residual90_only`
  4. `fcos_artefact_filtered` (`residual90 + P24 dust + Otsu contour`, **no epithelium filter** — required ablation)
  5. `fcos_p24_full` (`residual90 + P24 dust + Otsu contour + epithelium p > 0.5`, divided by clean epithelial tumour mm² — **primary E574 arm**)
  6. `fcos_p24_full_on_clean_tumour` (denominator sensitivity: clean CM5 tumour mm²)
  7. `fcos_p24_full_nonzero_epi` (epithelium threshold sensitivity: `!= 0`)
  8. `fcos_l0_focus_drop10` (Group A2 exact L0 bottom-10% sharpest field drop per slide)
  9. `fcos_l0_focus_within_format` (Group A2 exact L0 fit-fold within-format 10th-percentile sharpness floor)
  10. `fcos_p24_plus_l0_focus` (combined A1 + A2)
  11. `fcos_p24_all_fields` (combined A1 + A3 `sample + 3 blocks`)
  12. `fcos_p24_uncertainty_gated` & `fcos_p24_hinge_q75` (combined A1 + A4 asymmetric fusion)

## Go Rule (Primary `fcos_p24_full` on `grouped_oof_1428` vs `E563`)
- Paired family bootstrap (`2,000` draws, seed `20261205`) `ΔAUROC >= +0.005` with 95% CI lower bound `> 0`,
- `ΔMAE <= 0` (not worse than `E563`),
- `strong_high_risk_misses <= 25` (not increased over `E563`),
- Positive control (offline join against the 618 graded training slides if workbook not mounted on cluster): Spearman `ρ >= 0.245`.
