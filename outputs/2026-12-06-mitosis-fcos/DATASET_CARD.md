# Dataset card: mitotic density (FCOS-x101, CM5, L0)

Config: [`configs/data/features/mitosis_fcos_x101.yaml`](../../configs/data/features/mitosis_fcos_x101.yaml) · Pre-registration: [preregistration.md](preregistration.md) · Built 2026-12-06

## Summary

Automated mitotic-figure counts per mm² of tumour for every **training** slide in the CM5 selection (1,428 slides). Each slide gets about 10 mm² of randomly sampled tumour fields plus 3 contiguous hotspot blocks, all read at the scanner's native resolution. The detector is the MIDOG++ FCOS with a ResNeXt101 backbone, frozen and unmodified. **Validation and test slides were not processed.**

## Contents

| File | Grain | Where |
|---|---|---|
| `full-summary.parquet` | 1 row per slide (1,428) | local, this folder (SHA-256 `0e40f2ff…f358`) |
| `slides/<id>/fields.parquet` | 1 row per field (~230–260 per slide) | MLflow, 32 shard runs listed in the config |
| `slides/<id>/detections.parquet` | 1 row per candidate, score ≥ 0.2 | MLflow |
| `slides/<id>/overlays/*.jpg` | 2 annotated fields per slide | MLflow |

**Per-slide columns (`full-summary.parquet`)**

| Column | Meaning |
|---|---|
| `density_per_mm2` | **Primary feature.** Mitoses (score > 0.548, centre inside tumour) in the sampled fields ÷ tumour mm² of those fields |
| `block_max_density_per_mm2` | Highest density among the 3 hotspot blocks (~2.2 mm² each) |
| `sample_mitoses`, `sample_cancer_mm2`, `sample_fields` | Numerator, denominator and number of fields behind the density |
| `fields`, `unreadable_fields` | Fields run (sample + blocks); fields skipped because the image region was corrupt |
| `candidates` | All detections ≥ 0.2, inside or outside tumour |
| `mpp0` | Level-0 resolution, µm/px (0.234–0.243) |
| `label_counts` | Detector class labels (always class 1 so far) |
| `prepare_s`, `wait_s`, `gpu_s`, `seconds` | Runtime diagnostics |

**Per-field and per-detection extras.**
- **Fields:** each field also stores its tumour fraction at heatmap cutoffs 0.3 / 0.5 / 0.7 (`cancer_fraction_p30`, `cancer_fraction`, `cancer_fraction_p70`).
- **Detections:** each detection stores the raw heatmap value at its centre (`cancer_value`, 0–255).
- **Re-counting:** detections can be recounted at any score ≥ 0.2 or any tumour cutoff without rerunning. Which fields were sampled is fixed by the 0.5 cutoff.

## Generation

| Step | Detail |
|---|---|
| Slides | CM5 frozen selection run `6d2c5bc4…` (digest `aa2737f2…`), `split == train`, ≥ 1 CM5 tile |
| Tumour mask | CM5 cancer heatmaps, run `70b1c915…`; pixel ≥ 128 means probability > 0.5 |
| Fields | 1024 × 1024 L0 cells (≈ 248 µm) on a slide-aligned grid, eligible if ≥ 50% tumour |
| Sampling | Seeded random eligible fields totalling ~10 mm², plus 3 seeded 6 × 6 field blocks |
| Detector | `FCOS_x101.ckpt` (jonas-amme/FCOS_Inference_CLI v1.0.0, MIT), SHA-256 `11d57340…c33e`, byte-identical to the MIDOG25 reference; loaded strictly |
| Parity | Reproduces the MIDOG25 reference fixture: 26 / 26 positives, scores within 0.003 ([parity.md](parity.md)) |
| Compute | 32 shards on ≤ 4 A40s, ~18–22 s per slide (GPU-bound), 2 h 45 min wall time, 2026-12-06 |
| Code | Commit `e7b1827` plus worker `preprocessing/mitosis_fcos.py` (SHA-256 prefix `d6cf2ca0…`, uncommitted at the time of the run) |

## Distribution (1,428 slides)

Density per mm² of tumour: median 0.63, IQR 0.31–1.44, mean 1.17, max 12.7. The distribution is right-skewed, so use `log1p(density)`.

No slide failed. 82 fields on 23 slides were unreadable because of corrupt level-0 data (`ZIPDecode`); they were excluded from both numerator and denominator.

## Validation

**Positive control (pre-registered, passed).** On the 618 training slides with a recorded overall grade (2025–26 workbook; G1 30, G2 454, G3 134), Spearman ρ(density, grade) = **0.245**, 95% bootstrap CI **[0.170, 0.318]**.

| Grade | n | Median density /mm² | IQR | Mean |
|---|---|---|---|---|
| G1 | 30 | 0.52 | 0.24–0.81 | 0.60 |
| G2 | 454 | 0.58 | 0.31–1.22 | 0.91 |
| G3 | 134 | 1.11 | 0.52–2.33 | 1.74 |

- Kruskal–Wallis p = 4.5 × 10⁻⁹.
- G3 > G2: p = 2.7 × 10⁻⁹.
- G2 > G1: p = 0.09 (only 29 G1 slides).
- Block-max density vs grade: ρ = 0.21.

The Kruskal–Wallis, G3 > G2, G2 > G1 and block-max figures come from the first run of the join (614 slides). They were not recomputed after the corrected join added 4 graded slides.

**MammaPrint test (step 3, pre-registered, GO).** +0.008 grouped-OOF AUROC over the reference ridge, 95% CI [+0.003, +0.014]. See [step3-results.md](step3-results.md).

**Detector precision on our slides (smoke sample, 34 counted detections).**
- One human rater gave 0.53. Three AI raters gave 0.91 on majority vote; they are lenient, and their agreement with the human was fair (κ ≈ 0.4 on decisive calls).
- Human-rated false positives cluster by slide.
- Expect a substantial, slide-dependent false-positive floor.

## Known limitations

- **Grade join (verified).**
  - Slides are matched by ID format: workbook record `2025/4360` ↔ slide `P2025_04360`.
  - 668 of 677 training slides from 2025–26 matched.
  - Every match was checked against the MammaPrint index, within 10⁻³: 663 of 663 single records agree.
  - The 5 duplicate records that hit training slides were resolved by keeping the row whose index matches.
  - Slides with a rank suffix (e.g. `-1`) are not joined.
- **Training data only.** The validation and test sets are spent for model selection, so any gain in MammaPrint prediction must be confirmed externally. **Only TJMUCH can do that**, provided its WSIs are scanned at about 40× (~0.25 µm/px). UChicago provides only pre-cut tiles at about 1 µm/px, which is too coarse for this detector.
- **Domain shift.** The detector was trained on MIDOG++. Its precision here is uncertain, may differ by scanner (MRXS vs TIFF) or year, and no expert labels exist yet.
- **Not a pathologist count.** This is random-field density, not the 10-HPF hotspot count used in Nottingham grading. The block maximum only approximates a hotspot count.
- **Partial tumour masking.** The mask is a coarse heatmap (L3-derived, ~217 µm stride), so field borders can include stroma.

## Intended use

- **Intended:** one covariate in the pre-registered test (step 3). That test is the partial association with the MammaPrint index beyond the reference ridge's grouped out-of-fold prediction, and ΔAUROC ≥ +0.005 with CI > 0.
- **Not intended:** clinical use, or tuning a threshold against MammaPrint outside nested cross-validation.
