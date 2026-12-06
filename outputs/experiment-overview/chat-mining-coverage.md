# Chat-mining coverage of the experiment register

This file records how the register was checked against the Claude Code conversations for this project (6 December 2026). Every experiment that a conversation ran, submitted, prepared, blocked or accepted as a next step was matched to a register record. Missing records were added, and records that lacked their reasoning, run links or decision were updated through `scripts/ml/experiment_overview.py`. Updated records carry a paragraph starting with "From the Claude sessions:" in their outcome.

## Scope

- Mined: all 32 top-level Claude Code transcripts recorded for this repository (July 22 to December 6, 2026), the two July–August transcripts from the breast-cancer repository that produced the cancer-mask heatmaps, and the final reports of their subagents. Forked conversations were de-duplicated by message. Five transcripts are API-error stubs and one is git help; they contain no experiments.
- Deterministic check: every MLflow run URL in the raw transcripts was compared with the register. Fourteen runs were missing before this pass, and all fourteen are now tracked.
- Not mined: Codex conversations and Claude conversations that are no longer stored locally (for example, sessions between 9 September and 21 November). Output folders from that period without a register record include `qc-artifact-audit-20261102`, `l3-mean-regression-error-buckets-20261117`, `explanation-submission-20261117`, `exact-mean-submission-20261119` and `optimus-h0-a40-20261130`.
- Excluded: brainstorm or idea lists that were never accepted or run, such as literature-review proposal menus, multiscale proposals P3–P6, TIGER zero-shot, the CPMP checkpoint, and clean-crop or pathologist labelling. Also excluded were code review, refactoring and git help with no experimental result.

## Candidates and their register records

| Date | Sessions | Experiment found in chat | Action | Register record |
|---|---|---|---|---|
| 2026-07-23 | 6c0e532f | Prefer QC-resampled TIFF copies over original MRXS slides in the data mapping | added | [MP-QC-TIFF-DATA-MAPPING](index.html#MP-QC-TIFF-DATA-MAPPING) |
| 2026-07-27 | d33c31b4, 27d40a80 | Tissue-only L1–L5 tiling and Virchow2 embedding jobs (feat/tiling-values) | added | [MP-TISSUE-L1-L5-TILING-EMBED](index.html#MP-TISSUE-L1-L5-TILING-EMBED) |
| 2026-07-30 | 6dfbe5df, 87210795, 27d40a80, f6cd6d4d | July pilot MIL sweep: linear head on tissue-only Virchow2, loss × aggregator × level (L3–L5) | added | [MP-JUL-PILOT-MIL-SWEEP](index.html#MP-JUL-PILOT-MIL-SWEEP) |
| 2026-08-01 | 27d40a80, f6cd6d4d | SpatialTransformerMIL: 2D sinusoidal positional encoding from tile coordinates at L3 | added | [MP-L3-SPATIAL-TRANSFORMER-MIL](index.html#MP-L3-SPATIAL-TRANSFORMER-MIL) |
| 2026-08-01 | 27d40a80, f6cd6d4d | TransformerMIL aggregator sweep at L3 (CLS token, no positional encoding), 3 losses × 2 heads | added | [MP-L3-TRANSFORMER-MIL-SWEEP](index.html#MP-L3-TRANSFORMER-MIL-SWEEP) |
| 2026-08-03 | f6cd6d4d | Re-run failed post-fit test inference into the same MLflow run (resume_test) | added | [MP-RESUME-TEST-INFERENCE](index.html#MP-RESUME-TEST-INFERENCE) |
| 2026-08-11 | bc-3216b726, bc-9da8cb02 | Virchow2 carcinoma heatmap prediction on MammaPrint tilings (cancer-mask producer debugging) | added | [MP-CANCER-HEATMAP-PRODUCER-DEBUG](index.html#MP-CANCER-HEATMAP-PRODUCER-DEBUG) |
| 2026-08-19 | df18149e | Branch review smoke test: tile-count-weighted epoch metrics and attention-only final transformer layer | added | [MP-METRIC-WEIGHTING-FIX](index.html#MP-METRIC-WEIGHTING-FIX) |
| 2026-09-08 | af12032e | Training data-loader benchmark (per-slide parquet read cost) | added | [MP-DATALOADER-BENCHMARK](index.html#MP-DATALOADER-BENCHMARK) |
| 2026-10-17 | 23c2ff98, b2be3265, def135d7 | Historical seeds 0-2 MIL sweep in MLflow experiment 3 (mask x level x aggregator x head x objective) | added | [MP-SWEEP-OCT17-SEEDS](index.html#MP-SWEEP-OCT17-SEEDS) |
| 2026-11-15 | 23c2ff98, b2be3265, 89b91e3c | GPU QC retraining: uniform90 / residual90 tile selection for L2 linear MIL (Nov 15) | added | [MP-QC-GPU-RETRAIN-NOV15](index.html#MP-QC-GPU-RETRAIN-NOV15) |
| 2026-11-22 | 23c2ff98, b2be3265 | Diagnose CM5-L2-Lin-Attn-Reg-s2: attention collapses to a mean-pooled linear probe; seed-selection optimism | added | [MP-CM5-L2-ATTN-DIAGNOSIS](index.html#MP-CM5-L2-ATTN-DIAGNOSIS) |
| 2026-11-22 | 23c2ff98, b2be3265 | Ensemble of six explained top checkpoints (CM5/EAN5, L2/L3, mean/attention, regression/BCE) | added | [MP-SIX-CHECKPOINT-ENSEMBLE](index.html#MP-SIX-CHECKPOINT-ENSEMBLE) |
| 2026-11-22 | 23c2ff98, b2be3265 | Exact tile-removal counterfactuals on the CM5-L2 attention model (edge/ink, QC, stroma, extreme tiles, mask thresholds) | added | [MP-CM5-L2-TILE-REMOVAL-COUNTERFACTUALS](index.html#MP-CM5-L2-TILE-REMOVAL-COUNTERFACTUALS) |
| 2026-11-22 | 23c2ff98, b2be3265 | Option 2: embed L1 (20x) with no overlap and a per-slide tile cap, then compare L1 vs L2 | reasoning added to | [REF-L1-CM5](index.html#REF-L1-CM5) |
| 2026-11-22 | 23c2ff98, b2be3265 | Option 3: ridge regression on cached per-slide mean/std embeddings as the screening engine | reasoning added to | [REF-L2-CM5](index.html#REF-L2-CM5) |
| 2026-11-22 | 23c2ff98, b2be3265 | Option 4: ABMIL with per-tile projector and fixed training recipe | reasoning added to | [MP-L2-ABMIL-PROJECTION](index.html#MP-L2-ABMIL-PROJECTION) |
| 2026-11-22 | 23c2ff98, b2be3265 | Stain intensity, scan format and assay-year effects on CM5-L2 attention predictions | added | [MP-STAIN-FORMAT-YEAR-EFFECTS](index.html#MP-STAIN-FORMAT-YEAR-EFFECTS) |
| 2026-11-22 | 23c2ff98, b2be3265 | Tile subsampling and overlap sensitivity of the CM5-L2 attention model | added | [MP-CM5-L2-TILE-SUBSAMPLING](index.html#MP-CM5-L2-TILE-SUBSAMPLING) |
| 2026-11-22 | 23c2ff98, b2be3265 | Visual review of 12 badly predicted test slides vs 4 well-predicted controls (CM5-L2 attention model) | added | [MP-CM5-L2-VISUAL-ERROR-REVIEW](index.html#MP-CM5-L2-VISUAL-ERROR-REVIEW) |
| 2026-11-22 | 23c2ff98, b2be3265, 8b0f3013 | K16 semi-NMF concept dictionary and reconstruction for CM5-L2-Lin-Attn-Reg-s2 (MLflow exp 84) | added | [MP-K16-CONCEPT-DICTIONARY](index.html#MP-K16-CONCEPT-DICTIONARY) |
| 2026-11-23 | 73ac2f93 | Original L4/L3/L2 pyramid slide-attention regression MIL (CM5 and EAN5) | added | [MP-PYRAMID-SLIDE-ATTENTION-MIL](index.html#MP-PYRAMID-SLIDE-ATTENTION-MIL) |
| 2026-11-23 | 73ac2f93 | Pyramid slide-attention multiscale regression (L4/L3/L2 anchors), CM5 and EAN5 | merged into | [MP-PYRAMID-SLIDE-ATTENTION-MIL](index.html#MP-PYRAMID-SLIDE-ATTENTION-MIL) |
| 2026-11-27 | 73ac2f93 | L4/L3/L2 multiscale MIL comparison matrix: confounds found in the multi-scale inventory | reasoning added to | [MP-MULTISCALE-MIG24](index.html#MP-MULTISCALE-MIG24) |
| 2026-12-01 | a0b63ce6 | Label workbook coverage, clinical-variable availability and grouping-key audit | added | [MP-LABEL-WORKBOOK-AUDIT](index.html#MP-LABEL-WORKBOOK-AUDIT) |
| 2026-12-02 | a0b63ce6 | Label drift by assay year, in-house/sending-lab residual offsets and patient-grouping check | reasoning added to | [MP-DRIFT-GROUPING-AUDIT](index.html#MP-DRIFT-GROUPING-AUDIT) |
| 2026-12-02 | a0b63ce6 | Literature best-practices review and repository protocol audit (13 subagent extractions, ranked plan) | added | [MP-LIT-BEST-PRACTICES-REVIEW](index.html#MP-LIT-BEST-PRACTICES-REVIEW) |
| 2026-12-05 | 73ac2f93 | Average predictions over multiple sections of the same accession | reasoning added to | [E142](index.html#E142) |
| 2026-12-05 | 73ac2f93 | Cluster-conditional (MoSPR-style) deviations alongside the L2 CM5 mean ridge | reasoning added to | [E145](index.html#E145) |
| 2026-12-05 | 73ac2f93 | Cross-scale redundancy diagnostic on cached L1/L2/L4 slide means | reasoning added to | [MP-MULTISCALE-REDUNDANCY](index.html#MP-MULTISCALE-REDUNDANCY) |
| 2026-12-05 | 73ac2f93 | Cross-tab of the 39 persistent strong-index wrong signs against case metadata | reasoning added to | [E141](index.html#E141) |
| 2026-12-05 | 73ac2f93 | H-optimus-0/1 encoder benchmark (E90): prior expectation and transport readout | reasoning added to | [E90](index.html#E90) |
| 2026-12-05 | 73ac2f93 | L2 2×2 neighbourhood MIL: field-of-view critique | reasoning added to | [MP-L2-2X2-LINEAR](index.html#MP-L2-2X2-LINEAR) |
| 2026-12-05 | 73ac2f93 | L3 2×2 neighbourhood MIL: field-of-view critique | reasoning added to | [MP-L3-2X2-LINEAR](index.html#MP-L3-2X2-LINEAR) |
| 2026-12-05 | 73ac2f93 | Lab-aware calibration with leave-lab-out folds | reasoning added to | [E143](index.html#E143) |
| 2026-12-05 | 73ac2f93 | Nested block-weight ridge over L1–L4 CM5 slide means (linear multi-scale ceiling) | reasoning added to | [MP-MULTISCALE-BLOCK-RIDGE](index.html#MP-MULTISCALE-BLOCK-RIDGE) |
| 2026-12-05 | 73ac2f93 | P1 pseudo-scale region pooling on L2 (context-conditioned means, region heterogeneity, hotspot means) | reasoning added to | [E509](index.html#E509) |
| 2026-12-05 | 73ac2f93 | Pre-registered mitotic density from a frozen detector added to the L2 ridge (proposal from the Dec 5 literature pass) | reasoning added to | [E487](index.html#E487) |
| 2026-12-05 | 73ac2f93 | TJMUCH-MP external cohort accession reconciliation | reasoning added to | [E31](index.html#E31) |
| 2026-12-05 | 73ac2f93 | UChicago Zenodo 7490381 qualification as an external MammaPrint check | added | [MP-UCHICAGO-ZENODO-QUALIFICATION](index.html#MP-UCHICAGO-ZENODO-QUALIFICATION) |
| 2026-12-05 | 73ac2f93, c12349d7, 89b91e3c, fbe99b4a, 8b0f3013 | Historical single-tile baseline run for MP-L2-2X2-LINEAR (L2 gated attention seed 2) | reasoning added to | [MP-L2-2X2-LINEAR](index.html#MP-L2-2X2-LINEAR) |
| 2026-12-05 | 73ac2f93, c12349d7, 89b91e3c, fbe99b4a, 8b0f3013 | Historical single-tile baseline run for MP-L3-2X2-LINEAR (L3 mean pooling seed 1) | reasoning added to | [MP-L3-2X2-LINEAR](index.html#MP-L3-2X2-LINEAR) |
| 2026-12-05 | 73ac2f93, c12349d7, fbe99b4a, 8b0f3013, 89b91e3c | Independent-cohort audit and locked comparison scorer for frozen L1/L2 ridge heads | added | [MP-INDEPENDENT-COHORT-AUDIT](index.html#MP-INDEPENDENT-COHORT-AUDIT) |
| 2026-12-05 | def135d7 | Re-select the historical sweep on validation instead of test; is F1 the right metric? | reasoning added to | [MP-SWEEP-VAL-SELECTION](index.html#MP-SWEEP-VAL-SELECTION) |
| 2026-12-05 | fbe99b4a | 5 Dec trajectory review and steering memo (loop E01-E101 and Dec 3-4 screens vs literature) | added | [MP-TRAJECTORY-REVIEW-DEC05](index.html#MP-TRAJECTORY-REVIEW-DEC05) |
| 2026-12-06 | 78aff086, 8b0f3013, 8c322d0f | Confidence-labelled xOpat tile report for the L2 CM5 ridge on 308 test slides (explain job) | reasoning added to | [E491](index.html#E491) |
| 2026-12-06 | 7959ae8c | Frozen three-arm independent comparison protocol (raw L2 CM5 vs H-optimus-1 vs H-optimus-1 + density) and CPU-only next-step triage | already complete | [E511](index.html#E511) |
| 2026-12-06 | 89b91e3c | Re-read of L1 vs L2 CM5 and GP mask-threshold searches (user doubted L2 CM5 0.5 is optimal) | already complete | [MP-L1245-MASK-SCREEN](index.html#MP-L1245-MASK-SCREEN) |
| 2026-12-06 | 89b91e3c | Selective prediction by ridge margin: coverage-vs-agreement curves on training OOF and frozen thresholds on validation | reasoning added to | [E491](index.html#E491) |
| 2026-12-06 | 89b91e3c, 8b0f3013 | Confidence-labelled bucket HTML report and confident-subset metrics on the 308 test slides (CPU cluster job) | reasoning added to | [E491](index.html#E491) |
| 2026-12-06 | 8b0f3013, 8c322d0f | xOpat ridge tile-evidence report with confidence badges on the 308 test slides (prep, smoke and full CPU jobs) | reasoning added to | [E491](index.html#E491) |
| 2026-12-06 | 8c322d0f | Fold-honest tile-evidence review of misclassified training slides (subagent mask examination) | added | [MP-FOLD-HONEST-TRAIN-ERROR-REVIEW](index.html#MP-FOLD-HONEST-TRAIN-ERROR-REVIEW) |
| 2026-12-06 | 8c322d0f | Per-threshold metrics (accuracy, F1, AUROC, sensitivity/specificity, missed high risk) for full set and three confidence tiers | already complete | [E491](index.html#E491) |
| 2026-12-06 | 8db0cbcb | Grade on the ridge's low-confidence slides (/pred/ < 0.155) | already complete | [E490](index.html#E490) |
| 2026-12-06 | 8db0cbcb | Identify Buchta's BRC grading model and audit his MammaPrint comparison | reasoning added to | [E488](index.html#E488) |
| 2026-12-06 | 8db0cbcb | Recorded-grade gate on the L2 CM5 ridge (618 graded training slides) | already complete | [E489](index.html#E489) |
| 2026-12-06 | 8db0cbcb, c12349d7 | FCOS mitosis detector smoke run (10 slides) before the full mitotic-density job | reasoning added to | [MP-L0-FCOS-MITOSIS-PRODUCTION](index.html#MP-L0-FCOS-MITOSIS-PRODUCTION) |
| 2026-12-06 | c12349d7 | AI-subagent rating of FCOS smoke detections (65 crops, 3 blinded raters) | added | [MP-FCOS-SMOKE-AI-RATERS](index.html#MP-FCOS-SMOKE-AI-RATERS) |
| 2026-12-06 | c12349d7 | FCOS-x101 mitosis detector weight check and CPU parity against the MIDOG25 reference | reasoning added to | [MP-L0-FCOS-MITOSIS-PRODUCTION](index.html#MP-L0-FCOS-MITOSIS-PRODUCTION) |
| 2026-12-06 | c12349d7 | Full FCOS-x101 mitotic density run on all 1,428 training slides | reasoning added to | [MP-L0-FCOS-MITOSIS-PRODUCTION](index.html#MP-L0-FCOS-MITOSIS-PRODUCTION) |
| 2026-12-06 | c12349d7 | Human rater vs AI raters on FCOS smoke detections | added | [MP-FCOS-SMOKE-HUMAN-RATER](index.html#MP-FCOS-SMOKE-HUMAN-RATER) |
| 2026-12-06 | c12349d7 | Mitosis FCOS-x101 smoke job on 10 seeded training slides | reasoning added to | [MP-L0-FCOS-MITOSIS-PRODUCTION](index.html#MP-L0-FCOS-MITOSIS-PRODUCTION) |
| 2026-12-06 | c12349d7 | Mitotic density threshold choice: 0.7 sensitivity, nested threshold search and threshold-free score bands | reasoning added to | [MP-FCOS-MITOSIS-THRESHOLD](index.html#MP-FCOS-MITOSIS-THRESHOLD) |
| 2026-12-06 | c12349d7 | Positive control: mitotic density vs recorded histological grade | reasoning added to | [E487](index.html#E487) |
| 2026-12-06 | c12349d7 | Status check of confidence-report and confidence explain jobs | already tracked in | [E491](index.html#E491) |
| 2026-12-06 | c12349d7 | Step 3: add log1p mitotic density to the reference OOF stacker (pre-registered MammaPrint test) | reasoning added to | [E487](index.html#E487) |
| 2026-12-06 | c12349d7 | Uncapped H-optimus-1 L2 tissue embedding (4 A40 shards) | reasoning added to | [OPTIMUS-L2-TISSUE-UNCAPPED](index.html#OPTIMUS-L2-TISSUE-UNCAPPED) |
| 2026-12-06 | fbe99b4a | 6 Dec review of the experiment register: which experiments improved performance, dataset-card test coverage, attention vs linear | added | [MP-REGISTER-REVIEW-DEC06](index.html#MP-REGISTER-REVIEW-DEC06) |
| 2026-12-06 | fbe99b4a, 08be1067 | Uncapped H-optimus-1 L2 all-tissue embedding in 4 A40 shards | reasoning added to | [OPTIMUS-L2-TISSUE-UNCAPPED](index.html#OPTIMUS-L2-TISSUE-UNCAPPED) |
| 2026-12-06 | fbe99b4a, 08be1067, 7959ae8c | H-optimus-1 L1 MIL arms: CM5 attention, tissue attention, CM5 mean pooling (3 seeds each, MIG 2g.24gb) | reasoning added to | [MP-H1-L1-MIL](index.html#MP-H1-L1-MIL) |

## Provenance by record

<a id="e141"></a>
### E141

- Cross-tab of the 39 persistent strong-index wrong signs against case metadata (sessions 73ac2f93; reasoning added to)

<a id="e142"></a>
### E142

- Average predictions over multiple sections of the same accession (sessions 73ac2f93; reasoning added to)

<a id="e143"></a>
### E143

- Lab-aware calibration with leave-lab-out folds (sessions 73ac2f93; reasoning added to)

<a id="e145"></a>
### E145

- Cluster-conditional (MoSPR-style) deviations alongside the L2 CM5 mean ridge (sessions 73ac2f93; reasoning added to)

<a id="e31"></a>
### E31

- TJMUCH-MP external cohort accession reconciliation (sessions 73ac2f93; reasoning added to)

<a id="e487"></a>
### E487

- Pre-registered mitotic density from a frozen detector added to the L2 ridge (proposal from the Dec 5 literature pass) (sessions 73ac2f93; reasoning added to)
- Positive control: mitotic density vs recorded histological grade (sessions c12349d7; reasoning added to)
- Step 3: add log1p mitotic density to the reference OOF stacker (pre-registered MammaPrint test) (sessions c12349d7; reasoning added to)

<a id="e488"></a>
### E488

- Identify Buchta's BRC grading model and audit his MammaPrint comparison (sessions 8db0cbcb; reasoning added to)

<a id="e491"></a>
### E491

- Confidence-labelled xOpat tile report for the L2 CM5 ridge on 308 test slides (explain job) (sessions 78aff086, 8b0f3013, 8c322d0f; reasoning added to)
- Selective prediction by ridge margin: coverage-vs-agreement curves on training OOF and frozen thresholds on validation (sessions 89b91e3c; reasoning added to)
- Confidence-labelled bucket HTML report and confident-subset metrics on the 308 test slides (CPU cluster job) (sessions 89b91e3c, 8b0f3013; reasoning added to)
- xOpat ridge tile-evidence report with confidence badges on the 308 test slides (prep, smoke and full CPU jobs) (sessions 8b0f3013, 8c322d0f; reasoning added to)
- Status check of confidence-report and confidence explain jobs (sessions c12349d7; already tracked in)

<a id="e509"></a>
### E509

- P1 pseudo-scale region pooling on L2 (context-conditioned means, region heterogeneity, hotspot means) (sessions 73ac2f93; reasoning added to)

<a id="e51"></a>
### E51

- Production CM5 heatmap run pinned to the 11 Aug coordinate-join fix (see MP-CANCER-HEATMAP-PRODUCER-DEBUG) (sessions bc-3216b726, bc-9da8cb02; reasoning added to)

<a id="e90"></a>
### E90

- H-optimus-0/1 encoder benchmark (E90): prior expectation and transport readout (sessions 73ac2f93; reasoning added to)

<a id="mp-cancer-heatmap-producer-debug"></a>
### MP-CANCER-HEATMAP-PRODUCER-DEBUG

- Virchow2 carcinoma heatmap prediction on MammaPrint tilings (cancer-mask producer debugging) (sessions bc-3216b726, bc-9da8cb02; added)

<a id="mp-cm5-l2-attn-diagnosis"></a>
### MP-CM5-L2-ATTN-DIAGNOSIS

- Diagnose CM5-L2-Lin-Attn-Reg-s2: attention collapses to a mean-pooled linear probe; seed-selection optimism (sessions 23c2ff98, b2be3265; added)

<a id="mp-cm5-l2-tile-removal-counterfactuals"></a>
### MP-CM5-L2-TILE-REMOVAL-COUNTERFACTUALS

- Exact tile-removal counterfactuals on the CM5-L2 attention model (edge/ink, QC, stroma, extreme tiles, mask thresholds) (sessions 23c2ff98, b2be3265; added)

<a id="mp-cm5-l2-tile-subsampling"></a>
### MP-CM5-L2-TILE-SUBSAMPLING

- Tile subsampling and overlap sensitivity of the CM5-L2 attention model (sessions 23c2ff98, b2be3265; added)

<a id="mp-cm5-l2-visual-error-review"></a>
### MP-CM5-L2-VISUAL-ERROR-REVIEW

- Visual review of 12 badly predicted test slides vs 4 well-predicted controls (CM5-L2 attention model) (sessions 23c2ff98, b2be3265; added)

<a id="mp-dataloader-benchmark"></a>
### MP-DATALOADER-BENCHMARK

- Training data-loader benchmark (per-slide parquet read cost) (sessions af12032e; added)

<a id="mp-drift-grouping-audit"></a>
### MP-DRIFT-GROUPING-AUDIT

- Label drift by assay year, in-house/sending-lab residual offsets and patient-grouping check (sessions a0b63ce6; reasoning added to)

<a id="mp-fcos-mitosis-threshold"></a>
### MP-FCOS-MITOSIS-THRESHOLD

- Mitotic density threshold choice: 0.7 sensitivity, nested threshold search and threshold-free score bands (sessions c12349d7; reasoning added to)

<a id="mp-fcos-smoke-ai-raters"></a>
### MP-FCOS-SMOKE-AI-RATERS

- AI-subagent rating of FCOS smoke detections (65 crops, 3 blinded raters) (sessions c12349d7; added)

<a id="mp-fcos-smoke-human-rater"></a>
### MP-FCOS-SMOKE-HUMAN-RATER

- Human rater vs AI raters on FCOS smoke detections (sessions c12349d7; added)

<a id="mp-fold-honest-train-error-review"></a>
### MP-FOLD-HONEST-TRAIN-ERROR-REVIEW

- Fold-honest tile-evidence review of misclassified training slides (subagent mask examination) (sessions 8c322d0f; added)

<a id="mp-h1-l1-mil"></a>
### MP-H1-L1-MIL

- H-optimus-1 L1 MIL arms: CM5 attention, tissue attention, CM5 mean pooling (3 seeds each, MIG 2g.24gb) (sessions fbe99b4a, 08be1067, 7959ae8c; reasoning added to)

<a id="mp-independent-cohort-audit"></a>
### MP-INDEPENDENT-COHORT-AUDIT

- Independent-cohort audit and locked comparison scorer for frozen L1/L2 ridge heads (sessions 73ac2f93, c12349d7, fbe99b4a, 8b0f3013, 89b91e3c; added)

<a id="mp-jul-pilot-mil-sweep"></a>
### MP-JUL-PILOT-MIL-SWEEP

- July pilot MIL sweep: linear head on tissue-only Virchow2, loss × aggregator × level (L3–L5) (sessions 6dfbe5df, 87210795, 27d40a80, f6cd6d4d; added)

<a id="mp-k16-concept-dictionary"></a>
### MP-K16-CONCEPT-DICTIONARY

- K16 semi-NMF concept dictionary and reconstruction for CM5-L2-Lin-Attn-Reg-s2 (MLflow exp 84) (sessions 23c2ff98, b2be3265, 8b0f3013; added)

<a id="mp-l0-fcos-mitosis-production"></a>
### MP-L0-FCOS-MITOSIS-PRODUCTION

- FCOS mitosis detector smoke run (10 slides) before the full mitotic-density job (sessions 8db0cbcb, c12349d7; reasoning added to)
- FCOS-x101 mitosis detector weight check and CPU parity against the MIDOG25 reference (sessions c12349d7; reasoning added to)
- Full FCOS-x101 mitotic density run on all 1,428 training slides (sessions c12349d7; reasoning added to)
- Mitosis FCOS-x101 smoke job on 10 seeded training slides (sessions c12349d7; reasoning added to)

<a id="mp-l2-2x2-linear"></a>
### MP-L2-2X2-LINEAR

- L2 2×2 neighbourhood MIL: field-of-view critique (sessions 73ac2f93; reasoning added to)
- Historical single-tile baseline run for MP-L2-2X2-LINEAR (L2 gated attention seed 2) (sessions 73ac2f93, c12349d7, 89b91e3c, fbe99b4a, 8b0f3013; reasoning added to)

<a id="mp-l2-abmil-projection"></a>
### MP-L2-ABMIL-PROJECTION

- Option 4: ABMIL with per-tile projector and fixed training recipe (sessions 23c2ff98, b2be3265; reasoning added to)

<a id="mp-l3-2x2-linear"></a>
### MP-L3-2X2-LINEAR

- L3 2×2 neighbourhood MIL: field-of-view critique (sessions 73ac2f93; reasoning added to)
- Historical single-tile baseline run for MP-L3-2X2-LINEAR (L3 mean pooling seed 1) (sessions 73ac2f93, c12349d7, 89b91e3c, fbe99b4a, 8b0f3013; reasoning added to)

<a id="mp-l3-spatial-transformer-mil"></a>
### MP-L3-SPATIAL-TRANSFORMER-MIL

- SpatialTransformerMIL: 2D sinusoidal positional encoding from tile coordinates at L3 (sessions 27d40a80, f6cd6d4d; added)

<a id="mp-l3-transformer-mil-sweep"></a>
### MP-L3-TRANSFORMER-MIL-SWEEP

- TransformerMIL aggregator sweep at L3 (CLS token, no positional encoding), 3 losses × 2 heads (sessions 27d40a80, f6cd6d4d; added)

<a id="mp-label-workbook-audit"></a>
### MP-LABEL-WORKBOOK-AUDIT

- Label workbook coverage, clinical-variable availability and grouping-key audit (sessions a0b63ce6; added)

<a id="mp-lit-best-practices-review"></a>
### MP-LIT-BEST-PRACTICES-REVIEW

- Literature best-practices review and repository protocol audit (13 subagent extractions, ranked plan) (sessions a0b63ce6; added)

<a id="mp-metric-weighting-fix"></a>
### MP-METRIC-WEIGHTING-FIX

- Branch review smoke test: tile-count-weighted epoch metrics and attention-only final transformer layer (sessions df18149e; added)

<a id="mp-multiscale-block-ridge"></a>
### MP-MULTISCALE-BLOCK-RIDGE

- Nested block-weight ridge over L1–L4 CM5 slide means (linear multi-scale ceiling) (sessions 73ac2f93; reasoning added to)

<a id="mp-multiscale-mig24"></a>
### MP-MULTISCALE-MIG24

- L4/L3/L2 multiscale MIL comparison matrix: confounds found in the multi-scale inventory (sessions 73ac2f93; reasoning added to)

<a id="mp-multiscale-redundancy"></a>
### MP-MULTISCALE-REDUNDANCY

- Cross-scale redundancy diagnostic on cached L1/L2/L4 slide means (sessions 73ac2f93; reasoning added to)

<a id="mp-pyramid-slide-attention-mil"></a>
### MP-PYRAMID-SLIDE-ATTENTION-MIL

- Original L4/L3/L2 pyramid slide-attention regression MIL (CM5 and EAN5) (sessions 73ac2f93; added)
- Pyramid slide-attention multiscale regression (L4/L3/L2 anchors), CM5 and EAN5 (sessions 73ac2f93; merged into)

<a id="mp-qc-gpu-retrain-nov15"></a>
### MP-QC-GPU-RETRAIN-NOV15

- GPU QC retraining: uniform90 / residual90 tile selection for L2 linear MIL (Nov 15) (sessions 23c2ff98, b2be3265, 89b91e3c; added)

<a id="mp-qc-tiff-data-mapping"></a>
### MP-QC-TIFF-DATA-MAPPING

- Prefer QC-resampled TIFF copies over original MRXS slides in the data mapping (sessions 6c0e532f; added)

<a id="mp-register-review-dec06"></a>
### MP-REGISTER-REVIEW-DEC06

- 6 Dec review of the experiment register: which experiments improved performance, dataset-card test coverage, attention vs linear (sessions fbe99b4a; added)

<a id="mp-resume-test-inference"></a>
### MP-RESUME-TEST-INFERENCE

- Re-run failed post-fit test inference into the same MLflow run (resume_test) (sessions f6cd6d4d; added)

<a id="mp-six-checkpoint-ensemble"></a>
### MP-SIX-CHECKPOINT-ENSEMBLE

- Ensemble of six explained top checkpoints (CM5/EAN5, L2/L3, mean/attention, regression/BCE) (sessions 23c2ff98, b2be3265; added)

<a id="mp-stain-format-year-effects"></a>
### MP-STAIN-FORMAT-YEAR-EFFECTS

- Stain intensity, scan format and assay-year effects on CM5-L2 attention predictions (sessions 23c2ff98, b2be3265; added)

<a id="mp-sweep-oct17-seeds"></a>
### MP-SWEEP-OCT17-SEEDS

- Historical seeds 0-2 MIL sweep in MLflow experiment 3 (mask x level x aggregator x head x objective) (sessions 23c2ff98, b2be3265, def135d7; added)

<a id="mp-sweep-val-selection"></a>
### MP-SWEEP-VAL-SELECTION

- Re-select the historical sweep on validation instead of test; is F1 the right metric? (sessions def135d7; reasoning added to)

<a id="mp-tissue-l1-l5-tiling-embed"></a>
### MP-TISSUE-L1-L5-TILING-EMBED

- Tissue-only L1–L5 tiling and Virchow2 embedding jobs (feat/tiling-values) (sessions d33c31b4, 27d40a80; added)

<a id="mp-trajectory-review-dec05"></a>
### MP-TRAJECTORY-REVIEW-DEC05

- 5 Dec trajectory review and steering memo (loop E01-E101 and Dec 3-4 screens vs literature) (sessions fbe99b4a; added)

<a id="mp-uchicago-zenodo-qualification"></a>
### MP-UCHICAGO-ZENODO-QUALIFICATION

- UChicago Zenodo 7490381 qualification as an external MammaPrint check (sessions 73ac2f93; added)

<a id="optimus-l2-tissue-uncapped"></a>
### OPTIMUS-L2-TISSUE-UNCAPPED

- Uncapped H-optimus-1 L2 tissue embedding (4 A40 shards) (sessions c12349d7; reasoning added to)
- Uncapped H-optimus-1 L2 all-tissue embedding in 4 A40 shards (sessions fbe99b4a, 08be1067; reasoning added to)

<a id="ref-l1-cm5"></a>
### REF-L1-CM5

- Option 2: embed L1 (20x) with no overlap and a per-slide tile cap, then compare L1 vs L2 (sessions 23c2ff98, b2be3265; reasoning added to)

<a id="ref-l2-cm5"></a>
### REF-L2-CM5

- Option 3: ridge regression on cached per-slide mean/std embeddings as the screening engine (sessions 23c2ff98, b2be3265; reasoning added to)

