# E587 metric panel on the frozen E563 H-optimus-1 residual90 predictions

E563 reported AUROC, index MAE, wrong signs and strong-case counts for the H-optimus-1 L1 CM5 residual90 normalized α=1 ridge (grouped OOF AUROC 0.8579, MAE 0.1601) and its Virchow2 encoder reference. Published MammaPrint and Oncotype work also reports correlation, concordance, calibration, AUPRC, kappa and MCC. In Orpheus (P12), AUROC 0.85 over the whole range fell to 0.51-0.65 inside the intermediate band, and CCC exposed a calibration shift that AUROC missed. E587 scores the saved E563 predictions with that fuller panel. It refits nothing and moves no prediction, so it cannot pass or fail the model go rule. [E587 experiment](../index.html#E587) · [E563 experiment](../index.html#E563) · [E563 aggregate](e563-h1-l1-cm5-residual90-ridge-aggregate-20261210.json)

## Inputs and gates

The worker reads `predictions.private.npz`, `aggregate.json` and `manifest.json` from the E563 output root on PVC `projects-rw`, at `mammaprint/magnification-mask-screen/mammaprint-e563-h1-l1-cm5-residual90-ridge-20261210/`. It also reads the pinned development roster (SHA-256 04c81a81…) and data mapping (90cfde84…). All five files are mounted read-only. The run stops at the first gate that fails:

1. The manifest must hash to 7486f55a…, the `manifest_sha256` that the evidence aggregate records. It must name E563, the pinned roster and the pinned mapping. The predictions and the aggregate must match the digests that the manifest lists.
2. The saved aggregate must record 2,000 draws, seed 20261205, the manifest's head SHA-256, and the same per-cohort draw digests and arm metrics as the evidence copy.
3. The saved train and validation slide orders must equal the roster order used to write them. Targets come from the mapping's development labels; test labels are never parsed.
4. For both arms and both cohorts, the saved scores must reproduce the recorded AUROC and index MAE to 1e-10. Wrong signs and strong-case counts must match exactly: H-optimus-1 OOF 333 wrong signs, 25/246 strong high-risk misses, 13/187 strong low-risk flags; validation 65 wrong signs, 3/53 misses. The bootstrap draw digests must equal E563's. The paired H-optimus-1 minus Virchow2 dAUROC and dMAE, with their intervals, must reproduce E563 to 1e-10 (OOF +0.0160 [+0.0080, +0.0245]).
5. For every arm and cohort, the panel's bootstrap AUROC must equal the shared `auc_draws` result on the same draws to 1e-10.

## Panel

All metrics use the E563 sign rule: an index of 0 or more is low risk, and AUROC takes low risk as the positive class. Strong cases have |index| ≥ 0.30.

| Metric | Definition |
|---|---|
| AUROC, index MAE | As in E563 |
| Pearson r, Spearman ρ | Recorded index against prediction (E287 definitions) |
| Lin CCC | 2·cov / (var_y + var_p + (mean_y − mean_p)²), population moments |
| R² | 1 − Σ(y − p)² / Σ(y − ȳ)² on the raw prediction (sklearn `r2_score`) |
| Calibration slope and intercept | OLS of the recorded index on the prediction; ideal 1 and 0 |
| AUPRC, low risk positive | Average precision (sklearn definition) with score p |
| AUPRC, high risk positive | Average precision with score −p |
| MCC, balanced accuracy, binary kappa | Sign calls at index 0 |
| Four-tier exact accuracy and unweighted kappa | E144/E311 tiers: ≤ −0.57, (−0.57, 0), [0, 0.355], > 0.355 |
| Wrong-sign, strong high-risk miss and strong low-risk flag rates | Count over cohort or strong-group size |
| AUROC in the recorded-index band | Slides with \|index\| < 0.15 |
| AUROC in the predicted band | Slides with \|prediction\| < 0.155, the frozen E490 band, chosen per arm |
| Label-cutoff sweep | AUROC for label index ≥ c, c = −0.6 to +0.6 in 0.1 steps (13 cutoffs) |

Banded and cutoff AUROCs are skipped when the observed cohort has fewer than 30 slides in either class: 15 on reused validation. Class counts are reported for every band and cutoff, whether or not it runs. The aggregate also reports the four-tier confusion tables and per-arm strong-case transitions.

## Intervals

Every metric gets a marginal 95% percentile interval from the 2,000 sign-stratified normalized accession-family resamples (seed 20261205) that E563 used. The draw digests are checked against E563. Paired H-optimus-1 minus Virchow2 differences use the same draw for both arms. As in E311, a metric gets no interval when fewer than 95% of draws produce a finite value, and the count of valid draws is reported.

## Comparisons

**Arm 1 (primary), grouped OOF over 1,428 slides in 1,413 families.** The full H-optimus-1 panel with intervals. Adoption rule: the panel becomes standard secondary reporting for residual90 work when gates 1-5 pass. The model go rule stays as it is (paired dAUROC ≥ +0.005 with the lower 95% bound above zero, and index MAE not worse). Panel metrics are reported beside it and cannot pass or veto a candidate on their own.

**Arm 2, sensitivity on the known encoder contrast.** Paired H-optimus-1 minus Virchow2 differences with intervals for every panel metric. Two lists are written to the aggregate:

- Opposite direction: metrics whose interval excludes zero on the side opposite to dAUROC. Higher is better for every AUROC, AUPRC, correlation, CCC, R², MCC, balanced accuracy and kappa. Lower is better for MAE, the error rates, |slope − 1| and |intercept|. Raw slope and intercept have no direction and are not in this list.
- Near zero: applied only when the whole-range dAUROC interval excludes zero. Lists the in-band AUROCs and the extreme cutoffs (|c| ≥ 0.30) whose difference interval contains zero.

Strong high-risk misses and strong low-risk flags are also reported with the cases each arm corrects and introduces. This arm is descriptive and selects no model.

**Arm 3, reused 304-slide archived validation in 302 families.** The same panel with class minimums of 15. It is retrospective and descriptive and cannot rescue or veto an OOF result. For a calibration shift like the one P12 found, the aggregate puts validation and OOF calibration slope, intercept and CCC side by side with their differences. No interval is given for these differences, because the cohorts are not paired.

## Implementation

The worker imports `arm_metrics`, `paired_contrast`, `draw_digest` and the E563 constants from the E563 worker, and `stratified_record_draws` and `auc_draws` from the shared screen module. It copies E311's `tiers`, `kappa` and `intervals` and E287's Pearson and sign-kappa formulas instead of importing them: E311 imports E287, and with both added the payload exceeds the 120 KiB environment-variable limit. Tests check that the copies match the originals. Offline tests check each metric against sklearn, scipy or a hand computation. An end-to-end synthetic run covers the manifest, replay and draw-digest gates and the no-identifier output. [Worker](../../../scripts/ml/run_e587_h1_metric_panel.py) · [Renderer](../../../scripts/ml/render_e587_h1_metric_panel_job.py) · [Tests](../../../tests/test_e587_h1_metric_panel.py)

## Submission scope

One CPU Job, `mammaprint-e587-h1-metric-panel-20261211`, on Kubas (`kubas-cluster`), namespace `rationai-jobs-ns`. Requests and limits are 2 CPUs and 4 GiB RAM, with no GPU. There is no ephemeral-storage request or limit, no scratch size limit and no deadline. The Job reads the five read-only inputs above and contacts neither MLflow nor any embedding archive. It writes `aggregate.json` and `manifest.json` to a new directory, `/mnt/projects/mammaprint/magnification-mask-screen/mammaprint-e587-h1-metric-panel-20261211/` (subPath `mammaprint/magnification-mask-screen/mammaprint-e587-h1-metric-panel-20261211`), and prints the aggregate to stdout. Worker stderr goes to private scratch. Neither output contains slide identifiers. On synthetic data at full cohort size, the bootstrap takes about 6 s. Wall time should be under 5 minutes, mostly image pull and dependency install. Submission requires explicit approval. [Job manifest](e587-h1-metric-panel.job.json)

The computation does not need a cluster. It could run locally once the predictions, roster and mapping are copied out under the usual data-governance rules, since `predictions.private.npz` holds slide identifiers and the mapping holds labels. No such copy has been made.
