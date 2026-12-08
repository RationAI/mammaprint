# E553 PARSE predicted expression stacked on the metadata-free H1 stacker

Test whether per-slide PARSE predicted gene expression adds to the metadata-free H-optimus-1 stacker from [E542](../index.html#E542), whose frozen heads [E547](../index.html#E547) compiled. Status: prepared offline, not submitted. Submission needs explicit approval.

## Prerequisite

Do not submit until [E552](../index.html#E552) has completed and its card `configs/data/features/parse_expression_l1_cm5.yaml` is published. Copy the per-slide parquet to the project volume, then re-render with `--parse-subpath` and `--parse-sha256` so the table is mounted read-only and pinned. The committed manifest is a draft with a placeholder mount and no pin. The expected columns are `slide_id`, `n_tiles` and, for every gene, `mean_<SYMBOL>` and `q90_<SYMBOL>`. The worker rejects missing pairs, duplicates, unknown prefixes, non-finite values and non-positive `n_tiles`. `n_tiles` is never a model input. If the table lacks any validation slide, the validation cohort is reported as skipped. A missing training slide is fatal.

## Baseline and arms

The baseline is the E542 H-optimus-1 stacker without format or year: OLS of the index on an intercept and the inner out-of-fold H1 ridge score (normalized α=1). The Job replays its recorded training OOF values before scoring any new arm: AUROC 0.85793, MAE 0.15979, 24 strong high-risk misses, and for the FCOS version 0.86404, 0.15808, 27. A mismatch beyond 1e-9 aborts.

- (a) H1 stacker plus the PARSE gene ridge: a ridge on all z-scored `mean_` and `q90_` columns, α=100, whose inner out-of-fold score is a second stacker input. Exploratory α=10 and 1,000 variants are labelled as such.
- (b) H1 stacker plus one predicted-gene signature score: each gene mean is z-scored, oriented by the sign of its covariance with the index, and averaged into a single scalar. The stacker sees that scalar.
- (c) PARSE alone, descriptive: the α=100 ridge score and the calibrated signature score, with standalone 95% intervals.
- (d) Reference: the E542 H1 plus frozen FCOS density stacker without metadata.

Every learned quantity is fitted inside the original family-excluded folds. For each outer fold, standardization, ridge weights, signature orientation and stacker slopes use only that fold's fitting rows. Stacker slopes are trained on scores from the four inner family-excluded folds, as in E492 and E542. Unit tests perturb held-out outcomes and other held rows' features and require unchanged scores.

## Cohorts

Primary: grouped OOF over the 1,428 training slides in 1,413 families (`record_grouped_oof_v1`). Secondary, retrospective: the reused 304-slide archived validation cohort, fitted on training minus overlapping families. FCOS density exists for training slides only, so the (d) reference row is not available on validation. The test split is never read.

## Metrics and rule

Zero-cutoff AUROC, index MAE, wrong signs and strong high-risk misses (index ≤ −0.30 called low risk), with introduced and corrected counts and the strong low-risk counterpart. This matters because the FCOS gain in E492 and E542 raised strong high-risk misses (24 to 27 in E542). Paired 95% intervals use 2,000 family resamples, stratified by sign pattern, seed 20261206. Arms (a) and (b) advance only on the primary cohort with ΔAUROC ≥ +0.005, lower bound above zero, and index-MAE paired upper bound at or below zero, each against the metadata-free baseline. A net rise in strong high-risk misses is flagged for review and is not an advancement criterion. (a) and (b) are also contrasted with (d), descriptively. Gene-level PARSE predictions are model outputs, not measured expression, so a gain describes a learned image-derived signal and nothing about gene biology.

## Intended CPU Job

`mammaprint-e553-parse-expression-stack-20261208` targets `kubas-cluster` in `rationai-jobs-ns`, image `cerit.io/rationai/base@sha256:5f4e26b1…`. Four CPUs, 6 GiB, no GPU, parallelism 1. It reuses the E542 binder and its six read-only project mounts plus the pinned PARSE table, with the E492 source lock and the 32 MLflow detector summaries used by E542 for FCOS. There is no writable project mount, ephemeral-storage request, scratch size limit or deadline. The worker prints aggregate JSON to stdout.

Estimate 1 to 3 minutes. E542, which refits 21 stackers plus policy calibration on the same inputs, ran 27 s (22:55:18 to 22:55:45 on 2026-12-07) and E547 35 s. E553 fits one encoder and adds a few small ridge heads per fold, with no policy calibration.

[Exact manifest](e553-parse-expression-stack.job.json) · [Worker](../../../scripts/ml/run_e553_parse_expression_stack.py) · [Renderer](../../../scripts/ml/render_e553_parse_expression_stack_job.py) · [Tests](../../../tests/test_e553_parse_expression_stack.py) · [E492 source lock](e492-training-source-lock-20261206.json)
