# E520 directional loss for the H-optimus-1 density model

E492 added 0.00578 AUROC to the H-optimus-1 stacker using FCOS mitotic density. Its paired 95% interval was [0.00177, 0.00974] and MAE fell by 0.00167. At the zero cutoff, strong high-risk misses rose from 23 to 28. E514 found a similar ranking gain and increase in strong high-risk misses using 1,000 tiles per slide. E410 used symmetric index weights on the raw L2 ridge and raised MAE. E518 applied directional weights to a deferral ranker with fixed index predictions. E520 tests whether the numeric stacker can recover some of the strong high-risk cases while preserving the ranking gain. [E492](../index.html#E492) · [E514](e514-h1-cap-density-result-20261207.json) · [E410](../index.html#E410) · [E518](e518-density-veto-result-20261207.json)

## Cohort and fit

The cohort comprises the original 1,428 training slides and 1,413 normalized families, with the five outer assessment folds and four inner assessment folds per outer fit from E492. Apply the original family exclusions. Keep the H-optimus-1 L1 CM5 mean and normalized α=1 ridge unchanged. For each outer fold, generate the stacker inputs from inner OOF ridge scores and the recorded image format and accession year. The density arms also use the existing log-transformed FCOS measure, `log1p(mitoses per sampled cancer mm²)`.

| Numeric stacker loss | Without density | With density |
|---|---|---|
| Ordinary least squares | E492 H1 reference | E492 density reference |
| Weight 2 at assay index ≤ −0.30 and 1 elsewhere | Directional control | Primary candidate |
| Weight 2 at assay index magnitude ≥ 0.30 and 1 elsewhere | Symmetric control | Symmetric density control |

Set weights from the fit labels within each outer partition. Keep all other stacker terms, the unpenalized intercept and the continuous index target fixed. Report the raw L2 CM5 α=100 incumbent alongside the six arms. The directional loss with density is the sole candidate.

## Replay E492

Bind the original roster, source mapping, L2 mean pool, E90 L1 CM5 pool and coordinate receipt, and all 32 frozen FCOS training shard witnesses against the [E492 training source lock](e492-training-source-lock-20261206.json). Check the original row order, targets, formats, years, family assignments, folds and pooled array digests. Mount the original E492 fit directory read-only. The worker reads only `manifest.json`, `training-input-receipt.json` and `predictions.private.npz` from that directory and verifies each against its pinned SHA-256 digest.

Replay the raw L2 reference and both ordinary H1 stackers before judging the candidate. Require a maximum absolute prediction difference at or below `1e-10` and identical zero-cutoff calls and 662-answer masks for all three references. Use the sealed reference scores for comparisons after this check. The original source storage includes split metadata used for binding. Evaluation uses the original training rows only.

## Endpoints and decision

Report AUROC and index MAE for all arms, and paired differences versus the H1 references, the loss and density controls, and the L2 incumbent. Report the directional-loss-by-density interaction. Use 2,000 paired family-bootstrap draws stratified by assay-sign pattern with seed 20261206. Report percentile bounds at 2.5% and 97.5% and the median of each paired distribution.

At zero, predict high risk for scores below zero. At fixed coverage, answer the 662 slides with the largest absolute scores in each arm using the existing [E511 tie rule](../../../scripts/ml/evaluate_e511_three_arm_endpoints.py#L76). Keep the answer masks fixed in the bootstrap. Count strong high-risk misses among assay indices ≤ −0.30 and strong low-risk misses among indices ≥ +0.30. Report eligible and answered counts, agreement, new and resolved misses, and whether a previous miss became a correct answer or a deferral. Use every eligible slide in the denominator of the paired miss-rate differences.

The candidate advances past this training screen only if it passes every gate.

- Versus the E492 H1 arm without density, gain at least 0.005 AUROC with the paired 95% lower bound above zero, and lower index MAE.
- Versus that same arm, introduce zero strong high-risk or strong low-risk misses at zero and at 662 answers. Correct at least one strong high-risk miss at zero. At 662 answers, preserve overall agreement and the number of correctly answered strong high-risk slides.
- Versus the E492 density arm, the paired 95% AUROC lower bound must exceed −0.003 and the paired 95% MAE upper bound must be below +0.001. Record fewer strong high-risk misses at zero and no increase at 662 answers.

## Execution

The proposed job runs on four CPUs in `kubas-cluster` and `rationai-jobs-ns`. It reads the pinned project inputs through read-only mounts and the detector summaries from the existing MLflow service. It writes one aggregate to pod scratch and stdout. [Exact submission scope and digests](e520-h1-directional-loss-scope-20261207.json)

The focused local tests used synthetic data. They checked the weight boundaries, reproduction of the three references, held-family exclusion, both directional miss guards, and the packaged CLI. A real-data fit requires the read-only input scope and explicit approval of the rendered manifest.
