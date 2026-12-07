# Account for sampled cancer area in the H-optimus-1 density model

E492 added 0.00578 AUROC to the H-optimus-1 CM5 stacker using FCOS mitotic density. Strong high-risk misses at zero rose from 23 to 28. E514 reproduced the ranking gain at a smaller embedding tile cap. The detector stores the mitosis count and sampled cancer area separately. The same count per mm² can carry less information when it comes from fewer readable tumor fields or less sampled cancer area. E523 tests whether accounting for that exposure preserves the ranking gain and avoids some of the directional errors. [E492 source lock](e492-training-source-lock-20261206.json) · [E514 result](e514-h1-cap-density-result-20261207.json) · [Detector feature card](../../../configs/data/features/mitosis_fcos_x101.yaml)

## Cohort and inputs

Use the original 1,428 training slides and 1,413 normalized families. Preserve the five original outer assessment folds and the four family-excluded inner assessments within each outer fit. The E492 binder verifies the original roster, mapping and training targets, L2 mean pool, and H-optimus-1 L1 CM5 mean pool and coordinate receipt. It reconstructs the original detector count and sampled cancer area from the 32 frozen training summaries, checks every shard witness and the whole ordered numeric witness, and verifies that the count divided by area is the original density. Require a nonnegative integer count and a finite positive area measured in mm². The detector threshold and sampled fields stay fixed.

Replay the original raw L2 α100 ridge and the H-optimus-1 α1 stackers with and without raw log-transformed density. Require per-slide agreement within 10⁻¹⁰ with the sealed E492 scores, and exact zero-cutoff calls and 662-answer masks. The E492 fit directory is mounted read-only. The worker consumes its checksum-bound manifest, training input receipt and training OOF prediction bundle. After parity passes, use the sealed E492 scores as the references. Evaluation covers the original training cohort.

## Exposure adjustment

For each outer fit, let `C_i` be the number of counted mitoses and `A_i` the sampled cancer area in mm². Estimate the Gamma–Poisson prior using only these quantities from the outer fitting rows.

```text
μ = Σ C_i / Σ A_i
v = Σ [(C_i − A_i μ)² − C_i] / Σ A_i²
b = μ / v
```

The prior mean μ is in counts per mm² and b is an equivalent sampled area in mm². Excess variance v subtracts the variation expected from Poisson counting. If μ, v or b is nonpositive or nonfinite, or bμ is nonfinite, record the affected fold and stop before fitting either adjusted arm. A nonpositive v represents the Poisson limit of the empirical prior. The count-model qualification has one frozen estimator.

The candidate applies `log1p((C_i + bμ) / (A_i + b))`. Low-exposure measurements receive more prior weight `b / (A_i + b)`. The fixed control applies the same formula using the outer fit's median exposure `A*` and a count of `A* × C_i / A_i` for every row. At equal exposure the two formulas coincide. This control tests whether the candidate's improvement comes from using the amount of sampled tumor on each slide.

Keep the H-optimus-1 first-stage ridge, inner OOF score stream, format and year inputs, ordinary least squares and signed index target fixed. Freeze the same outer-fit prior across that fold's stacker fit and assessment. The prior uses only fitting counts and areas. The model addresses counting variation and leaves systematic detector or mask bias unresolved.

## Endpoints and advancement

Use 2,000 paired family-bootstrap draws stratified by assay-sign pattern with seed 20261206. Report paired AUROC and index MAE differences versus the H-optimus-1 stacker without density, the original raw-density stacker and the median-exposure control. Report zero-cutoff and 662-answer agreement and directional misses, including changes due to entering or leaving the answer set. Use the existing absolute-margin rule and hash tie-break separately for each arm. The bootstrap keeps these answer masks fixed. Strong high risk means assay index ≤ −0.30 and strong low risk means assay index ≥ +0.30. [Fixed-coverage implementation](../../../scripts/ml/evaluate_e511_three_arm_endpoints.py#L76)

The exposure-adjusted model is the sole candidate. It advances only if it meets every gate.

- Versus the E492 H1 stacker without density, increase AUROC by at least 0.005 with paired 95% lower bound above zero and lower index MAE.
- Versus that same reference, introduce zero strong high-risk misses and zero strong low-risk misses at zero and at exactly 662 answers. Preserve both overall agreement and the number of correctly answered strong high-risk slides at 662.
- Versus the E492 raw-density arm, the paired 95% AUROC lower bound must exceed −0.003 and the paired 95% MAE upper bound must be below +0.001. Record fewer strong high-risk misses at zero and no increase at 662 answers.

Report exposure and prior weight quantiles, numbers of zero counts in each fit, prior parameters by fold, and how often the candidate changes a raw-density score by at least 0.01 index units or changes its sign. The median-exposure arm is a mechanism control. Interpret candidate improvements as evidence for exposure weighting only when the corresponding paired interval against that control favors the candidate.

## Execution

The proposed job uses four CPUs in `kubas-cluster` and `rationai-jobs-ns`. It reads the same six project mounts and 32 training summary responses used for E520. It writes one aggregate to pod scratch and stdout. [Exact submission scope and digests](e523-h1-density-exposure-scope-20261207.json)
