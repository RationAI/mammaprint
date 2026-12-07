# Match ridge effective degrees of freedom to the L2 dropout head

In E521, training with 50% feature dropout reduced mean absolute score drift on the combined stain-and-rotation view even with clean-only training. Removing dropout in that study changed both the strength and shape of regularization. E522 compares the fixed E521 dropout clean-only head with a clean-only scalar ridge head at the same effective degrees of freedom. If the scalar penalty reduces held-out drift while preserving clean performance and directional safety, it merits a separate production check. [E521 aggregate](e521-l2-dropout-expectation-aggregate-20261207.json)

## Cohort and reference checks

Use the original 1,428 L2 CM5 training slides, 1,413 normalized families and five original folds. Exclude every held-out family from the corresponding fit. Use the published E87 clean training members for all fitting. Apply each fitted head to both the clean and combined views of the held-out slides. Read no archived-validation arrays, test inputs, detector data or raw tile bags. [E521 pinned inputs](e521-l2-dropout-expectation-scope-20261207.json)

Before fitting the candidate, require the exact E492 training witnesses and raw L2 α100 out-of-fold replay with an absolute score tolerance of 10⁻¹⁰ and identical zero calls and coverage masks. Replay the E521 dropout clean-only head on both held-out views. Require its published AUROC, MAE, other aggregate metrics and mean paired drift to agree within 10⁻¹⁰, with exact sign and directional counts at zero and 662 answers. The published E521 receipt contains aggregate metrics. E492 also supplies row-level score parity through its sealed training reference. [E492 lock](e492-training-source-lock-20261206.json) · [E521 completion receipt](e521-l2-dropout-expectation-completion-20261207.json)

## Capacity match

Keep the published input feature scale and fit the intercept as in E521. Use the mean-squared loss scale in both heads. The expected-dropout reference uses a coefficient penalty of 0.0005 plus the fit-fold mean square for each feature. Both heads penalize the intercept by 0.0005. The candidate uses one scalar coefficient penalty, ρ, fixed separately within each fold from the eligible clean features alone.

For the design A equal to the clean feature matrix with an intercept column, divided by √n, and the penalty matrix P, compute effective degrees of freedom as trace of K(K + I)⁻¹ where K = AP⁻¹Aᵀ. The smallest and largest dropout coefficient penalties bracket the scalar match. Use the lowest endpoint that matches the reference within 10⁻⁷ when both endpoints qualify. Uniform reference penalties give the same scalar penalty. Otherwise solve the bracketed scalar equation and verify the achieved effective degrees of freedom by a separate eigendecomposition. Stop if the achieved value differs by more than 10⁻⁶ in any fold. Match before using targets in the candidate normal equations.

## Endpoints and decision

The primary contrast is candidate minus reference mean absolute held-out clean-to-combined score drift. Require a point reduction of at least 20% and a paired 95% interval with an upper bound strictly below zero. A zero reference drift stops the comparison because the relative reduction is undefined. Equality in the primary drift contrast cannot pass. Use the original 2,000 paired family bootstrap draws, stratified by family target-sign pattern, with seed 20261206.

On clean views, require the lower paired 95% bound for ΔAUROC to be at least −0.003 and the upper bound for ΔMAE to be at most +0.001. Require zero newly introduced strong high-risk misses (index ≤ −0.30) on both held views under the zero cutoff and at 662 answers. Require zero newly introduced strong low-risk misses (index ≥ +0.30) on clean held views under both policies. Rank absolute scores separately for each arm and view using the frozen label-blind rule. Report misses, introduced and removed misses, and correct answers over the common strong-risk denominators. Report clean-score standard deviation, 5th/50th/95th percentiles and median absolute score to show any score compression. [Coverage implementation](../../../scripts/ml/evaluate_e511_three_arm_endpoints.py)

Matching degrees of freedom holds a single measure of model flexibility fixed. The comparison estimates the effect of replacing the diagonal penalty at that matched value on the published E87 means. It does not evaluate stochastic Adam, the live GPU comparisons, or the production DataModule cache. A pass would justify a follow-up production check. A fail retains the E521 reference.

The planned Kubas Job reads about 28.8 MiB of pooled artifacts through the same ten read-only input mounts as E521. The aggregate E521 witness travels with the worker. Requests are 4 CPU, 6 GiB memory and 4 GiB ephemeral storage with a one-hour deadline. Local synthetic capacity matching on one 1,142 × 2,560 fold took 0.235 s. The Job writes only aggregate JSON to scratch and stdout.
