# Compare stain-only and combined perturbations on the fixed L2 head

E87 varied the training views and scored clean slides. E521 and E522 measured score drift on the combined stain-and-rotation view. E525 holds the E521 50% dropout clean-only head fixed and removes rotation from that held-out view. The single candidate is stain-only. Clean scores anchor the drift measure, and rotation-only scores describe a separate published perturbation. [E87 worker](../../../scripts/ml/run_e87_l2_augmentation_ridge.py) · [E521 aggregate](e521-l2-dropout-expectation-aggregate-20261207.json)

## Frozen views and reference

Use the same 1,428 original L2 CM5 training slides, 1,413 normalized families and five original folds. Exclude every held-out family before replaying the head. All four pooled inputs come from E87. Decode only `train_*` members of the clean container. Require exactly the original training slides, order, and per-slide tile counts for all three augmented views. Verify all four byte hashes and the published E87 receipts. The worker does not use archived-validation arrays, test inputs, detector data or raw tiles. [E521 input scope](e521-l2-dropout-expectation-scope-20261207.json)

The E84 inventory binds the three augmented views to the same frozen coordinates, encoder revision, producer runtime, recipe and seed. Verify the byte-pinned producer code and regenerate its deterministic draw inputs for all training slides. The stain scale draws must match between stain-only and combined. The cardinal turns must match between rotation-only and combined. The combined recipe applies stain adjustment first and rotation second. This verifies the recorded draw design and the released embeddings. [E84 coverage receipt](https://xopat.rationai.cloud.trusted.e-infra.cz/api/raw?path=projects%2Fmammaprint%2Fmagnification-mask-screen%2F20261205-e84-tiling-values-card-coverage%2Flocal-augmentation-coverage.json) · [Producer recipe](../../../preprocessing/tile_augmentation.py) · [Blinded provenance review](e521-l2-view-provenance-20261207.md)

Require the exact E492 training witnesses and raw L2 α100 out-of-fold replay within 10⁻¹⁰, with identical zero calls and 662-answer membership. Reproduce the E521 dropout clean-only head with the pinned objective. Before evaluation, require its published clean and combined metrics to agree within 10⁻¹⁰, and require exact sign and directional counts at zero and 662 answers. Apply each fold's same coefficients and intercept to all four held-out views. [E492 lock](e492-training-source-lock-20261206.json) · [E521 completion receipt](e521-l2-dropout-expectation-completion-20261207.json)

## Endpoints and decision

The primary contrast is stain-only minus combined in mean absolute score displacement from clean. Require at least 20% lower point drift and an upper paired 95% delta bound below zero. Pair the original 2,000 target-sign-stratified family bootstrap draws with seed 20261206. A zero combined drift stops the comparison because relative reduction is undefined.

Require at least one fewer strong high-risk miss (index ≤ −0.30) for stain-only at the zero cutoff. Require no newly introduced strong high- or low-risk miss (low risk is index ≥ +0.30) for stain-only versus combined at either zero or 662 answers. Select the 662 per view by the frozen absolute-margin rule and retain the same eligible denominator for each risk direction. Report introduced and corrected misses, deferral changes and correct-answer counts. Report the clean-reference gaps and the rotation-only results without choosing a second candidate. [Coverage implementation](../../../scripts/ml/evaluate_e511_three_arm_endpoints.py)

Report AUROC, Spearman correlation, index MAE, signed mean error and the descriptive observed-index-on-score intercept and slope for all four views. The calibration summary does not change any score. The four views use the same head and source cohort.

A pass identifies a published perturbation worth following up under a controlled stain-only recipe. The contrast estimates sensitivity to the released embeddings under their fixed recipe order. It does not evaluate augmentation-training efficacy, generalization, or the live GPU fits.

The pooled files total 57,489,419 bytes. The planned Kubas scope has 13 file-specific read-only mounts and requests 4 CPU, 6 GiB memory and 4 GiB ephemeral storage with a one-hour deadline. It publishes only aggregate JSON to scratch and stdout.
