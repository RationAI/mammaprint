# E514 tile cap and mitotic density

The previous H-optimus-1 run used 65.7% fewer tiles at 1,000 per slide. Its grouped training AUROC changed by −0.00060 (95% CI −0.00184 to +0.00056) versus the 3,000-tile arm. In E492, adding mitotic density at 3,000 tiles improved AUROC by +0.00578 (95% CI +0.00177 to +0.00974). Strong high-risk misses rose from 23 to 28 at the zero cutoff. E514 measures whether reducing the tile count changes the AUROC gain or the direction of errors from adding density. [Cap result](h1-l1-cm5-tile-cap-result-20261207.json) · [E492 record](../index.html#E492)

## Cohort and arms

Use the original 1,428 training slides in 1,413 normalized families and the five existing folds. Reuse the published H-optimus-1 L1 CM5 training bags and the cap worker's coordinate order and slide-derived seed 42. A slide contributes up to 1,000 or up to 3,000 tiles. Each cap has two arms, with and without the unchanged E492 log1p FCOS mitotic density. All four use the E492 format and accession-year covariates. [H1 dataset](../../../configs/data/embedded/cancer_mask_5_h_optimus_1/l1.yaml) · [FCOS dataset](../../../configs/data/features/mitosis_fcos_x101.yaml) · [Cap worker](../../../scripts/ml/run_h1_l1_cap_ridge.py)

Fit the normalized ridge at α = 1 separately for each cap. In each outer fold, family-purged inner out-of-fold ridge scores feed the two least-squares stackers. Learn encoding levels and stacker coefficients on outer fit rows. Predict only the original held rows.

The worker verifies the published cap inventory and the sealed E492 training row order, families, folds, targets, covariates, and 3,000-tile mean matrix. It reconstructs the frozen density from the 32 training-only shard summaries and checks the E492 numeric witness. Before either capped stacker runs, both 3,000-tile scores must reproduce the E492 held scores to 10⁻¹⁰ absolute error with identical signs at zero. The roster and mapping are pinned original files. The worker selects training rows before reading outcome values and streams only training embedding bags. [E492 source lock](e492-training-source-lock-20261206.json) · [Scoring worker](../../../scripts/ml/run_e514_h1_cap_density.py)

## Readout

Report AUROC, index MAE, and directional sign errors for each arm. Use 2,000 paired, label-pattern-stratified family bootstrap draws with the E492 seed. Report the same five contrasts and the density-by-cap difference of differences for AUROC and MAE. The interaction subtracts the 3,000-tile density increment from the 1,000-tile density increment. The intervals condition on the realized held predictions.

Use the zero cutoff and the 662 most confident calls per arm. Resolve equal absolute margins with the existing E511 hash order. A strong high-risk miss occurs when the recorded index is at or below −0.30 and the predicted index is nonnegative. Report introduced and corrected misses for each contrast, and the number of cases answered by both arms at matched coverage. Report realized H1 tile counts as a proxy for embedding work. Detector computation is held fixed and is outside that proxy.

To propose the 1,000-tile density arm for independent evaluation, require all of the following.

- Within 1,000 tiles, the density arm gains at least +0.005 AUROC with its paired 95% interval above zero and has lower MAE than the arm without density.
- Against 3,000 tiles with density, the paired AUROC interval excludes a loss of 0.003 and the paired MAE interval excludes an increase of 0.001. The 1,000-tile arm uses at most half the realized tiles.
- The AUROC interaction interval excludes attenuation of 0.003 in the density gain.
- Against both comparators, the candidate introduces zero strong high-risk misses at zero. At 662 answers, it has at most as many strong high-risk misses and at least as much agreement.

## CPU job

Job `mammaprint-e514-h1-cap-density-20261207` targets `kubas-cluster` in `rationai-jobs-ns`. It requests four CPUs, 12 GiB RAM and 10 GiB ephemeral storage with zero Kubernetes retries. It reads the pinned roster and mapping, the sealed E492 fit, the published H1 training bags, and the FCOS training summaries. It writes one aggregate JSON to the project volume. [Renderer](../../../scripts/ml/render_e514_h1_cap_density_job.py) · [Fixtures](../../../tests/test_e514_h1_cap_density.py)

The manifest SHA-256 is `f19e813c407da2340658d8280d73071d1646612a22ff549978e888651327cdc6`. The packed worker SHA-256 is `244eff03656296e3c37bc43f30e6fc158012b7312e502cfdbca3794e1ecfb7ef`.
