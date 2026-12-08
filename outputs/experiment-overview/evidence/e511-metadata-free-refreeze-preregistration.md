# E554 Metadata-free E511 re-freeze

Freeze three scoring heads for E511 that use no file format and no accession year, and retain them in a protected directory. E542 found that format and accession year add about zero to the H1 stacker, and neither covariate exists in a comparable form for an external cohort. E547 and E548 already compiled and discarded the two metadata-free H1 heads. E547 kept no coefficients and recovered no original E511 freeze, so a scorer-ready freeze needs one new CPU Job. [E547](e547-metadata-free-h1-compiler-preregistration.md) · [E542](e542-metadata-ablation-preregistration.md) · [Worker](../../../scripts/ml/run_e511_metadata_free_refreeze.py) · [Renderer](../../../scripts/ml/render_e511_metadata_free_refreeze_job.py)

## Arms and freeze

| Arm key in the scorer | Head | Inputs |
| --- | --- | --- |
| `raw_l2_cm5_alpha100` | Original raw L2 CM5 ridge, α=100, refit on the 1,428 training slides | `l2` (2,560 columns) |
| `stack_l1_optimus_1_cm5` | Intercept plus H-optimus-1 L1 CM5 α=1 base score, composed with the exact E503 affine | `h1` (1,536 columns) |
| `stack_l1_optimus_1_cm5_mitosis` | Same stacker plus `log1p` of the frozen FCOS in-tumour density per sampled cancer mm² | `h1`, `density` |

The arm keys keep the names the E511 evaluator already uses. The H1 heads must reproduce the E547 packet (SHA-256 `0f0998402d55e6b9925d21f50dd8c571989b847dc5c2d0ae65342b285ea25128`) byte for byte, which is the packet E548 pinned.

The Job replays the original three E492 score vectors on the original outer and inner family folds and requires the E542 replay parity within 1e-10. It then reads the metadata-free out-of-fold scores of the two stackers. The L2 arm keeps the original cutoff 0.155319934171661. Each stacker gets the smallest absolute margin that keeps exactly 662 of the 1,428 training answers, and the Job refuses an exact boundary tie. The scorer seals these three cutoffs into the score bundle so the evaluator reports the frozen numeric operating points without a format-or-year dependency.

## Scorer change

`run_e511_independent.py` selects its schema from the freeze manifest scope. The metadata-free scope `development_training_only_metadata_free_head_freeze` requires `metadata_inputs: none`, a features NPZ with exactly `ids`, `l2`, `h1` and `density`, and a head bundle with exactly the seven metadata-free fields. A features file that carries `formats` or `years` is rejected. The original scope still requires formats and years and scores as before.

## Submission scope

`mammaprint-e554-e511-metadata-free-refreeze-20261208` targets `kubas-cluster/rationai-jobs-ns`. One CPU Job, 4 CPUs and 6 GiB RAM, zero retries. It reads the ten E547 input files read-only and writes one new directory `20261208-e511-metadata-free-refreeze` under the project's `magnification-mask-screen` folder through a writable subPath mount. It sets no ephemeral-storage request or limit, no scratch size limit and no execution deadline. Nothing is submitted until the user approves the exact manifest.

The Job prints one aggregate JSON line with the manifest SHA-256, the head-bundle SHA-256, the three cutoffs and the parity receipts. It prints no coefficients and no case-level values. Record both digests in the register before any scoring. Only one training roster is read. No test, validation or independent value is decoded.

## What this does not do

It does not recover the original E511 freeze or its digest. It does not grant TJMUCH-MP access. It does not change the E511 decision rule: ΔAUROC at least +0.005 with the paired interval above zero, and no increase in strong high-risk misses at index ≤ −0.30, with the one-sided 95% upper bound at or below zero. The metadata-free arms replace the format-and-year arms for the independent cohort and must be recorded as a pre-access amendment to the E511 protocol.
