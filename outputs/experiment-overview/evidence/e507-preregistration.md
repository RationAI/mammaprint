# E507 One-read retrospective test comparison

Status: awaiting approval. Nothing here has been run, and no test feature, outcome or archive has been opened.

The 308-slide historical test set is not unseen. MP-QC-GPU-RETRAIN-NOV15 compared models on test F1 and selected a best seed, REF-M3-S1 reviewed 227 correct calls on the 308 slides, and E488 used the set for explanation overlays. A read now is therefore **retrospective** and cannot be reported as a sealed confirmation. E511 on an independently linked cohort is the only comparison that can still be unspent. [E507 record](../index.html#E507) · [E511 protocol note](../next-comparisons-20261207.md#3-e511-independent-comparison)

## Arms

1. **Challenger:** the frozen E503 H-optimus-1 L1 CM5 normalized ridge, α=1, 1,428 training slides, exact published affine. Manifest SHA-256 `f27eb3d3029102f6e285fce35a54e4cf4e40e3c14fd7b563935c0ce67d91aa8e`, head SHA-256 `5a03d9010f1337f6194adf098e5270d50835760b7300e784232b000c29ee0d43`.
2. **Comparator:** REF-L2-CM5, raw L2 CM5 ridge α=100 from the development freeze.
3. **Optional secondary:** the metadata-free H1 plus FCOS density stacker from the E554 freeze, read only if the user also approves FCOS counting on the 308 test bags and the E548 validation result has been reviewed. Without it, E507 has two arms.

No head, alpha, cutoff or roster is refitted or tuned after approval.

## Endpoints and cutoffs

- **AUROC** for assay sign, high risk defined as index < 0, 2,000 stratified family-level bootstrap draws, seed 20261206, paired between arms.
- **Index MAE** against the recorded continuous index.
- **Strong high-risk misses:** among slides with index ≤ −0.30, the rate at which the arm's score is ≥ 0, with the paired difference and one-sided 95% upper bound from `strong_high_risk_guard`.
- **Operating points:** score zero for the sign call. As a descriptive second view, the label-blind fixed-coverage mask at 662 of 1,428 of the roster, ties broken by the fixed opaque-ID hash. The L2 arm's frozen absolute cutoff 0.155319934171661 is also reported. The H1 arm has no frozen absolute cutoff and none is invented.
- Exact zero is audited separately, as in E511.

## Decision rule

Taken from the E511 section of the next-comparisons note and applied unchanged. The challenger advances over the comparator only if ΔAUROC ≥ +0.005 with the paired 95% interval above zero, and the strong high-risk miss-rate difference and its one-sided 95% upper bound are both at or below zero. The same rule applies to the optional secondary arm against the E503 head. A pass is reported as a retrospective replay. A failure on either contrast is final.

## One-read policy

- The test features are read once. The scorer writes the sealed score bundle with exclusive creation and prints its SHA-256 before outcomes are joined.
- The first decode of any test feature or outcome value spends the read, even if the Job later fails. A failed read is not retried with changed code, inputs or arms. Any rerun needs a new written decision from the user that names why the first read cannot count.
- No per-slide values leave the protected directory. Only the aggregate is registered.
- The result must not change which arms are frozen for E511.

## Gates before any read

1. The user approves the exact Job, target cluster, namespace and scope after choosing between reading now and waiting for E511 access.
2. A worker exists that pools the 308 test bags to CM5 means for the L2 and H1 archives. None exists: the E90 pooler refuses any archive under a `test` path. A renderer and manifest are not prepared yet for the same reason.
3. The common test roster is verified against the original families and assay linkage, and the paired eligible roster count is recorded.
4. The prepare script `scripts/ml/prepare_e507_retrospective_replay.py` passes against a recovered freeze whose manifest SHA-256 is recorded. The original E511 freeze is not recoverable in this checkout. The E554 freeze can serve instead once it exists.
5. For the optional secondary arm, FCOS counting on the test bags is separately approved.

## Consequence of the choice

Reading now spends the only retrospective read of the test set and leaves E511 as the independent comparison. It cannot be repeated, so the arms must be final before approval. Waiting keeps the read available, and a later E511 result then does not depend on any test contact by these heads.
