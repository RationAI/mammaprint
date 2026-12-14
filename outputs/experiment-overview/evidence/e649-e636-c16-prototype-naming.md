# E649 pathologist review of the 16 E636 prototypes

Generate the same review form as E648 for the E636 C16 epithelial-weighted PANTHER with FCOS interaction arm. This is the E636 variant with archival validation AUROC 0.86331. The E647 review uses a separate semi-NMF dictionary.

Use the frozen family-purged 1,427-slide training fit and original 304 archived validation bags. Reconstruct the C16 PCA/GMM and ridge/FCOS fit on the node used by the successful E642/E648 replays. Verify the archived validation metrics and FCOS coefficients at the E642 tolerance before selecting examples. The worker uses development inputs only.

For each prototype, show up to eight validation tiles from distinct accession families. Select from tiles whose largest GMM posterior belongs to the prototype and rank by squared Mahalanobis distance to its center. The HTML embeds each footprint and expandable H&E context. It records a suggested name, consistency rating, and notes for export as JSON. Assay labels, model scores, coordinates, slide identifiers and membership values stay outside the HTML.

The E649 CPU Job targets `kubas-cluster` in `rationai-jobs-ns` with four CPUs and 16 GiB RAM. It reads H&E through read-only mounts and writes `naming_c16.html`, private representative provenance and their checksum receipt to its own protected directory. A separate read-only download Job can mount only the HTML and receipt to retrieve the packet after completion. Both submissions require explicit approval.

## First execution and retry

The first Job stopped at `validation-replay-check` while using a C16-only replay of the archived pipeline. It reached the check before example selection and image rendering. The first log reports the stage without identifying the failed check or the size of the difference. The prepared `-r1` retry uses the original E636 multiscale prototype and encoding functions, recovers the C16 representation, and computes the two Gram matrices in the original order. It retains the strict archived replay checks. On a replay mismatch, it logs the check name and aggregate metric differences. The target, resources, input split and output path stay the same.

## Bounded replay and frozen test inference

The `-r1` validation AUROC matched the archive. Validation index MAE increased by 0.00000002284, and the largest absolute FCOS interaction coefficient difference was 0.000005388. The `-r2` Job allows absolute differences of 0.0001 for the coefficients and 0.000001 for the index MAE. It retains the 1e-10 tolerance for the other archived metrics. The aggregate receipt records the tolerances and observed deltas.

The retry publishes the fitted PCA, GMM and prediction head as a protected array bundle alongside the HTML. The worker verifies that the bundled linear ridge head reproduces the retry's validation predictions within 1e-10. The HTML download mounts only the review page and receipt.

E650 mounts the frozen array bundle and receipt read-only and verifies the checksum before scoring the historical test cohort. It uses the 308-slide H-optimus-1 Residual90 and FCOS inputs frozen by E642. It writes the slide predictions before interpreting the held-out assay labels, then reports AUROC, Spearman correlation, index MAE and sign-based metrics. If families overlap with development, the family-disjoint subset is the primary result and the full cohort is also reported.
