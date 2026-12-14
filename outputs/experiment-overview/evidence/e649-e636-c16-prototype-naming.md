# E649 pathologist review of the 16 E636 prototypes

Generate the same review form as E648 for the E636 C16 epithelial-weighted PANTHER with FCOS interaction arm. This is the E636 variant with archival validation AUROC 0.86331. The E647 review uses a separate semi-NMF dictionary.

Use the frozen family-purged 1,427-slide training fit and original 304 archived validation bags. Reconstruct the C16 PCA/GMM and ridge/FCOS fit on the node used by the successful E642/E648 replays. Verify the archived validation metrics and FCOS coefficients at the E642 tolerance before selecting examples. The worker uses development inputs only.

For each prototype, show up to eight validation tiles from distinct accession families. Select from tiles whose largest GMM posterior belongs to the prototype and rank by squared Mahalanobis distance to its center. The HTML embeds each footprint and expandable H&E context. It records a suggested name, consistency rating, and notes for export as JSON. Assay labels, model scores, coordinates, slide identifiers and membership values stay outside the HTML.

The E649 CPU Job targets `kubas-cluster` in `rationai-jobs-ns` with four CPUs and 16 GiB RAM. It reads H&E through read-only mounts and writes `naming_c16.html`, private representative provenance and their checksum receipt to its own protected directory. A separate read-only download Job can mount only the HTML and receipt to retrieve the packet after completion. Both submissions require explicit approval.
