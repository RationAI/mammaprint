# E655 validation concept review

Fit one 16-prototype PANTHER dictionary each for H-optimus-0, Virchow2, Prov-GigaPath, Midnight-12k, and Midnight-12k-SPECTRA. Use the same family-purged 1,427 training slides and the same 304 archived validation slides as [E649](../index.html#E649). Retain the existing H-optimus-1 C16 review as the reference.

Each job checks its embedding archives against recorded inventories and verifies the Residual90 coordinate digest and tile count on both development splits. The fit samples up to 64 ordered tiles per training slide using the E649 seed, fits randomized PCA with 64 components, and fits a 16-component diagonal Gaussian mixture with the E649 initialization and iteration settings. The review uses the mixture directly to assign tiles. Epithelial weighting and the FCOS mitotic-density interaction affect E649 slide prediction, so they are outside this morphology review. The jobs use no test embedding split, test slide images, or assay scores.

For each prototype, choose up to eight validation exemplars from distinct accession families. Each exemplar belongs to the prototype by its largest posterior and is ranked by squared Mahalanobis distance to that component’s center. The review uses the E649 footprint and context renderer and its name, consistency, and notes form. Reviewers see packet codes, prototype numbers, and images. Each job writes its own protected HTML, exemplar provenance, frozen PCA and mixture arrays, and aggregate receipt with artifact checksums and example counts. The receipt also records mixture convergence.

## Proposed submission

The five CPU Jobs target `kubas-cluster` in `rationai-jobs-ns`. Each requests 4 CPUs and 16 GiB RAM. They read pinned development embeddings from MLflow, mount the frozen roster and H&E paths read-only, and write to the job’s own protected directory under `/mnt/projects/mammaprint/magnification-mask-screen/`. Submit only with explicit approval. Once the packets finish, verify their receipts before retrieving the HTML for the doctor.

| Encoder | Manifest |
|---|---|
| H-optimus-0 | [Job](e655-c16-review-h-optimus-0.job.json) |
| Virchow2 | [Job](e655-c16-review-virchow2.job.json) |
| Prov-GigaPath | [Job](e655-c16-review-prov-gigapath.job.json) |
| Midnight-12k | [Job](e655-c16-review-midnight-12k.job.json) |
| Midnight-12k-SPECTRA | [Job](e655-c16-review-midnight-12k-spectra.job.json) |
