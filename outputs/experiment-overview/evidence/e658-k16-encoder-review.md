# E658 semi-NMF concept review for the matched ridge models

Fit separate 16-concept dictionaries for H-optimus-1, H-optimus-0, Virchow2, Prov-GigaPath, Midnight-12k, and Midnight-12k-SPECTRA. All six use the same L1 CM5 Residual90 coordinates, train and validation slides, sampling rules, and naming form. The image encoder supplies tile embeddings, the historical semi-NMF protocol finds concepts, and normalized α=1 ridge on each slide’s mean embedding predicts the MammaPrint index. [Historical concept method](../index.html#MP-K16-CONCEPT-DICTIONARY) · [H-optimus-1 ridge precedent](../index.html#E647)

Each job verifies the published embedding inventory and the common Residual90 coordinate digest, then replays its encoder’s registered grouped OOF and archival validation ridge AUROC and index MAE. Fit the dictionary from the same seeded sample of up to 500 tiles on each of 400 training slides. The sampling pool excludes training families present on validation, leaving 1,427 eligible slides. E647 centers the sample and uses signed atoms, nonnegative coefficients, 16 unit-norm atoms, seed 42, one pass, 25,600 tiles per batch, 200 NNLS iterations, forgetting 0.95 and ridge 1e-6. All six jobs use these settings and the pinned historical source.

Encode the same 304 validation slides and select up to eight high-share tiles from different slides per concept using the E647 eligibility and ranking rules. Each blinded HTML page includes a footprint and expandable tissue context. The reader can record a name, mark a concept mixed, suggest an index direction, identify a duplicate, and copy their answers as JSON before revealing model effects.

The jobs compare original ridge scores with scores reconstructed through the dictionary, and report index MAE, RMSE, tail error, threshold agreement, and AUROC. The signed effects describe changing one coefficient in the reconstructed embeddings while holding the ridge head and other coefficients fixed. Use reconstruction fidelity when interpreting those effects. The jobs use only training and validation embedding splits and render only validation slide images.

## Proposed submission

Six CPU Jobs on `kubas-cluster` in `rationai-jobs-ns`, each requesting 4 CPUs and 16 GiB RAM. They read the pinned embedding archives, development roster and mapping, and selected validation H&E. They write separate protected outputs under `/mnt/projects/mammaprint/magnification-mask-screen/`. Each output holds the HTML, dictionary, frozen ridge head, validation coefficients, private example provenance, and checksum manifest. Each submission requires explicit approval.

| Encoder | Manifest |
|---|---|
| H-optimus-1 | [Job](e658-k16-review-h-optimus-1.job.json) |
| H-optimus-0 | [Job](e658-k16-review-h-optimus-0.job.json) |
| Virchow2 | [Job](e658-k16-review-virchow2.job.json) |
| Prov-GigaPath | [Job](e658-k16-review-prov-gigapath.job.json) |
| Midnight-12k | [Job](e658-k16-review-midnight-12k.job.json) |
| Midnight-12k-SPECTRA | [Job](e658-k16-review-midnight-12k-spectra.job.json) |
