# E509 spatial screen result and input review

The E509 job completed at 15:44:15 UTC on 7 December 2026. All five outer-fold screens were inconclusive. The aggregate covers 1,428 original training slides in 1,413 families. The decoded CM5 means reproduced the parent cache exactly, and the maximum absolute difference from the E492 baseline was 2.12 × 10⁻¹⁴. [Completion receipt](e509-spatial-fit-completion-20261207.json) · [Screen aggregate](e509-spatial-fit-aggregate-20261207.json)

## Screen and development criteria

For each outer partition, the reported ρ is the inner-fold Spearman correlation with the baseline residual. Each arm used the ridge penalty that minimized inner residual MAE. The within-scale control clusters individual CM5 tile embeddings. [Protocol](../next-comparisons-20261207.md#4-e509-larger-window-regional-pooling) · [Deployed model](../../../scripts/ml/e509_deployed/e509_spatial_model.py)

| Outer fold | Context | Context shuffle | Heterogeneity | Heterogeneity shuffle | Hotspots | Hotspots shuffle | Within-scale |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 1 | 0.0778 | −0.0075 | 0.0686 | 0.0744 | −0.0322 | −0.0038 | 0.1202 |
| 2 | 0.0997 | −0.0049 | 0.1120 | 0.1057 | −0.0440 | −0.0243 | 0.1092 |
| 3 | 0.1594 | −0.0225 | 0.0639 | 0.0488 | −0.0182 | −0.0132 | 0.1492 |
| 4 | 0.0813 | −0.0002 | 0.0627 | 0.0543 | −0.0184 | −0.0144 | 0.0845 |
| 5 | 0.0823 | 0.0116 | 0.0743 | 0.0622 | 0.0332 | 0.0242 | 0.1114 |

A block needed ρ ≥ 0.20 and a higher ρ than its matched shuffle to advance. No block reached 0.20. Context beat its shuffle in all five folds, heterogeneity in four, and hotspots in one. The stop rule required all three blocks to fall below 0.15 and none to beat its shuffle. Context beat its shuffle in every fold and also exceeded 0.15 in fold 3. [Screen aggregate](e509-spatial-fit-aggregate-20261207.json)

With zero selected folds, the worker skipped the outer efficacy fit. The development criteria required paired ΔAUROC of at least +0.005 with a lower 95% confidence bound above zero, lower index MAE than raw L2 CM5 ridge, and performance at least as good as the E36 reference on AUROC (0.845589) and index MAE (0.163668). The aggregate records a false development gate. [Deployed worker](../../../scripts/ml/e509_deployed/run_e509_spatial_fit.py) · [Deployed model](../../../scripts/ml/e509_deployed/e509_spatial_model.py)

The within-scale control was higher than context in four folds. Because the context dictionary pools CM5 tiles together with the other tissue tiles in each matched cell, the shuffle advantage could reflect shared tile composition, surrounding tissue or both. In the heterogeneity arm, six of the seven summary statistics per scale stay the same when scores change spatial position. The shuffle can change Moran's I, the term based on adjacency within the grid. The experiment ends at the planned screen, with those questions about spatial signal unresolved. [Region statistics](../../../scripts/ml/p1_region_statistics.py) · [Screen aggregate](e509-spatial-fit-aggregate-20261207.json)

## Source geometry on two blinded controls

Two outcome-blind controls, one MRXS and one TIFF, came from the previously sealed development panel and matched the E509 roster checksum. Both pinned training inventories matched on a new listing. The review read only the Parquet footer and coordinate pages for the four selected source objects. On both controls the CM5 tile coordinates exactly matched the original CM5 tiler and were present in the E509 tissue coordinates. Resolved embedding and tiler configurations connected the archive geometry to the original tissue TIFF and CM5 heatmap. The inspected H&E crops were bound to those same original slide sources. [Original CM5 card](../../../configs/data/embedded/cancer_mask_5/l2.yaml) · [Original tissue card](../../../configs/data/embedded/tissue_only/l2.yaml) · [Paired-source verification](../../../scripts/ml/audit_e509_p1_pairing.py) · [Sealed control procedure](e515-fcos-tissue-preregistration.md)

In both native crops, the tissue overlay followed stained structures, and the coarse CM5 heatmap extended across adjacent pale spaces. The exact 4-, 8- and 12-step cells included mixtures of stained structures and pale spaces. As expected for cells defined by tile coordinates, a cell with CM5 tile support could cover areas outside the local mask boundaries. These two examples illustrate how the source geometry enters E509. The prevalence of the mask differences and their effect on the screen remain unknown. The full coordinate audit independently found a matched tissue region for every occupied CM5 region at all three window sizes. [Coordinate audit](e509-full-coordinate-audit-20261207.json) · [Region statistics](../../../scripts/ml/p1_region_statistics.py)
