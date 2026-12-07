# L1 tissue attention on the 305-slide validation roster

The three Virchow2 fits completed. The selected checkpoint artifacts agree with the minimum logged validation MSE, and the reported metrics come from the corresponding step. The checkpoint global step is one greater than the metric step. The resolved configurations match across Virchow2 seeds apart from seed and run metadata. [Selected checkpoint receipt](mp-l1-v2-tissue-attention-selected-20261207.json)

The published Virchow2 and H-optimus-1 tissue cards match on 1,429 training and 305 validation file stems per encoder. Both series use a frozen encoder, 512-unit gated attention, a linear regression head with dropout 0.5, MSE, Adam and minimum-validation-MSE checkpoint selection. The historical control was also replayed from its saved checkpoints. [Roster and recipe receipt](mp-l1-encoder-mask-mil.json) · [Historical H-optimus-1 record](../index.html#MP-H1-L1-MIL)

| Virchow2 seed | Selected epoch | Validation MSE | Validation AUROC | Validation MAE | Validation Spearman | AUROC difference vs H-optimus-1 | MAE difference vs H-optimus-1 |
|---:|---:|---:|---:|---:|---:|---:|---:|
| 0 | 26 | 0.05448 | 0.82945 | 0.18788 | 0.64081 | −0.01501 | +0.00283 |
| 1 | 30 | 0.05442 | 0.83131 | 0.18854 | 0.64812 | −0.01393 | +0.00428 |
| 2 | 11 | 0.05303 | 0.83648 | 0.18585 | 0.65063 | −0.01372 | +0.00407 |

Across seeds, Virchow2 AUROC was 0.83241 ± 0.00364 and MAE was 0.18742 ± 0.00140. The registered H-optimus-1 values were 0.84663 ± 0.00311 and 0.18370 ± 0.00170. The Virchow2 means were 0.01422 lower in AUROC and 0.00373 higher in MAE. H-optimus-1 had higher AUROC and lower MAE in every seed. Virchow2 MSE averaged 0.05398 ± 0.00082 and Spearman 0.64652 ± 0.00510. The full-roster historical record provides AUROC and MAE for comparison.

The SDs summarize variation across three fits on the same reused validation set. A paired uncertainty estimate and strong-risk miss comparison require per-slide output from the exact six selected checkpoints joined to the original 305-slide tissue roster, signed assay targets and normalized accession families in protected storage. The receipt verifies the current saved checkpoint metadata and its selected metric step. A separate forward replay on that roster would verify the saved Virchow2 scores. Studying whether tissue quality accounts for model disagreements would also require blinded native H&E and the original tissue and QC masks registered to matched retained tile coordinates.
