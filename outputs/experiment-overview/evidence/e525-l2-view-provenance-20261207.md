# E525 four-view recipe check

The offline check reused the two previously retrieved, outcome-blind E521 fields, one MRXS and one TIFF. It verified their frozen tile alignment and recovered the prior tissue and CM5 mask projections from the lossless overlays. [E521 provenance review](e521-l2-view-provenance-20261207.md)

The pinned recipe reproduced the cached combined view pixel for pixel. Rotation-only reoriented the fields with unchanged RGB values. Undoing rotation in the combined view reproduced stain-only exactly. Both mask projections followed the registered orientation, and bright pixels stayed unchanged after restoring that orientation.

On the full E525 cohort, mean absolute score drift was 0.01847 for rotation-only, 0.01907 for the combined view and 0.00543 for stain-only. The replay confirms the transforms on the two retrieved fields. Original producer pixel equivalence, full-cohort encoder parity and the cause of the score changes remain outside that evidence. [E525 aggregate](e525-l2-stain-perturbation-aggregate-20261207.json)
