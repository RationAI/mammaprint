# MammaPrint Annex B draft

This draft records the choices the analyst can prepare. [XAI-A-22](https://youtrack.rationai.cloud.e-infra.cz/articles/XAI-A-22/Protocol-Evaluating-concept-based-explanations-against-histology) requires the application parameters before A1 and a second commit at A4 that freezes the final catalogue, chosen fits, script and sample sizes before the evaluation draw.

| Parameter | Draft |
|---|---|
| Model to explain | Use the frozen H-optimus-1 PANTHER C16 + FCOS fit as the primary model. For the encoder comparison, keep the six E658 mean-pooled ridge models on the matched footprints. Treat the PANTHER C24 gallery as a descriptive review unless the team specifies a formal C24 analysis before the freeze. |
| Output | Continuous MammaPrint index. Higher index means lower predicted risk. Tile direction is the original index minus the index after removing that tile. For C16, recompute PANTHER pooling while holding the recorded slide-level FCOS input fixed. Record that intervention at the freeze. |
| Parts | L1 CM5 Residual90. 224-pixel tiles on a 224-pixel stride at the recorded WSI pyramid level. Inherit the frozen tile roster and scale from E562. |
| Concept method | PANTHER C16 has 16 intrinsic prototypes in the fixed predictor. Freeze how its nonnegative responsibilities will be used and document the fixed-fit treatment relative to A3. For the linear models, use plain semi-NMF and apply A3 on development data. The existing E658 dictionaries provide a one-seed K16 starting point. Record the candidate K grid, three seeds, and common method in the final Annex B. |
| Training | Original 1,428-slide development training roster. The fit for the 304 validation slides used 1,427 eligible training slides after removing the training slide whose accession family also appears in validation. |
| Development | The 304 archived validation slides. Use them for the catalogue pilot and fit selection. |
| Formal evaluation | Open. The 308 historical test slides are family-disjoint from train and validation in the pinned mapping. E642 and E650 scored them, E651 swept coverage descriptively, and E652 evaluated cutoffs chosen on validation. Review that exposure and decide the formal evaluation roster before A1. Document which data were seen before each choice. There is no verified independent cohort in the register yet. |
| Strata | Open until the evaluation roster and available centre metadata are known. Specify the strata or a single stratum before the freeze. |
| Roles | Proposed catalogue author is Ruda. Confirm who will label the pilot and main sample. Each reader labels independently. |
| Budget and sizes | Use the protocol default of 10 hours per application as the planning assumption. Derive the main sample size from the primary reader's median time on the 30-tile pilot. |
| Viewer | xOpat with an outlined tile for the formal context step. The prepared pilot displays the same footprint and outlined 3 × 3 context in its HTML. Confirm this pilot presentation before freezing. |
| Thresholds and seeds | Protocol defaults for faithfulness and stability, with the pilot draw seed 20261216. Pin the main sampling and analysis seeds at the freeze. |

[Frozen model](../index.html#E659) · [Matched ridge fits](../index.html#E658) · [C24](../index.html#E648) · [C16](../index.html#E649) · [Historical test](../index.html#E650) · [Coverage sweep](../index.html#E651) · [Fixed-cutoff evaluation](../index.html#E652) · [Independent cohort audit](../index.html#MP-INDEPENDENT-COHORT-AUDIT)

## Custody and overlap

The analyst checked the SHA-256 of the fixed development roster and full mapping against the repository pins, reconciled the development rows by slide, split and accession, then applied the repository's normalized accession-family function.

| Split | Slides | Normalized accession families |
|---|---:|---:|
| Development train | 1,428 | 1,413 |
| Archived validation | 304 | 302 |
| Historical test | 308 | 306 |

Train and validation share one family. One training slide belongs to that family. Test shares zero families with either development split. The earlier WSI-filename audit found all 304 current validation slides in both historical concept-report validation archives. The legacy M3-S1 and CM5-L2 attention reports each contain 16 named concepts with a pre-reveal export. The legacy reports and the eight new exemplar galleries can support descriptive naming and cross-reference after the new blind labels are locked. The independent catalogue author works from practice and literature.

[M3-S1 labels](https://xopat.rationai.cloud.trusted.e-infra.cz/api/html/secure_mlflow/84/daaaf4e6a1ff4b03a97f9675e9583048/artifacts/val/pathologist-review.html?js=1) · [CM5-L2 labels](https://xopat.rationai.cloud.trusted.e-infra.cz/api/html/secure_mlflow/84/cd6fd7234ce841f68bc345fb1ed1ab24/artifacts/val/pathologist-review.html?js=1) · [Eight validation galleries](https://rationai.slack.com/archives/D09GG00R1L1/p1797246081090049)

## Analyst run order

1. Review the draft application parameters with the breast team and obtain the independent catalogue CSV. The [catalogue editor](../../../scripts/ml/xai_a22_catalogue.html) exports the six protocol fields.
2. With the draft in hand, render the 30-tile [E660 pilot](../index.html#E660) manifest locally using `python -m scripts.ml.render_e660_catalogue_pilot_job --catalogue-draft <path>`. Review the manifest and obtain explicit submission approval. Its proposed scope is one job on `kubas-cluster` in `rationai-jobs-ns`, with 2 CPUs and 8 GiB. It reads the pinned validation archive, E563 tile counts, frozen selection geometry, and selected WSIs. It writes one protected PROJECTS output directory containing the standalone pilot HTML, private sample key, catalogue draft and receipt.
3. Use the same frozen catalogue candidate in the pilot HTML shown to all readers. Collect the CSVs, summarize agreement and time per tile, and return disagreements to the catalogue author for revision. Commit the final catalogue. Run the A3 faithfulness and stability work on training and development data in parallel.
4. Finish the main analysis implementation and verify it on pilot labels, planted associations, and random labels. Commit the A4 freeze before running on the formal evaluation roster.
5. After A4, compute the original-model leave-one-out weight and signed direction on each eligible evaluation tile. Draw reliance-weighted tiles and uniform controls using the frozen strata and sizes. Shuffle the reviewer tiles. Keep the sample key and outcome data outside the HTML.
6. After the reader CSVs are locked, run the frozen within-slide permutation tests and false-discovery correction for coherence, compute the share of total reliance on coherent concepts using the complete evaluation inventory, and run the prescribed direction test. Add the descriptive morphology crosswalk after labels are locked.
