# E662: Describe slides by their single nuclei at 0.24 µm/px

Earlier models average whole tiles, most of them at 0.485 µm/px. Nuclear grade is judged one nucleus at a time and at higher magnification. The one earlier result that used fine detail, FCOS mitotic density at 0.24 µm/px, did add to the ridge. E662 embeds individual nuclei with H-optimus-1 and tests whether they add to [E563](../index.html#E563).

## Data

For each of the 1,732 development slides, the embedding job re-reads up to 64 random residual90 tiles at level 0. The field covers the same 109 µm as the original tile, now at 448 × 448 px.

Nuclei are found without a trained model: hematoxylin deconvolution, one Otsu threshold per slide, then a distance watershed. Objects must measure 10 to 250 µm² and lie inside the field. A nucleus vector is the average of the H-optimus-1 patch tokens it covers, weighted by covered pixels. One token spans 3.4 µm.

The dataset card is [e662_h1_l0_nuclei.yaml](../../../configs/data/derived/e662_h1_l0_nuclei.yaml).

## Arms

| Arm | Slide representation | Purpose |
|---|---|---|
| `nucleus_panther` | C=16 PANTHER prototypes fitted on single nuclei, plus their mean | Primary |
| `cls` | Mean CLS token of the same level-0 fields | Control for magnification and tile count |
| `patch` | Mean of all patch tokens | Control for the token readout |
| `nuclear`, `background` | Patch tokens on and off nuclei | Shows where the signal sits |
| `morphometry` | Size, shape, stain and crowding statistics | Needs no encoder |

Each arm joins the E563 kernel with weight 0, 0.25 or 0.5, chosen by family-grouped inner folds. Weight 0 is the E563 baseline. Prototypes, scaling and weights are fitted without the assessed slides.

## Rules

- **Before reading the fit**, open the 12 overlay images in `qc/` and check that the outlines follow nuclei. The fit refuses to run if more than 5% of slides have fewer than 50 nuclei.
- **Go** if `nucleus_panther` against E563 gains at least 0.005 out-of-fold AUROC with its 95% interval above 0, and the upper bound of the index MAE change is at most 0.
- **Credit nuclei only** if `nucleus_panther` also beats the `cls` arm by the same rule. If both beat E563 equally, the gain comes from magnification.
- The other arms are descriptive. The 304 validation slides have been reused and are descriptive too.

A pass would lead to a separate test on top of the E636 model, since nuclear features may repeat what mitotic density already provides.

## Jobs

Target `kubas-cluster`, namespace `rationai-jobs-ns`. Both embedding jobs were submitted on 2026-12-22 and failed on corrupt level-0 regions. The first manifest now holds the `-r2` retry, which skips and counts such fields and reuses finished slides. The retry was submitted on 2026-12-22. The fit has not been submitted.

| Manifest | Jobs | Resources per job | Estimated time |
|---|---|---|---|
| [e662-1-nucleus-embedding.jobs.json](e662-1-nucleus-embedding.jobs.json) | 2 | 1 A40, 16 CPU, 64 GiB | about 2.5 h |
| [e662-2-nucleus-fit.jobs.json](e662-2-nucleus-fit.jobs.json) | 1 | 8 CPU, 16 GiB | under 2 h, not measured |

The embedding time assumes 25 tiles/s, the A40 speed measured for a ViT-g/14 encoder in E549. If a shard stops, delete its Job, which also removes its Secret, and submit the same manifest again with `--job-name`. Finished slides are skipped. Submit the fit after both shards succeed. It reads their fixed output directory, so its manifest does not need to be rendered again.

```bash
export KUBECONFIG=~/.kube/config.yaml   # if kubas-cluster is not in your default kubeconfig
export HF_TOKEN=...   # a token with access to bioptimus/H-optimus-1
uv run --frozen --with kubernetes==36.0.3 python -m scripts.ml.submit_prepared_jobs outputs/experiment-overview/evidence/e662-1-nucleus-embedding.jobs.json --submit
uv run --frozen --with kubernetes==36.0.3 python -m scripts.ml.submit_prepared_jobs outputs/experiment-overview/evidence/e662-2-nucleus-fit.jobs.json --submit
```

After the shards finish, put the digests of `shard0.private.json` and `shard1.private.json` in the dataset card.

## Limits

- On a public breast H&E sample at 0.25 µm/px the outlines followed most nuclei, with a median area of 32 µm². Crowded, darkly stained epithelium was sometimes merged or missed. The method has not been checked on this cohort.
- 64 fields sample a small part of each slide. In E575, 200 random tiles lost 0.0026 AUROC against 3,000.
