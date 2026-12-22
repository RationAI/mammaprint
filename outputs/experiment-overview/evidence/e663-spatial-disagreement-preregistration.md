# E663: How much the predicted index varies within a slide

The assay measures RNA from one piece of tumour. The model averages the whole section. If different parts of a section get clearly different predictions, part of the remaining error may depend on which part was assayed, and slides that disagree with themselves should be less reliable. [E570](../index.html#E570) added tile standard deviations as features and [E509](../index.html#E509) tested regional features. No record measures how far the prediction itself varies between regions, or relates that variation to the error.

## Method

The [E563](../index.html#E563) ridge is linear, so the prediction for a region is the average of its tile scores. The job streams each development bag once and scores its tiles with a ridge that never saw the slide. It cuts the slide into two halves along its principal axis, and each half into two quarters.

Disagreement is the mean squared deviation of the quarters from the slide score. It is compared with the exact expectation for random quarters of the same size, so ordinary tile sampling noise is not counted as spatial variation. Quarters are the prespecified measure and halves are descriptive.

## Questions and rules

1. **Can region choice explain much of the error?** Report the excess of observed over chance disagreement as a share of the out-of-fold mean squared error. If it is below 5%, stop working on tile or region sampling for this model.
2. **Does disagreement help choose which slides to answer?** Rank slides by `|score| / sqrt(a + b · disagreement)`, with `a` and `b` fitted on the other folds. Compare its wrong-sign rate with ranking by `|score|` alone. Coverage of 45% is primary. The rule passes if the 95% interval of the difference lies below 0. Coverages of 30%, 60% and 75% are secondary.

Also report the rank correlation between disagreement and absolute error after adjusting for `|score|`. The primary cohort is the 1,428 out-of-fold training slides. The 304 reused validation slides are descriptive.

## Job

Target `kubas-cluster`, namespace `rationai-jobs-ns`. Submitted and completed on 2026-12-22. The method and rules above were committed before the run. See the [aggregate](e663-spatial-disagreement-aggregate-20261222.json).

[e663-spatial-disagreement.jobs.json](e663-spatial-disagreement.jobs.json) holds one job with 4 CPUs and 8 GiB. It streams roughly 30 GB of saved embeddings and needs no GPU or Hugging Face token. The run time has not been measured.

```bash
export KUBECONFIG=~/.kube/config.yaml   # if kubas-cluster is not in your default kubeconfig
uv run --frozen --with kubernetes==36.0.3 python -m scripts.ml.submit_prepared_jobs outputs/experiment-overview/evidence/e663-spatial-disagreement.jobs.json --submit
```

## Limits

- This measures variation in the prediction within one section. Differences between tissue blocks can be larger and are not visible here, so a small share does not rule out sampling error in the label.
- A large share shows that region choice could matter. It does not show which region was assayed.
