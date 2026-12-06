# MammaPrint experiment overview

Open [index.html](index.html) in a browser. The page works from a local checkout without a server. Search or filter by changed factor, job status, or verdict. When you select both a changed factor and a verdict, they must match the same comparison. **No comparison verdict** finds records with no comparisons. Expand an experiment for its run and report links, click its baseline to follow the comparison, and use **Compared against this run** to follow the branches that used it as a baseline.

## Explore the comparison graph

Choose **Graph** to see how experiments branch from registered baselines. Arrows point from the baseline to the experiment that used it. Search by experiment ID or title, zoom or pan the view, and select a node to open its experiment or follow a neighboring node. Records with no graph connections still appear. Comparisons linked to source reports can be opened from their experiment cards.

## Rank runs

Each expanded experiment begins with a **Results** panel. It shows the recorded metrics by arm and cohort, paired changes and available 95% confidence intervals, and the reported outcomes for studies such as field reviews.

Open **Rank runs** to sort completed model arms on the same evaluation cohort. **AUROC** ranks how well the score separates the two assay-sign classes. Higher is better. **Index MAE** measures the average absolute error on the continuous assay index. Lower is better.

The 304-slide validation cohort has been reused for development. Treat its rankings as retrospective and read the paired AUROC interval where recorded. Grouped training results pool out-of-fold predictions from the original five folds and exclude related accession families from fitting. These scores stay within their own cohort. Local field reviews, morphology endpoints, and studies on selected subsets keep their results in their experiment entries.

## Datasets

Datasets are defined by the YAML cards under `configs/data`. The [dataset catalog](../dataset-overview/README.md) is generated from those cards and links each card to the records here. When a record produces or uses a dataset, put the card path (`../../configs/data/...yaml`) in its `links`, or cite the split run IDs, so that the catalog can link them.

## Record an experiment

[`experiments.jsonl`](experiments.jsonl) is the source of truth for the overview. Each line is a complete JSON record. Run these commands from the repository root with Python 3.

```bash
python3 scripts/ml/experiment_overview.py add /tmp/new-experiment.json
python3 scripts/ml/experiment_overview.py show E109 > /tmp/experiment-update.json
python3 scripts/ml/experiment_overview.py update /tmp/experiment-update.json
python3 scripts/ml/experiment_overview.py validate
```

`add` and `update` regenerate `index.html`. They also accept `-` to read JSON from standard input. Edit the file produced by `show` before running `update`. After editing the JSONL directly, run `python3 scripts/ml/experiment_overview.py build` and reload the page.

This example shows a planned single-variable comparison. Replace its ID and values with the experiment being recorded.

```json
{
  "id": "E109",
  "date": "2026-12-05",
  "title": "Compare two L2 cancer mask cutoffs",
  "status": "planned",
  "description": "Check whether a stricter cutoff improves the slide-level index prediction.",
  "data": {
    "source": "Existing L2 Virchow2 tile embeddings and registered cancer scores",
    "split": "Frozen 1,428 training and 304 archived validation slides. Use grouped training OOF for selection."
  },
  "comparisons": [
    {
      "baseline": "L2 CM5 ridge",
      "baseline_id": "REF-L2-CM5",
      "changes": [{"factor": "mask", "from": "Cancer score >0.50", "to": "Cancer score >0.55"}],
      "held_fixed": "Magnification, embedding encoder, slide roster, pooling and ridge penalty",
      "verdict": "pending",
      "result": "Measure paired AUROC and index MAE on the same slides."
    }
  ],
  "links": [
    {"label": "CM5 cutoff sensitivity", "url": "../mask-error-driven-loop-20261205/cm5-cutoff-sensitivity.md"}
  ]
}
```

- Add one comparison per baseline or independently interpretable contrast. Set `baseline_id` to the exact registered baseline to create links in both directions. Use `baseline_url` for a source link to a comparison arm described in a report. A reusable baseline may have its own record with `kind` set to `reference`.
- When several factors change together, list each change in the same comparison and name the settings that actually stayed fixed. Use an empty `comparisons` array for work with no comparator, such as a transport preflight. Use `outcome` for its finding.
- Put the metric, paired difference or counts and the evidence scope in `result`. Name the source cohort and split, including whether validation was reused or the work used external morphology labels. Add `decision` when the result changes what to keep or test next.
- Put verified run and report URLs in `tracking` as `{ "kind": "mlflow_run", "label": "…", "url": "…" }`. The supported kinds are `mlflow_run`, `mlflow_report`, `cluster_job` and `cluster_report`. Use `cluster_job` for a job page or captured job status and `cluster_report` for an output artifact. Keep job manifests and dataset cards under `links`.
- Use `scores` for comparable completed model arms. For example, a score row can be `{ "label": "L2 CM5 ridge", "cohort": "archived_val_304", "auroc": 0.8294314381270903, "index_mae": 0.18881688487899084, "source_url": "../mask-error-driven-loop-20261205/scale-error-overlap-results/metrics.csv" }`. The `record_grouped_oof_v1` cohort is reserved for pooled predictions covering the same 1,428 training slides and original five grouped folds. When verified, add the paired `delta_auroc`, `baseline` name, and a two-value `delta_auroc_ci`. Record sweep-selected arms as exploratory in their labels.
- Use `completed`, `in_progress`, `prepared`, `awaiting_approval`, `blocked` or `planned` for status. A completed preflight can have a descriptive outcome. Use `improved`, `no_clear_gain`, `worse`, `mixed`, `descriptive` or `pending` for each comparison verdict.
- The change factors are `mask`, `magnification`, `field of view`, `training`, `embedding`, `data`, `evaluation`, `review`, `quality control`, `augmentation` and `other`. Links can be HTTPS URLs or repository paths relative to this directory. Keep private scratch paths and slide identifiers out of the register.
