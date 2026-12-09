# Sweep dashboard and comparison figures

## Validation sweep

Run the validation exporter from the repository root. It joins the published
October snapshot to `mlflow/checkpoint-aligned-validation.csv` in the same
snapshot directory.

```sh
uv run python -m scripts.ml.export_validation_sweep
```

Open `outputs/sweep-dashboard/validation-20261209/index.html` offline. The output
directory also contains a run CSV with `validation_f1`, the three-seed ranking,
and the one-factor comparisons. The ranking averages the F1 at each seed's
first minimum logged validation loss. The matched group view averages scores
across shared configurations. Mask and level variants can have different
validation membership.

Pass `--predictions PATH` to add paired patient-bootstrap intervals for eligible
neighbors. The private input CSV needs `run_id`, `split` (`validation`),
`checkpoint_step` (the MLflow logging step), `slide_id`, `patient_id`, and
binary `target` and `prediction` columns. Use each run's original decision rule.
The exporter checks the run and checkpoint IDs and replays its logged F1. For
each pair with all six runs available, it restricts to slides shared across all
six, checks patient and target agreement, and resamples patients together in
2,000 replicates. The output contains aggregate scores and sample counts only.
The reused validation set makes the comparisons exploratory.

## Original test dashboard

`charts.js` owns the comparison calculations, labels, palette, distribution plots
and interaction heatmaps. The interactive dashboard and report exporter both call
this module. Report generation does not reimplement the statistics or chart marks.

## Rebuild an existing snapshot and its figures

From the repository root:

```sh
uv run python scripts/ml/export_sweep_dashboard.py \
  --output-dir outputs/sweep-dashboard/2026-10-17 \
  --reuse-snapshot --comparison-figures
```

`--reuse-snapshot` reads the existing `snapshot.json` and validates the CSV hash;
it does not fetch new runs or publish anything. Omitting it performs the normal
MLflow export. Publication still requires `--publish`.

## Generate figures from a downloaded dashboard

```sh
uv run python scripts/ml/export_sweep_comparison.py \
  --input ~/Downloads/mammaprint/index.html \
  --output-dir ~/Downloads/mammaprint/comparison-figures
```

The input can be the portable dashboard HTML, a `{meta, rows}` snapshot JSON, or
the compact `{meta, columns, values}` JSON embedded in the dashboard. Node.js is
required. PNG generation uses locally installed Chrome/Chromium in an isolated
temporary profile; `--browser PATH` selects a browser explicitly. `--svg-only`
generates the vector figures and gallery without a browser.

To produce a separate mean/median/max F1 version:

```sh
uv run python scripts/ml/export_sweep_comparison.py \
  --input ~/Downloads/mammaprint/index.html \
  --summary mean-median-max
```

This mode defaults to `comparison-figures-mean-median-max`, leaving the original
figure directory untouched. The default `--summary mean` retains the existing
charts. Median and max are computed across retained configuration seed means;
max is not the best individual seed. Point plots retain only mean diamonds,
sample SD whiskers and faint points. The alternate output adds tables of all
three statistics, three-statistic heatmaps, and `objective-summary.svg/png`.
Its broad comparison plots use a shared 50–85% F1 range to focus on the main
cluster. Left-edge triangles and counts identify configuration points below the
axis; every configuration still contributes to all statistics. All means and SD
endpoints remain visible. The candidate seed plot uses its own tighter automatic
range. The shared renderer's opt-in `cropPoints` setting crops only individual
points: requested ranges still expand if needed to retain summary endpoints.
Candidate tables summarize the individual seeds within each configuration;
their median and max therefore refer to seed scores instead.

Outputs:

- `single-hyperparameter.svg` / `.png`: one matched comparison per parameter.
- `interactions.svg` / `.png`: the specified joint comparisons.
- `candidate-seeds.svg` / `.png`: the five candidates discussed in the report.
- `comparison-figures.html`: an offline gallery with embedded vector figures
  and, in the alternate mode, mean/median/max tables after each comparison.
- `comparison-manifest.json`: source and code hashes, selected settings, per-run
  scores, configuration means, sample SDs and paired comparisons.

## Reading the figures

For one-parameter comparisons, faint dots represent individual configurations,
each averaged across selected seeds. Diamonds show group means; whiskers show
sample SD across configuration means, matching the dashboard. Candidate plots
show individual seed scores and sample seed SD instead. Neither is a confidence
interval for performance on independent cohorts.

Heatmaps use the same green as the dashboard. Cells show the score without
repeating configuration counts. Missing or unsupported cells remain blank.
The interactive heatmap uses the currently selected comparison groups, metric,
seeds and comparison basis. Axes can be changed using its row/column controls.
Changing axes is preserved when saving the view.

The views are declared in `export_sweep_comparison.py`; add further reproducible
report comparisons there and additional chart formats in the shared `charts.js`.
Figures use the supplied dated snapshot, not current live MLflow state.

## Validation

```sh
node --test tests/ml/test_sweep_dashboard.cjs
node --check scripts/ml/sweep_dashboard/dashboard.js
```
