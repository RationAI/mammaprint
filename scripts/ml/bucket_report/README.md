# Prediction bucket and scatter reports

`scripts/ml/build_bucket_report.py` turns **saved slide-level predictions**
into one shareable HTML report. It does not load models, read WSI pixels, recompute
explanations, submit jobs, or write to MLflow. No GPU is needed.

Each report covers one regression or binary classification run.

## Quick start

Run from the repository root. Python 3.12+ is required. The script declares its
lightweight reporting dependencies in PEP 723 metadata, independently of the
training environment:

```bash
uv run --script scripts/ml/build_bucket_report.py \
  --input-dir /path/to/explanation-artifacts \
  --output outputs/regression-review
```

The input directory contains `slides.parquet` and, preferably, `manifest.json`.
An existing environment with pandas, PyArrow and PyYAML can instead run
`python scripts/ml/build_bucket_report.py ...`; MLflow is imported only in remote
mode. `uv` also installs `mlflow-skinny` for remote artifact retrieval. No PyTorch,
CUDA, Codex installation, browser, web server or Node is required to **build** the
report. Dependency bounds are compatible ranges, not a frozen environment.

For a saved MLflow **explanation run**, supply its tracking server:

```bash
uv run --script scripts/ml/build_bucket_report.py \
  --run-id aaa4dc8412674373a4f8ec19055e0042 \
  --tracking-uri https://mlflow-s3.rationai.cloud.trusted.e-infra.cz \
  --config configs/reports/regression_buckets.yaml \
  --output outputs/l3-regression-review
```

`MLFLOW_TRACKING_URI` can replace `--tracking-uri`. Existing MLflow credentials
and artifact permissions apply; do not place credentials in the report config.
Remote mode makes read-only calls to get the run and download
`explanations/slides.parquet` and `explanations/manifest.json`. It downloads no
checkpoints, tile tables or heatmap images. Override `--artifact-path` if those
two files are stored under a different artifact directory. Temporary downloads
are removed on completion. The manifest must match both the requested run and
its experiment. Use the explanation run ID, not its source training run ID.

Open the generated `index.html` in Chrome. You can send **just that file**:
all chart code, styles and data are embedded, so the report works offline.
Slide links need internet and the recipient's own access to xOpat. The HTML
contains slide identifiers and numeric results; use the same sharing rules as
the source report. Credentials are not embedded by the script. URLs containing
embedded username/password credentials are rejected.

## Configuration and input schema

The default profile is `configs/reports/regression_buckets.yaml`. Copy it for
another regression target and pass `--config`. For BCE, pass
`--config configs/reports/classification_buckets.yaml`. That profile reads
`label/luminal_a_logit` as the binary recorded label (Luminal B = 0, Luminal A = 1)
and `prediction_probability/luminal_a_logit` as the predicted Luminal A probability.
It uses probability ≥ 0.5 for Luminal A, equivalent to logit ≥ 0 for these runs.
Probability error is the absolute difference between probability and label, so
its MAE and the regression index MAE use different scales.

Every listed key is required;
unknown keys fail to catch misspellings. Use YAML `null` for `manifest_mae_key`
when no corresponding manifest metric exists.

| Setting | Meaning |
|---|---|
| `task` | `regression` for scalar indices, `classification` for binary labels and probabilities in [0, 1]. |
| `title`, `value_label`, `units` | Report title, target label and error units. |
| `columns` | Explicit input column mappings (see below). |
| `class_threshold` | Values **greater than or equal** to this boundary are positive. |
| `positive_class`, `negative_class` | Display names for those two classes. |
| `index_edges`, `index_labels` | Strictly increasing boundaries and unique names for recorded/predicted bins. Edges must span negative to positive infinity and include the class threshold as an interior edge. |
| `error_edges` | Strictly increasing absolute-error boundaries, starting at 0 and ending at positive infinity. Fixed edges make bucket definitions consistent across separately generated reports. |
| `manifest_mae_key` | Key under `manifest.json` → `cohort_metrics` to check, or `null`. |
| `manifest_mae_tolerance` | Nonnegative absolute tolerance for that comparison; default `0.000001`. |

Intervals include the lower endpoint and exclude the upper endpoint, including
values exactly at −0.3, −0.1, 0, 0.1 and 0.3. Infinite outer bins retain outliers.
At most 30 index bins and 50 error bins are supported for readability. Errors
are calculated from the saved numeric values, with no rounding before grouping.
Rounding to four decimal places is for display only. Therefore a value displayed
as a boundary can actually lie just below it in the saved data.

| `columns` entry | Default column | Required? |
|---|---|---|
| `slide_id` | `slide_id` | Yes; nonempty and unique across **all** input rows. |
| `recorded` | `mammaprint_index` | Yes; recorded scalar value. |
| `predicted` | `prediction_raw/mammaprint_index` | Yes; model output in the same units. |
| `record` | `record_num` | Optional; shared records are allowed. |
| `status` | `status` | Optional; when present, only `ok` rows are eligible. |
| `viewer_url` | `viewer_url` | Optional; original HTTP(S) link retained without reconstruction. |
| `viewer_status` | `viewer_status` | Optional; when present, must be `ok` to expose the link. |
| `overlay_status` | `overlay_status` | Optional; when present, must be `ok` to expose the link. |

Rows with unsuccessful status, missing/nonfinite recorded values or predictions,
or a nonfinite computed error are excluded with explicit reasons. With no
eligible slides, generation fails. Missing or unsafe viewer URLs and unsuccessful
overlay/viewer statuses disable the link **without removing a valid prediction**
from the analysis. No live access check is implied by a valid saved link.

Local `manifest.json` is optional. When present, the report retains source run,
training run and split metadata. The source Parquet and configuration file hashes
are saved for provenance. If the configured manifest MAE exists and the numeric
cohort has not been reduced, a mismatch fails generation. If rows were excluded
for invalid numeric data, the check is marked `different_cohort`; no misleading
comparison to the original aggregate is made. A missing metric is marked
`not_available`. Source success-status exclusions alone do not disable the check,
because the source regression metric is expected to cover successful slides.

## Views and interaction

| View | X axis | Y axis |
|---|---|---|
| Recorded vs. predicted buckets | Predicted index or probability bin | Recorded index bin or class |
| Absolute error vs. class agreement buckets | Same / different class | Absolute-error interval |
| Recorded vs. predicted dots | Exact predicted index or probability | Exact recorded index or class lane |
| Absolute error vs. class agreement dots | Same / different class lane | Exact absolute error |

**Bucket width** starts with the configured boundaries. Width choices from 0.10
to 0.50 recompute the counts, MAE and membership in the browser. Each bucket view
keeps its own choice during the session. Index and probability bins are anchored
at the class cutoff. Error bins are anchored at zero. The outer bins cover the
whole cohort. The browser disables widths that would exceed the chart limits.
Switching widths leaves the saved predictions, class assignments and exported
default bucket assignments unchanged.

Y runs from low at the bottom to high at the top. Cell values can show count or
MAE; an empty MAE is `—`, never zero. Colour scales use the maximum for the active
view and measure; they are not shared between different files. Tooltips show axis
values, count, cohort percentage and MAE with four decimals. Every cell, including
an empty one, is a native keyboard-accessible button. Activating it opens its
slide list, moves focus and scrolls to its heading, and highlights it for three
seconds. Reduced-motion settings disable smooth scrolling. Slide names and
“Open heatmaps” both link to the original viewer URL.

Within each bucket, slides are sorted by decreasing absolute error, then ID.
Every eligible slide appears exactly once in each grouping, even when its heatmap
is unavailable. Failed slides are visible separately under exclusions.

Each dot represents a slide. Blue circles mark agreement and red diamonds mark
class mismatches. The regression plot uses the same scale for both axes, with
a perfect-prediction diagonal and dashed class boundaries. The classification
plot uses two recorded-class rows with a vertical probability cutoff. Horizontal
spacing within the error lanes is for readability. The vertical coordinates
use the saved errors. Click a dot or move between dots with the arrow keys and
press Enter to open its case details. The same panel is available via **Case
details** in a bucket row. When nearby marks overlap, a picker includes the
neighboring slides. The panel retains the original xOpat heatmap link.

## Author-picked cases

Supply a JSON array with exactly `slide_id` and `note` per entry:

```json
[
  {"slide_id": "P2024_00001", "note": "Compare with the next slide: same recorded index, different prediction."},
  {"slide_id": "P2025_00002", "note": "Target-matched comparison; these are different records."}
]
```

Pass the file as `--selected-cases /path/to/selected-cases.json`. Order and notes
are preserved. Unknown, excluded or duplicate selected slide IDs fail validation.
The page labels these cases as manually selected and explains that the doctor can
find additional cases through the grouped views. No automatic clinical ranking
is generated; notes are prompts, not established histological findings.

## Outputs and reruns

| File | Contents |
|---|---|
| `index.html` | Standalone report; this is the shareable file. |
| `bucket-data.json` | Cases, bucket memberships, axes, settings, selection notes, exclusions and provenance. Infinite endpoints are strict-JSON strings `Infinity` / `-Infinity`. |
| `assignments.parquet` | One row per eligible slide with errors, class values and default bucket IDs. The class-to-class bucket ID is retained for downstream analysis. |
| `validation.json` | Input/included/excluded counts, missing links, metrics and validation results. |
| `excluded-slides.json` | Excluded slide IDs and reasons. |
| `source-manifest.json` | Copy of the source manifest, or `{}` when absent. |
| `resolved-config.json` | Parsed configuration used for generation. |

A nonempty output directory requires `--force`. Only the generated filenames are
replaced; unrelated files are retained. Input and output directories must differ.
Source artifacts are never overwritten. Inputs and calculations are validated
before writing outputs. Do not put credentials or other secrets in custom notes,
metadata or URLs: these values are intended to be shared with the report.

## Verification

Semantic tests use synthetic cohorts and include exact boundaries, a nonzero
threshold, missing/failed slides, invalid links, duplicate IDs, a large correct-class
error versus a small class flip, overflow errors, manifest mismatches, selected
notes containing markup, output protection, and read-only remote artifact calls:

```bash
python -m unittest discover -s tests/ml -p test_bucket_report.py -v
ruff check --no-fix scripts/ml/build_bucket_report.py scripts/ml/bucket_report tests/ml/test_bucket_report.py
```

Use the same installed Python dependencies, or prefix the test command with
`uv run --no-project --with pandas --with pyarrow --with pyyaml`.

The browser check takes an existing generated report. It uses Playwright and a
locally installed Chrome/Chromium; these are development-only requirements:

```bash
node tests/ml/check_bucket_report.cjs /absolute/path/to/index.html
```

It intercepts network requests and checks both bucket views, both measures,
width changes, exact membership totals, both scatter plots, keyboard navigation,
case highlighting, the overlap picker, mobile overflow and link targets. It
saves a JSON validation summary and desktop
and phone screenshots beside the report. Set `PLAYWRIGHT_MODULE` to an absolute
Playwright module directory when it is not installed on Node's normal search path;
set `CHROME_CHANNEL=chromium` for Playwright's bundled Chromium.

For a known historical run, also compare the generated numeric results with its
saved bucket assignments. This verifies migration of the old report without
hardcoding historical slide IDs or cohort counts into the reusable implementation.

### Verification record (2026-11-19)

- All 14 synthetic semantic/failure-path tests passed; Ruff lint and formatting
  checks passed for the added Python files.
- Local artifacts from explanation run `aaa4dc8412674373a4f8ec19055e0042`
  reproduced all 308 previous slide values/errors within `1e-14` (the older
  workflow round-tripped predictions through CSV), exact class assignments and
  all 36 recorded/predicted index-cell memberships. MAE is
  `0.17869792562331582`; 233 slides retain class.
- Live read-only MLflow retrieval of the two metadata artifacts produced the same
  cases and provenance as local generation. No inference or MLflow writes ran.
- Chrome passed all six view/measure combinations, hover formatting, original
  links, focus/scroll/highlight and cleanup, empty-cell keyboard activation,
  eight author-picked cases, normal and reduced-motion scrolling, and layouts
  at widths 1280, 390 and 320. Dark/phone/desktop screenshots were inspected.
  The page made zero HTTP requests while operating; an external popup was
  intercepted locally to test its target without accessing private slide images.
- Validation artifacts and screenshots are generated under the selected output
  directory; clinical data and generated reports are not part of this change.

## Explanation semantics

The script groups predictions and preserves viewer settings; it does not change
the explanation masks. For the existing L3 linear + mean model, LOO attribution
is `full_output - output_without_tile`. Positive/red means the tile supports a
higher output, so **removing it lowers** the output. The existing viewer wording
“Tile removal — raises” can be misread as the effect of removal.

For that model, singleton and LOO rankings are mathematically equivalent; matching
heatmaps are not independent confirmation. Faithfulness SRG is removal-curve
separation, not accuracy, confidence or histological validity. These observations
are specific to the explanation method/model, not assumptions made by this
generic bucketing code.

## Future extensions

Multi-run comparison should explicitly match slide IDs and recorded values,
report unmatched cohorts, and make colour scales comparable.
A later chat skill can invoke this tested CLI, retrieve artifacts and return its
outputs without duplicating calculations in instructions.
