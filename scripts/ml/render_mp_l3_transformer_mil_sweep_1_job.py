"""Render the MP-L3-TRANSFORMER-MIL-SWEEP-1 Job offline. Never submits it.

The transformer needs three seeds on tissue-only and on CM5 tiles, with the recipe that
learned in the MP-L3-SPATIAL-TRANSFORMER-MIL-1 pilot. The tissue-only fits are the
arms without a positional term of that experiment: a positional scale of 0 is the plain
transformer. This Job adds the three CM5 fits.
"""

import argparse
import contextlib
import io
import json
from pathlib import Path

from scripts.ml import render_training_batch_job as renderer
from scripts.ml.render_data_ready_mil_jobs import CONTEXT, IMAGE, NAMESPACE
from scripts.ml.render_mp_jul_pilot_mil_sweep_1_jobs import (
    EVIDENCE,
    SOURCE,
    require_published,
)
from scripts.ml.run_mp_l3_spatial_1_learnable import TRAINING_CHANGE


BATCH = "mp-l3-transformer-mil-sweep-1-cm5"
OVERRIDES = (
    "data/embedded=cancer_mask_5/l3",
    "ml/metrics=[mae,mse,spearman,sign_auroc]",
    "test_after_fit=false",
    "~datamodule.test",
    # The rest repeats the pilot recipe.
    *(f"{key}={value}" for key, value in TRAINING_CHANGE.items()),
    "ml.aggregator.final_cls_query_only=true",
    "+datamodule.train_seed=${seed}",
    "+trainer.precision=32-true",
    "+trainer.num_sanity_val_steps=0",
    "trainer.max_epochs=30",
)


def render():
    argv = [
        *("--context", CONTEXT, "--namespace", NAMESPACE),
        *("--job-name", f"mammaprint-{BATCH}", "--batch-id", BATCH),
        *("--source-commit", SOURCE, "--image", IMAGE, "--gpu", "A40"),
        *("--cpu", "8", "--memory", "48Gi", "--shm", "8Gi"),
        *("--output-root", "/mnt/projects/mammaprint/training-batches"),
        *("--experiment", "ml/train_mil_embeddings_transformer_regression"),
        # One fit peaked at 10.3 GiB in the pilot, so three stay below 80% of 45 GiB.
        *("--seeds", "0", "1", "2", "--max-parallel", "3"),
        *("--threads-per-fit", "2", "--stage-embeddings", "3"),
        *(part for value in OVERRIDES for part in ("--override", value)),
    ]
    rendered = io.StringIO()
    with contextlib.redirect_stdout(rendered):
        renderer.main(argv)
    job = json.loads(rendered.getvalue())
    for volume in job["spec"]["template"]["spec"]["volumes"]:
        if volume["name"] == "scratch":
            volume["emptyDir"] = {}
    return job


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, default=EVIDENCE / f"{BATCH}.job.json")
    args = parser.parse_args(argv)
    require_published(SOURCE)
    args.output.write_text(json.dumps(render(), indent=2) + "\n", encoding="utf-8")
    print(args.output)


if __name__ == "__main__":
    main()
