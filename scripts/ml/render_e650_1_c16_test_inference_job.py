"""Render the E650-1 test scoring of the frozen E649-1 model. Never submits it.

This opens the historical test split again after E642 and E650. Pass
``--open-test-split`` only after the user has approved that.
"""

import argparse
import json
from pathlib import Path

from preprocessing.slide_statistics import file_digest
from scripts.ml.render_corrected_epithelium_job import (
    EVIDENCE,
    PREFIX,
    parent_result,
    score_inputs,
)
from scripts.ml.render_e636_test_followup_jobs import (
    BASENAMES,
    E649_BASE,
    PROJECT,
)
from scripts.ml.render_e636_test_followup_jobs import (
    render as render_e650,
)
from scripts.ml.render_e649_1_c16_prototype_naming_job import (
    BASE as E649_1_BASE,
)
from scripts.ml.render_e649_1_c16_prototype_naming_job import (
    JOB_NAME as E649_1_JOB,
)
from scripts.ml.render_e649_1_c16_prototype_naming_job import (
    REFIT_TOLERANCES,
    archived_config,
    container_of,
    fit_scores,
    repack,
    score_card,
)
from scripts.ml.run_e642_e636_test_inference import TEST
from scripts.ml.run_e648_e636_prototype_naming import C16_FROZEN_MODEL


BASE = "e650-1-c16-test-inference"
ENTRY = "scripts.ml.run_e650_1_c16_test_inference"
E649_1 = EVIDENCE / "e649-1-c16-prototype-naming-result.json"
E650_RESULT = EVIDENCE / "e650-e636-c16-test-inference-result-20261214.json"
BASELINE = f"/baseline-input/{TEST}"


def render(*, open_test_split, card=None):
    if not open_test_split:
        raise ValueError("Get the user's approval to open the test split again")
    frozen = parent_result(E649_1, "E649-1")
    card = card or score_card()
    scores, _ = fit_scores(card)
    if frozen["epithelium_scores"] != scores:
        raise ValueError("E649-1 was fitted on other epithelium scores than the card")
    files, mounts = score_inputs(("test",), card)
    archived = json.loads(E650_RESULT.read_bytes())

    original = render_e650("c16-test")
    config = archived_config(original) | {
        "epithelium_scores": scores | {"files": files},
        "replay_tolerances": REFIT_TOLERANCES,
        "frozen_model_sha256": frozen["artifacts"][C16_FROZEN_MODEL],
        "baseline": {
            "auroc": archived["cohorts"]["test"]["metrics"]["auroc"],
            "predictions": {"path": BASELINE, "sha256": archived["artifacts"][TEST]},
        },
    }
    for mount in container_of(original)["volumeMounts"]:
        if mount["mountPath"].startswith("/review-input/"):
            mount["subPath"] = mount["subPath"].replace(E649_BASE, E649_1_BASE)
    baseline = {
        "name": "results",
        "mountPath": BASELINE,
        "subPath": f"{PROJECT}/{BASENAMES['c16-test']}/{TEST}",
        "readOnly": True,
    }
    return repack(
        original,
        "E650-1",
        BASE,
        ENTRY,
        config,
        [*mounts, baseline],
        {
            PREFIX + "scope": "e650-1-repeated-use-of-historical-308-slide-test",
            PREFIX + "depends-on": E649_1_JOB,
            PREFIX + "e649-aggregate-sha256": file_digest(E649_1),
        },
    )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--open-test-split", action="store_true")
    parser.add_argument("--write", type=Path, required=True)
    args = parser.parse_args()
    job = render(open_test_split=args.open_test_split)
    args.write.write_text(json.dumps(job, indent=2) + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()
