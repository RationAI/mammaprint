"""Score the frozen E511 heads, then evaluate against independently linked outcomes."""

import argparse
import json
import os
from pathlib import Path

import numpy as np

from preprocessing.slide_statistics import file_digest, write_json
from scripts.ml.e147_cluster_feature_contract import sealed
from scripts.ml.evaluate_e511_three_arm_endpoints import ARMS, evaluate
from scripts.ml.run_e492_nested_optimus_mitosis import stacker_inputs


def load_npz(path, sha, fields):
    with np.load(sealed(path, sha), allow_pickle=False) as data:
        if set(data.files) != set(fields):
            raise ValueError(f"{path.name} does not match the input schema")
        return {key: data[key] for key in fields}


def case_ids(values):
    if (
        values.ndim != 1
        or not len(values)
        or values.dtype.kind != "U"
        or np.any(values == "")
        or len(set(values)) != len(values)
    ):
        raise ValueError("Each row needs a unique opaque patient ID")
    return values


def score(args):
    manifest = json.loads(
        sealed(args.freeze / "manifest.json", args.freeze_sha256).read_bytes()
    )
    if (
        manifest.get("experiment") != "E511"
        or manifest.get("scope") != "development_training_only_head_freeze"
        or manifest.get("training_slides") != 1428
        or manifest.get("test_rows_opened") != 0
        or manifest.get("external_rows_opened") != 0
    ):
        raise ValueError("Use the original development-only E511 freeze")
    features = load_npz(
        args.features,
        args.features_sha256,
        (
            "ids",
            "l2",
            "h1",
            "formats",
            "years",
            "density",
        ),
    )
    ids = case_ids(features["ids"])
    l2, h1, formats, years, density = (
        features[key] for key in ("l2", "h1", "formats", "years", "density")
    )
    if (
        l2.shape != (len(ids), 2560)
        or h1.shape != (len(ids), 1536)
        or formats.shape != ids.shape
        or formats.dtype.kind != "U"
        or np.any(formats == "")
        or years.shape != ids.shape
        or years.dtype.kind not in "iu"
        or density.shape != ids.shape
        or np.any(density < 0)
        or not all(np.isfinite(value).all() for value in (l2, h1, density))
    ):
        raise ValueError("Invalid aligned E511 features or detector densities")
    heads = load_npz(
        args.freeze / "three-arm-heads.npz",
        manifest["head_bundle_sha256"],
        (
            "l2_weights",
            "l2_intercept",
            "h1_weights",
            "h1_intercept",
            "no_density_stack",
            "density_stack",
            "format_levels",
            "year_levels",
        ),
    )
    l2_score = l2.astype(np.float64) @ heads["l2_weights"] + heads["l2_intercept"]
    h1_base = h1.astype(np.float64) @ heads["h1_weights"] + heads["h1_intercept"]
    design = stacker_inputs(
        h1_base, formats, years, heads["format_levels"], heads["year_levels"]
    )
    scores = (
        l2_score,
        design @ heads["no_density_stack"],
        np.column_stack((design, np.log1p(density.astype(np.float64))))
        @ heads["density_stack"],
    )
    if any(
        values.shape != ids.shape or not np.isfinite(values).all() for values in scores
    ):
        raise ValueError("Frozen scoring produced invalid values")
    with args.output.open("xb") as stream:
        np.savez(stream, ids=ids, **dict(zip(ARMS, scores, strict=True)))
    print(
        json.dumps(
            {
                "patients": len(ids),
                "unseen_format": int((~np.isin(formats, heads["format_levels"])).sum()),
                "unseen_year": int((~np.isin(years, heads["year_levels"])).sum()),
                "frozen_manifest_sha256": args.freeze_sha256,
                "features_sha256": args.features_sha256,
                "scores_sha256": file_digest(args.output),
            }
        )
    )


def endpoints(args):
    scores = load_npz(args.scores, args.scores_sha256, ("ids", *ARMS))
    outcomes = load_npz(args.outcomes, args.outcomes_sha256, ("ids", "target"))
    ids = case_ids(scores.pop("ids"))
    outcome_ids = case_ids(outcomes["ids"])
    if set(ids) != set(outcome_ids) or outcomes["target"].shape != outcome_ids.shape:
        raise ValueError("Outcomes must cover exactly the sealed scoring roster")
    indexes = {value: index for index, value in enumerate(outcome_ids)}
    target = outcomes["target"][[indexes[value] for value in ids]]
    result = evaluate(target, ids, scores)
    result.update(
        scores_sha256=args.scores_sha256, outcomes_sha256=args.outcomes_sha256
    )
    write_json(args.output, result)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    phases = parser.add_subparsers(dest="phase", required=True)
    for name, run, inputs in (
        ("score", score, ("freeze", "features")),
        ("evaluate", endpoints, ("scores", "outcomes")),
    ):
        phase = phases.add_parser(name)
        phase.set_defaults(run=run)
        for flag in inputs:
            phase.add_argument(f"--{flag}", type=Path, required=True)
            phase.add_argument(f"--{flag}-sha256", required=True)
        phase.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    if args.output.exists() or not args.output.parent.is_dir():
        parser.error("Use a new output file in an existing protected directory")
    os.umask(0o077)
    args.run(args)


if __name__ == "__main__":
    main()
