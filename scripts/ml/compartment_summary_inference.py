"""Score the fixed E26 compartment models from a complete archived L2 CM5 bag."""

import argparse
import json
from pathlib import Path

import numpy as np


RAW = "l2_cm5"
TIL_CHALLENGER = "calibrated_plus_constrained_til"
ARMS = (
    RAW,
    "calibrated_mean",
    "calibrated_plus_old_epithelium",
    "calibrated_plus_student_epithelium",
    TIL_CHALLENGER,
    "calibrated_plus_joint_pupils",
)
FEATURES = (
    "stage_one",
    "old_epi_mean",
    "old_epi_sd",
    "student_epi_mean",
    "student_epi_sd",
    "til_mean",
    "til_sd",
)


def score_features(parameters, raw_mean, summaries, arms=ARMS):
    """Apply the locked coefficients to a batch of cached slide features."""
    raw_mean = np.atleast_2d(np.asarray(raw_mean, dtype=np.float64))
    weight = parameters["stage_one_weight"]
    if raw_mean.shape[1] != len(weight) or not np.isfinite(raw_mean).all():
        raise ValueError("Invalid raw CM5 mean")
    raw = raw_mean @ weight + float(parameters["stage_one_intercept"])
    outputs = {}
    center, scale = parameters["meta_center"], parameters["meta_scale"]
    for arm in arms:
        if arm == RAW:
            outputs[arm] = raw
            continue
        columns = parameters[f"{arm}_columns"]
        features = [
            raw if i == 0 else np.asarray(summaries[FEATURES[i]]) for i in columns
        ]
        if any(f.shape != raw.shape or not np.isfinite(f).all() for f in features):
            raise ValueError(f"Invalid slide summary for {arm}")
        z = (np.column_stack(features) - center[columns]) / scale[columns]
        outputs[arm] = z @ parameters[f"{arm}_weight"] + float(
            parameters[f"{arm}_intercept"]
        )
    return outputs


def bag_features(
    parameters, embedding, xy, old_epithelium=None, arms=(TIL_CHALLENGER,)
):
    """Pool the untouched CM5 mean and the population weight summaries."""
    width = len(parameters["stage_one_weight"])
    matrix = np.asarray(embedding, dtype=np.float32)
    if matrix.ndim != 2 or matrix.shape[1] != width or not len(matrix):
        raise ValueError("Expected a complete nonempty CM5 embedding matrix")
    if not np.isfinite(matrix).all():
        raise ValueError("Nonfinite CM5 embeddings")
    xy = np.asarray(xy)
    stride = int(parameters["tile_stride_l2"])
    if (
        xy.shape != (len(matrix), 2)
        or xy.dtype.kind not in "iu"
        or (xy < 0).any()
        or ((xy.astype(np.int64) - xy[0].astype(np.int64)) % stride).any()
        or len(np.unique(xy, axis=0)) != len(matrix)
    ):
        raise ValueError("Expected unique coordinates on the archived L2 CM5 grid")
    matrix = matrix.astype(np.float64)
    raw_mean = matrix.mean(axis=0).astype(np.float32)
    columns = {
        int(i) for arm in arms if arm != RAW for i in parameters[f"{arm}_columns"]
    }
    floor = float(parameters["weight_floor"])
    summaries = {}
    if columns & {1, 2}:
        values = np.asarray(old_epithelium, dtype=np.float64)
        if (
            values.shape != (len(matrix),)
            or not np.isfinite(values).all()
            or ((values < 0) | (values > 1)).any()
        ):
            raise ValueError(
                "Expected original epithelial overlaps, aligned to CM5 rows"
            )
        weights = floor + (1 - floor) * values
        summaries.update(
            old_epi_mean=np.array([weights.mean()]),
            old_epi_sd=np.array([weights.std()]),
        )
    if columns & {3, 4}:
        values = matrix @ parameters["epithelial_pupil_weight"].astype(np.float64)
        values += float(parameters["epithelial_pupil_intercept"])
        weights = floor + (1 - floor) * values.clip(0, 1)
        summaries.update(
            student_epi_mean=np.array([weights.mean()]),
            student_epi_sd=np.array([weights.std()]),
        )
    if columns & {5, 6}:
        order = np.lexsort((xy[:, 1], xy[:, 0]))
        values = matrix @ parameters["til_pupil_weight"].astype(np.float64)
        values += float(parameters["til_pupil_intercept"])
        weights = floor + (1 - floor) * values[order].clip(0, 1)
        summaries.update(
            til_mean=np.array([weights.mean()]), til_sd=np.array([weights.std()])
        )
    return raw_mean, summaries


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--model", type=Path, required=True, help="Frozen parameters.npz."
    )
    parser.add_argument(
        "--bag",
        type=Path,
        required=True,
        help="NPZ with embedding, xy, and optional old_epithelium.",
    )
    parser.add_argument("--arm", action="append", choices=ARMS)
    args = parser.parse_args()
    arms = tuple(dict.fromkeys(args.arm or [TIL_CHALLENGER]))
    with (
        np.load(args.model, allow_pickle=False) as model,
        np.load(args.bag, allow_pickle=False) as bag,
    ):
        mean, summary = bag_features(
            model, bag["embedding"], bag["xy"], bag.get("old_epithelium"), arms
        )
        values = score_features(model, mean, summary, arms)
    print(json.dumps({arm: float(score[0]) for arm, score in values.items()}, indent=2))


if __name__ == "__main__":
    main()
