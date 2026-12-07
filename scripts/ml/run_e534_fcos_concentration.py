"""Check same-field FCOS concentration on six sealed outcome-blind controls."""

import argparse
import hashlib
import io
import json
import os
from math import isfinite
from pathlib import Path

import numpy as np
import pyarrow.parquet as pq


ROOT = Path(__file__).resolve().parents[2]
SOURCE_LOCK = (
    ROOT
    / "outputs/experiment-overview/evidence/e492-training-source-lock-20261206.json"
)
PUBLIC_REPLAY = (
    ROOT
    / "outputs/experiment-overview/evidence/e515-six-control-readiness-20261207.json"
)
PRODUCER = ROOT / "preprocessing/mitosis_fcos.py"
SOURCE_LOCK_SHA = "d38b1a557b5cf27c5ba555e8456228bb39718efdf4a418abb4d6650c13d2a005"
PUBLIC_REPLAY_SHA = "9200b2378fb6ef6802a8ead55ead25c83a1c2ead635b3e9460564c62ef678622"
PRODUCER_SHA = "d6cf2ca01ae4baafea085426af1b538ea804db1d37e5d86feb7298e67543ab50"
PANEL_PIN = (
    "panel.private.json",
    "01f40226f0ad02025ef61ecf11bf013356e44cad09d3eb98d64f6d52cdec4d83",
)
CATALOG_PIN = (
    "controls-source-receipt.private.json",
    "6fb48af26600a35e1d90a7abebf6c28f36fae04b1ff6210c9d5f00ca6b5a0eb4",
)
REPLAY_PIN = (
    "six-control-replay.private.json",
    "4e2e9dd272b290997b28dd4b1e2c37a1c46ccc9585383318b434240bd43d3e83",
)
FIELD = 1024
CM5 = 128
SCORE = 0.548
DRAWS = 10000
SEED = 20261207
MIN_ESTIMABLE = 4
MIN_WITH_PAIR = 2
FIELDS = ("gx", "gy", "x0", "y0", "cancer_fraction", "cancer_mm2", "sample", "read_ok")
DETECTIONS = ("field", "x", "y", "score", "in_cancer", "cancer_value")


def digest(raw):
    return hashlib.sha256(raw).hexdigest()


def sealed(path, sha, *, size=None):
    if path.is_symlink() or not path.is_file():
        raise ValueError("Expected original regular source file")
    body = path.read_bytes()
    if digest(body) != sha or (size is not None and len(body) != size):
        raise ValueError("Sealed source byte witness differs")
    return body


def read_local_panel(directory):
    if directory.is_symlink():
        raise ValueError("Use the original owner-only source directory")
    directory = directory.resolve(strict=True)
    if (
        not directory.is_dir()
        or directory.stat().st_mode & 0o077
        or directory.stat().st_uid != os.geteuid()
    ):
        raise ValueError("Use the owner-only original source directory")
    panel, catalog, replay = (
        json.loads(sealed(directory / name, sha))
        for name, sha in (PANEL_PIN, CATALOG_PIN, REPLAY_PIN)
    )
    lock = json.loads(sealed(SOURCE_LOCK, SOURCE_LOCK_SHA))
    public = json.loads(sealed(PUBLIC_REPLAY, PUBLIC_REPLAY_SHA))
    sealed(PRODUCER, PRODUCER_SHA)
    if (
        panel["experiment"] != "E515"
        or panel["source_lock_sha256"] != SOURCE_LOCK_SHA
        or panel["fcos_selection_sha256"] != lock["detector_selection_manifest_sha256"]
        or catalog["panel_sha256"] != PANEL_PIN[1]
        or public["panel"]["sha256"] != PANEL_PIN[1]
        or public["original_fcos"][
            "controls_matching_stored_original_count_area_and_density"
        ]
        != 6
        or public["original_fcos"]["sealed_summary_shard_witnesses_matched"] != 6
        or any(len(doc["controls"]) != 6 for doc in (panel, catalog, replay))
    ):
        raise ValueError("The verified original E515 controls are incomplete")
    control_docs = []
    joined = zip(
        panel["controls"], catalog["controls"], replay["controls"], strict=True
    )
    for slot, (identity, row, witness) in enumerate(joined, start=1):
        if (
            any(row[key] != value for key, value in identity.items())
            or witness["slot"] != slot
            or witness["format"] != row["format"]
        ):
            raise ValueError("Original control receipt order differs")
        shard = lock["detector_shards"][row["training_ordinal"] % 32]
        bodies = []
        for role in ("fields", "detections"):
            proof = row["artifacts"][role]
            relative = Path(proof["file"])
            path = directory / relative
            if (
                proof["run_id"] != shard["run_id"]
                or proof["artifact"] != f"slides/{row['id']}/{role}.parquet"
                or relative.is_absolute()
                or ".." in relative.parts
                or not path.resolve(strict=True).is_relative_to(directory)
            ):
                raise ValueError("Original per-control producer locator differs")
            bodies.append(sealed(path, proof["sha256"], size=proof["bytes"]))
        control_docs.append((slot, row, witness["fcos_replay"], bodies))
    return control_docs, public["original_fcos"][
        "readable_random_sample_fields_checked"
    ]


def measure(fields, detections, dimensions, mpp_x):
    width, height = dimensions
    if not isfinite(mpp_x) or not 0.20 <= mpp_x <= 0.30:
        raise ValueError("Frozen pitch falls outside the producer range")
    field_area = (FIELD * mpp_x / 1000) ** 2
    sampled = []
    previous = (-1, -1)
    for i, field in enumerate(fields):
        gx, gy, x, y = (field[key] for key in ("gx", "gy", "x0", "y0"))
        fraction, area = field["cancer_fraction"], field["cancer_mm2"]
        if (
            not all(type(v) is int for v in (gx, gy, x, y))
            or (gy, gx) <= previous
            or (x, y) != (gx * FIELD, gy * FIELD)
            or not (0 <= x <= width - FIELD and 0 <= y <= height - FIELD)
            or not (0.5 <= fraction <= 1.0 and area == field_area * fraction)
            or type(field["sample"]) is not bool
            or type(field["read_ok"]) is not bool
        ):
            raise ValueError("Original field grid, support or flags differ")
        previous = gy, gx
        if field["sample"] and field["read_ok"]:
            sampled.append(i)
    if not sampled:
        raise ValueError("No readable sample in sealed control")
    counts = np.zeros(len(fields), dtype=np.int64)
    for detection in detections:
        index = detection["field"]
        if type(index) is not int or not 0 <= index < len(fields):
            raise ValueError("Candidate does not reference its original field")
        f = fields[index]
        value = detection["cancer_value"]
        if (
            not f["read_ok"]
            or not f["x0"] <= detection["x"] < f["x0"] + FIELD
            or not f["y0"] <= detection["y"] < f["y0"] + FIELD
            or not 0.2 <= detection["score"] <= 1.0
            or type(value) is not int
            or not 0 <= value <= 255
            or type(detection["in_cancer"]) is not bool
            or detection["in_cancer"] != (value >= CM5)
        ):
            raise ValueError(
                "Original candidate location, confidence or cancer flag differs"
            )
        if detection["score"] > SCORE and value >= CM5:
            counts[index] += 1
    return counts[sampled], np.asarray([fields[i]["cancer_mm2"] for i in sampled])


def conditional_statistic(counts, areas):
    total = int(counts.sum())
    p = areas / areas.sum()
    null_pairs = float(p @ p)
    observed_pairs = int(np.sum(counts * (counts - 1)))
    value = (observed_pairs / (total * (total - 1))) - null_pairs if total >= 2 else 0.0
    return value, observed_pairs, p, null_pairs


def simulate_conditional_null(total, p, slot, *, draws=DRAWS):
    if total < 2:
        return np.zeros(draws), np.zeros(draws, dtype=bool)
    rng = np.random.Generator(np.random.PCG64(np.random.SeedSequence([SEED, slot])))
    allocation = rng.multinomial(total, p, size=draws)
    pair_count = np.sum(allocation * (allocation - 1), axis=1)
    return pair_count / (total * (total - 1)) - (p @ p), pair_count > 0


def run(directory):
    panel, original_fields = read_local_panel(directory)
    fields_total = empty_fields = estimable = paired_controls = ordered_pairs = (
        events
    ) = 0
    null_expected_pairs = 0.0
    statistics = []
    null_panel = np.zeros(DRAWS)
    null_support = np.zeros(DRAWS, dtype=np.int64)
    for slot, identity, replay, (field_bytes, detection_bytes) in panel:
        fields = (
            pq.ParquetFile(io.BytesIO(field_bytes))
            .read(columns=list(FIELDS), use_threads=False)
            .to_pylist()
        )
        detections = (
            pq.ParquetFile(io.BytesIO(detection_bytes))
            .read(columns=list(DETECTIONS), use_threads=False)
            .to_pylist()
        )
        counts, areas = measure(
            fields, detections, identity["wsi_dimensions"], identity["wsi_pitch"][0]
        )
        total = int(counts.sum())
        if (
            total != replay["original_count"]
            or sum(areas.tolist()) != replay["original_area"]
        ):
            raise ValueError("Original count or ordered area sum did not replay")
        statistic, pairs, p, expected_same_field_fraction = conditional_statistic(
            counts, areas
        )
        null, has_pair = simulate_conditional_null(total, p, slot)
        fields_total += len(counts)
        empty_fields += int((counts == 0).sum())
        events += total
        null_expected_pairs += total * (total - 1) / 2 * expected_same_field_fraction
        estimable += int(total >= 2)
        paired_controls += int(pairs > 0)
        ordered_pairs += pairs
        statistics.append(statistic)
        null_panel += null / len(panel)
        null_support += has_pair
    if fields_total != original_fields:
        raise ValueError("Total readable randomized fields differ from E515")
    return {
        "experiment": "E534",
        "scope": "six_sealed_e515_controls_measurement_only",
        "controls": len(panel),
        "verified_fcos_field_and_detection_objects": 2 * len(panel),
        "controls_matching_original_count_and_area": len(panel),
        "readable_random_sample_fields": fields_total,
        "sample_fields_with_no_positive_detection": empty_fields,
        "observed_positive_detections": events,
        "controls_with_at_least_two_detections": estimable,
        "controls_with_a_same_field_pair": paired_controls,
        "observed_within_field_unordered_pairs": ordered_pairs // 2,
        "observed_panel_mean_pair_excess": float(np.mean(statistics)),
        "analytic_null_expected_within_field_unordered_pairs": null_expected_pairs,
        "null": {
            "draws_per_control": DRAWS,
            "seed": SEED,
            "mean_panel_pair_excess": float(null_panel.mean()),
            "central_95_panel_pair_excess": np.quantile(
                null_panel, [0.025, 0.975]
            ).tolist(),
            "mean_controls_with_a_pair": float(null_support.mean()),
            "fraction_with_at_least_two_pair_supporting_controls": float(
                (null_support >= MIN_WITH_PAIR).mean()
            ),
        },
        "support_gate": {
            "min_controls_with_at_least_two_detections": MIN_ESTIMABLE,
            "min_controls_with_a_same_field_pair": MIN_WITH_PAIR,
            "passes": estimable >= MIN_ESTIMABLE and paired_controls >= MIN_WITH_PAIR,
        },
        "source_sha256": {
            "e492_lock": SOURCE_LOCK_SHA,
            "e515_public_readiness": PUBLIC_REPLAY_SHA,
            "e515_panel": PANEL_PIN[1],
            "e515_controls_source_receipt": CATALOG_PIN[1],
            "e515_count_area_replay_receipt": REPLAY_PIN[1],
            "original_fcos_producer": PRODUCER_SHA,
        },
        "assay_or_model_scores_opened": False,
        "masks_or_image_bytes_opened": False,
        "fetch_or_cluster_operations": False,
        "fit_ran": False,
        "case_outputs_retained": False,
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--sources", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    os.umask(0o077)
    try:
        parent = args.output.parent
        if (
            parent.is_symlink()
            or not parent.is_dir()
            or parent.stat().st_mode & 0o077
            or parent.stat().st_uid != os.geteuid()
            or os.path.lexists(args.output)
        ):
            raise ValueError("Expected unused output in owner-only scratch")
        report = json.dumps(run(args.sources), sort_keys=True, allow_nan=False)
        with args.output.open("x") as out:
            out.write(report + "\n")
    except (OSError, ValueError, TypeError, KeyError, ArithmeticError):
        parser.exit(1, "E534 sealed-source or measurement parity check failed\n")
    print(report)


if __name__ == "__main__":
    main()
