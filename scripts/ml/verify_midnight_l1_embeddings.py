"""Verify the E549/E550 Midnight L1 CM5 embedding runs against the H-optimus-1 CM5 run.

Checks 1-3 of evidence/e549-e550-preregistration.md, read-only through MLflow:
inventories, per-split tile counts, sizes, and on 16 fixed development slides the
Parquet SHA-256, ordered coordinates and mask scores against H-optimus-1, vector
width and finiteness. Writes an aggregate JSON receipt without slide identifiers.
"""

from __future__ import annotations

import argparse
import collections
import hashlib
import json
import tempfile
from pathlib import Path

import numpy as np
import pyarrow.parquet as pq
from mlflow import MlflowClient


TRACKING_URI = "https://mlflow-s3.rationai.cloud.trusted.e-infra.cz"
REFERENCE_RUN = "82ac4250c48a47dd936bafc836f30bb4"
RUNS = {
    "E549": "d3147a0b31b44c2c9a61f40b96341343",
    "E550": "7ef91c5d98b04701903c08cdcb29f630",
}
EXPECTED = {
    "slides": {"train": 1428, "val": 304, "test": 308},
    "tiles": {"train": 4156719, "val": 874536, "test": 897840},
}
WIDTH = 3072
SCORE_COLUMNS = (
    "x",
    "y",
    "sample_rank",
    "tissue_overlap",
    "blur_overlap",
    "folding_overlap",
    "residual_overlap",
    "cancer_overlap",
    "epithelium_overlap",
)
SAMPLE_PER_SPLIT = 8


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(1 << 20), b""):
            digest.update(block)
    return digest.hexdigest()


def inventory(client: MlflowClient, run: str, scratch: Path) -> dict:
    path = client.download_artifacts(run, "metadata/l1_inventory.json", str(scratch / run))
    return json.loads(Path(path).read_text())


def sample(complete: dict) -> list[str]:
    """Eight train and eight validation slides, ordered by a fixed hash of the ID."""
    chosen = []
    for split in ("train", "val"):
        ids = sorted(
            (slide for slide, row in complete.items() if row["split"] == split),
            key=lambda slide: hashlib.sha256(f"e549-e550:{slide}".encode()).hexdigest(),
        )
        chosen += ids[:SAMPLE_PER_SPLIT]
    return chosen


def check_run(client, run, reference, slides, scratch) -> dict:
    inv = inventory(client, run, scratch)
    complete = inv["complete"]
    result = {
        "run_id": run,
        "status": client.get_run(run).info.status,
        "complete": len(complete),
        "missing_or_invalid": len(inv["missing_or_invalid"]),
        "unexpected": len(inv["unexpected"]),
        "zero_eligible_tiles": len(inv["zero_eligible_tiles"]),
        "zero_eligible_same_as_reference": sorted(inv["zero_eligible_tiles"])
        == sorted(reference["zero_eligible_tiles"]),
    }
    slides_by, tiles_by = collections.Counter(), collections.Counter()
    for row in complete.values():
        slides_by[row["split"]] += 1
        tiles_by[row["split"]] += row["tiles"]
    result["slides_by_split"] = dict(slides_by)
    result["tiles_by_split"] = dict(tiles_by)
    ref = reference["complete"]
    result["same_slides_split_tiles_digest_as_reference"] = set(complete) == set(ref) and all(
        (complete[s]["split"], complete[s]["tiles"], complete[s]["selection_digest"])
        == (ref[s]["split"], ref[s]["tiles"], ref[s]["selection_digest"])
        for s in ref
    )
    listed = {
        Path(item.path).stem: (item.path, item.file_size)
        for item in client.list_artifacts(run, "embeddings")
    }
    receipts = {Path(item.path).stem for item in client.list_artifacts(run, "complete")}
    result["parquets"] = len(listed)
    result["receipts"] = len(receipts)
    result["parquet_receipt_sets_equal"] = set(listed) == receipts == set(complete)
    result["size_mismatches"] = sum(
        listed.get(s, (None, None))[1] != row["size"] for s, row in complete.items()
    )
    meta = client.download_artifacts(run, "metadata/run.json", str(scratch / run))
    result["run_metadata"] = json.loads(Path(meta).read_text())

    sampled = collections.Counter()
    for slide in slides:
        local = Path(client.download_artifacts(run, listed[slide][0], str(scratch / run)))
        ref_local = Path(
            client.download_artifacts(REFERENCE_RUN, f"embeddings/{slide}.parquet", str(scratch / "ref"))
        )
        sampled["slides"] += 1
        sampled["sha256_match"] += sha256(local) == complete[slide]["sha256"]
        table = pq.read_table(local)
        ref_table = pq.read_table(ref_local, columns=list(SCORE_COLUMNS))
        sampled["tiles"] += table.num_rows
        sampled["scores_and_order_match_reference"] += all(
            table.column(name).equals(ref_table.column(name)) for name in SCORE_COLUMNS
        )
        sampled["residual_float64"] += str(table.schema.field("residual_overlap").type) == "double"
        values = np.asarray(table.column("embedding").combine_chunks().values, dtype=np.float32)
        width_ok = values.size == table.num_rows * WIDTH and str(
            table.schema.field("embedding").type
        ) == f"fixed_size_list<element: float>[{WIDTH}]"
        sampled["width_3072"] += width_ok
        sampled["finite"] += bool(np.isfinite(values).all())
        local.unlink()
        ref_local.unlink()
    result["sample"] = dict(sampled)
    return result


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    client = MlflowClient(TRACKING_URI)
    with tempfile.TemporaryDirectory() as tmp:
        scratch = Path(tmp)
        reference = inventory(client, REFERENCE_RUN, scratch)
        slides = sample(reference["complete"])
        report = {
            "reference_run_id": REFERENCE_RUN,
            "expected": EXPECTED,
            "sampled_development_slides": {"train": SAMPLE_PER_SPLIT, "val": SAMPLE_PER_SPLIT},
            "runs": {
                name: check_run(client, run, reference, slides, scratch)
                for name, run in RUNS.items()
            },
        }
    for res in report["runs"].values():
        s = res["sample"]
        res["passed"] = bool(
            res["status"] == "FINISHED"
            and res["complete"] == 2040
            and res["missing_or_invalid"] == 0
            and res["unexpected"] == 0
            and res["zero_eligible_same_as_reference"]
            and res["slides_by_split"] == EXPECTED["slides"]
            and res["tiles_by_split"] == EXPECTED["tiles"]
            and res["same_slides_split_tiles_digest_as_reference"]
            and res["parquet_receipt_sets_equal"]
            and res["size_mismatches"] == 0
            and all(
                s[key] == s["slides"]
                for key in (
                    "sha256_match",
                    "scores_and_order_match_reference",
                    "residual_float64",
                    "width_3072",
                    "finite",
                )
            )
        )
    args.output.write_text(json.dumps(report, indent=2, sort_keys=True) + "\n")
    print(json.dumps({n: r["passed"] for n, r in report["runs"].items()}))


if __name__ == "__main__":
    main()
