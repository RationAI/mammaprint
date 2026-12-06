"""Reconcile a locked E33 centroid expansion without publishing field identities."""

import argparse
import csv
import hashlib
import json
import os
from decimal import Decimal
from pathlib import Path
from stat import S_IMODE


def sha(path):
    if path.is_symlink() or not path.is_file():
        raise ValueError(f"Expected a regular file: {path.name}")
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def checked_json(path, expected=None):
    actual = sha(path)
    if expected is not None and actual != expected:
        raise ValueError(f"Digest mismatch: {path.name}")
    return json.loads(path.read_bytes(), parse_float=Decimal)


def read_centroids(path):
    with path.open(newline="") as stream:
        reader = csv.DictReader(stream)
        columns = tuple(reader.fieldnames or ())
        rows = list(reader)
    identity_columns = {"Identifier.ObjectCode", "Identifier.CentroidX", "Identifier.CentroidY"}
    if not identity_columns.issubset(columns):
        raise ValueError("Missing centroid identity columns")
    codes = [row["Identifier.ObjectCode"] for row in rows]
    if len(codes) != len(set(codes)):
        raise ValueError("Duplicate centroid identities")
    return columns, rows


def center(row, offset=0):
    return int(row["Identifier.CentroidX"]) + offset, int(row["Identifier.CentroidY"]) + offset


def contains(point, rectangle):
    x, y = point
    left, top, right, bottom = rectangle
    return left <= x < right and top <= y < bottom


def reconciliation(field, baseline, expanded, old_run, new_run, full_anchor):
    old_record = field["original"]
    new_record = field["expanded"]
    name = old_record["id"]
    mask = f"{name}-mask.png"
    csv_file = f"{name}-nuclei.csv"
    if new_record != {**old_record, "central_xyxy": [0, 0, 1024, 1024]}:
        raise ValueError("The expanded record changed outside the allowed export rectangle")

    for (filename, key, mode_key) in [
        (mask, "old_mask_sha256", "mask_png"),
        (csv_file, "old_csv_sha256", "objects_csv"),
    ]:
        original = baseline / filename
        if sha(original) != field[key] or old_run["artifact_sha256"][filename] != field[key]:
            raise ValueError("The original E33 mask or centroid table is outside the lock")
        if oct(S_IMODE(original.stat().st_mode)) != field["old_mode_octal"][mode_key]:
            raise ValueError("The original E33 mask or centroid file mode changed")

    new_mask_sha = new_run["artifact_sha256"][mask]
    if sha(expanded / mask) != new_mask_sha:
        raise ValueError("The expanded mask differs from its manifest")
    mask_identical = new_mask_sha == field["old_mask_sha256"]
    old_columns, old_rows = read_centroids(baseline / csv_file)
    new_csv_sha = new_run["artifact_sha256"].get(csv_file)
    if new_csv_sha is None:
        if (expanded / csv_file).exists():
            raise ValueError("The expanded centroid table is absent from the replay manifest")
        return {
            "mask_identical": mask_identical,
            "original_csv_exact": False,
            "defined_objects": False,
            "original_worker_objects": len(old_rows),
        }, {"mask_sha256": new_mask_sha, "centroid_csv_sha256": None}
    if sha(expanded / csv_file) != new_csv_sha:
        raise ValueError("The expanded centroid table differs from its manifest")
    new_columns, new_rows = read_centroids(expanded / csv_file)

    old_worker_box = tuple(round(v) for v in old_record["central_xyxy"])
    if any(not contains(center(row), (0, 0, 1024, 1024)) for row in new_rows):
        raise ValueError("The new centroid table contains objects outside the author RGB input")
    restricted = [row for row in new_rows if contains(center(row), old_worker_box)]
    original_csv_exact = old_columns == new_columns and old_rows == restricted

    old_left, old_top, old_right, old_bottom = field["old_exact_author_tile_xyxy"]
    old_anchor = (old_left + 40, old_top + 40, old_right - 40, old_bottom - 40)
    half_pixel = Decimal("0.5")
    if any(not contains(center(row), old_worker_box) for row in old_rows):
        raise ValueError("The original CSV is outside the original worker rectangle")
    inside_full_anchor = [row for row in new_rows if contains(center(row, half_pixel), full_anchor)]
    newly_eligible = [
        row for row in inside_full_anchor if not contains(center(row, half_pixel), old_anchor)
    ]
    newly_exported = [row for row in inside_full_anchor if not contains(center(row), old_worker_box)]
    if len(newly_exported) > len(newly_eligible):
        raise ValueError("Newly exported object count exceeds newly eligible anchors")

    return {
        "mask_identical": mask_identical,
        "original_csv_exact": original_csv_exact,
        "defined_objects": bool(new_rows),
        "original_worker_objects": len(old_rows),
        "full_worker_objects": len(new_rows),
        "original_eligible_anchors": sum(
            contains(center(row, half_pixel), old_anchor) for row in old_rows
        ),
        "full_eligible_anchors": len(inside_full_anchor),
        "newly_eligible_anchors": len(newly_eligible),
        "newly_exported_eligible_anchors": len(newly_exported),
        "previously_exported_newly_eligible_anchors": len(newly_eligible) - len(newly_exported),
    }, {"mask_sha256": new_mask_sha, "centroid_csv_sha256": new_csv_sha}


def write_new(path, value, private=False):
    flags = os.O_WRONLY | os.O_CREAT | os.O_EXCL
    mode = 0o400 if private else 0o644
    with os.fdopen(os.open(path, flags, mode), "w") as stream:
        stream.write(json.dumps(value, indent=2, sort_keys=True) + "\n")


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--lock", required=True, type=Path)
    parser.add_argument("--lock-sha256", required=True)
    parser.add_argument("--baseline", required=True, type=Path)
    parser.add_argument("--expanded", required=True, type=Path)
    parser.add_argument("--aggregate", required=True, type=Path)
    parser.add_argument("--private-index", required=True, type=Path)
    args = parser.parse_args(argv)
    if args.aggregate.resolve() == args.private_index.resolve() or any(
        path.exists() or path.is_symlink() for path in (args.aggregate, args.private_index)
    ):
        raise ValueError("The aggregate and private index need distinct new paths")

    lock = checked_json(args.lock, args.lock_sha256)
    if lock["experiment"] != "E229" or len(lock["field_map"]) != 24:
        raise ValueError("This receipt requires the sealed 24-field E229 scope")
    original = checked_json(args.baseline / "run.json", lock["source_manifests_sha256"]["E33 run"])
    expanded = checked_json(args.expanded / "run.json")
    for key in (
        "device", "torch", "torch_threads", "torch_interop_threads", "mpp", "context_mpp",
        "normalization", "model_sha256", "region_codes", "nucleus_codes", "raw_mask_channels",
    ):
        if original[key] != expanded[key]:
            raise ValueError(f"The runtime changes the locked configuration: {key}")
    if expanded["fields"] != 24 or expanded["device"] != "cpu" or expanded["torch_threads"] != 4:
        raise ValueError("Expected one four-thread CPU replay for the full reserve")
    manifest_sha = lock["source_manifests_sha256"]["E229 expanded manifest"]
    manifest = checked_json(args.expanded / "input-manifest.json", manifest_sha)
    if expanded["manifest_sha256"] != manifest_sha or len(manifest["fields"]) != 24:
        raise ValueError("The expanded run did not use the prelocked input manifest")
    by_id = {f["id"]: f for f in manifest["fields"]}
    full_anchor = lock["control"]["full_anchor_author_xyxy"]
    if full_anchor != [40, 40, 984, 984]:
        raise ValueError("The full anchor support must have the exact 20 µm inset")

    results = []
    private = {}
    for alias, field in sorted(lock["field_map"].items()):
        source_id = field["original"]["id"]
        if by_id[source_id] != field["expanded"]:
            raise ValueError("An expanded manifest row differs from the locked row")
        outcome, digests = reconciliation(
            field, args.baseline, args.expanded, original, expanded, full_anchor
        )
        private[alias] = {"source_field_id": source_id, **digests, **outcome}
        results.append(outcome)

    supported = [result for result in results if result["defined_objects"]]
    parity = [result for result in supported if result["mask_identical"] and result["original_csv_exact"]]
    counts = {
        key: sum(r[key] for r in parity)
        for key in (
            "original_worker_objects", "full_worker_objects", "original_eligible_anchors",
            "full_eligible_anchors", "newly_eligible_anchors", "newly_exported_eligible_anchors",
            "previously_exported_newly_eligible_anchors",
        )
    }
    change = counts["full_eligible_anchors"] - counts["original_eligible_anchors"]
    if change != counts["newly_eligible_anchors"]:
        raise ValueError("The eligible-anchor change does not reconcile")
    aggregate = {
        "experiment": "E229",
        "reserve_fields": 24,
        "defined_expanded_objects_in_fields": len(supported),
        "undefined_expanded_object_fields": len(results) - len(supported),
        "byte_identical_masks": sum(result["mask_identical"] for result in results),
        "exact_ordered_original_centroid_subsets": sum(result["original_csv_exact"] for result in results),
        "eligible_parity_verified_fields": len(parity),
        "anchor_inset_um_each_side": 20,
        "anchor_counts_for_parity_verified_fields_only": counts,
        "threads": expanded["torch_threads"],
        "interop_threads": expanded["torch_interop_threads"],
        "runtime_seconds": float(expanded["wall_seconds"]),
        "peak_rss_bytes": expanded["peak_rss_bytes"],
        "private_input_lock_sha256": args.lock_sha256,
        "expanded_worker_manifest_sha256": manifest_sha,
        "replay_artifact_manifest_sha256": sha(args.expanded / "run.json"),
        "worker_sha256": lock["control"]["worker_sha256"],
        "no_new_images_specialist_contours_or_assay_values": True,
    }
    write_new(
        args.private_index,
        {"experiment": "E229", "full_anchor_author_xyxy": full_anchor, "fields": private},
        private=True,
    )
    write_new(args.aggregate, aggregate)
    print(json.dumps(aggregate, sort_keys=True))


if __name__ == "__main__":
    main()
