"""Score frozen E547 H1 heads on the original E90 validation roster."""

import argparse
import csv
import hashlib
import io
import json
import os
from http.client import HTTPConnection, HTTPException
from pathlib import Path
from tempfile import TemporaryDirectory
from zipfile import ZipFile

import numpy as np
import pyarrow.parquet as pq
from threadpoolctl import threadpool_limits

from scripts.ml import assemble_e492_train_inputs as binder
from scripts.ml import run_e547_metadata_free_h1_compiler as compiler
from scripts.ml.evaluate_e511_three_arm_endpoints import (
    answer_summary,
    fixed_coverage_mask,
)
from scripts.ml.fit_magnification_mask_screen import auc_draws, stratified_record_draws
from scripts.ml.fit_tiling_values_mask_pools import point_estimates
from scripts.ml.record_families import canonical_family


PACKET_SHA256 = "0f0998402d55e6b9925d21f50dd8c571989b847dc5c2d0ae65342b285ea25128"
VALIDATION_ROWS = 304
FEATURES = 1536
FCOS_RUN = "2bac62f47e094d08872806075c6f7074"
FCOS_SHA256 = "db2eba4ab2d6af0a02d6280bbca3c059523faae18acf0d45e88ad689f6f36410"
FCOS_BYTES = 21848


def frozen_heads(raw):
    if len(raw) > 100_000 or hashlib.sha256(raw).hexdigest() != PACKET_SHA256:
        raise ValueError("Frozen compiler packet differs from E547")
    fields = compiler.HEAD_FIELDS
    with np.load(io.BytesIO(raw), allow_pickle=False) as archive:
        if len(archive.files) != len(fields) or set(archive.files) != fields:
            raise ValueError("Frozen affine fields differ")
        return {key: archive[key] for key in fields}


def fetch_validation_density():
    path = f"/api/2.0/mlflow-artifacts/artifacts/3/{FCOS_RUN}/artifacts/summary.parquet"
    connection = HTTPConnection(binder.TRACKING_HOST, timeout=30)
    try:
        connection.request("GET", path, headers={"Accept-Encoding": "identity"})
        with connection.getresponse() as response:
            if response.status != 200 or response.headers.get_all(
                "Content-Encoding"
            ) not in (None, ["identity"]):
                raise ValueError("Unexpected validation detector response")
            raw = response.read(FCOS_BYTES + 1)
    finally:
        connection.close()
    if len(raw) != FCOS_BYTES or hashlib.sha256(raw).hexdigest() != FCOS_SHA256:
        raise ValueError("Validation detector byte pin differs")
    rows = pq.read_table(
        io.BytesIO(raw), columns=["slide_id", "split", "density_per_mm2"]
    ).to_pylist()
    values = {row["slide_id"]: row["density_per_mm2"] for row in rows}
    if (
        len(rows) != VALIDATION_ROWS
        or len(values) != len(rows)
        or any(row["split"] != "val" for row in rows)
    ):
        raise ValueError("Validation detector roster differs")
    return values


def bind_validation(source, lock):
    roster = binder.load_reference_roster(
        {"reference_roster": {"path": source["roster"], "sha256": binder.ROSTER_SHA}}
    )
    density = fetch_validation_density()
    selected = {key for key, row in roster.items() if row["split"] == "val"}
    if selected != set(density) or len(selected) != VALIDATION_ROWS:
        raise ValueError("Detector and E90 validation rosters differ")
    labels = {}
    with binder.sealed(Path(source["mapping"]), lock["original_mapping_sha256"]).open(
        newline="", encoding="utf-8-sig"
    ) as stream:
        for row in csv.DictReader(stream):
            if row["split"] != "val":
                continue
            key = Path(row["path"]).stem
            if key not in selected:
                continue
            if key in labels or row["record_num"].strip() != roster[key]["record_num"]:
                raise ValueError("Validation mapping identity differs")
            labels[key] = float(row["mammaprint_index"])
    if set(labels) != selected:
        raise ValueError("Validation mapping coverage differs")

    positions = [pos for pos, key in enumerate(roster) if key in selected]
    roster_ids = list(roster)
    development = ((0, binder.DEVELOPMENT),)
    with ZipFile(
        binder.sealed(Path(source["l1-pool"]), lock["e90_cm5_pool_sha256"])
    ) as pool:
        ids = binder.l1_member(pool, "slide_ids", development)
        splits = binder.l1_member(pool, "splits", development)
        if not np.array_equal(ids, roster_ids) or not np.array_equal(
            splits, [row["split"] for row in roster.values()]
        ):
            raise ValueError("E90 validation row positions differ")
        keys = ids[positions]
        h1 = binder.l1_member(
            pool,
            "h_optimus_1",
            tuple((pos, pos + 1) for pos in positions),
            (FEATURES,),
            "<f4",
        )
    bundle = {
        "ids": keys,
        "split": splits[positions],
        "families": np.array(
            [canonical_family(roster[key]["record_num"]) for key in keys]
        ),
        "target": np.array([labels[key] for key in keys], dtype=np.float64),
        "h1": h1,
        "fcos_density": np.array([density[key] for key in keys], dtype=np.float64),
    }
    train_families = {
        canonical_family(row["record_num"])
        for row in roster.values()
        if row["split"] == "train"
    }
    keep = ~np.isin(bundle["families"], sorted(train_families))
    if (
        not np.isfinite(bundle["target"]).all()
        or not np.isfinite(bundle["fcos_density"]).all()
        or np.any(bundle["fcos_density"] < 0)
    ):
        raise ValueError("Invalid source validation values")
    return {key: value[keep] for key, value in bundle.items()}, int((~keep).sum())


def evaluate(bundle, heads, *, rows=VALIDATION_ROWS, features=FEATURES):
    ids, families, split, target, h1, density = (
        bundle[key]
        for key in ("ids", "families", "split", "target", "h1", "fcos_density")
    )
    if (
        any(
            x.shape != (rows,) or x.dtype.kind != "U" or not np.all(x != "")
            for x in (ids, families, split)
        )
        or len(set(ids)) != rows
        or not np.all(split == "val")
        or target.shape != (rows,)
        or density.shape != (rows,)
        or h1.shape != (rows, features)
        or any(
            x.dtype.kind != "f" or not np.isfinite(x).all()
            for x in (target, density, h1)
        )
        or np.any(density < 0)
        or not np.any(target < 0)
        or not np.any(target >= 0)
    ):
        raise ValueError("Require one finite original validation cohort")
    for key, value in heads.items():
        shape = (features,) if key.endswith("_weights") else ()
        if (
            value.shape != shape
            or value.dtype.kind != "f"
            or not np.isfinite(value).all()
        ):
            raise ValueError("Invalid frozen affine")
    x = h1.astype(np.float64)
    baseline = x @ heads["h1_weights"] + heads["h1_intercept"]
    candidate = (
        x @ heads["h1_fcos_weights"]
        + heads["h1_fcos_intercept"]
        + heads["h1_fcos_log_density_weight"] * np.log1p(density.astype(np.float64))
    )
    if not np.isfinite(baseline).all() or not np.isfinite(candidate).all():
        raise ValueError("Frozen scoring produced nonfinite values")
    labels = target >= 0
    draws = stratified_record_draws(labels, families, 2000, 20261206)
    auc = auc_draws(labels, candidate, draws) - auc_draws(labels, baseline, draws)
    error_delta = np.abs(target - candidate) - np.abs(target - baseline)
    mae = np.array([error_delta[draw].mean() for draw in draws])
    report = {
        "experiment": "E548",
        "scope": "original_reused_validation_only",
        "slides": rows,
        "normalized_families": len(set(families)),
        "matched_coverage_rule": "floor(n*662/1428), descending absolute score",
        "bootstrap_draws": len(draws),
        "paired_delta_auroc_95_ci": np.quantile(auc, [0.025, 0.975]).tolist(),
        "paired_delta_mae_95_ci": np.quantile(mae, [0.025, 0.975]).tolist(),
        "arms": {},
        "paired_misses": {},
    }
    masks = [fixed_coverage_mask(score, ids) for score in (baseline, candidate)]
    for name, score, mask in zip(
        ("h1", "h1_fcos"), (baseline, candidate), masks, strict=True
    ):
        report["arms"][name] = {
            "metrics": point_estimates(target, score),
            "matched_coverage": answer_summary(target, score, mask),
        }
    for name, (old_keep, new_keep) in {
        "zero_cutoff": (np.ones(rows, dtype=bool),) * 2,
        "matched_coverage": masks,
    }.items():
        report["paired_misses"][name] = {}
        for direction, strong, old_wrong, new_wrong in (
            ("strong_high", target <= -0.30, baseline >= 0, candidate >= 0),
            ("strong_low", target >= 0.30, baseline < 0, candidate < 0),
        ):
            old_miss = strong & old_keep & old_wrong
            new_miss = strong & new_keep & new_wrong
            report["paired_misses"][name][direction] = {
                "baseline": int(old_miss.sum()),
                "candidate": int(new_miss.sum()),
                "introduced": int((new_miss & ~old_miss).sum()),
                "removed": int((old_miss & ~new_miss).sum()),
            }
    return report


def run(config, scratch):
    os.umask(0o077)
    scratch.mkdir(mode=0o700, exist_ok=True)
    if (
        scratch.is_symlink()
        or scratch.stat().st_mode & 0o077
        or scratch.stat().st_uid != os.geteuid()
    ):
        raise ValueError("Require owner-only compiler scratch")
    lock = binder.load_lock(Path(config["binder"]["lock"]["path"]))
    with TemporaryDirectory(prefix="e548-", dir=scratch) as root:
        work = Path(root)
        inputs, _, _ = compiler.e523.bind_inputs(config, work)
        data, lock_sha = compiler.e492.load_inputs(inputs)
        if lock_sha != binder.LOCK_SHA:
            raise ValueError("E492 source lock changed")
        reference, _ = compiler.verify_reference(Path(config["e492_fit"]), inputs, data)
        original = compiler.e526.witness_scores(
            Path(config["e508_lock"]), Path(config["e503_training"]), data
        )
        with threadpool_limits(limits=4, user_api="blas"):
            replay, _ = compiler.e492.fit_nested_optimus_mitosis(data)
            compiler.e533.oof_receipt(data, replay, reference)
            compiler.verify_parity(
                {compiler.e526.H1: compiler.e533.h1_oof(data)},
                {compiler.e526.H1: original},
                data.ids,
            )
            published = compiler.e533.verified_published_head(lock)
            frozen = []
            for name in ("first", "second"):
                heads, _ = compiler.compile_heads(
                    data.features[compiler.e526.H1_KEY],
                    data.target,
                    data.density,
                    original,
                    published,
                )
                frozen.append(compiler.checked_packet(work / name, heads))
            if frozen[0] != frozen[1]:
                raise ValueError("E547 compiler passes differ")
            heads = frozen_heads(frozen[0])
            bundle, excluded = bind_validation(config["binder"]["sources"], lock)
            report = evaluate(bundle, heads, rows=VALIDATION_ROWS - excluded)
    report["original_validation_slides"] = VALIDATION_ROWS
    report["crossing_train_family_slides_excluded"] = excluded
    report["heads_sha256"] = PACKET_SHA256
    report["validation_density_sha256"] = FCOS_SHA256
    report["validation_density_run"] = FCOS_RUN
    return report


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, required=True)
    parser.add_argument("--scratch", type=Path, required=True)
    args = parser.parse_args()
    try:
        report = run(json.loads(args.config.read_bytes()), args.scratch)
        print(json.dumps(report, allow_nan=False, sort_keys=True))
    except (OSError, ValueError, TypeError, ArithmeticError, KeyError, HTTPException):
        parser.exit(1, "E548 input custody, scoring or aggregate validation failed\n")


if __name__ == "__main__":
    main()
