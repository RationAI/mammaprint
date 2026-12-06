"""Migrate a stored report's xOpat links with verified MLflow backup and rollback."""

from __future__ import annotations

import argparse
import json
import os
import re
from pathlib import Path

from ml.explainability.dataset_mask_report import DEFAULT_XOPAT
from ml.explainability.tile_removal_report import sha256
from ml.explainability.xopat_links import (
    build_xopat_artifact_url,
    rewrite_xopat_report_links,
)
from scripts.ml.backfill_tile_removal_reports import (
    _RECEIPT_VERSION,
    MlflowReport,
    _artifact,
    finish_report_update,
    rollback_report,
    validate_tracking_uri,
)


_KIND = "xopat_links"


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    source = parser.add_mutually_exclusive_group(required=True)
    source.add_argument(
        "--input", type=Path, help="Local copy of the exact MLflow artifact."
    )
    source.add_argument("--tracking-uri")
    parser.add_argument("--experiment-id", required=True)
    parser.add_argument("--run-id", required=True)
    parser.add_argument("--artifact-path", required=True)
    parser.add_argument("--xopat-ui-uri", default=DEFAULT_XOPAT)
    parser.add_argument("--artifact-mount", default="secure_mlflow")
    parser.add_argument("--preview", type=Path)
    parser.add_argument("--apply", action="store_true")
    parser.add_argument(
        "--rollback", help="Receipt artifact returned by a successful apply."
    )
    parser.add_argument("--expected-original-sha256")
    parser.add_argument("--expected-updated-sha256")
    args = parser.parse_args()

    if not re.fullmatch(r"[0-9]+", args.experiment_id) or not re.fullmatch(
        r"[0-9a-f]{32}", args.run_id
    ):
        parser.error("Expected an exact MLflow experiment and run ID.")
    artifact = _artifact(args.artifact_path)
    mount = _artifact(args.artifact_mount)
    if artifact.suffix != ".html" or len(mount.parts) != 1:
        parser.error("Expected an HTML artifact path and one xOpat mount component.")
    if args.input and (args.apply or args.rollback):
        parser.error("Apply and rollback require the exact MLflow target.")
    if (
        args.apply
        and not args.rollback
        and not (args.expected_original_sha256 and args.expected_updated_sha256)
    ):
        parser.error("Apply requires both approved preview hashes.")

    xopat = validate_tracking_uri(args.xopat_ui_uri)
    mounted = mount / args.experiment_id / args.run_id / "artifacts" / artifact
    store = None
    if args.tracking_uri:
        from mlflow import MlflowClient

        tracking = validate_tracking_uri(args.tracking_uri)
        store = MlflowReport(
            MlflowClient(tracking_uri=tracking),
            tracking,
            args.experiment_id,
            args.run_id,
            args.artifact_path,
            require_report_tag=False,
        )
        if args.rollback:
            print(
                json.dumps(
                    rollback_report(store, args.rollback, apply=args.apply, kind=_KIND),
                    indent=2,
                )
            )
            return 0
        original = store.read(store.artifact)
    else:
        original = args.input.read_bytes()

    updated, changes = rewrite_xopat_report_links(
        original, xopat, artifact_folder=mounted.parent.as_posix()
    )
    receipt = {
        "version": _RECEIPT_VERSION,
        "target": store.target if store else mounted.as_posix(),
        "xopat_url": build_xopat_artifact_url(xopat, mounted.as_posix()),
        "original_sha256": sha256(original),
        "updated_sha256": sha256(updated),
        **changes,
    }
    if store is not None:
        receipt = finish_report_update(
            store,
            original,
            updated,
            receipt,
            kind=_KIND,
            preview=args.preview,
            apply=args.apply,
            expected_original=args.expected_original_sha256,
            expected_updated=args.expected_updated_sha256,
        )
    elif args.preview:
        with os.fdopen(
            os.open(args.preview, os.O_CREAT | os.O_EXCL | os.O_WRONLY, 0o600), "wb"
        ) as file:
            file.write(updated)
    print(json.dumps(receipt, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
