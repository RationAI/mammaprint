"""Stage the unchanged E257 validation cohort with attested storage ownership."""

import json
import os
import stat
from pathlib import Path
from tempfile import TemporaryDirectory

from scripts.ml import e257_volume_custody as custody
from scripts.ml import stage_e257_l2_validation as original
from scripts.ml.run_e492_protected_fit import sha256_file


PARENT_MOUNT = "/e257-parent"


def stage_project(parent, source_paths, proof):
    if parent.resolve(strict=True) != parent or not stat.S_ISDIR(
        parent.lstat().st_mode
    ):
        raise ValueError("The fixed project parent is unavailable")
    root = parent / custody.R2_PROJECT_CHILD
    root.mkdir(mode=0o700)
    owner = custody.probe_output(root)
    custody.finalize_new_directory(root, owner)
    log = root / "e257-stage.private.log"
    if original.get_tracking_uri() != original.TRACKING_URI:
        raise ValueError("Unexpected cluster MLflow tracking endpoint")
    with (
        custody.private_log(log, owner),
        TemporaryDirectory(prefix=".e257-input-", dir=root) as temporary,
    ):
        work = Path(temporary)
        custody.finalize_new_directory(work, owner)
        ready = work / "input"
        ready.mkdir(mode=0o700)
        custody.finalize_new_directory(ready, owner)
        client = original.MlflowClient(tracking_uri=original.TRACKING_URI)
        original.stage_input(
            ready, work, source_paths, proof, client, storage_owner=owner
        )
        original.save_json(
            ready / custody.CUSTODY, custody.receipt(owner, ready, revision=2)
        )
        custody.private_tree(ready, owner, exact=True)
        output = root / "output"
        output.mkdir(mode=0o700)
        custody.finalize_new_directory(output, owner)
        deposit = root / "input"
        if os.path.lexists(deposit):
            raise ValueError("The E244 input already exists")
        ready.rename(deposit)
    return {
        "stage": custody.R2_WORKFLOW,
        "dry_run": json.loads((deposit / custody.DRY_RECEIPT).read_bytes()),
        "custody_sha256": sha256_file(deposit / custody.CUSTODY),
    }


def main():
    os.umask(0o077)
    try:
        original.check_cpu_runtime()
        result = stage_project(
            Path(PARENT_MOUNT),
            tuple(Path(path) for path in original.SOURCE_MOUNTS),
            Path(original.PROOF),
        )
    except Exception:
        # The custodian can inspect the owner-only staging log after a worker failure.
        raise SystemExit(
            f"{custody.R2_WORKFLOW} staging failed; see the protected project log"
        ) from None
    print(json.dumps(result, sort_keys=True), flush=True)


if __name__ == "__main__":
    main()
