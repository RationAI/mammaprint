"""Bind the E257 staging and scoring permissions to the same project volume."""

import json
import os
import stat
import sys
import traceback
from contextlib import ExitStack, contextmanager, redirect_stderr, redirect_stdout
from pathlib import Path
from tempfile import TemporaryDirectory

from scripts.ml.run_e492_protected_fit import (
    SHA256,
    preflight_publication,
    sha256_file,
    verify_private,
)


PROJECT_PARENT = "mammaprint/magnification-mask-screen"
PROJECT_CHILD = "20261206-e244-l2-validation"
PROJECT_DIRECTORY = f"{PROJECT_PARENT}/{PROJECT_CHILD}"
R2_PROJECT_CHILD = "20261207-e244-l2-validation-r2"
R2_PROJECT_DIRECTORY = f"{PROJECT_PARENT}/{R2_PROJECT_CHILD}"
R2_WORKFLOW = "E257-r2"
CUSTODY = "e257-volume-custody.json"
DRY_RECEIPT = "e241-preflight/receipt.json"
SCOPE = "archived_val_304"


def probe_output(directory):
    """Use a fresh private child on the actual volume, then remove the probe."""
    with TemporaryDirectory(prefix=".e257-storage-probe-", dir=directory) as work:
        return preflight_publication(Path(work))


def private_directory(path, owner, *, exact=False):
    if path.resolve(strict=True) != path:
        raise ValueError("The protected project directory is not canonical")
    verify_private(path, directory=True, mode=0o700, owner=owner)
    if exact and stat.S_IMODE(path.lstat().st_mode) != 0o700:
        raise ValueError("The protected project directory must have exact mode 0700")


def finalize_new_directory(path, owner):
    """Clear inherited setgid on a newly created owner-only directory."""
    if path.resolve(strict=True) != path:
        raise ValueError("The new protected project directory is not canonical")
    fd = os.open(path, os.O_RDONLY | os.O_DIRECTORY | os.O_NOFOLLOW)
    try:
        metadata = os.fstat(fd)
        mode = stat.S_IMODE(metadata.st_mode)
        if metadata.st_uid != owner or mode not in (0o700, 0o2700):
            raise ValueError("Unexpected owner or mode on the new protected directory")
        if mode == 0o2700:
            os.fchmod(fd, 0o700)
    finally:
        os.close(fd)
    private_directory(path, owner, exact=True)


def private_tree(root, owner, *, exact=False):
    private_directory(root, owner, exact=exact)
    for path in root.rglob("*"):
        if stat.S_ISDIR(path.lstat().st_mode):
            private_directory(path, owner, exact=exact)
        else:
            verify_private(path, directory=False, mode=0o600, owner=owner)


@contextmanager
def private_log(path, owner):
    """Keep Python, native libraries and child process output in private custody."""
    with path.open("x", encoding="utf-8") as handle, ExitStack() as stack:
        verify_private(path, directory=False, mode=0o600, owner=owner)
        for descriptor, stream in ((1, sys.stdout), (2, sys.stderr)):
            stream.flush()
            backup = os.dup(descriptor)
            stack.callback(os.close, backup)
            stack.callback(os.dup2, backup, descriptor)
            os.dup2(handle.fileno(), descriptor)
        with redirect_stdout(handle), redirect_stderr(handle):
            try:
                yield
            except Exception:
                traceback.print_exc(file=handle)
                raise


def receipt(owner, staged, *, revision=1):
    project = PROJECT_DIRECTORY if revision == 1 else R2_PROJECT_DIRECTORY
    return {
        "schema_version": 1,
        "workflow": f"E257-r{revision}",
        "cohort": SCOPE,
        "project_directory": project,
        "storage_owner_uid": owner,
        "staging_effective_uid": os.geteuid(),
        "bundle_sha256": sha256_file(staged / "bundle.json"),
        "dry_receipt_sha256": sha256_file(staged / DRY_RECEIPT),
    }


def read_receipt(path, *, revision=1):
    if not stat.S_ISREG(path.lstat().st_mode) or path.stat().st_size > 4096:
        raise ValueError("Expected the bounded standalone storage custody receipt")
    record = json.loads(path.read_bytes())
    project = PROJECT_DIRECTORY if revision == 1 else R2_PROJECT_DIRECTORY
    fixed = {
        "schema_version": 1,
        "workflow": f"E257-r{revision}",
        "cohort": SCOPE,
        "project_directory": project,
    }
    integer_keys = ("storage_owner_uid", "staging_effective_uid")
    hash_keys = ("bundle_sha256", "dry_receipt_sha256")
    if (
        not isinstance(record, dict)
        or set(record) != {*fixed, *integer_keys, *hash_keys}
        or any(
            type(record[k]) is not type(v) or record[k] != v for k, v in fixed.items()
        )
        or any(type(record[k]) is not int or record[k] < 0 for k in integer_keys)
        or any(
            not isinstance(record[k], str) or not SHA256.fullmatch(record[k])
            for k in hash_keys
        )
    ):
        raise ValueError(f"The storage custody receipt differs from E257-r{revision}")
    return record


def check_scoring_mounts(
    input_root, output_root, expected_custody_sha, bundle_sha, *, revision=1
):
    manifest = input_root / CUSTODY
    observed = read_receipt(manifest, revision=revision)
    owner = observed["storage_owner_uid"]
    verify_private(manifest, directory=False, mode=0o600, owner=owner)
    private_directory(input_root, owner, exact=revision == 2)
    private_directory(output_root, owner, exact=revision == 2)
    bundle, staged_dry = input_root / "bundle.json", input_root / DRY_RECEIPT
    private_directory(staged_dry.parent, owner, exact=revision == 2)
    for path in (bundle, staged_dry):
        verify_private(path, directory=False, mode=0o600, owner=owner)
    if (
        observed["staging_effective_uid"] != os.geteuid()
        or sha256_file(manifest) != expected_custody_sha
        or observed["bundle_sha256"] != bundle_sha
        or sha256_file(bundle) != bundle_sha
        or sha256_file(staged_dry) != observed["dry_receipt_sha256"]
        or probe_output(output_root) != owner
    ):
        raise ValueError(
            f"Scoring custody disagrees with the verified E257-r{revision} stage"
        )
    return owner
