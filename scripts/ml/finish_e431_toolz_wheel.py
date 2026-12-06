"""Verify the frozen E431 prefix and stage only its final toolz wheel."""

import argparse
import http.client
import json
import os
from pathlib import Path
from urllib.parse import urlsplit

from scripts.ml import audit_e431_distilled_beetle_author_runtime as original
from scripts.ml import continue_e431_distilled_beetle_wheels as continuation
from scripts.ml.stage_e427_distilled_beetle_weight import header, stream_exact


FINAL_LOCK_SHA = "7b041cdfddbf1304f6c8bee13dbcb4601caf4d6c3af016b5644dfb10dd4af555"
REQUIRE = original.require


def checked_header(response, row, media):
    content_type = header(response, "content-type")
    REQUIRE(
        response.status == 200
        and header(response, "content-length") == str(row["bytes"])
        and content_type is not None
        and content_type.split(";", 1)[0].lower() in media
        and header(response, "content-encoding") in (None, "identity")
        and header(response, "transfer-encoding") is None
        and header(response, "content-range") is None
        and header(response, "location") is None
        and header(response, "x-pypi-file-project") in (None, row["project"])
        and header(response, "x-pypi-file-version") in (None, row["version"])
        and header(response, "x-pypi-file-package-type") in (None, "bdist_wheel"),
        "The pinned official wheel response did not meet its binary-object framing",
    )


def cache_binding(root, whole, final):
    first = continuation.read_exact(
        root / "wheel-transfer-terminal.json", final["original_terminal_sha256"]
    )
    second = continuation.read_exact(
        root / "wheel-continuation-terminal.json",
        final["first_continuation_terminal_sha256"],
    )
    prefix = whole["wheels"][:-1]
    row = whole["wheels"][-1]
    names = [entry["filename"] for entry in prefix]
    REQUIRE(
        final["toolz"] == row
        and row["filename"] == "toolz-1.1.0-py3-none-any.whl"
        and row["bytes"] == 58_093
        and first["attempted"] == 3
        and second["attempted"] == 6
        and second["failure_phase"] == "validate_headers"
        and first["verified"] + second["verified"] == names
        and final["original_verified_wheels"]
        == [
            {key: entry[key] for key in ("filename", "bytes", "sha256")}
            for entry in prefix
        ],
        "The original exact seven-wheel prefix or final object changed",
    )
    wheel_dir = root / "wheels"
    original.private_root(wheel_dir)
    REQUIRE(
        {entry.name for entry in wheel_dir.iterdir()} == set(names),
        "Expected exactly the seven verified wheel files",
    )
    for entry in prefix:
        original.verify_wheel_file(root, entry)
    return row


def fetch(root, whole, final, row):
    with (root / "final-toolz-attempted.lock").open("x"):
        pass
    path = root / "wheels" / row["filename"]
    partial = path.with_suffix(".partial")
    connection = http.client.HTTPSConnection(original.WHEEL_HOST, timeout=30)
    phase = "connect_and_get_headers"
    try:
        try:
            connection.request(
                "GET",
                urlsplit(row["url"]).path,
                headers={
                    "Accept": "application/octet-stream, binary/octet-stream",
                    "Accept-Encoding": "identity",
                    "Connection": "close",
                },
            )
            response = connection.getresponse()
            phase = "validate_headers"
            checked_header(response, row, final["allowed_exact_object_media_types"])
            phase = "read_and_verify_exact_body"
            with partial.open("xb") as stream:
                stream_exact(response, stream, row["bytes"], row["sha256"])
                stream.flush()
                os.fsync(stream.fileno())
            phase = "publish_verified_local_file"
            partial.rename(path)
        finally:
            connection.close()
            if partial.exists():
                partial.unlink()
    except (OSError, ValueError, http.client.HTTPException, KeyboardInterrupt) as error:
        original.output(
            root / "final-toolz-terminal.json",
            {
                "failure_phase": phase,
                "failure_kind": type(error).__name__,
                "lock_sha256": FINAL_LOCK_SHA,
            },
        )
        raise ValueError(
            f"Exact final wheel stopped at {phase} without retry"
        ) from None
    original.output(
        root / "final-toolz-verified.json",
        {
            "lock_sha256": FINAL_LOCK_SHA,
            "filename": row["filename"],
            "sha256": row["sha256"],
            "verified_body_bytes": row["bytes"],
        },
    )
    original.output(
        root / "wheel-transfer-verified.json",
        {
            "lock_sha256": original.LOCK_SHA,
            "final_lock_sha256": FINAL_LOCK_SHA,
            "original_terminal_sha256": final["original_terminal_sha256"],
            "first_continuation_terminal_sha256": final[
                "first_continuation_terminal_sha256"
            ],
            "verified_wheel_filenames": [
                entry["filename"] for entry in whole["wheels"]
            ],
            "verified_body_bytes": whole["whole_wheel_request_max_bytes"],
        },
    )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("step", choices=("verify", "fetch-toolz"))
    parser.add_argument("--lock", type=Path, required=True)
    parser.add_argument("--continuation-lock", type=Path, required=True)
    parser.add_argument("--toolz-lock", type=Path, required=True)
    parser.add_argument("--stage-root", type=Path, required=True)
    args = parser.parse_args()
    root = args.stage_root
    original.private_root(root)
    final = continuation.read_exact(args.toolz_lock, FINAL_LOCK_SHA)
    REQUIRE(
        final["original_lock_sha256"] == original.LOCK_SHA
        and original.sha(Path(original.__file__)) == final["original_worker_sha256"]
        and final["first_continuation_lock_sha256"] == continuation.CONTINUATION_SHA
        and original.sha(Path(continuation.__file__))
        == final["first_continuation_worker_sha256"],
        "Original author runtime or first continuation worker changed",
    )
    continuation.read_exact(args.continuation_lock, continuation.CONTINUATION_SHA)
    whole = original.read_lock(args.lock)
    original.verify_platform(whole)
    original.verify_source(root, whole)
    row = cache_binding(root, whole, final)
    if args.step == "verify":
        print(
            json.dumps(
                {
                    "final_lock_sha256": FINAL_LOCK_SHA,
                    "verified_cached_wheels": 7,
                    "single_wheel": row["filename"],
                    "maximum_body_bytes": row["bytes"],
                    "sha256": row["sha256"],
                }
            )
        )
    else:
        fetch(root, whole, final, row)


if __name__ == "__main__":
    os.umask(0o077)
    main()
