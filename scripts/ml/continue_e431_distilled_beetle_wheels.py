"""Continue the exact E431 wheel subset from its original stopped receipt."""

import argparse
import http.client
import json
import os
from pathlib import Path
from types import SimpleNamespace
from urllib.parse import urlsplit

from scripts.ml import audit_e431_distilled_beetle_author_runtime as original
from scripts.ml.stage_e427_distilled_beetle_weight import header, stream_exact


CONTINUATION_SHA = "d15105c8b2e6a81370c035e2e3d3b874b32a6f5ce7b41d05d6839793e31e1cee"
REQUIRE = original.require


def read_exact(path, digest):
    REQUIRE(
        not path.is_symlink() and original.sha(path) == digest,
        "Reviewed continuation input changed",
    )
    return json.loads(path.read_bytes())


def gate_wheel_headers(response, row, observed):
    if row["filename"] != observed["filename"]:
        original.gate_wheel_headers(response, row)
        return
    REQUIRE(
        row["bytes"] == observed["bytes"]
        and row["project"] == observed["project"]
        and row["version"] == observed["version"]
        and header(response, "content-type") == observed["content_type"]
        and header(response, "etag") == observed["etag"],
        "Safetensors response differs from the exact published MIME and ETag observation",
    )
    verified_headers = [
        (key, "application/octet-stream" if key.lower() == "content-type" else value)
        for key, value in response.getheaders()
    ]
    original.gate_wheel_headers(
        SimpleNamespace(status=response.status, getheaders=lambda: verified_headers),
        row,
    )


def verify_prefix(root, lock, continuation):
    terminal = read_exact(
        root / "wheel-transfer-terminal.json",
        continuation["original_terminal_receipt_sha256"],
    )
    fixed = continuation["cached_verified_wheels"]
    prefix = lock["wheels"][: len(fixed)]
    rows = lock["wheels"][len(fixed) :]
    REQUIRE(
        terminal["attempted"] == len(fixed) + 1
        and terminal["verified"] == [r["filename"] for r in prefix]
        and fixed
        == [{k: r[k] for k in ("filename", "bytes", "sha256")} for r in prefix]
        and [r["filename"] for r in rows] == continuation["remaining_exact_filenames"]
        and len(rows) == 6
        and sum(r["bytes"] for r in rows)
        == continuation["remaining_total_body_cap_bytes"],
        "Original prefix and remaining exact six-wheel budget changed",
    )
    existing = root / "wheels"
    original.private_root(existing)
    REQUIRE(
        {entry.name for entry in existing.iterdir()} == set(terminal["verified"]),
        "Continuation requires exactly the two original verified local wheels",
    )
    for row in prefix:
        original.verify_wheel_file(root, row)
    return rows


def continue_wheels(root, original_lock, lock, rows):
    wheel_dir = root / "wheels"
    with (root / "wheel-continuation-attempted.lock").open("x"):
        pass
    verified = []
    attempts = 0
    phase = "before_request"
    try:
        for row in rows:
            attempts += 1
            phase = "connect_and_get_headers"
            path = wheel_dir / row["filename"]
            partial = path.with_suffix(".partial")
            connection = http.client.HTTPSConnection(original.WHEEL_HOST, timeout=30)
            try:
                connection.request(
                    "GET",
                    urlsplit(row["url"]).path,
                    headers={
                        "Accept": "application/octet-stream",
                        "Accept-Encoding": "identity",
                        "Connection": "close",
                    },
                )
                response = connection.getresponse()
                phase = "validate_headers"
                gate_wheel_headers(
                    response, row, lock["safetensors_immutable_publisher_head"]
                )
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
            verified.append(row["filename"])
    except (OSError, ValueError, http.client.HTTPException, KeyboardInterrupt) as error:
        original.output(
            root / "wheel-continuation-terminal.json",
            {
                "attempted": attempts,
                "verified": verified,
                "failure_phase": phase,
                "failure_kind": type(error).__name__,
                "continuation_lock_sha256": CONTINUATION_SHA,
            },
        )
        raise ValueError(
            f"Exact wheel continuation stopped at {phase} without retry"
        ) from None
    original.output(
        root / "wheel-continuation-verified.json",
        {
            "continuation_lock_sha256": CONTINUATION_SHA,
            "verified_wheel_filenames": verified,
            "verified_body_bytes": lock["remaining_total_body_cap_bytes"],
        },
    )
    original.output(
        root / "wheel-transfer-verified.json",
        {
            "lock_sha256": original.LOCK_SHA,
            "continuation_lock_sha256": CONTINUATION_SHA,
            "original_terminal_sha256": lock["original_terminal_receipt_sha256"],
            "verified_wheel_filenames": [
                r["filename"] for r in original_lock["wheels"]
            ],
            "verified_body_bytes": original_lock["whole_wheel_request_max_bytes"],
        },
    )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("step", choices=("verify", "fetch-remaining"))
    parser.add_argument("--lock", type=Path, required=True)
    parser.add_argument("--continuation-lock", type=Path, required=True)
    parser.add_argument("--stage-root", type=Path, required=True)
    args = parser.parse_args()
    root = args.stage_root
    original.private_root(root)
    continuation = read_exact(args.continuation_lock, CONTINUATION_SHA)
    REQUIRE(
        continuation["original_lock_sha256"] == original.LOCK_SHA
        and original.sha(Path(original.__file__))
        == continuation["original_worker_sha256"],
        "Original staged wheel worker or scope changed",
    )
    lock = original.read_lock(args.lock)
    original.verify_platform(lock)
    original.verify_source(root, lock)
    rows = verify_prefix(root, lock, continuation)
    if args.step == "verify":
        print(
            json.dumps(
                {
                    "continuation_lock_sha256": CONTINUATION_SHA,
                    "cached_verified_wheels": continuation["cached_verified_wheels"],
                    "remaining_body_cap_bytes": continuation[
                        "remaining_total_body_cap_bytes"
                    ],
                }
            )
        )
    else:
        continue_wheels(root, lock, continuation, rows)


if __name__ == "__main__":
    os.umask(0o077)
    main()
