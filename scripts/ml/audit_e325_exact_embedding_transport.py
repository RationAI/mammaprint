"""Verify or read the eight exact E322 historical embedding artifacts."""

from __future__ import annotations

import argparse
import base64
import binascii
import fcntl
import json
import os
import re
import stat
import tempfile
import urllib.error
import urllib.parse
import urllib.request
from dataclasses import dataclass
from hashlib import file_digest, sha256
from pathlib import Path


REQUEST_SHA = "79d1508ed7d1ea4ab859deda4f5f0e6f4ece2066d75180f3549fc9a61f6a6cb8"
SELECTION_SHA = "6dc44906faecf771333f0b0d7f51b54dd8ac7865c21fc376e564ffe198436e44"
SOURCE_PREFIX = (
    "/3/b88229631c214c8e8d1161ce5f2ef23b/artifacts/l2_cancer_mask_5_embed_train/"
)
ENDPOINT = "https://xopat.rationai.cloud.trusted.e-infra.cz/api/raw"
SIZES = {
    (1, "control"): 57_757_809,
    (1, "miss"): 66_298_719,
    (2, "control"): 220_702_945,
    (2, "miss"): 224_061_443,
    (3, "control"): 38_205_910,
    (3, "miss"): 51_511_207,
    (4, "control"): 102_236_189,
    (4, "miss"): 67_292_055,
}
SCOPE_BYTES = 828_066_277


@dataclass(frozen=True)
class Object:
    nomination: int
    arm: str
    size: int
    url: str

    @property
    def basename(self):
        return f"pair-{self.nomination:02d}-{self.arm}.parquet"


class NoRedirect(urllib.request.HTTPRedirectHandler):
    def redirect_request(self, *args, **kwargs):
        return None


def require(condition, message):
    if not condition:
        raise ValueError(message)


def owner_private(path, directory=False):
    info = path.lstat()
    if directory:
        valid = stat.S_ISDIR(info.st_mode) and stat.S_IMODE(info.st_mode) == 0o700
    else:
        valid = stat.S_ISREG(info.st_mode) and not info.st_mode & 0o077
    require(valid and info.st_uid == os.getuid(), "Expected owner-private local path")
    return path


def load_json(path, expected=None):
    payload = owner_private(path).read_bytes()
    require(
        expected is None or sha256(payload).hexdigest() == expected,
        "Pinned input changed",
    )
    return json.loads(payload)


def write_json(path, value):
    with path.open("x") as stream:
        json.dump(value, stream, sort_keys=True, indent=2, allow_nan=False)
        stream.write("\n")
        stream.flush()
        os.fsync(stream.fileno())


def objects(plan):
    require(
        plan["selection_sha256"] == SELECTION_SHA, "Expected the fixed E322 selection"
    )
    count_and_size = {
        (r["nomination"], r["arm"]): r["historical_listed_bytes"]
        for r in plan["assets"]
    }
    require(
        len(plan["assets"]) == len(SIZES)
        and count_and_size == SIZES
        and sum(SIZES.values()) == SCOPE_BYTES,
        "The eight-file scope changed",
    )
    targets = []
    for row in plan["assets"]:
        u = urllib.parse.urlsplit(row["artifact_uri"])
        require(
            u.scheme == "mlflow-artifacts"
            and not any((u.netloc, u.query, u.fragment))
            and re.fullmatch(
                re.escape(SOURCE_PREFIX) + r"[A-Za-z0-9._-]+\.parquet", u.path
            ),
            "Object fell outside the exact verified original training source",
        )
        url = (
            ENDPOINT + "?" + urllib.parse.urlencode({"path": "/secure_mlflow" + u.path})
        )
        targets.append(
            Object(row["nomination"], row["arm"], row["historical_listed_bytes"], url)
        )
    require(
        len({o.url for o in targets}) == len(SIZES), "An original object is duplicated"
    )
    return sorted(targets, key=lambda o: (o.nomination, o.arm))


def request(opener, obj, method, headers=None):
    merged = {"Accept-Encoding": "identity"} | (headers or {})
    return opener.open(
        urllib.request.Request(obj.url, method=method, headers=merged), timeout=60
    )


def verify_headers(response, obj, status, nbytes):
    require(
        response.status == status and response.geturl() == obj.url,
        "Unexpected status or final URL",
    )
    require(
        response.headers.get_all("Content-Length") == [str(nbytes)],
        "Historical byte size not reproduced",
    )
    require(
        response.headers.get("Content-Encoding") in (None, "identity")
        and response.headers.get("Transfer-Encoding") is None,
        "Unexpected transport encoding",
    )


def strong_etag(headers):
    value = headers.get("ETag")
    return value if value and re.fullmatch(r'"[\x21\x23-\x7e]*"', value) else None


def repr_sha256(headers):
    value = headers.get("Repr-Digest", "")
    match = re.search(r"(?:^|,)\s*sha-256=:([A-Za-z0-9+/]+={0,2}):\s*(?:,|$)", value)
    if not match:
        return None
    try:
        value = base64.b64decode(match[1], validate=True)
    except binascii.Error:
        return None
    return value.hex() if len(value) == 32 else None


def short_error(error):
    # Do not log exceptions that may contain the private request path or proxy data.
    if isinstance(error, urllib.error.HTTPError):
        error.close()
    return {
        "error_type": type(error).__name__,
        "http_status": getattr(error, "code", None),
    }


def head_one(opener, obj):
    row = {
        "nomination": obj.nomination,
        "arm": obj.arm,
        "basename": obj.basename,
        "expected_bytes": obj.size,
        "body_bytes_read": 0,
    }
    try:
        with request(opener, obj, "HEAD") as response:
            row["http_status"] = response.status
            verify_headers(response, obj, 200, obj.size)
            require(
                response.headers.get("Content-Range") is None,
                "Unexpected HEAD partial metadata",
            )
            return row | {
                "status": "verified_headers",
                "accept_ranges_bytes": "bytes"
                in [
                    v.strip().lower()
                    for v in response.headers.get("Accept-Ranges", "").split(",")
                ],
                "strong_etag": strong_etag(response.headers),
                "representation_sha256": repr_sha256(response.headers),
            }
    except (OSError, ValueError) as error:
        return row | {"status": "rejected_headers"} | short_error(error)


def preflight(opener, targets, output):
    rows = [head_one(opener, target) for target in targets]
    verified = [row for row in rows if row["status"] == "verified_headers"]
    write_json(
        output,
        {
            "schema": 1,
            "stage": "head_only",
            "request_sha256": REQUEST_SHA,
            "scope_bytes": SCOPE_BYTES,
            "results": rows,
        },
    )
    print(
        json.dumps(
            {
                "verified_headers": len(verified),
                "requests": len(targets),
                "historical_bytes": SCOPE_BYTES,
                "matched_head_bytes": sum(r["expected_bytes"] for r in verified),
                "body_bytes_read": 0,
                "status_counts": {
                    status: sum(str(x.get("http_status")) == status for x in rows)
                    for status in sorted({str(r.get("http_status")) for r in rows})
                },
                "strong_etag_count": sum(
                    r["strong_etag"] is not None for r in verified
                ),
                "repr_sha256_count": sum(
                    r["representation_sha256"] is not None for r in verified
                ),
                "advertised_range_count": sum(
                    r["accept_ranges_bytes"] for r in verified
                ),
            }
        )
    )
    return 0 if len(verified) == len(targets) else 1


def emit_atomic(path, value):
    if path.exists() or path.is_symlink():
        owner_private(path)
    with tempfile.NamedTemporaryFile(mode="w", dir=path.parent, delete=False) as stream:
        temp = Path(stream.name)
        json.dump(value, stream, sort_keys=True, indent=2, allow_nan=False)
        stream.write("\n")
        stream.flush()
        os.fsync(stream.fileno())
    temp.replace(path)


def hash_file(path):
    with owner_private(path).open("rb") as stream:
        return file_digest(stream, "sha256")


def verify_parquet(path, size):
    require(owner_private(path).stat().st_size == size, "Staged size changed")
    with path.open("rb") as stream:
        first = stream.read(4)
        stream.seek(-4, 2)
        last = stream.read(4)
    require(first == last == b"PAR1", "Staged file is not a Parquet body")


def validated_heads(targets, head):
    require(
        head["stage"] == "head_only"
        and head["schema"] == 1
        and head["request_sha256"] == REQUEST_SHA
        and head["scope_bytes"] == SCOPE_BYTES
        and len(head["results"]) == len(targets),
        "Expected the exact eight-object HEAD receipt",
    )
    rows = {r["basename"]: r for r in head["results"]}
    require(
        set(rows) == {o.basename for o in targets}, "HEAD receipt object set changed"
    )
    for obj in targets:
        r = rows[obj.basename]
        require(
            (
                r["nomination"],
                r["arm"],
                r["status"],
                r["http_status"],
                r["expected_bytes"],
                r["body_bytes_read"],
            )
            == (obj.nomination, obj.arm, "verified_headers", 200, obj.size, 0),
            "Every body requires complete verified zero-byte preflight",
        )
    return rows


def confirm_checkpoint(path, checkpoint, obj, preflight_pin):
    state = load_json(checkpoint)
    actual_size = owner_private(path).stat().st_size
    computed = hash_file(path)
    require(
        state["object"] == obj.basename
        and state["preflight_sha256"] == preflight_pin
        and state["size"] == actual_size <= obj.size
        and state["sha256"] == computed.hexdigest(),
        "Staged bytes no longer agree with the previous checkpoint",
    )
    return actual_size, computed


def receive(opener, obj, partial, checkpoint, row, preflight_pin, start, computed):
    etag, rep_hash = row["strong_etag"], row["representation_sha256"]
    headers = {"If-Match": etag} if etag else {}
    observed_repr_hash = None
    if start:
        require(
            row["accept_ranges_bytes"] and (etag or rep_hash),
            "Partial body retained. A range and strong representation validator are required to resume it",
        )
        headers["Range"] = f"bytes={start}-{obj.size - 1}"
    n = start
    try:
        with request(opener, obj, "GET", headers) as response:
            verify_headers(response, obj, 206 if start else 200, obj.size - start)
            cr = f"bytes {start}-{obj.size - 1}/{obj.size}" if start else None
            require(
                response.headers.get("Content-Range") == cr,
                "Body did not match the exact expected range",
            )
            require(
                etag is None or strong_etag(response.headers) == etag,
                "Object ETag changed",
            )
            observed_repr_hash = repr_sha256(response.headers)
            require(
                not (observed_repr_hash and rep_hash) or observed_repr_hash == rep_hash,
                "Object representation digest changed",
            )
            with partial.open("ab" if partial.exists() else "xb") as stream:
                while n < obj.size:
                    payload = response.read(min(1024**2, obj.size - n))
                    if not payload:
                        break
                    require(
                        stream.write(payload) == len(payload), "Incomplete local write"
                    )
                    computed.update(payload)
                    n += len(payload)
                stream.flush()
                os.fsync(stream.fileno())
        require(n == obj.size, "Incomplete body retained without automatic retry")
    finally:
        if partial.exists():
            actual_hash = hash_file(partial).hexdigest()
            require(
                partial.stat().st_size == n <= obj.size
                and actual_hash == computed.hexdigest(),
                "Staged byte prefix differs from transferred prefix",
            )
            emit_atomic(
                checkpoint,
                {
                    "object": obj.basename,
                    "preflight_sha256": preflight_pin,
                    "size": n,
                    "sha256": actual_hash,
                    "response_representation_sha256": observed_repr_hash,
                },
            )
    return n, computed


def body_one(opener, obj, dest, row, preflight_pin):
    final = dest / obj.basename
    partial = final.with_suffix(".partial")
    checkpoint = final.with_suffix(".checkpoint.json")
    if final.exists() or final.is_symlink():
        require(
            not partial.exists() and not partial.is_symlink(),
            "Both partial and complete paths exist",
        )
        n, computed = confirm_checkpoint(final, checkpoint, obj, preflight_pin)
    else:
        if partial.exists() or partial.is_symlink():
            n, computed = confirm_checkpoint(partial, checkpoint, obj, preflight_pin)
        else:
            require(
                not checkpoint.exists() and not checkpoint.is_symlink(),
                "Checkpoint exists without staged bytes",
            )
            n, computed = 0, sha256()
        if n < obj.size:
            n, computed = receive(
                opener, obj, partial, checkpoint, row, preflight_pin, n, computed
            )
        verify_parquet(partial, obj.size)
        state = load_json(checkpoint)
        expected = (
            row["representation_sha256"] or state["response_representation_sha256"]
        )
        require(
            expected is None or expected == computed.hexdigest(),
            "Representation digest failed",
        )
        partial.rename(final)
    verify_parquet(final, obj.size)
    state = load_json(checkpoint)
    expected = row["representation_sha256"] or state["response_representation_sha256"]
    require(
        n == obj.size and (expected is None or expected == computed.hexdigest()),
        "Completed body size or source digest differs",
    )
    return {
        "nomination": obj.nomination,
        "arm": obj.arm,
        "basename": obj.basename,
        "status": "verified_body",
        "bytes_read": obj.size,
        "sha256": computed.hexdigest(),
        "source_representation_sha256_verified": expected is not None,
    }


def bodies(opener, targets, dest, head, preflight_pin):
    rows = validated_heads(targets, head)
    output = dest / "transport-receipt.json"
    completed = []
    for obj in targets:
        try:
            completed.append(
                body_one(opener, obj, dest, rows[obj.basename], preflight_pin)
            )
        except (OSError, ValueError) as error:
            print(
                json.dumps(
                    {
                        "status": "stopped",
                        "alias": obj.basename,
                        "completed_files": len(completed),
                    }
                    | short_error(error)
                )
            )
            return 1
    require(
        sum(o["bytes_read"] for o in completed) == SCOPE_BYTES,
        "Exact body budget changed",
    )
    receipt = {
        "schema": 1,
        "request_sha256": REQUEST_SHA,
        "scope_bytes": SCOPE_BYTES,
        "preflight_sha256": preflight_pin,
        "results": completed,
    }
    if output.exists() or output.is_symlink():
        require(load_json(output) == receipt, "Existing final receipt differs")
    else:
        write_json(output, receipt)
    print(
        json.dumps(
            {
                "status": "verified_exact_bodies",
                "files": len(completed),
                "indexed_bytes": SCOPE_BYTES,
            }
        )
    )
    return 0


def main():
    os.umask(0o077)
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--stage", choices=("head", "body"), required=True)
    parser.add_argument("--sealed-requests", type=Path, required=True)
    parser.add_argument("--dest", type=Path, required=True)
    parser.add_argument("--preflight-sha256")
    args = parser.parse_args()
    dest = owner_private(args.dest, directory=True)
    targets = objects(load_json(args.sealed_requests, REQUEST_SHA))
    opener = urllib.request.build_opener(NoRedirect())
    head_path = dest / "head-check.json"
    if args.stage == "head":
        require(
            not head_path.exists() and not head_path.is_symlink(),
            "HEAD receipt already present",
        )
        return preflight(opener, targets, head_path)
    require(
        args.preflight_sha256 is not None
        and re.fullmatch(r"[a-f0-9]{64}", args.preflight_sha256),
        "Explicit exact HEAD receipt SHA-256 is required",
    )
    with os.fdopen(
        os.open(
            dest / "transport.lock", os.O_WRONLY | os.O_CREAT | os.O_NOFOLLOW, 0o600
        ),
        "w",
    ) as lock:
        info = os.fstat(lock.fileno())
        require(
            stat.S_ISREG(info.st_mode)
            and info.st_uid == os.getuid()
            and not info.st_mode & 0o077,
            "Expected owner-private regular lock file",
        )
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        return bodies(
            opener,
            targets,
            dest,
            load_json(head_path, args.preflight_sha256),
            args.preflight_sha256,
        )


if __name__ == "__main__":
    raise SystemExit(main())
