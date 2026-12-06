"""Bound the exact nine public GEO and Zenodo sidecar reads for E336."""

from __future__ import annotations

import argparse
import json
import os
import stat
import urllib.error
import urllib.parse
import urllib.request
from hashlib import file_digest, sha256
from pathlib import Path


LOCK_SHA = "6a41b65265746a2e700bd51e88510b3cb824a19197f4770e677570a90a4f260c"
HOSTS = {"ftp.ncbi.nlm.nih.gov", "zenodo.org"}


def require(condition, message):
    if not condition:
        raise ValueError(message)


def hash_file(path, algorithm="sha256"):
    require(not path.is_symlink() and path.is_file(), "Expected local regular file")
    with path.open("rb") as stream:
        if algorithm == "md5":
            import hashlib

            return file_digest(
                stream, lambda: hashlib.md5(usedforsecurity=False)
            ).hexdigest()
        return file_digest(stream, "sha256").hexdigest()


def pinned_plan(lock_path, evidence_path):
    require(hash_file(lock_path) == LOCK_SHA, "E336 scope lock changed")
    lock = json.loads(lock_path.read_bytes())
    require(
        hash_file(evidence_path) == lock["e329_exact_head_evidence_sha256"],
        "E329 source metadata changed",
    )
    evidence = json.loads(evidence_path.read_bytes())
    entries = []
    for row in evidence["head_entries"]:
        kind, sample = row["kind"], row["name"]
        if kind == "native_tiff":
            continue
        name = (
            f"{sample}-{kind}.csv.gz"
            if kind in ("visium_positions", "annotations")
            else "full_resolution_positions.xlsx"
        )
        u = urllib.parse.urlsplit(row["url"])
        require(
            u.scheme == "https"
            and u.netloc in HOSTS
            and not u.query
            and not u.fragment
            and row["http_status"] == 200
            and row["body_bytes_read"] == 0
            and u.path.endswith((".csv.gz", ".xlsx"))
            and lock["exact_sidecar_sizes_bytes"][name] == row["content_length"],
            "Unexpected sidecar or historical HEAD identity",
        )
        checksum = row.get("publisher_md5")
        require(
            checksum == lock["publisher_checksums"].get(name),
            "Published checksum differs",
        )
        entries.append(
            {
                "basename": name,
                "url": row["url"],
                "bytes": row["content_length"],
                "publisher_md5": checksum,
            }
        )
    require(
        len(entries) == len({r["url"] for r in entries}) == lock["request_count"] == 9
        and sum(r["bytes"] for r in entries) == lock["compressed_bytes"] == 1_268_951
        and {r["basename"] for r in entries} == set(lock["exact_sidecar_sizes_bytes"]),
        "Exact nine-object budget changed",
    )
    return entries


class NoRedirect(urllib.request.HTTPRedirectHandler):
    def redirect_request(self, *args, **kwargs):
        return None


def private_file(path):
    info = path.lstat()
    require(
        stat.S_ISREG(info.st_mode)
        and info.st_uid == os.getuid()
        and stat.S_IMODE(info.st_mode) == 0o600,
        "Expected a mode-0600 owner-private file",
    )
    return info


def verify_local(path, expected):
    require(private_file(path).st_size == expected["bytes"], "Staged size changed")
    checksum = expected["publisher_md5"]
    require(
        checksum is None or hash_file(path, "md5") == checksum, "Publisher MD5 differs"
    )
    return hash_file(path)


def fetch_one(opener, row, root):
    path = root / row["basename"]
    partial = path.with_suffix(path.suffix + ".partial")
    receipt = path.with_suffix(path.suffix + ".receipt.json")
    require(
        not partial.exists() and not partial.is_symlink(),
        "Unfinished sidecar retained for review",
    )
    if path.exists() or path.is_symlink():
        private_file(receipt)
        local = verify_local(path, row)
        required = {
            "basename": row["basename"],
            "bytes": row["bytes"],
            "sha256": local,
            "publisher_md5_verified": row["publisher_md5"] is not None,
        }
        require(
            json.loads(receipt.read_bytes()) == required,
            "Completed file lacks exact verification",
        )
        return required
    require(
        not receipt.exists() and not receipt.is_symlink(),
        "Unexpected receipt without completed sidecar",
    )
    observed = sha256()
    count = 0
    req = urllib.request.Request(
        row["url"], method="GET", headers={"Accept-Encoding": "identity"}
    )
    with opener.open(req, timeout=30) as resp:
        require(
            resp.status == 200
            and resp.geturl() == row["url"]
            and resp.headers.get_all("Content-Length") == [str(row["bytes"])]
            and resp.headers.get("Content-Encoding") in (None, "identity")
            and resp.headers.get("Transfer-Encoding") is None
            and resp.headers.get("Content-Range") is None,
            "Refused unexpected address, encoding, full-object status or size before reading",
        )
        with partial.open("xb") as stream:
            while count < row["bytes"]:
                block = resp.read(min(128 * 1024, row["bytes"] - count))
                if not block:
                    break
                require(stream.write(block) == len(block), "Incomplete local write")
                observed.update(block)
                count += len(block)
            stream.flush()
            os.fsync(stream.fileno())
    require(
        count == row["bytes"] and verify_local(partial, row) == observed.hexdigest(),
        "Incomplete body retained without retry",
    )
    path_result = {
        "basename": row["basename"],
        "bytes": count,
        "sha256": observed.hexdigest(),
        "publisher_md5_verified": row["publisher_md5"] is not None,
    }
    with receipt.open("x") as out:
        json.dump(path_result, out, sort_keys=True)
    partial.rename(path)
    return path_result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--stage", choices=("plan", "fetch"), required=True)
    for name in ("lock", "evidence"):
        parser.add_argument(f"--{name}", type=Path, required=True)
    parser.add_argument("--output", type=Path)
    parser.add_argument("--authorized-count", type=int)
    parser.add_argument("--authorized-bytes", type=int)
    args = parser.parse_args()
    os.umask(0o077)
    entries = pinned_plan(args.lock, args.evidence)
    total = sum(row["bytes"] for row in entries)
    if args.stage == "plan":
        print(
            json.dumps(
                {
                    "stage": "offline_plan",
                    "count": len(entries),
                    "bytes": total,
                    "network_reads": 0,
                }
            )
        )
        return 0
    require(
        args.output is not None
        and args.authorized_count == len(entries)
        and args.authorized_bytes == total,
        "Exact authorized scope required",
    )
    info = args.output.lstat()
    require(
        stat.S_ISDIR(info.st_mode)
        and info.st_uid == os.getuid()
        and stat.S_IMODE(info.st_mode) == 0o700,
        "Expected owner-private mode-0700 destination",
    )
    opener = urllib.request.build_opener(NoRedirect())
    results = []
    for row in entries:
        try:
            results.append(fetch_one(opener, row, args.output))
        except (OSError, ValueError) as error:
            if isinstance(error, urllib.error.HTTPError):
                error.close()
            print(
                json.dumps(
                    {
                        "status": "stopped",
                        "alias": row["basename"],
                        "completed": len(results),
                        "error_type": type(error).__name__,
                        "http_status": getattr(error, "code", None),
                    }
                )
            )
            return 1
    packet = {
        "experiment": "E336",
        "lock_sha256": LOCK_SHA,
        "scope_bytes": total,
        "files": results,
    }
    path = args.output / "sidecar-receipt.json"
    if path.exists() or path.is_symlink():
        private_file(path)
        require(
            json.loads(path.read_bytes()) == packet, "Existing final receipt differs"
        )
    else:
        with path.open("x") as stream:
            json.dump(packet, stream, sort_keys=True, indent=2)
            stream.write("\n")
    print(
        json.dumps(
            {
                "status": "verified",
                "files": len(results),
                "total_bytes": total,
                "publisher_md5_matches": sum(
                    row["publisher_md5_verified"] for row in results
                ),
            }
        )
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
