"""Read only calibration JSON bodies and image headers for the seven E422 fields."""

import argparse
from concurrent.futures import ThreadPoolExecutor
from contextlib import closing
from email.message import Message
from http.client import HTTPSConnection
import json
import math
from pathlib import Path
import subprocess
from urllib.parse import parse_qs, urlencode, urlsplit

from audit_e422_tilseg_nucls import METADATA_CAP, require, sha, write


PLAN_SHA = "fc7bdbb14dd4228c5d055d405d56a39b0231e2409a6eaf76f1b8b4c0d57789ec"
DSA_HOST = "demo.kitware.com"
DRIVE_HOST = "drive.google.com"
STORAGE_HOST = "drive.usercontent.google.com"


def request(method, url, *, calibration=False):
    parts = urlsplit(url)
    require(
        parts.scheme == "https"
        and parts.netloc in {DSA_HOST, DRIVE_HOST, STORAGE_HOST}
        and not parts.fragment,
        "Unexpected HTTPS source",
    )
    require(
        method == "HEAD"
        or (method == "GET" and calibration and parts.netloc == DSA_HOST
            and parts.path.endswith("/tiles") and not parts.query),
        "Only exact slide-calibration JSON may have a response body",
    )
    if parts.netloc == DSA_HOST:
        return dsa_request(method, url)
    target = parts.path + ("?" + parts.query if parts.query else "")
    with closing(HTTPSConnection(parts.netloc, timeout=16)) as conn:
        conn.request(method, target, headers={"Accept-Encoding": "identity"})
        response = conn.getresponse()
        headers = {key.lower(): value for key, value in response.getheaders()}
        return response.status, headers, b""


def dsa_request(method, url):
    """Use the same curl transport previously verified for public BCSS metadata."""
    method_args = (
        ["--head", "--dump-header", "-", "--output", "/dev/null"]
        if method == "HEAD" else ["--max-filesize", str(METADATA_CAP)]
    )
    result = subprocess.run(
        [
            "curl", "--silent", "--show-error", "--fail", "--max-time", "22",
            "--proto", "=https",
            "--suppress-connect-headers", "--header", "Accept-Encoding: identity",
            *method_args, "--write-out", "\n%{http_code}\n%{content_type}", url,
        ],
        capture_output=True, check=False,
    )
    require(result.returncode == 0, f"DSA {method} failed: {result.stderr.decode().strip()}")
    body, status, content_type = result.stdout.rsplit(b"\n", 2)
    if method == "HEAD":
        headers = {}
        for line in body.decode("latin-1").splitlines():
            if ":" in line:
                field, value = line.split(":", 1)
                headers[field.lower()] = value.strip()
        return int(status), headers, b""
    require(
        int(status) == 200 and content_type.startswith(b"application/json") and 0 < len(body) < METADATA_CAP,
        f"DSA calibration JSON is unavailable or reached byte ceiling, HTTP {int(status)}",
    )
    return int(status), {}, body


def content_length(headers):
    value = headers.get("content-length", "")
    return int(value) if value.isascii() and value.isdecimal() else None


def mime(headers):
    return headers.get("content-type", "").split(";", 1)[0].strip().lower()


def attachment(headers):
    msg = Message()
    msg["Content-Disposition"] = headers.get("content-disposition", "")
    return msg.get_filename()


def calibration(field):
    _, _, body = request("GET", field["dsa_tiles_metadata"], calibration=True)
    meta = json.loads(body)
    pitch = [float(meta[key]) * 1000 for key in ("mm_x", "mm_y")]
    size = [int(meta[key]) for key in ("sizeX", "sizeY")]
    require(all(math.isfinite(x) and 0.24 <= x <= 0.265 for x in pitch),
            "Source pitch outside the predeclared native-scale envelope")
    prior = field["e140_pitch_um"]
    require(prior is None or abs(prior - pitch[0]) <= 0.00005, "Mismatch to E140 calibration")
    require(abs(pitch[0] - pitch[1]) <= 0.0001, "Source calibration anisotropy exceeds tolerance")
    return {"body_bytes": len(body), "pitch_xy_um": pitch, "native_wh": size,
            "metadata_reported_magnification": meta.get("magnification"), "metadata": meta}


def publisher_header(field):
    object_id = field["rgb_object"]
    params = {"id": object_id, "export": "download"}
    status, headers, _ = request("HEAD", f"https://{DRIVE_HOST}/uc?{urlencode(params)}")
    require(status == 303, f"Publisher attachment HEAD returned HTTP {status}")
    parts = urlsplit(headers.get("location", ""))
    allowed = {key: [value] for key, value in params.items()}
    require(
        parts.scheme == "https" and parts.netloc == STORAGE_HOST and parts.path == "/download"
        and not parts.fragment
        and parse_qs(parts.query, strict_parsing=True, keep_blank_values=True)
        in (allowed, {**allowed, "authuser": ["0"]}),
        "Publisher changed the exact anonymous same-object download location",
    )
    url = parts.geturl()
    status, headers, _ = request("HEAD", url)
    name = field["stem"] + ".png"
    length = content_length(headers)
    require(
        status == 200 and attachment(headers) == name and length is not None
        and 0 < length <= field["publisher_rgb_cap"]
        and mime(headers) in {"image/png", "application/octet-stream"}
        and headers.get("content-encoding", "identity") == "identity",
        f"Publisher PNG header did not confirm exact named attachment and bounded size, HTTP {status}",
    )
    return {"size_bytes": length, "mime": mime(headers), "url": url, "filename": name}


def native_header(field):
    status, headers, _ = request("HEAD", field["native_region_url"])
    size = content_length(headers)
    require(
        status == 200 and mime(headers) == "image/png"
        and headers.get("content-encoding", "identity") == "identity"
        and (size is None or 0 < size <= field["native_region_cap"]),
        f"Exact DSA native PNG header unavailable or exceeds byte cap, HTTP {status}",
    )
    return {"size_bytes": size, "mime": mime(headers), "etag": headers.get("etag")}


def attempt(fn, field):
    try:
        return {"ok": True, **fn(field)}
    except Exception as err:
        return {"ok": False, "error": str(err)}


def collect(fields, prior=None):
    samples = {field["dsa_item"]: field for field in fields}
    with ThreadPoolExecutor(max_workers=4) as executor:
        calibrations = {
            item: executor.submit(attempt, calibration, field) for item, field in samples.items()
        }
        publishers = {} if prior else {
            field["anchor"]: executor.submit(attempt, publisher_header, field) for field in fields
        }
        natives = {
            field["anchor"]: executor.submit(attempt, native_header, field) for field in fields
        }
        return {
            "plan_sha256": PLAN_SHA,
            "calibrations": {item: future.result() for item, future in calibrations.items()},
            "publisher_headers": (
                {int(anchor): data for anchor, data in prior["publisher_headers"].items()}
                if prior else {anchor: future.result() for anchor, future in publishers.items()}
            ),
            "native_headers": {anchor: future.result() for anchor, future in natives.items()},
            "image_response_body_bytes": 0,
        }


def summary(receipt, fields):
    rows = []
    for field in fields:
        anchor = field["anchor"]
        calibration_data = receipt["calibrations"][field["dsa_item"]]
        native = receipt["native_headers"][anchor]
        publisher = receipt["publisher_headers"][anchor]
        _, _, right, bottom = field["native_region_xyxy"]
        fits = calibration_data["ok"] and all(
            edge <= limit for edge, limit in zip((right, bottom), calibration_data["native_wh"], strict=True)
        )
        rows.append({
            "case": field["case"], "anchor": anchor, "native_region_within_wsi": fits,
            "dsa_calibration": {key: value for key, value in calibration_data.items() if key != "metadata"},
            "publisher": {key: value for key, value in publisher.items() if key not in {"url", "filename"}},
            "native": native,
        })
    ready = all(
        row["native_region_within_wsi"] and row["publisher"]["ok"] and row["native"]["ok"]
        for row in rows
    )
    return {
        "plan_sha256": PLAN_SHA, "fields": rows, "ready_for_bounded_rgb_review": ready,
        "calibration_body_bytes": sum(
            value.get("body_bytes", 0) for value in receipt["calibrations"].values()
        ),
        "image_response_body_bytes": 0,
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--private-plan", type=Path, required=True)
    parser.add_argument("--private-receipt", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--reuse-publisher-headers", type=Path)
    args = parser.parse_args()
    require(
        not args.private_plan.is_symlink() and args.private_plan.stat().st_mode & 0o077 == 0
        and sha(args.private_plan) == PLAN_SHA, "Expected the exact owner-only geometry lock",
    )
    fields = json.loads(args.private_plan.read_text())
    prior = None
    if args.reuse_publisher_headers:
        path = args.reuse_publisher_headers
        require(not path.is_symlink() and path.stat().st_mode & 0o077 == 0, "Owner-only prior receipt required")
        prior = json.loads(path.read_text())
        require(
            prior["plan_sha256"] == PLAN_SHA and prior["image_response_body_bytes"] == 0
            and all(prior["publisher_headers"][str(field["anchor"])]["ok"] for field in fields),
            "Prior receipt lacks matching successful exact publisher headers",
        )
    receipt = collect(fields, prior)
    write(args.private_receipt, receipt, private=True)
    write(args.output, summary(receipt, fields))


if __name__ == "__main__":
    main()
