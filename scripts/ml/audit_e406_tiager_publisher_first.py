"""Verify the first TIAger H5 from its separately reviewed public file link."""

import argparse
import hashlib
import http.client
import os
from datetime import UTC, datetime, timedelta
from pathlib import Path
from urllib.parse import urlsplit

import numpy as np

from scripts.ml import audit_e400_tiager_cpu_preflight as e400
from scripts.ml import audit_e403_tiager_first_weight as e403
from scripts.ml.audit_e341_lyon_m2_native_structure import (
    hash_file,
    read,
    require,
    write,
)


LOCK_SHA = "363ae8c9707c029250a9b72ec07ee55ac8b8e5ca1031ebe25e9f67aa341e5fab"
ROOT = Path("outputs/mask-error-driven-loop-20261205")


def source_gate(args, lock):
    require(
        hash_file(Path(e403.__file__)) == lock["e403_helper_worker_sha256"]
        and hash_file(Path(e400.__file__)) == lock["e400_topology_worker_sha256"],
        "Original transport or topology helpers changed",
    )
    earlier = read(
        ROOT / "e403-tiager-first-weight.json",
        lock["preserved_e403_terminal_receipt_sha256"],
    )
    head = read(
        ROOT / "e405-tiager-publisher-head.json", lock["e405_exact_head_receipt_sha256"]
    )
    e400_result = read(
        ROOT / "e400-tiager-cpu-preflight.json", lock["e400_exact_result_sha256"]
    )
    e400_lock = read(
        ROOT / "e400-tiager-cpu-preflight-lock.json", lock["e400_lock_sha256"]
    )
    metadata = read(args.record_json, lock["official_zenodo_metadata_sha256"])
    source, transport = lock["source"], lock["transport"]
    endpoint = urlsplit(source["url"])
    prior = head["head_probe"]
    headers = prior["selected_headers"]
    published = e400_lock["segmentation_members_in_author_order"][0]
    (member,) = [row for row in metadata["files"] if row["key"] == source["name"]]
    sent = datetime.fromisoformat(transport["head_observed_utc"])
    earliest = datetime.fromisoformat(transport["earliest_request_utc"])
    require(
        head["e403_terminal_receipt_sha256"]
        == lock["preserved_e403_terminal_receipt_sha256"]
        and earlier["source"]
        == published
        == e400_result["segmentation_files_metadata_only"][0]
        and earlier["response"]["http_status"] == 403
        and earlier["accepted_verified_body_bytes"]
        == e400_result["official_checkpoint_bytes_read"]
        == 0
        and head["publisher_record_ui_metadata"]["record_and_files_labeled_public"]
        and head["publisher_record_ui_metadata"]["listed_file"] == source["name"]
        and head["publisher_record_ui_metadata"]["listed_md5"] == source["md5"]
        and head["observed_utc"] == transport["head_observed_utc"]
        and prior["url"] == source["url"]
        and prior["method"] == "HEAD"
        and prior["requests"] == transport["max_requests"] == 1
        and prior["status"] == transport["exact_required_http_status"] == 200
        and prior["response_body_bytes_received"] == 0
        and prior["redirects_followed"] == 0
        and not prior["credentials_supplied"]
        and headers["Content-Length"] == str(source["bytes"])
        and headers["Content-Type"] in transport["accepted_media_types"]
        and headers["Content-Disposition"] == f"attachment; filename={source['name']}"
        and headers["Retry-After"] == str(transport["head_retry_after_seconds"])
        and earliest == sent + timedelta(seconds=int(headers["Retry-After"]))
        and (endpoint.scheme, endpoint.netloc) == ("https", "zenodo.org")
        and endpoint.path == f"/records/8113085/files/{source['name']}"
        and endpoint.query == "download=1"
        and not endpoint.fragment
        and metadata["id"] == 8113085
        and member["links"]["self"] == published["url"]
        and member["checksum"] == f"md5:{source['md5']}"
        and member["size"] == source["bytes"] == transport["body_cap_bytes"],
        "The verified public link, frozen file identity or timing does not match the scope",
    )
    return e400_lock, endpoint, earliest


def accepted_headers(response, source, transport):
    metadata, base_pass = e403.header_receipt(response, source, transport)
    dispositions = response.headers.get_all("Content-Disposition", [])
    attachment = response.headers.get_content_disposition()
    filename = response.headers.get_filename()
    ranged = response.getheader("Content-Range") is not None
    metadata |= {
        "content_disposition": attachment,
        "attachment_filename": filename,
        "content_range_header_present": ranged,
    }
    return metadata, (
        base_pass
        and len(dispositions) == 1
        and attachment == "attachment"
        and filename == source["name"]
        and not ranged
    )


def acquire(args, lock, endpoint, earliest):
    e403.private_staging(args.raw)
    now = datetime.now(UTC)
    require(
        now >= earliest, "The publisher's observed Retry-After window has not elapsed"
    )
    source, transport = lock["source"], lock["transport"]
    target = args.raw / source["name"]
    partial = args.raw / f".{source['name']}.partial"
    conn = http.client.HTTPSConnection(endpoint.netloc, timeout=60)
    md5 = hashlib.md5(usedforsecurity=False)
    sha256 = hashlib.sha256()
    observed, n_read = None, 0
    receipt = {
        "experiment": "E406",
        "lock_sha256": LOCK_SHA,
        "source": source,
        "attempt_utc": now.strftime("%Y-%m-%dT%H:%M:%SZ"),
        "exact_request_attempts": 1,
        "body_cap_bytes": transport["body_cap_bytes"],
    }
    try:
        conn.request(
            "GET",
            f"{endpoint.path}?{endpoint.query}",
            headers={
                "Accept-Encoding": "identity",
                "Accept": "application/octet-stream",
            },
        )
        with conn.getresponse() as response:
            observed, allowed = accepted_headers(response, source, transport)
            require(allowed, "Response headers refused before reading any weight body")
            with partial.open("xb") as stream:
                while n_read < source["bytes"]:
                    n = min(transport["read_buffer_bytes"], source["bytes"] - n_read)
                    chunk = response.read(n)
                    require(0 < len(chunk) <= n, "Truncated or oversized weight body")
                    n_read += len(chunk)
                    stream.write(chunk)
                    md5.update(chunk)
                    sha256.update(chunk)
            require(
                n_read == partial.stat().st_size == source["bytes"]
                and md5.hexdigest() == source["md5"],
                "Full weight bytes or official MD5 did not verify",
            )
        os.link(partial, target)
    except (OSError, ValueError, http.client.HTTPException) as error:
        if isinstance(error, http.client.IncompleteRead):
            n_read += len(error.partial)
        return receipt | {
            "status": "abstained_after_single_exact_transfer_attempt",
            "response": observed,
            "bytes_received_before_stop": n_read,
            "accepted_verified_body_bytes": 0,
            "literal_error": f"{type(error).__name__}: {error}",
        }
    finally:
        conn.close()
        partial.unlink(missing_ok=True)
    return receipt | {
        "status": "verified_exact_first_checkpoint",
        "response": observed,
        "accepted_verified_body_bytes": n_read,
        "md5": md5.hexdigest(),
        "sha256": sha256.hexdigest(),
        "published_checkpoint_mode": oct(target.stat().st_mode & 0o777),
    }


def learned_probe(args, lock, e400_lock):
    receipt = read(args.transport, args.transport_sha256)
    source = lock["source"]
    path = args.raw / source["name"]
    require(
        receipt["lock_sha256"] == LOCK_SHA
        and receipt["status"] == "verified_exact_first_checkpoint"
        and receipt["source"] == source
        and receipt["accepted_verified_body_bytes"]
        == path.stat().st_size
        == source["bytes"]
        and receipt["md5"] == source["md5"]
        and not path.stat().st_mode & 0o077
        and hash_file(path) == receipt["sha256"],
        "The exact verified local publisher checkpoint is required",
    )
    e400.verify_inputs(args, e400_lock)
    layout = e400.h5_summary(path)
    require(
        layout.get("serialized_semantic_out_activation", "softmax") == "softmax",
        "Serialized segmentation activation disagrees with author constructor",
    )
    tf, model = e400.cpu_graph(args.source)
    ready = e400.author_normalization(tf, e400.synthetic_rgb())[None, ...]
    small = ready[:, 224:288, 224:288]
    initial = e403.tensor_digests(model.weights)
    initial_probabilities = model(small, training=False).numpy()
    model.load_weights(path)
    learned = e403.tensor_digests(model.weights)
    full = model.predict_on_batch(ready.astype(np.float64))
    e400.verify_output(full)
    first = model(small, training=False).numpy()
    changed = sum(a != b for a, b in zip(initial, learned, strict=True))
    require(
        changed > 0 and not np.array_equal(initial_probabilities, first),
        "Checkpoint did not change parameters and synthetic predictions",
    )
    final = model.layers[-1]
    stem = tf.keras.Model(inputs=model.inputs, outputs=final.input)
    features = stem(small, training=False).numpy().astype(np.float64)
    kernel, bias = final.get_weights()
    logits = features @ kernel[0, 0].astype(np.float64) + bias
    expected = np.exp(logits - logits.max(axis=-1, keepdims=True))
    expected /= expected.sum(axis=-1, keepdims=True)
    max_error = float(np.max(np.abs(expected - first)))
    require(max_error <= 2e-6, "Independent last-layer softmax evaluation differs")
    center = full[(0, *e400.CENTER, slice(1, 3))]
    return {
        "experiment": "E406",
        "lock_sha256": LOCK_SHA,
        "checkpoint_sha256": receipt["sha256"],
        "h5_layout": layout,
        "changed_parameter_tensors": changed,
        "architecture_parameter_tensors": len(learned),
        "loaded_ordered_parameter_digest": hashlib.sha256(
            "".join(learned).encode()
        ).hexdigest(),
        "full_512_softmax_sha256": hashlib.sha256(
            full.astype("<f4", copy=False).tobytes()
        ).hexdigest(),
        "central_tumor_stroma_softmax_sha256": hashlib.sha256(
            center.astype("<f4", copy=False).tobytes()
        ).hexdigest(),
        "input": "synthetic RGB only",
        "full_512_softmax_shape": list(full.shape),
        "central_tumor_stroma_shape": list(center.shape),
        "maximum_independent_softmax_error": max_error,
    }


def main():
    os.umask(0o077)
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("stage", choices=("verify", "acquire", "learned"))
    for name in ("lock", "record-json", "raw", "output"):
        parser.add_argument(f"--{name}", type=Path, required=True)
    for name in ("source", "transport"):
        parser.add_argument(f"--{name}", type=Path)
    parser.add_argument("--transport-sha256")
    args = parser.parse_args()
    require(
        not args.output.exists() and not args.output.is_symlink(),
        "Use a fresh terminal output",
    )
    lock = read(args.lock, LOCK_SHA)
    e400_lock, endpoint, earliest = source_gate(args, lock)
    if args.stage == "verify":
        e403.private_staging(args.raw)
        result = {
            "experiment": "E406",
            "lock_sha256": LOCK_SHA,
            "status": "offline_source_and_private_stage_verified",
            "source": lock["source"],
            "official_checkpoint_bytes_read": 0,
            "publisher_retry_after_elapsed": datetime.now(UTC) >= earliest,
        }
    elif args.stage == "acquire":
        result = acquire(args, lock, endpoint, earliest)
    else:
        require(
            args.source is not None
            and args.transport is not None
            and args.transport_sha256 is not None,
            "The local learned pass needs pinned source and exact transfer receipt",
        )
        result = learned_probe(args, lock, e400_lock)
    write(args.output, result)


if __name__ == "__main__":
    main()
