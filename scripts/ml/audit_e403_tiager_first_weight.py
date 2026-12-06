"""Verify exactly the first TIAger H5 member and its learned CPU topology."""

import argparse
import hashlib
import http.client
import os
from pathlib import Path
from urllib.parse import urlsplit

import numpy as np

from scripts.ml import audit_e400_tiager_cpu_preflight as e400
from scripts.ml.audit_e341_lyon_m2_native_structure import (
    hash_file,
    read,
    require,
    write,
)


LOCK_SHA = "ca197607d650285fa94469757064bff140874a05d68aebbdcaae9af2595fec0c"
ROOT = Path("outputs/mask-error-driven-loop-20261205")


def source_gate(args, lock):
    require(
        hash_file(Path(e400.__file__)) == lock["e400_topology_worker_sha256"],
        "E400 topology worker changed",
    )
    e400_result = read(
        ROOT / "e400-tiager-cpu-preflight.json", lock["e400_exact_result_sha256"]
    )
    e400_lock = read(
        ROOT / "e400-tiager-cpu-preflight-lock.json", lock["e400_lock_sha256"]
    )
    metadata = read(args.record_json, lock["official_zenodo_metadata_sha256"])
    source = lock["source"]
    (member,) = [row for row in metadata["files"] if row["key"] == source["name"]]
    endpoint = urlsplit(source["url"])
    require(
        source
        == e400_lock["segmentation_members_in_author_order"][0]
        == e400_result["segmentation_files_metadata_only"][0]
        and e400_result["official_checkpoint_bytes_read"] == 0
        and lock["transport"]["max_requests"] == 1
        and metadata["id"] == 8113085
        and e400_lock["zenodo_record_sha256"] == lock["official_zenodo_metadata_sha256"]
        and (endpoint.scheme, endpoint.netloc) == ("https", "zenodo.org")
        and not endpoint.query
        and not endpoint.fragment
        and member["links"]["self"] == source["url"]
        and member["checksum"] == f"md5:{source['md5']}"
        and member["size"] == source["bytes"] == lock["transport"]["body_cap_bytes"],
        "Official first release member, lock or byte cap changed",
    )
    return e400_lock, endpoint


def header_receipt(response, source, transport):
    mime = response.getheader("Content-Type", "").split(";", 1)[0].strip().lower()
    size = response.headers.get_all("Content-Length", [])
    encoding = response.headers.get_all("Content-Encoding", [])
    transfer = response.headers.get_all("Transfer-Encoding", [])
    response_metadata = {
        "http_status": response.status,
        "content_type": mime,
        "content_length_headers": size,
        "content_encoding_headers": encoding,
        "transfer_encoding_headers": transfer,
        "etag": response.getheader("ETag"),
        "location_header_present": response.getheader("Location") is not None,
    }
    passes = (
        response.status == transport["exact_required_http_status"]
        and size == [str(source["bytes"])]
        and mime in transport["accepted_media_types"]
        and encoding in ([], ["identity"])
        and not transfer
        and not response_metadata["location_header_present"]
    )
    return response_metadata, passes


def private_staging(raw):
    require(
        raw.is_dir()
        and not raw.is_symlink()
        and not raw.stat().st_mode & 0o077
        and not any(raw.iterdir()),
        "Use an empty owner-only checkpoint stage",
    )


def acquire(args, lock, endpoint):
    private_staging(args.raw)
    source, transport = lock["source"], lock["transport"]
    output = args.raw / source["name"]
    partial = args.raw / f".{source['name']}.partial"
    response_receipt = None
    content_received = 0
    md5 = hashlib.md5(usedforsecurity=False)
    sha256 = hashlib.sha256()
    conn = http.client.HTTPSConnection(endpoint.netloc, timeout=60)
    provenance = {
        "experiment": "E403",
        "lock_sha256": LOCK_SHA,
        "source": source,
        "exact_request_attempts": 1,
        "body_cap_bytes": transport["body_cap_bytes"],
    }
    try:
        conn.request(
            "GET",
            endpoint.path,
            headers={
                "Accept-Encoding": "identity",
                "Accept": "application/octet-stream",
            },
        )
        with conn.getresponse() as response:
            response_receipt, accepted = header_receipt(response, source, transport)
            require(accepted, "Response headers refused before reading any weight body")
            with partial.open("xb") as stream:
                while content_received < source["bytes"]:
                    n = min(
                        transport["read_buffer_bytes"],
                        source["bytes"] - content_received,
                    )
                    chunk = response.read(n)
                    require(0 < len(chunk) <= n, "Truncated or oversized weight body")
                    content_received += len(chunk)
                    stream.write(chunk)
                    md5.update(chunk)
                    sha256.update(chunk)
            require(
                content_received == partial.stat().st_size == source["bytes"]
                and md5.hexdigest() == source["md5"],
                "Full weight bytes or official MD5 did not verify",
            )
        os.link(partial, output)
    except (OSError, ValueError, http.client.HTTPException) as error:
        if isinstance(error, http.client.IncompleteRead):
            content_received += len(error.partial)
        return provenance | {
            "status": "abstained_after_single_exact_transfer_attempt",
            "response": response_receipt,
            "bytes_received_before_stop": content_received,
            "accepted_verified_body_bytes": 0,
            "literal_error": f"{type(error).__name__}: {error}",
        }
    finally:
        conn.close()
        partial.unlink(missing_ok=True)
    return provenance | {
        "status": "verified_exact_first_checkpoint",
        "response": response_receipt,
        "accepted_verified_body_bytes": content_received,
        "md5": md5.hexdigest(),
        "sha256": sha256.hexdigest(),
        "published_checkpoint_mode": oct(output.stat().st_mode & 0o777),
    }


def tensor_digests(tensors):
    values = []
    for tensor in tensors:
        data = np.asarray(tensor)
        require(
            data.dtype == np.float32 and np.isfinite(data).all(),
            "Nonfinite or unexpected CPU weights",
        )
        values.append(
            hashlib.sha256(data.astype("<f4", copy=False).tobytes()).hexdigest()
        )
    return values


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
        "Full exact private checkpoint receipt did not verify",
    )
    e400.verify_inputs(args, e400_lock)
    tf, model = e400.cpu_graph(args.source)
    ready = e400.author_normalization(tf, e400.synthetic_rgb())[None, ...]
    small = ready[:, 224:288, 224:288]
    initial = tensor_digests(model.weights)
    initial_probabilities = model(small, training=False).numpy()
    # Serialize no graph and load no executable model config.
    model.load_weights(path)
    learned = tensor_digests(model.weights)
    full = model.predict_on_batch(ready.astype(np.float64))
    e400.verify_output(full)
    first = model(small, training=False).numpy()
    changed = sum(a != b for a, b in zip(initial, learned, strict=True))
    require(
        changed > 0 and not np.array_equal(initial_probabilities, first),
        "Loaded checkpoint did not change parameters and synthetic predictions",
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
        "experiment": "E403",
        "lock_sha256": LOCK_SHA,
        "checkpoint_sha256": receipt["sha256"],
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
    e400_lock, endpoint = source_gate(args, lock)
    if args.stage == "verify":
        private_staging(args.raw)
        result = {
            "experiment": "E403",
            "lock_sha256": LOCK_SHA,
            "status": "offline_source_and_private_stage_verified",
            "source": lock["source"],
            "official_checkpoint_bytes_read": 0,
        }
    elif args.stage == "acquire":
        result = acquire(args, lock, endpoint)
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
