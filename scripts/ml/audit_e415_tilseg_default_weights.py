"""Verify the exact public TILseg discovery checkpoint with a staged CPU probe."""

import argparse
import hashlib
import http.client
import importlib.metadata
import json
import os
from datetime import UTC, datetime
from email.message import Message
from io import BytesIO
from pathlib import Path
from types import SimpleNamespace
from urllib.parse import urlsplit

import numpy as np

from scripts.ml import audit_e403_tiager_first_weight as transport_helpers
from scripts.ml import audit_e412_tilseg_3cc_cpu as e412
from scripts.ml.audit_e341_lyon_m2_native_structure import (
    hash_file,
    read,
    require,
    write,
)


LOCK_SHA = "61afeb4e854d7b892bbdc77226f4a18a2b457abffe26e0f976cddf383b1c0014"
ROOT = Path("outputs/mask-error-driven-loop-20261205")


def source_gate(lock):
    require(
        hash_file(Path(transport_helpers.__file__))
        == lock["e403_reusable_transfer_helpers_sha256"]
        and hash_file(Path(e412.__file__)) == lock["e412_cpu_worker_sha256"],
        "Pinned topology or header guard helper changed",
    )
    prior = read(
        ROOT / "e412-tilseg-3cc-cpu-lock.json", lock["e412_cpu_protocol_sha256"]
    )
    result = read(ROOT / "e412-tilseg-3cc-cpu.json", lock["e412_cpu_receipt_sha256"])
    head = read(
        ROOT / "e412-tilseg-3cc-publisher-head.json", lock["e412_head_receipt_sha256"]
    )
    source, transport = lock["source"], lock["transport"]
    endpoint = urlsplit(source["url"])
    expected = prior["default_published_checkpoint"]
    require(
        result["lock_sha256"] == lock["e412_cpu_protocol_sha256"]
        and result["learned_checkpoint_verified"] is False
        and result["official_checkpoint_body_bytes_read"] == 0
        and (endpoint.scheme, endpoint.netloc) == ("https", "raw.githubusercontent.com")
        and endpoint.path
        == f"/Shachi-Mittal-Lab/TILseg/{source['author_commit']}/models/{source['name']}"
        and not endpoint.query
        and not endpoint.fragment
        and head["url"] == source["url"] == expected["commit_pinned_raw"]
        and head["author_commit"] == source["author_commit"] == prior["author_commit"]
        and head["git_blob_sha1"]
        == source["git_blob_sha1"]
        == expected["git_blob_sha1"]
        and head["returned_content_length"] == source["bytes"] == expected["bytes"]
        and transport["body_cap_bytes"] == source["bytes"]
        and head["request_method"] == "HEAD"
        and head["request_count"] == 1
        and head["body_bytes"] == 0
        and head["redirects_followed"] == 0
        and head["http_status"] == 200
        and head["content_type"] == "application/octet-stream"
        and head["etag"] == source["head_etag"]
        and transport["max_requests"] == 1
        and transport["retries"] == transport["redirects"] == 0
        and transport["credentials"] is False,
        "Original model identity or one-request transport scope changed",
    )
    return endpoint, prior, result


def header_receipt(response, source, transport):
    record, allowed = transport_helpers.header_receipt(response, source, transport)
    record["content_range_header_present"] = (
        response.getheader("Content-Range") is not None
    )
    tag = response.headers.get_all("ETag", [])
    return record, (
        allowed
        and not record["content_range_header_present"]
        and tag == [source["head_etag"]]
    )


def write_exact_body(response, source, buffer_size, output, counter):
    git = hashlib.sha1(f"blob {source['bytes']}\0".encode())
    sha = hashlib.sha256()
    with output.open("xb") as file:
        while counter[0] < source["bytes"]:
            size = min(buffer_size, source["bytes"] - counter[0])
            chunk = response.read(size)
            require(0 < len(chunk) <= size, "Truncated or oversized weight body")
            counter[0] += len(chunk)
            git.update(chunk)
            sha.update(chunk)
            file.write(chunk)
    require(
        counter[0] == output.stat().st_size == source["bytes"]
        and git.hexdigest() == source["git_blob_sha1"],
        "Exact bytes or pinned Git blob identity failed",
    )
    return git.hexdigest(), sha.hexdigest()


def acquire(args, lock, endpoint):
    transport_helpers.private_staging(args.raw)
    source, transport = lock["source"], lock["transport"]
    target = args.raw / source["name"]
    partial = args.raw / f".{source['name']}.partial"
    conn = http.client.HTTPSConnection(endpoint.netloc, timeout=60)
    observed, read_count = None, [0]
    base = {
        "experiment": "E415",
        "lock_sha256": LOCK_SHA,
        "source": source,
        "attempt_utc": datetime.now(UTC).strftime("%Y-%m-%dT%H:%M:%SZ"),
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
            observed, allowed = header_receipt(response, source, transport)
            require(allowed, "Response headers refused before reading any weight body")
            git, sha = write_exact_body(
                response, source, transport["read_buffer_bytes"], partial, read_count
            )
        os.link(partial, target)
    except (OSError, ValueError, http.client.HTTPException) as error:
        if isinstance(error, http.client.IncompleteRead):
            read_count[0] += len(error.partial)
        return base | {
            "status": "abstained_after_single_exact_transfer_attempt",
            "response": observed,
            "bytes_received_before_stop": read_count[0],
            "accepted_verified_body_bytes": 0,
            "literal_error": f"{type(error).__name__}: {error}",
        }
    finally:
        conn.close()
        partial.unlink(missing_ok=True)
    return base | {
        "status": "verified_exact_default_checkpoint",
        "response": observed,
        "accepted_verified_body_bytes": read_count[0],
        "git_blob_sha1": git,
        "sha256": sha,
        "published_checkpoint_mode": oct(target.stat().st_mode & 0o777),
    }


def synthetic_header_and_body_guard(args, lock):
    source, transport = lock["source"], lock["transport"]
    headers = {
        "Content-Length": str(source["bytes"]),
        "Content-Type": "application/octet-stream",
        "ETag": source["head_etag"],
    }

    def check(status, values):
        message = Message()
        for key, value in values.items():
            message[key] = value
        return header_receipt(
            SimpleNamespace(status=status, headers=message, getheader=message.get),
            source,
            transport,
        )[1]

    require(check(200, headers), "Exact source header smoke failed")
    for status, invalid in (
        (403, headers),
        (200, headers | {"Content-Length": "1"}),
        (200, headers | {"Content-Type": "text/html"}),
        (200, headers | {"ETag": "changed"}),
        (200, headers | {"Transfer-Encoding": "chunked"}),
        (200, headers | {"Content-Encoding": "gzip"}),
        (200, headers | {"Content-Range": "bytes 0-5/6"}),
        (200, headers | {"Location": "https://example.invalid/"}),
    ):
        require(not check(status, invalid), "Synthetic invalid headers were accepted")
    payload = b"synthetic HDF"
    size = len(payload)
    expected = hashlib.sha1(f"blob {size}\0".encode() + payload).hexdigest()
    fixture_source = {"bytes": size, "git_blob_sha1": expected}
    for name in ("valid", "truncated", "wrong_hash"):
        data = {"valid": payload, "truncated": payload[:1], "wrong_hash": b"A" * size}[
            name
        ]
        path = args.raw / f"synthetic-{name}"
        try:
            git, sha = write_exact_body(BytesIO(data), fixture_source, 3, path, [0])
        except ValueError:
            require(name != "valid", "Exact synthetic Git blob refused")
        else:
            require(
                name == "valid"
                and git == expected
                and sha == hashlib.sha256(payload).hexdigest(),
                "Synthetic faulty Git body was accepted",
            )
        finally:
            path.unlink(missing_ok=True)
    return {"experiment": "E415", "lock_sha256": LOCK_SHA, "offline_guards_passed": 12}


def attribute_names(group, key):
    def strings(values):
        return [v.decode() if isinstance(v, bytes) else str(v) for v in values]

    if key in group.attrs:
        return strings(group.attrs[key])
    combined, index = [], 0
    while f"{key}{index}" in group.attrs:
        combined.extend(strings(group.attrs[f"{key}{index}"]))
        index += 1
    return combined


def hard_linked(container, relative):
    import h5py

    for item in relative.split("/"):
        require(item not in ("", ".", ".."), "Unexpected relative HDF5 link name")
        require(
            isinstance(container.get(item, getlink=True), h5py.HardLink),
            "Indirect HDF5 weight link refused",
        )
        container = container[item]
    return container


def hdf5_tensor_receipt(path):
    import h5py

    hashes, shapes = [], []
    with h5py.File(path, "r") as file:
        group = hard_linked(file, "model_weights") if "model_weights" in file else file
        layers = attribute_names(group, "layer_names")
        require(
            layers and len(layers) == len(set(layers)),
            "Missing or duplicate HDF5 layers",
        )
        activation = None
        if "model_config" in file.attrs:
            cfg = file.attrs["model_config"]
            require(len(cfg) < 1_000_000, "Unexpected serialized model-config size")
            info = json.loads(cfg)
            final = info["config"]["layers"][-1]
            config = final["config"]
            activation = config.get("activation")
            require(
                final["class_name"] == "Dense"
                and config["units"] == 3
                and activation == "softmax",
                "Static serialized output disagrees with the audited graph",
            )
        for layer in layers:
            block = hard_linked(group, layer)
            names = attribute_names(block, "weight_names")
            require(len(names) == len(set(names)), "Duplicate weight names in layout")
            for name in names:
                weights = hard_linked(block, name)
                require(
                    isinstance(weights, h5py.Dataset)
                    and not weights.is_virtual
                    and not weights.external
                    and weights.dtype == np.dtype("float32")
                    and weights.size <= 2_500_000,
                    "Unverified or externally backed weight tensor",
                )
                hashes.extend(transport_helpers.tensor_digests([weights[()]]))
                shapes.append(list(weights.shape))
        metadata = {
            "weights_group": group.name,
            "serialized_model_config_present": "model_config" in file.attrs,
            "serialized_final_activation": activation,
            "optimizer_group_present": "optimizer_weights" in file,
            "legacy_topology_layer_count": len(layers),
            "stored_weight_tensor_count": len(shapes),
        }
    return metadata, shapes, hashes


def learned_probe(args, lock, baseline):
    transport = read(args.transport, args.transport_sha256)
    source = lock["source"]
    path = args.raw / source["name"]
    require(
        transport["status"] == "verified_exact_default_checkpoint"
        and transport["lock_sha256"] == LOCK_SHA
        and transport["source"] == source
        and path.is_file()
        and not path.is_symlink()
        and not path.stat().st_mode & 0o077
        and path.stat().st_size
        == transport["accepted_verified_body_bytes"]
        == source["bytes"]
        and transport["git_blob_sha1"] == source["git_blob_sha1"],
        "Verified exact owner-only checkpoint receipt required",
    )
    with path.open("rb") as stream:
        git = hashlib.file_digest(
            stream, lambda: hashlib.sha1(f"blob {source['bytes']}\0".encode())
        )
        stream.seek(0)
        sha = hashlib.file_digest(stream, "sha256")
    require(
        git.hexdigest() == source["git_blob_sha1"]
        and sha.hexdigest() == transport["sha256"],
        "Staged checkpoint bytes differ from the verified release",
    )
    metadata, shapes, stored = hdf5_tensor_receipt(path)
    os.environ["CUDA_VISIBLE_DEVICES"] = "-1"
    os.environ["TF_CPP_MIN_LOG_LEVEL"] = "2"
    import tensorflow as tf

    tf.config.set_visible_devices([], "GPU")
    tf.config.threading.set_intra_op_parallelism_threads(4)
    tf.config.threading.set_inter_op_parallelism_threads(1)
    tf.keras.utils.set_random_seed(4122026)
    runtime = {
        name: importlib.metadata.version(name)
        for name in ("tensorflow", "keras", "h5py", "pillow")
    }
    require(
        runtime == baseline["runtime_check"]["runtime"], "Existing CPU runtime changed"
    )
    cnn = tf.keras.applications.VGG19(
        include_top=False, weights=None, input_shape=e412.MODEL_SHAPE
    )
    model = tf.keras.Sequential(
        [
            cnn,
            tf.keras.layers.Flatten(),
            tf.keras.layers.Dense(1024, activation="relu"),
            tf.keras.layers.Dropout(0.2),
            tf.keras.layers.Dense(3, activation="softmax"),
        ]
    )
    yy, xx = np.indices(e412.MODEL_SHAPE[:2], dtype=np.uint16)
    rgb = np.stack(((7 * xx) % 256, (11 * yy) % 256, (3 * xx + 5 * yy) % 256), axis=-1)
    x = np.stack((rgb, rgb[::-1, ::-1])).astype(np.float32) / np.float32(255)
    initial = model(x, training=False).numpy()
    contract = lock["cpu_check"]
    require(
        model.count_params() == contract["model_parameters"]
        and len(model.weights) == len(stored) == contract["model_tensors"]
        and [list(w.shape) for w in model.weights] == shapes
        and hashlib.sha256(initial.tobytes()).hexdigest()
        == baseline["runtime_check"]["synthetic_output_sha256"],
        "HDF5 tensor topology or baseline synthetic graph differs",
    )
    uninitialized = transport_helpers.tensor_digests(model.weights)
    model.load_weights(path)
    assigned = transport_helpers.tensor_digests(model.weights)
    result = model(x, training=False).numpy()
    require(
        assigned == stored
        and assigned != uninitialized
        and not np.array_equal(result, initial)
        and result.shape == initial.shape
        and np.all(np.isfinite(result) & (result >= 0) & (result <= 1))
        and np.max(np.abs(result.sum(axis=1) - 1)) <= 2e-6,
        "Topology-only restore did not assign every stored tensor or return finite learned probabilities",
    )
    head = model.layers[-1]
    feature_model = tf.keras.Model(inputs=model.inputs, outputs=head.input)
    features = feature_model(x, training=False).numpy().astype(np.float64)
    weights, bias = head.get_weights()
    logits = features @ weights.astype(np.float64) + bias
    expected = np.exp(logits - logits.max(axis=1, keepdims=True))
    expected /= expected.sum(axis=1, keepdims=True)
    error = float(np.max(np.abs(expected - result)))
    require(error <= 2e-6, "Independent last-layer softmax differs")
    return {
        "experiment": "E415",
        "lock_sha256": LOCK_SHA,
        "worker_sha256": hash_file(Path(__file__)),
        "weight_sha256": sha.hexdigest(),
        "git_blob_sha1": git.hexdigest(),
        "HDF5_static_metadata": metadata,
        "topology_only_complete_tensor_parity": True,
        "learned_weight_tensors_changed": sum(
            a != b for a, b in zip(assigned, uninitialized, strict=True)
        ),
        "learned_tensor_digest_sha256": hashlib.sha256(
            "".join(assigned).encode()
        ).hexdigest(),
        "learned_synthetic_probabilities": result.tolist(),
        "learned_synthetic_output_sha256": hashlib.sha256(result.tobytes()).hexdigest(),
        "independent_last_layer_softmax_max_error": error,
        "case_pixels_or_labels_opened": False,
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("stage", choices=("acquire", "offline-fixture", "probe"))
    for name in ("lock", "raw", "output", "transport"):
        parser.add_argument(f"--{name}", type=Path, required=name != "transport")
    parser.add_argument("--transport-sha256")
    args = parser.parse_args()
    os.umask(0o077)
    require(not args.output.exists(), "Use a fresh private output receipt")
    lock = read(args.lock, LOCK_SHA)
    endpoint, _, baseline = source_gate(lock)
    if args.stage == "acquire":
        result = acquire(args, lock, endpoint)
    elif args.stage == "offline-fixture":
        transport_helpers.private_staging(args.raw)
        result = synthetic_header_and_body_guard(args, lock)
    else:
        require(
            args.transport and args.transport_sha256,
            "The sealed transport receipt is required",
        )
        result = learned_probe(args, lock, baseline)
    write(args.output, result)


if __name__ == "__main__":
    main()
