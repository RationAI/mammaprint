"""Verify exactly one public stroma H5 and inspect only its local metadata."""

import argparse
import hashlib
import http.client
import json
import os
from collections import Counter
from datetime import UTC, datetime, timedelta
from pathlib import Path
from urllib.parse import urlsplit

from scripts.ml import audit_e403_tiager_first_weight as e403
from scripts.ml import audit_e406_tiager_publisher_first as e406
from scripts.ml.audit_e341_lyon_m2_native_structure import (
    hash_file,
    read,
    require,
    write,
)


LOCK_SHA = "a40a13fbc3a6db7e83558cc84524e83a6a1838877784d591dd54c32686ad70cb"
ROOT = Path("outputs/mask-error-driven-loop-20261205")
FEATURES = ("stack2_block3_deep_3_bn", "stack5_block4_post_2_swish")


def source_gate(args, lock):
    require(
        hash_file(Path(e403.__file__)) == lock["e403_helper_worker_sha256"]
        and hash_file(Path(e406.__file__)) == lock["e406_helper_worker_sha256"],
        "Original exact transfer helpers changed",
    )
    preflight = read(
        ROOT / "e408-abdelazeez-stroma-preflight-lock.json", lock["e408_scope_sha256"]
    )
    head = read(ROOT / "e408-abdelazeez-stroma-head.json", lock["e408_head_sha256"])
    synthetic = read(
        ROOT / "e408-abdelazeez-stroma-preflight.json",
        lock["e408_synthetic_result_sha256"],
    )
    metadata = read(args.record_json, lock["official_zenodo_metadata_sha256"])
    source, transport = lock["source"], lock["transport"]
    endpoint = urlsplit(source["url"])
    prior = head["head_probe"]
    headers = prior["selected_headers"]
    (member,) = [row for row in metadata["files"] if row["key"] == source["name"]]
    sent = datetime.fromisoformat(transport["head_observed_utc"])
    earliest = datetime.fromisoformat(transport["earliest_request_utc"])
    require(
        source == preflight["single_proposed_asset"] == head["asset"]
        and preflight["public_record"]["metadata_sha256"]
        == lock["official_zenodo_metadata_sha256"]
        and head["lock_sha256"] == synthetic["lock_sha256"] == lock["e408_scope_sha256"]
        and synthetic["official_checkpoint_bytes_read"] == 0
        and head["observed_utc"] == transport["head_observed_utc"]
        and head["earliest_new_separately_managed_get_utc"]
        == transport["earliest_request_utc"]
        and prior["url"] == source["url"]
        and prior["method"] == "HEAD"
        and prior["requests"] == transport["max_requests"] == 1
        and prior["status"] == transport["exact_required_http_status"] == 200
        and prior["response_body_bytes_received"] == prior["redirects_followed"] == 0
        and not prior["credentials_supplied"]
        and headers["Content-Length"] == str(source["bytes"])
        and headers["Content-Type"] in transport["accepted_media_types"]
        and headers["Content-Disposition"] == f"attachment; filename={source['name']}"
        and headers["Retry-After"] == str(transport["head_retry_after_seconds"])
        and earliest == sent + timedelta(seconds=int(headers["Retry-After"]))
        and (endpoint.scheme, endpoint.netloc) == ("https", "zenodo.org")
        and endpoint.path == f"/api/records/19027775/files/{source['name']}/content"
        and not endpoint.query
        and not endpoint.fragment
        and metadata["id"] == 19027775
        and metadata["metadata"]["access_right"] == "open"
        and metadata["metadata"]["license"]["id"] == "cc-by-4.0"
        and member["links"]["self"] == source["url"]
        and member["checksum"] == f"md5:{source['md5']}"
        and member["size"] == source["bytes"] == transport["body_cap_bytes"],
        "The verified public stroma file, HEAD or timing does not match the reviewed scope",
    )
    return endpoint, earliest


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
        "experiment": "E413",
        "lock_sha256": LOCK_SHA,
        "source": source,
        "attempt_utc": now.strftime("%Y-%m-%dT%H:%M:%SZ"),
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
            observed, allowed = e406.accepted_headers(response, source, transport)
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
        "status": "verified_exact_stroma_checkpoint",
        "response": observed,
        "accepted_verified_body_bytes": n_read,
        "md5": md5.hexdigest(),
        "sha256": sha256.hexdigest(),
        "published_checkpoint_mode": oct(target.stat().st_mode & 0o777),
    }


def text_scalar(value):
    if isinstance(value, bytes):
        return value.decode("utf-8")
    return value if isinstance(value, str) else None


def static_config(raw):
    if raw is None:
        return None
    encoded = text_scalar(raw)
    require(encoded is not None, "Keras model_config is not a text metadata scalar")
    tree = json.loads(encoded)
    require(isinstance(tree, dict), "Keras model_config is not a JSON object")
    classes, modules, names = Counter(), set(), set()
    queue = [tree]
    while queue:
        item = queue.pop()
        if isinstance(item, dict):
            for key, catalog in (
                ("class_name", classes),
                ("module", modules),
                ("name", names),
            ):
                entry = item.get(key)
                if isinstance(entry, str):
                    if key == "class_name":
                        classes[entry] += 1
                    else:
                        catalog.add(entry)
            queue.extend(item.values())
        elif isinstance(item, list):
            queue.extend(item)
    outer = tree.get("config", {})
    layer_records = outer.get("layers", []) if isinstance(outer, dict) else []
    last_layer = layer_records[-1] if layer_records else {}
    last_config = last_layer.get("config", {})
    return {
        "sha256_of_static_model_config_text": hashlib.sha256(
            encoded.encode()
        ).hexdigest(),
        "top_level_class_name": text_scalar(tree.get("class_name")),
        "config_class_name_counts": dict(sorted(classes.items())),
        "config_modules": sorted(modules),
        "named_author_backbone_features_present": [
            name for name in FEATURES if name in names
        ],
        "last_top_level_layer_class": text_scalar(last_layer.get("class_name")),
        "last_top_level_layer_activation": text_scalar(last_config.get("activation")),
    }


def inventory(path):
    import h5py

    tensors = []
    with h5py.File(path, "r") as handle:
        weight_group = handle.get("model_weights", handle)

        def append_metadata(name, entry):
            if isinstance(entry, h5py.Dataset) and not name.startswith(
                "optimizer_weights/"
            ):
                tensors.append((name, tuple(entry.shape), str(entry.dtype), entry.size))

        weight_group.visititems(append_metadata)
        layers = weight_group.attrs.get("layer_names")
        desc = {
            text_scalar(name.rsplit("/", 1)[0].split("/")[0]) for name, *_ in tensors
        }
        return {
            "group_names_at_root": sorted(handle.keys()),
            "root_attributes": sorted(handle.attrs.keys()),
            "weight_group": weight_group.name,
            "weight_group_keras_version": text_scalar(
                weight_group.attrs.get("keras_version")
            ),
            "root_keras_version": text_scalar(handle.attrs.get("keras_version")),
            "weight_group_backend": text_scalar(weight_group.attrs.get("backend")),
            "legacy_weight_layer_names_declared": None
            if layers is None
            else len(layers),
            "found_author_feature_prefixes_in_weight_paths": [
                feature
                for feature in FEATURES
                if any(feature in row[0] for row in tensors)
            ],
            "weight_dataset_count": len(tensors),
            "tensor_scalars_from_shapes": sum(row[-1] for row in tensors),
            "weight_dtypes": sorted({row[2] for row in tensors}),
            "nested_weight_layer_folder_count": len(desc),
            "weight_shape_metadata_sha256": hashlib.sha256(
                json.dumps(sorted(tensors)).encode()
            ).hexdigest(),
            "training_config_present": "training_config" in handle.attrs,
            "optimizer_group_present": "optimizer_weights" in handle,
            "static_model_config": static_config(handle.attrs.get("model_config")),
        }


def inspect(args, lock):
    receipt = read(args.transport, args.transport_sha256)
    source = lock["source"]
    path = args.raw / source["name"]
    require(
        receipt["lock_sha256"] == LOCK_SHA
        and receipt["status"] == "verified_exact_stroma_checkpoint"
        and receipt["source"] == source
        and receipt["accepted_verified_body_bytes"]
        == path.stat().st_size
        == source["bytes"]
        and receipt["md5"] == source["md5"]
        and not path.stat().st_mode & 0o077
        and hash_file(path) == receipt["sha256"],
        "The exact verified local publisher checkpoint is required",
    )
    return {
        "experiment": "E413",
        "lock_sha256": LOCK_SHA,
        "checkpoint_sha256": receipt["sha256"],
        "checkpoint_size_bytes": source["bytes"],
        "h5": inventory(path),
        "executed_deserialized_code": False,
        "weight_arrays_read_for_model": False,
        "model_inference_performed": False,
        "image_or_label_bytes_read": 0,
    }


def main():
    os.umask(0o077)
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("stage", choices=("verify", "acquire", "inspect"))
    for name in ("lock", "record-json", "raw", "output"):
        parser.add_argument(f"--{name}", type=Path, required=True)
    parser.add_argument("--transport", type=Path)
    parser.add_argument("--transport-sha256")
    args = parser.parse_args()
    require(
        not args.output.exists() and not args.output.is_symlink(),
        "Use a fresh terminal output",
    )
    lock = read(args.lock, LOCK_SHA)
    endpoint, earliest = source_gate(args, lock)
    if args.stage == "verify":
        e403.private_staging(args.raw)
        result = {
            "experiment": "E413",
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
            args.transport is not None and args.transport_sha256 is not None,
            "Static inspection needs its exact transfer receipt",
        )
        result = inspect(args, lock)
    write(args.output, result)


if __name__ == "__main__":
    main()
