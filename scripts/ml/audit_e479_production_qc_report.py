#!/usr/bin/env python3
"""Discover the historical QC report without reading any report or images."""

import base64
import http.client
import json
import os
import re
import sys
from urllib.parse import urlencode

import yaml


HOST = "mlflow-s3.rationai.cloud.trusted.e-infra.cz"
API = "/api/2.0/mlflow"
EXPERIMENT_ID = "3"
EXPERIMENT_NAME = "MammaPrint"
RUN_NAME = "Mammaprint QC Masks"
MAX_RUNS = 25
MAX_CONFIG_BYTES = 65_536
METADATA_BYTES = 131_072
PRODUCTION_ROOT = "/mnt/projects/mammaprint/qc_masks"
CONFIG_ARTIFACT = "configs/config-resolved.yaml"
REPORT_ARTIFACT = "report.html"
VARIANTS = {
    "f2ec592c7cd84b8e84703628cafad284": ("_big_diff", "data_mapping_diff_big.csv"),
    "56d475c70de945008382a303048c38f6": ("_big_diff_2", "data_mapping_missing_qc.csv"),
}
YAML_TYPES = {
    "application/octet-stream",
    "application/x-yaml",
    "application/yaml",
    "text/plain",
    "text/x-yaml",
    "text/yaml",
}


class AuditError(Exception):
    """Fixed diagnostic codes keep server responses out of terminal output."""


def authorization():
    token = os.environ.get("MLFLOW_TRACKING_TOKEN")
    username = os.environ.get("MLFLOW_TRACKING_USERNAME")
    password = os.environ.get("MLFLOW_TRACKING_PASSWORD")
    if token:
        return "Bearer " + token
    if username and password:
        secret = base64.b64encode(f"{username}:{password}".encode()).decode("ascii")
        return "Basic " + secret
    if username or password:
        raise AuditError("incomplete_cli_credentials")
    return None


def read_response(method, path, *, limit, content_types, body=None):
    headers = {
        "Accept-Encoding": "identity",
        "Accept": ", ".join(sorted(content_types)),
    }
    if body is not None:
        headers["Content-Type"] = "application/json"
    auth = authorization()
    if auth is not None:
        headers["Authorization"] = auth

    connection = http.client.HTTPSConnection(HOST, timeout=15)
    try:
        connection.request(method, path, body=body, headers=headers)
        with connection.getresponse() as response:
            if response.status in {401, 403} or 300 <= response.status < 400:
                raise AuditError("authentication_or_redirect")
            if response.status != 200:
                raise AuditError(f"http_status_{response.status}")
            content_type = response.headers.get_content_type()
            if content_type not in content_types:
                raise AuditError("unexpected_content_type")
            if response.headers.get("Content-Encoding", "identity") != "identity":
                raise AuditError("unexpected_content_encoding")

            content_length = response.headers.get("Content-Length")
            if content_length is not None:
                if not content_length.isascii() or not content_length.isdecimal():
                    raise AuditError("invalid_content_length")
                if int(content_length) > limit:
                    raise AuditError("advertised_body_exceeds_limit")
            payload = response.read(limit + 1)
            if len(payload) > limit:
                raise AuditError("received_body_exceeds_limit")
            return payload
    finally:
        connection.close()


def json_request(method, path, *, body=None, limit=METADATA_BYTES):
    payload = read_response(
        method,
        path,
        limit=limit,
        content_types={"application/json"},
        body=json.dumps(body).encode() if body is not None else None,
    )
    document = json.loads(payload)
    if not isinstance(document, dict):
        raise AuditError("invalid_json_shape")
    return document


def list_artifacts(run_id, folder):
    parameters = urlencode({"run_id": run_id, "path": folder})
    listing = json_request("GET", f"{API}/artifacts/list?{parameters}")
    if listing.get("next_page_token"):
        raise AuditError("artifact_listing_paginated")
    entries = listing.get("files", [])
    if not isinstance(entries, list) or not all(
        isinstance(item, dict) for item in entries
    ):
        raise AuditError("invalid_artifact_listing")
    return entries


def artifact_size(entries, name):
    matching = [entry for entry in entries if entry.get("path") == name]
    if not matching:
        return None
    if len(matching) != 1 or matching[0].get("is_dir") is not False:
        raise AuditError("ambiguous_artifact_entry")
    size = matching[0].get("file_size")
    if type(size) is not int or size < 1:
        raise AuditError("missing_artifact_size")
    return size


def read_config(run_id):
    expected_size = artifact_size(list_artifacts(run_id, "configs"), CONFIG_ARTIFACT)
    if expected_size is None:
        return None
    if expected_size > MAX_CONFIG_BYTES:
        raise AuditError("config_exceeds_limit")
    url = f"/api/2.0/mlflow-artifacts/artifacts/{EXPERIMENT_ID}/{run_id}/artifacts/{CONFIG_ARTIFACT}"
    payload = read_response("GET", url, limit=expected_size, content_types=YAML_TYPES)
    if len(payload) != expected_size:
        raise AuditError("config_size_mismatch")
    # Resolved config does not need YAML aliases. Avoid alias expansion entirely.
    if any(
        isinstance(token, (yaml.tokens.AliasToken, yaml.tokens.AnchorToken))
        for token in yaml.scan(payload)
    ):
        raise AuditError("config_contains_anchors_or_aliases")
    config = yaml.safe_load(payload)
    if not isinstance(config, dict):
        raise AuditError("invalid_config_shape")
    return config


def run_ids():
    verified = json_request(
        "GET", f"{API}/experiments/get?experiment_id={EXPERIMENT_ID}"
    )
    experiment = verified.get("experiment", {})
    if (
        experiment.get("experiment_id") != EXPERIMENT_ID
        or experiment.get("name") != EXPERIMENT_NAME
    ):
        raise AuditError("experiment_identity_mismatch")

    search = json_request(
        "POST",
        f"{API}/runs/search",
        body={
            "experiment_ids": [EXPERIMENT_ID],
            "run_view_type": "ACTIVE_ONLY",
            "filter": f"tags.mlflow.runName = '{RUN_NAME}'",
            "max_results": MAX_RUNS,
            "order_by": ["attributes.start_time ASC"],
        },
        limit=524_288,
    )
    if search.get("next_page_token"):
        raise AuditError("run_search_paginated")
    runs = search.get("runs", [])
    if not isinstance(runs, list) or len(runs) > MAX_RUNS:
        raise AuditError("run_search_exceeds_scope")
    identifiers = []
    for run in runs:
        info = run["info"]
        run_id = info["run_id"]
        if (
            info.get("experiment_id") != EXPERIMENT_ID
            or info.get("run_name") != RUN_NAME
            or not isinstance(run_id, str)
            or re.fullmatch(r"[a-f0-9]{32}", run_id) is None
            or run_id in identifiers
        ):
            raise AuditError("run_identity_outside_search_scope")
        identifiers.append(run_id)
    if not VARIANTS.keys() <= set(identifiers):
        raise AuditError("known_variants_missing_from_search")
    return identifiers


def audit():
    identifiers = run_ids()
    for run_id, (suffix, mapping) in VARIANTS.items():
        config = read_config(run_id)
        paths = (config or {}).get("dataset", {}).get("paths", {})
        if (
            (config or {}).get("output_path") != PRODUCTION_ROOT + suffix
            or paths.get("qc_masks") != PRODUCTION_ROOT
            or paths.get("data_mapping") != "/mnt/projects/mammaprint/" + mapping
        ):
            raise AuditError("known_variant_config_mismatch")

    candidates = []
    missing_configs = 0
    for run_id in identifiers:
        if run_id in VARIANTS:
            continue
        config = read_config(run_id)
        if config is None:
            missing_configs += 1
            continue
        if config.get("output_path") == PRODUCTION_ROOT:
            size = artifact_size(list_artifacts(run_id, ""), REPORT_ARTIFACT)
            candidates.append(
                {
                    "run_id": run_id,
                    "report_present": size is not None,
                    "report_size_bytes": size,
                    "report_type_by_extension": "html" if size is not None else None,
                }
            )
    return {
        "matched_run_count": len(identifiers),
        "verified_variant_count": len(VARIANTS),
        "runs_without_listed_resolved_config": missing_configs,
        "exact_output_path_candidates": candidates,
    }


def main():
    try:
        result = audit()
    except AuditError as exc:
        print(json.dumps({"error": str(exc)}), file=sys.stderr)
        return 2
    except (OSError, http.client.HTTPException):
        print('{"error":"private_http_transport_failed"}', file=sys.stderr)
        return 2
    except (
        yaml.YAMLError,
        ValueError,
        TypeError,
        KeyError,
        AttributeError,
        RecursionError,
    ):
        print('{"error":"invalid_private_response"}', file=sys.stderr)
        return 2
    print(json.dumps(result, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
