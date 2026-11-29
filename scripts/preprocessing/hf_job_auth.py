"""Submit a job with an explicitly selected local Hugging Face credential."""

from __future__ import annotations

import json
import logging
import os
from contextlib import contextmanager
from typing import TYPE_CHECKING, Any

from kubernetes import client, config

from preprocessing.tile_encoders import encoder_spec
from scripts.preprocessing.check_hf_model_access import check_access


if TYPE_CHECKING:
    from argparse import Namespace
    from collections.abc import Iterator


@contextmanager
def _quiet_secret_responses() -> Iterator[None]:
    # The generated Kubernetes REST client logs complete Secret response bodies
    # at DEBUG independently of Configuration.debug. Disable that logger while
    # credentials are in flight, then restore the caller's logging configuration.
    logger = logging.getLogger("kubernetes.client.rest")
    disabled = logger.disabled
    logger.disabled = True
    try:
        yield
    finally:
        logger.disabled = disabled


def submit_with_local_token(args: Namespace, manifest: dict[str, Any]) -> None:
    """Keep the token out of Job JSON, logs and argv; never overwrite a Secret."""
    if (
        manifest["metadata"]["name"] != args.job_name
        or manifest["metadata"]["namespace"] != args.namespace
    ):
        raise ValueError("The job identity differs from the intended submission target")
    containers = manifest["spec"]["template"]["spec"]["containers"]
    refs = [
        env.get("valueFrom")
        for container in containers
        for env in container.get("env", [])
        if env["name"] == "HF_TOKEN"
    ]
    if refs != [{"secretKeyRef": {"name": args.hf_secret_name, "key": "token"}}]:
        raise ValueError("The job must reference its dedicated local-token Secret")
    token = os.environ.get(args.hf_token_env, "").strip()
    if not token:
        raise ValueError(f"Export {args.hf_token_env} in the submitting terminal first")
    report = check_access(token, [encoder_spec(args.encoder).model_id])
    print(json.dumps(report, indent=2))
    if not report["credential_valid"] or not all(
        item["authorized"] for item in report["models"]
    ):
        raise ValueError(
            "The exported token does not authorize this model; nothing was submitted"
        )
    # Do not use the default context implicitly when copying a credential.
    config.load_kube_config(context=args.context)
    with _quiet_secret_responses(), client.ApiClient() as connection:
        connection.configuration.debug = False
        core = client.CoreV1Api(connection)
        batch = client.BatchV1Api(connection)
        secret = client.V1Secret(
            metadata=client.V1ObjectMeta(name=args.hf_secret_name),
            type="Opaque",
            immutable=True,
            string_data={"token": token},
        )
        try:
            core.create_namespaced_secret(namespace=args.namespace, body=secret)
        except Exception as exc:
            # API exception bodies may echo request data; never expose them.
            status = getattr(exc, "status", "unknown")
            raise RuntimeError(
                f"Could not create the job credential Secret (HTTP {status}); nothing was submitted"
            ) from None
        try:
            created = batch.create_namespaced_job(
                namespace=args.namespace, body=manifest
            )
        except Exception as exc:
            # A network error may occur after server-side creation. Do not delete
            # the credential or retry automatically while that outcome is unclear.
            status = getattr(exc, "status", "unknown")
            raise RuntimeError(
                f"Job creation was not confirmed (HTTP {status}). Inspect Job {args.job_name} "
                f"and Secret {args.hf_secret_name} in {args.context}/{args.namespace} before retrying"
            ) from None
        try:
            core.patch_namespaced_secret(
                name=args.hf_secret_name,
                namespace=args.namespace,
                body={
                    "metadata": {
                        "ownerReferences": [
                            {
                                "apiVersion": "batch/v1",
                                "kind": "Job",
                                "name": args.job_name,
                                "uid": created.metadata.uid,
                                "blockOwnerDeletion": False,
                            }
                        ]
                    }
                },
            )
        except Exception:
            print(
                f"Job created; delete Secret {args.hf_secret_name} after the job stops (automatic cleanup linkage failed)"
            )
        print(f"job.batch/{args.job_name} created using exported {args.hf_token_env}")
