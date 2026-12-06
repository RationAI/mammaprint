"""Stage the same E432 publisher object under the separately reviewed native host pin."""

import argparse
import http.client
import json
import os
from importlib.metadata import version
from pathlib import Path

from scripts.ml import audit_e431_distilled_beetle_author_runtime as runtime
from scripts.ml import audit_e432_distilled_beetle_tls as native_tls
from scripts.ml import audit_e432_publisher_cdn_head as qualified
from scripts.ml import stage_e427_distilled_beetle_weight as frozen


NATIVE_SCOPE_SHA = "2a715f57c9d3db6e8ad36c4accf60220ffea24cc60c86efb2bbebfb1ac2643d4"


def verify(root, scope, head):
    runtime.private_root(root)
    frozen.require(
        root.resolve() == root and root.parent == Path("/private/tmp"),
        "Expected an exact fresh local scratch stage",
    )
    frozen.require(
        runtime.sha(scope) == NATIVE_SCOPE_SHA and not scope.is_symlink(),
        "Native transport review scope changed",
    )
    lock = json.loads(scope.read_bytes())
    frozen.require(
        runtime.sha(head) == lock["verified_native_head_receipt_sha256"]
        and not head.is_symlink()
        and runtime.sha(Path(frozen.__file__))
        == lock["original_transport_worker_sha256"]
        and runtime.sha(Path(native_tls.__file__)) == lock["native_trust_helper_sha256"]
        and runtime.sha(Path(qualified.__file__)) == lock["native_head_worker_sha256"]
        and version("truststore") == "0.10.4",
        "Qualified object parser, trust implementation or HEAD evidence changed",
    )
    proof = json.loads(head.read_bytes())[
        "authorized_resolver_and_pinned_publisher_cdn_head"
    ]
    frozen.require(
        all(
            [
                proof["all_exact_publisher_object_pins_verified"],
                proof["resolver_tls"]["certificate_chain_and_hostname_verified"],
                proof["cdn_tls"]["certificate_chain_and_hostname_verified"],
            ]
        )
        and proof["response_body_bytes"] == 0
        and proof["cdn_status"] == 200
        and proof["cdn_declared_length"] == str(frozen.WEIGHT_BYTES)
        and proof["cdn_media_type"] == "application/octet-stream"
        and not proof["cdn_redirect_present"]
        and lock["publisher_cdn_exact_host"] == qualified.CDN
        and lock["publisher_cdn_default_port"] == 443
        and lock["publisher_resolver_commit"] == frozen.REV
        and lock["publisher_xet_digest"] == frozen.XET
        and lock["exact_object_bytes"] == frozen.WEIGHT_BYTES
        and lock["exact_object_sha256"] == frozen.WEIGHT_SHA,
        "Immutable publisher object, length, native TLS, or authority review differs",
    )


def stage(root):
    path = root / frozen.NAME
    partial = root / f"{frozen.NAME}.partial"
    frozen.require(
        not path.exists() and not partial.exists(),
        "A checkpoint or partial attempt exists",
    )
    with (root / "transfer-attempted.lock").open("x"):
        pass
    context = native_tls.tls_context(True)
    phase = "exact_publisher_resolver"
    try:
        origin = http.client.HTTPSConnection(frozen.ORIGIN, timeout=30, context=context)
        try:
            target = qualified.pinned_cdn_path(frozen.request(origin, frozen.RESOLVER))
        finally:
            origin.close()
        phase = "exact_publisher_cdn_headers"
        cdn = http.client.HTTPSConnection(qualified.CDN, timeout=30, context=context)
        try:
            response = frozen.request(cdn, target)
            frozen.body_gate(response)
            phase = "read_and_verify_exact_object"
            with partial.open("xb") as stream:
                frozen.stream_exact(
                    response, stream, frozen.WEIGHT_BYTES, frozen.WEIGHT_SHA
                )
                stream.flush()
                os.fsync(stream.fileno())
            partial.rename(path)
        finally:
            cdn.close()
            if partial.exists():
                partial.unlink()
    except (OSError, ValueError, http.client.HTTPException, KeyboardInterrupt) as error:
        runtime.output(
            root / "native-transfer-terminal.json",
            {
                "experiment": "E432",
                "failure_phase": phase,
                "failure_kind": type(error).__name__,
                "transport_lock_sha256": NATIVE_SCOPE_SHA,
            },
        )
        raise ValueError(
            f"Exact E432 transfer stopped at {phase} without retry"
        ) from None
    runtime.output(
        root / "native-transfer-verified.json",
        {
            "experiment": "E432",
            "transport_lock_sha256": NATIVE_SCOPE_SHA,
            "verified_checkpoint_bytes": frozen.WEIGHT_BYTES,
            "sha256": frozen.WEIGHT_SHA,
            "verified_publisher_cdn": qualified.CDN,
        },
    )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("step", choices=("verify", "stage"))
    parser.add_argument("--owner-private-stage", type=Path, required=True)
    parser.add_argument("--transport-lock", type=Path, required=True)
    parser.add_argument("--head-receipt", type=Path, required=True)
    args = parser.parse_args()
    root = args.owner_private_stage
    verify(root, args.transport_lock, args.head_receipt)
    if args.step == "stage":
        stage(root)
    print(
        json.dumps(
            {
                "experiment": "E432",
                "step": args.step,
                "transport_lock_sha256": NATIVE_SCOPE_SHA,
                "exact_object_bytes": frozen.WEIGHT_BYTES,
                "sha256": frozen.WEIGHT_SHA,
            }
        )
    )


if __name__ == "__main__":
    os.umask(0o077)
    main()
