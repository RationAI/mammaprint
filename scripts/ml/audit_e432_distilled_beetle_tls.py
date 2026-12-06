"""Read only HEAD metadata with unchanged E427 resolver and object identity checks."""

import argparse
import http.client
import json
import re
import ssl
from urllib.parse import urlsplit

from scripts.ml import stage_e427_distilled_beetle_weight as frozen


def tls_context(use_native):
    if not use_native:
        return None
    import truststore

    context = truststore.SSLContext(ssl.PROTOCOL_TLS_CLIENT)
    frozen.require(
        context.check_hostname and context.verify_mode == ssl.CERT_REQUIRED,
        "Native platform trust must verify the TLS chain and hostname",
    )
    return context


def resolver_evidence(response):
    target = urlsplit(frozen.header(response, "location") or "")
    parts = target.path.strip("/").split("/")
    # Never emit the signed query or publisher location.
    return {
        "pinned_commit_matches": frozen.header(response, "x-repo-commit") == frozen.REV,
        "pinned_linked_bytes_match": frozen.header(response, "x-linked-size")
        == str(frozen.WEIGHT_BYTES),
        "pinned_linked_sha256_matches": frozen.header(response, "x-linked-etag")
        in (frozen.WEIGHT_SHA, f'"{frozen.WEIGHT_SHA}"'),
        "pinned_https_host_matches": target.scheme == "https"
        and target.netloc == frozen.CDN,
        "redirect_scheme": target.scheme
        if target.scheme in ("https", "http")
        else None,
        "redirect_hostname": target.hostname
        if target.hostname and re.fullmatch(r"[a-z0-9.-]{1,253}", target.hostname)
        else None,
        "redirect_port": target.port,
        "path_first_segment": parts[0]
        if parts and re.fullmatch(r"[a-z0-9-]{1,32}", parts[0])
        else None,
        "path_segment_lengths": [len(part) for part in parts],
        "pinned_xet_hash_in_path_matches": bool(parts and parts[-1] == frozen.XET),
        "pinned_optional_xet_header_matches": frozen.header(response, "x-xet-hash")
        in (None, frozen.XET),
        "redirect_has_query": bool(target.query),
        "redirect_has_user_or_fragment": bool(
            target.username or target.password or target.fragment
        ),
    }


def publisher_head(use_native, resolver_only=False):
    context = tls_context(use_native)
    evidence = {"uses_native_platform_trust": use_native, "response_body_bytes": 0}
    endpoint = "resolver"
    try:
        connection = http.client.HTTPSConnection(
            frozen.ORIGIN, timeout=12, context=context
        )
        try:
            connection.request(
                "HEAD",
                frozen.RESOLVER,
                headers={"Accept-Encoding": "identity", "Connection": "close"},
            )
            response = connection.getresponse()
            evidence["resolver_status"] = response.status
            evidence["resolver_metadata"] = resolver_evidence(response)
            if resolver_only:
                return evidence
            path = frozen.redirect_gate(response)
            evidence["publisher_object_identity_verified"] = True
        finally:
            connection.close()
        endpoint = "publisher_cdn"
        connection = http.client.HTTPSConnection(
            frozen.CDN, timeout=12, context=context
        )
        try:
            connection.request(
                "HEAD",
                path,
                headers={"Accept-Encoding": "identity", "Connection": "close"},
            )
            response = connection.getresponse()
            evidence["publisher_cdn_status"] = response.status
            evidence["publisher_cdn_content_type"] = frozen.header(
                response, "content-type"
            )
            evidence["publisher_cdn_declared_length"] = frozen.header(
                response, "content-length"
            )
        finally:
            connection.close()
    except ssl.SSLCertVerificationError as error:
        evidence.update(
            failure_endpoint=endpoint,
            failure_kind=type(error).__name__,
            tls_verification_code=error.verify_code,
            tls_verification_message=error.verify_message,
        )
    except (OSError, ValueError, http.client.HTTPException) as error:
        evidence.update(failure_endpoint=endpoint, failure_kind=type(error).__name__)
    return evidence


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--native-platform-trust", action="store_true")
    parser.add_argument("--resolver-only", action="store_true")
    args = parser.parse_args()
    print(
        json.dumps(
            publisher_head(args.native_platform_trust, args.resolver_only),
            sort_keys=True,
        )
    )


if __name__ == "__main__":
    main()
