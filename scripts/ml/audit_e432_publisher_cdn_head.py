"""Qualify the exact publisher-returned E432 CDN with native-trust HEAD only."""

import hashlib
import http.client
import json
import re
from urllib.parse import urlsplit

from scripts.ml.audit_e432_distilled_beetle_tls import tls_context
from scripts.ml.stage_e427_distilled_beetle_weight import (
    ORIGIN,
    RESOLVER,
    REV,
    WEIGHT_BYTES,
    WEIGHT_SHA,
    XET,
    header,
    require,
)


CDN = "us.aws.cdn.hf.co"


def pinned_cdn_path(response):
    require(
        response.status in (302, 307)
        and header(response, "x-repo-commit") == REV
        and header(response, "x-linked-size") == str(WEIGHT_BYTES)
        and header(response, "x-linked-etag") in (WEIGHT_SHA, f'"{WEIGHT_SHA}"')
        and header(response, "x-xet-hash") in (None, XET),
        "Publisher commit, size, SHA-256 or Xet linkage differs",
    )
    target = urlsplit(header(response, "location") or "")
    require(
        target.scheme == "https"
        and target.netloc == CDN
        and target.port is None
        and target.username is None
        and target.password is None
        and not target.fragment
        and bool(target.query)
        and re.fullmatch(rf"/xet-bridge-us/[0-9a-f]{{24}}/{XET}", target.path),
        "Unexpected publisher CDN authority or pinned 24/64-hex Xet object path",
    )
    return f"{target.path}?{target.query}"


def peer(connection):
    socket = connection.sock
    require(socket is not None, "No verified TLS connection")
    cert = socket.getpeercert(binary_form=True)
    require(cert, "Verified connection did not expose a server certificate")
    return {
        "certificate_chain_and_hostname_verified": True,
        "protocol": socket.version(),
        "leaf_certificate_sha256_diagnostic_only": hashlib.sha256(cert).hexdigest(),
    }


def head(connection, path):
    connection.request(
        "HEAD", path, headers={"Accept-Encoding": "identity", "Connection": "close"}
    )
    proof = peer(connection)
    return connection.getresponse(), proof


def run():
    context = tls_context(True)
    receipt = {
        "experiment": "E432",
        "requested_methods": ["HEAD"],
        "response_body_bytes": 0,
    }
    endpoint = "publisher_resolver"
    try:
        connection = http.client.HTTPSConnection(ORIGIN, timeout=12, context=context)
        try:
            response, cert = head(connection, RESOLVER)
            receipt["resolver_status"] = response.status
            receipt["resolver_tls"] = cert
            target = pinned_cdn_path(response)
            receipt["all_exact_publisher_object_pins_verified"] = True
        finally:
            connection.close()
        endpoint = "pinned_publisher_cdn"
        connection = http.client.HTTPSConnection(CDN, timeout=12, context=context)
        try:
            response, cert = head(connection, target)
            receipt["cdn_status"] = response.status
            receipt["cdn_tls"] = cert
            receipt["cdn_declared_length"] = header(response, "content-length")
            receipt["cdn_media_type"] = header(response, "content-type")
            receipt["cdn_content_encoding"] = header(response, "content-encoding")
            receipt["cdn_transfer_encoding_present"] = (
                header(response, "transfer-encoding") is not None
            )
            receipt["cdn_content_range_present"] = (
                header(response, "content-range") is not None
            )
            receipt["cdn_redirect_present"] = header(response, "location") is not None
            require(
                not receipt["cdn_redirect_present"],
                "Publisher CDN attempted a further redirect",
            )
        finally:
            connection.close()
    except (OSError, ValueError, http.client.HTTPException) as error:
        receipt.update(failure_endpoint=endpoint, failure_kind=type(error).__name__)
    return receipt


if __name__ == "__main__":
    print(json.dumps(run(), sort_keys=True))
