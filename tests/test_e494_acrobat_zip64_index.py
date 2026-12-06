import struct
from collections import Counter
from email.message import Message
from urllib.parse import urlsplit

import pytest

from scripts.ml import audit_e494_acrobat_zip64_index as audit


def make_directory():
    names = {f"valid/{i:03d}_HE_val.tif": 122_000_000 + i for i in range(200)}
    candidates = dict(list(names.items())[:6])
    rows = [("valid/", 0, 0, 0, 0)]
    for i, (name, expanded) in enumerate(names.items()):
        method = 8 if i % 2 else 0
        flags = int(i == 2)
        compressed = expanded // 2 if method else expanded
        rows.append((name, method, flags, compressed, expanded))

    def build(padding):
        offset = 0
        chunks = []
        for i, (name, method, flags, compressed, expanded) in enumerate(rows):
            raw_name = name.encode("ascii")
            extra = b""
            local = offset
            if local >= audit.SENTINEL:
                local = audit.SENTINEL
                extra += struct.pack("<HHQ", 1, 8, offset)
            if i == len(rows) - 1 and padding:
                extra += struct.pack("<HH", 0xBEEF, padding - 4) + bytes(padding - 4)
            chunks.append(
                audit.zipmeta.CENTRAL.pack(
                    b"PK\x01\x02",
                    45,
                    45,
                    flags,
                    method,
                    0,
                    0,
                    0,
                    compressed,
                    expanded,
                    len(raw_name),
                    len(extra),
                    0,
                    0,
                    0,
                    0,
                    local,
                )
                + raw_name
                + extra
            )
            offset += audit.zipmeta.LOCAL.size + len(raw_name) + compressed + 64
        assert offset < audit.DIRECTORY_OFFSET
        return b"".join(chunks)

    directory = build(audit.DIRECTORY_BYTES - len(build(0)))
    assert len(directory) == audit.DIRECTORY_BYTES
    return directory, names, candidates


class Response:
    def __init__(self, status, headers=(), data=None):
        self.status = status
        self.headers = Message()
        for key, value in headers:
            self.headers[key] = value
        self.data = data
        self.read_bytes = 0

    def read(self, n):
        assert self.data is not None, "A HEAD or rejected GET must not read a body"
        assert n == len(self.data)
        self.read_bytes += n
        return self.data


class FixtureTransport:
    route = "/public/fixed/valid.zip"
    target = f"https://{audit.CARRIER}{route}"

    def __init__(self, directory):
        self.calls = []
        self.etag = None
        self.responses = [
            Response(302, [("Location", self.target)]),
            Response(
                200,
                [
                    ("Content-Length", str(audit.SIZE)),
                    ("Accept-Ranges", "bytes"),
                    ("Content-Type", "application/zip"),
                ],
            ),
        ]
        locator = audit.zipmeta.ZIP64_LOCATOR.pack(
            b"PK\x06\x07", 0, audit.RECORD_OFFSET, 1
        )
        footer = audit.zipmeta.ZIP64_END.pack(
            b"PK\x06\x06",
            44,
            45,
            45,
            0,
            0,
            audit.COUNT,
            audit.COUNT,
            audit.DIRECTORY_BYTES,
            audit.DIRECTORY_OFFSET,
        )
        for (_, start, length), body in zip(
            audit.RANGES, (locator, footer, directory), strict=True
        ):
            self.responses.append(
                Response(
                    206,
                    [
                        (
                            "Content-Range",
                            f"bytes {start}-{start + length - 1}/{audit.SIZE}",
                        ),
                        ("Content-Length", str(length)),
                        ("Content-Type", "application/zip"),
                    ],
                    data=body,
                )
            )

    def __call__(self, host, method, path, handler, headers=None):
        n = len(self.calls)
        self.calls.append((host, method, path, headers))
        assert (host, method, path) == (
            (audit.ORIGIN, "HEAD", audit.ORIGIN_ROUTE)
            if n == 0
            else (audit.CARRIER, "HEAD" if n == 1 else "GET", self.route)
        )
        if n < 2:
            assert headers is None
        else:
            _, start, length = audit.RANGES[n - 2]
            expected = {"Range": f"bytes={start}-{start + length - 1}"}
            if self.etag:
                expected.update({"If-Match": self.etag, "If-Range": self.etag})
            assert headers == expected
        return handler(self.responses[n])

    def run(self, names, cases):
        return audit.audit(
            names,
            cases,
            audit.previous_observations(),
            transport=self,
            carrier_sha=audit.sha256(self.route.encode("ascii")),
        )


@pytest.fixture(scope="module")
def index():
    return make_directory()


def test_exact_zip64_index_reconciles_200_names_with_two_bodyless_heads(index):
    directory, names, cases = index
    server = FixtureTransport(directory)
    result = server.run(names, cases)
    assert len(server.calls) == 5
    assert [r.read_bytes for r in server.responses] == [0, 0, 20, 56, 19_962]
    assert result["accepted_body_bytes"] == audit.BODY_CAP == 20_038
    assert result["published_TIFF_names_and_lengths_verified"] == 200
    assert result["E481_candidate_names_and_lengths_verified"] == 6
    assert result["all_TIFF_compression_modes"] == {"stored": 100, "deflate": 100}
    assert (
        result[
            "six_case_members_potentially_addressable_after_separate_local_header_check"
        ]
        == 2
    )
    assert result["TIFF_member_or_local_ZIP_header_body_requests"] == 0
    assert result["verified_TIFF_header_ranges"] == 0
    assert not set(names) & set(result)


@pytest.mark.parametrize("bad", ["?token=unreviewed", "#anything", "?"])
def test_origin_redirect_never_sends_carrier_credentials_or_fragments(index, bad):
    directory, names, cases = index
    server = FixtureTransport(directory)
    server.responses[0].headers.replace_header("Location", server.target + bad)
    with pytest.raises(ValueError, match="queryless carrier"):
        server.run(names, cases)
    assert len(server.calls) == 1
    assert all(r.read_bytes == 0 for r in server.responses)


@pytest.mark.parametrize(
    "fault", ["status", "length", "range", "duplicate", "encoding", "chunked"]
)
def test_range_response_must_pass_framing_before_any_body(index, fault):
    directory, names, cases = index
    server = FixtureTransport(directory)
    response = server.responses[2]
    if fault == "status":
        response.status = 200
    if fault == "length":
        response.headers.replace_header("Content-Length", "21")
    if fault == "range":
        response.headers.replace_header("Content-Range", f"bytes 0-19/{audit.SIZE}")
    if fault == "duplicate":
        response.headers["Content-Length"] = "20"
    if fault == "encoding":
        response.headers["Content-Encoding"] = "gzip"
    if fault == "chunked":
        response.headers["Transfer-Encoding"] = "chunked"
    with pytest.raises(ValueError):
        server.run(names, cases)
    assert len(server.calls) == 3
    assert all(r.read_bytes == 0 for r in server.responses)


@pytest.mark.parametrize("stage", [2, 3])
def test_refuses_a_bad_locator_and_noncontiguous_directory_before_next_request(
    index, stage
):
    directory, names, cases = index
    server = FixtureTransport(directory)
    raw = bytearray(server.responses[stage].data)
    raw[-1] ^= 1
    server.responses[stage].data = bytes(raw)
    with pytest.raises(ValueError):
        server.run(names, cases)
    assert len(server.calls) == stage + 1
    assert [r.read_bytes for r in server.responses][stage + 1 :] == [0] * (4 - stage)


def test_checks_every_published_member_size(index):
    directory, names, cases = index
    server = FixtureTransport(directory)
    altered = names.copy()
    altered[next(reversed(altered))] += 1
    with pytest.raises(ValueError, match="byte lengths"):
        server.run(altered, cases)
    assert sum(r.read_bytes for r in server.responses) == 20_038


def test_carrier_path_and_optional_etag_are_bound(index):
    directory, names, cases = index
    server = FixtureTransport(directory)
    path = urlsplit(server.target).path.replace("fixed", "other")
    server.responses[0].headers.replace_header(
        "Location", f"https://{audit.CARRIER}{path}"
    )
    with pytest.raises(ValueError, match="encoded path"):
        server.run(names, cases)
    assert len(server.calls) == 1

    server = FixtureTransport(directory)
    server.etag = '"stable"'
    for r in server.responses[1:]:
        r.headers["ETag"] = server.etag
    server.responses[4].headers.replace_header("ETag", '"different"')
    with pytest.raises(ValueError, match="exact bound"):
        server.run(names, cases)
    assert Counter(method for _, method, _, _ in server.calls) == {"HEAD": 2, "GET": 3}
    assert sum(r.read_bytes for r in server.responses) == 76
