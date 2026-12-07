import base64
import gzip
import json
from contextlib import contextmanager
from email.message import Message
from hashlib import sha256
from time import monotonic
from types import SimpleNamespace

import numpy as np
import pyarrow as pa
import pyarrow.parquet as pq
import pytest

from scripts.ml import render_e536_coordinate_parity_job as renderer
from scripts.ml import run_e536_coordinate_parity as e536


class Response:
    def __init__(self, body, status=200, headers=None):
        self.body = body
        self.status = status
        self.headers = Message()
        self.reads = 0
        for header, value in (
            [("Content-Length", str(len(body)))] if headers is None else headers
        ):
            self.headers[header] = value
        self.chunked = self.headers.get_all("Transfer-Encoding") == ["chunked"]

    def __enter__(self):
        return self

    def __exit__(self, *_):
        pass

    def read1(self, size):
        assert 0 < size <= e536.CHUNK_SIZE
        self.reads += 1
        block, self.body = self.body[:size], self.body[size:]
        return block


def transport_for(responses):
    requests, closed = [], []

    def factory(host, *, timeout):
        assert host == e536.HOST
        assert timeout == e536.SOCKET_TIMEOUT

        def request(method, path, headers):
            requests.append((method, path, headers))

        return SimpleNamespace(
            request=request,
            close=lambda: closed.append(True),
            getresponse=lambda: responses[len(requests) - 1],
        )

    return factory, requests, closed


def dummy_stat():
    return {
        "requests": 0,
        "body_bytes_read": 0,
        "verified_body_bytes": 0,
        "accepted_framing": {"content_length": 0, "chunked": 0},
        "chunked_overrun_bytes": 0,
    }


@pytest.mark.parametrize(
    ("status", "headers"),
    [
        (302, [("Content-Length", "3"), ("Location", "http://unexpected.invalid/")]),
        (206, [("Content-Length", "3")]),
        (200, []),
        (200, [("Content-Length", "4")]),
        (200, [("Content-Length", "3"), ("Content-Length", "3")]),
        (200, [("Content-Length", "3"), ("Transfer-Encoding", "chunked")]),
        (200, [("Transfer-Encoding", "gzip, chunked")]),
        (200, [("Transfer-Encoding", "chunked"), ("Transfer-Encoding", "chunked")]),
        (200, [("Content-Length", "3"), ("Content-Encoding", "gzip")]),
    ],
)
def test_rejects_bad_headers_without_body_reads(tmp_path, monkeypatch, status, headers):
    name = "slides.parquet"
    monkeypatch.setitem(e536.TILER, name, (3, sha256(b"abc").hexdigest()))
    response = Response(b"abc", status, headers)
    factory, requested, closed = transport_for([response])
    stat = dummy_stat()
    with pytest.raises(e536.ProjectionError, match="tiler_transport_headers"):
        e536.fetch_object(name, tmp_path / name, monotonic() + 10, stat, factory)
    assert response.reads == 0
    assert len(requested) == len(closed) == 1
    assert stat == (dummy_stat() | {"requests": 1})
    assert not list(tmp_path.iterdir())


@pytest.mark.parametrize(
    ("body", "error"),
    [(b"ab", "tiler_transfer_length"), (b"abd", "tiler_source_digest")],
)
def test_wrong_body_fails_without_verified_bytes(tmp_path, monkeypatch, body, error):
    name = "slides.parquet"
    monkeypatch.setitem(e536.TILER, name, (3, sha256(b"abc").hexdigest()))
    factory, _, closed = transport_for(
        [Response(body, headers=[("Content-Length", "3")])]
    )
    stat = dummy_stat()
    with pytest.raises(e536.ProjectionError, match=error):
        e536.fetch_object(name, tmp_path / name, monotonic() + 10, stat, factory)
    assert stat == {
        "requests": 1,
        "body_bytes_read": len(body),
        "verified_body_bytes": 0,
        "accepted_framing": {"content_length": 1, "chunked": 0},
        "chunked_overrun_bytes": 0,
    }
    assert closed == [True]


@pytest.mark.parametrize("body", [b"abc", b"abcextra"])
def test_chunked_exact_size_or_one_byte_overrun(tmp_path, monkeypatch, body):
    name = "slides.parquet"
    monkeypatch.setitem(e536.TILER, name, (3, sha256(b"abc").hexdigest()))
    factory, _, closed = transport_for(
        [Response(body, headers=[("Transfer-Encoding", "chunked")])]
    )
    stat = dummy_stat()
    if len(body) == 3:
        e536.fetch_object(name, tmp_path / name, monotonic() + 10, stat, factory)
        assert stat["verified_body_bytes"] == stat["body_bytes_read"] == 3
        assert stat["chunked_overrun_bytes"] == 0
    else:
        with pytest.raises(e536.ProjectionError, match="tiler_transfer_length"):
            e536.fetch_object(name, tmp_path / name, monotonic() + 10, stat, factory)
        assert stat["verified_body_bytes"] == 0
        assert stat["body_bytes_read"] == 4
        assert stat["chunked_overrun_bytes"] == 1
    assert stat["accepted_framing"] == {"content_length": 0, "chunked": 1}
    assert closed == [True]
    assert (tmp_path / name).read_bytes() == b"abc"


def build_fixture(root, monkeypatch):
    for folder in ("inputs", "inputs/membership", "scratch", "sources"):
        (root / folder).mkdir(mode=0o700)
    paths = {
        role: root / str(path).lstrip("/") for role, path in e536.PROTECTED.items()
    }
    roster = paths["roster"]
    roster.write_text(
        "slide_id,split,record_num,fold\nfixtureb,train,b,2\nfixtureval,val,v,0\nfixturea,train,a,1\n"
    )
    mapping = paths["mapping"]
    mapping.write_text(
        "path,split,record_num,mammaprint_index\n"
        "/fixtureb.tiff,train,b,assay_column_must_not_be_decoded\n"
        "/fixturex.tiff,test,x,assay_column_must_not_be_decoded\n"
        "/fixturea.mrxs,train,a,assay_column_must_not_be_decoded\n"
        "/fixtureval.mrxs,val,v,assay_column_must_not_be_decoded\n"
    )
    ids = ["fixturea", "fixtureb"]
    canonical = e536.compiler.canonical_sha(ids)
    lock = {
        "original_roster_sha256": e536.file_digest(roster),
        "original_mapping_sha256": e536.file_digest(mapping),
        "canonical_training_order_sha256": canonical,
    }
    monkeypatch.setattr(e536.compiler.binder, "load_lock", lambda _: lock)
    monkeypatch.setattr(e536.compiler, "TRAIN_SLIDES", 2)
    monkeypatch.setattr(e536.compiler, "TRAIN_L2_TILES", 4)
    bags = [
        e536.compiler.native_keys(np.array([[0, 112], [112, 336]])),
        e536.compiler.native_keys(np.array([[0, 112], [112, 112]])),
    ]
    packet = paths["membership_packet"]
    np.savez(
        packet,
        original_counts=np.array([2, 2], dtype="<i8"),
        coordinate_sha256=np.array(
            [e536.compiler.coordinate_digest(row) for row in bags], dtype="S64"
        ),
        offsets=np.array([None], dtype=object),
        retained_counts=np.array([None], dtype=object),
        packed=np.array([None], dtype=object),
    )
    receipt = paths["membership_manifest"]
    receipt.write_text(
        json.dumps(
            {
                "lock_sha256": e536.compiler.E180_LOCK_SHA,
                "scope": "train_only",
                "training_bags": 2,
                "original_training_rows": 4,
                "canonical_slide_order_sha256": canonical,
                "coordinate_values_or_slide_ids_embedded": False,
                "membership_bytes": packet.stat().st_size,
                "membership_sha256": e536.file_digest(packet),
            }
        )
    )
    for source in (packet, receipt):
        source.chmod(0o600)
    monkeypatch.setattr(e536.compiler, "E180_MANIFEST_SHA", e536.file_digest(receipt))
    slides = root / "sources/slides.parquet"
    pq.write_table(
        pa.table(
            {
                "id": ["B", "Y", "A", "X"],
                "path": [
                    "/fixtureb.tiff",
                    "/fixtureval.mrxs",
                    "/fixturea.mrxs",
                    "/fixturex.tiff",
                ],
                "level": [2] * 4,
                "stride_x": [112] * 4,
                "stride_y": [112] * 4,
                "tile_extent_x": [224] * 4,
                "tile_extent_y": [224] * 4,
            }
        ),
        slides,
    )
    tiles = root / "sources/tiles.parquet"
    pq.write_table(
        pa.table(
            {
                "slide_id": ["B", "Y", "A", "B", "X", "A"],
                "x": [112, 0, 112, 0, 0, 0],
                "y": [112, -3, 336, 112, -7, 112],
            }
        ),
        tiles,
        row_group_size=2,
    )
    for path in (slides, tiles):
        monkeypatch.setitem(
            e536.TILER, path.name, (path.stat().st_size, e536.file_digest(path))
        )
    monkeypatch.setattr(e536.compiler, "TILER_SLIDES_SHA", e536.file_digest(slides))
    monkeypatch.setattr(e536.compiler, "TILER_TILES_SHA", e536.file_digest(tiles))
    return paths, slides, tiles


def test_complete_synthetic_route_matches_existing_compiler_and_cleans_scratch(
    tmp_path, monkeypatch
):
    paths, slides, tiles = build_fixture(tmp_path, monkeypatch)
    scratch = tmp_path / "scratch"
    factory, requested, closed = transport_for(
        [
            Response(slides.read_bytes()),
            Response(tiles.read_bytes(), headers=[("Transfer-Encoding", "chunked")]),
        ]
    )
    result = e536.run(scratch, paths, factory)
    assert result["status"] == "verified"
    assert result["coordinate_packet_retained"] is False
    assert result["verified_training_bags"] == result["verified_e180_bag_digests"] == 2
    assert result["training_coordinates"] == 4
    assert not list(scratch.iterdir())
    assert result["tiler_transport"] == {
        "requests": 2,
        "body_bytes_read": slides.stat().st_size + tiles.stat().st_size,
        "verified_body_bytes": slides.stat().st_size + tiles.stat().st_size,
        "accepted_framing": {"content_length": 1, "chunked": 1},
        "chunked_overrun_bytes": 0,
    }
    assert (
        requested
        == [
            (
                "GET",
                f"{e536.ARTIFACT_ROOT}/{name}",
                {"Accept-Encoding": "identity", "Connection": "close"},
            )
            for name in ("slides.parquet", "tiles.parquet")
        ]
        and len(closed) == 2
    )
    output = scratch / "registered.npz"
    existing = e536.compiler.compile_coordinates(
        SimpleNamespace(
            roster=paths["roster"],
            mapping=paths["mapping"],
            e180_membership=paths["membership_manifest"].parent,
            tiler_slides=slides,
            tiler_tiles=tiles,
            output=output,
        )
    )
    assert result["packet"]["sha256"] == existing["coordinate_packet_sha256"]
    assert all(
        value not in json.dumps(result)
        for value in (
            "fixturea",
            "fixtureval",
            "fixturex",
            "assay_column_must_not_be_decoded",
        )
    )


@pytest.mark.parametrize(
    ("broken", "reason"),
    [
        ("missing", "protected_source_unavailable"),
        ("public", "protected_membership_custody"),
        ("modified", "protected_source_digest_or_size"),
    ],
)
def test_protected_custody_failure_has_zero_gets(tmp_path, monkeypatch, broken, reason):
    paths, _, _ = build_fixture(tmp_path, monkeypatch)
    source = paths["membership_packet"]
    if broken == "missing":
        source.unlink()
    elif broken == "public":
        source.chmod(0o644)
    else:
        source.write_bytes(b"not the pinned membership")

    def no_connection(*args, **kwargs):
        pytest.fail("a request was attempted before protected binding")

    report = e536.run(tmp_path / "scratch", paths, no_connection)
    assert report["status"] == "blocked" and report["reason"] == reason
    assert report["coordinate_packet_retained"] is None
    assert report["tiler_transport"] == dummy_stat()


def test_packet_retention_is_unverified_on_cleanup_failure(tmp_path, monkeypatch):
    paths, slides, tiles = build_fixture(tmp_path, monkeypatch)
    factory, _, _ = transport_for(
        [Response(slides.read_bytes()), Response(tiles.read_bytes())]
    )
    temporary = e536.TemporaryDirectory

    @contextmanager
    def failed_cleanup(*args, **kwargs):
        with temporary(*args, **kwargs) as work:
            yield work
        raise OSError("private fixture")

    monkeypatch.setattr(e536, "TemporaryDirectory", failed_cleanup)
    report = e536.run(tmp_path / "scratch", paths, factory)
    assert report["status"] == "blocked"
    assert report["coordinate_packet_retained"] is None
    assert "private fixture" not in json.dumps(report)


def test_manifest_contains_fixed_cpu_scope_and_identical_compiler():
    job = renderer.render()
    assert job == renderer.render()
    spec = job["spec"]
    assert (spec["activeDeadlineSeconds"], spec["backoffLimit"]) == (1200, 0)
    pod = spec["template"]["spec"]
    assert pod["automountServiceAccountToken"] is False
    assert pod["volumes"][0]["persistentVolumeClaim"]["readOnly"] is True
    assert pod["volumes"][1]["emptyDir"] == {}
    (container,) = pod["containers"]
    assert container["resources"] == {
        "requests": {"cpu": "2", "memory": "4Gi", "ephemeral-storage": "2Gi"},
        "limits": {"cpu": "2", "memory": "4Gi"},
    }
    mounts = container["volumeMounts"]
    assert [m["subPath"] for m in mounts[:-1]] == list(renderer.MOUNTS.values())
    assert all(m["readOnly"] for m in mounts[:-1]) and mounts[-1] == {
        "name": "scratch",
        "mountPath": "/scratch",
    }
    env = {item["name"]: item["value"] for item in container["env"]}
    assert not any(key.startswith("MLFLOW_") for key in env)
    payload = base64.b64decode(
        "".join(
            value
            for name, value in env.items()
            if name.startswith(renderer.PAYLOAD_ENV)
        ),
        validate=True,
    )
    annotation = job["metadata"]["annotations"][
        "mammaprint.rationai.org/source-payload-sha256"
    ]
    assert sha256(payload).hexdigest() == annotation
    members = json.loads(gzip.decompress(payload))
    assert (
        sha256(members[renderer.COMPILER].encode()).hexdigest() == renderer.COMPILER_SHA
    )
    for name in renderer.FILES:
        assert members[name].encode() == (renderer.ROOT / name).read_bytes()
