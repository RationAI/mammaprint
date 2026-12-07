import base64
import hashlib
import io
import json
import unittest
from contextlib import contextmanager, redirect_stdout
from email.message import Message
from http.client import BadStatusLine, IncompleteRead
from unittest.mock import patch

import pyarrow as pa
import pyarrow.parquet as pq

from scripts.ml import e529_l3_readiness as worker
from scripts.ml import render_e529_l3_readiness_job as renderer


def row_count_parquet():
    dst = io.BytesIO()
    table = pa.Table.from_arrays(
        [pa.array(axis, type=pa.int32()) for axis in ([0, 1], [1, 0])]
        + [pa.array([[1.0], [1.0, 1.0]], type=pa.list_(pa.float32()))],
        ["x", "y", "embedding"],
    )
    pq.write_table(table, dst)
    return dst.getvalue()


class Response(io.BytesIO):
    def __init__(self, url, status, headers, body):
        super().__init__(body)
        self.url = url
        self.status = status
        self.headers = Message()
        for key, value in headers:
            self.headers.add_header(key, str(value))
        self.read_calls = 0

    def geturl(self):
        return self.url

    def read(self, size=-1):
        self.read_calls += 1
        return super().read(size)


class ReadinessTest(unittest.TestCase):
    def test_synthetic_exact_footer_no_feature_bytes(self):
        body = row_count_parquet()
        requests = []
        budget = worker.Budget()

        @contextmanager
        def exact_range(_opener, url, headers, meter, reserve):
            meter.before_request(reserve)
            lo, hi = map(int, headers["Range"].removeprefix("bytes=").split("-"))
            requests.append((lo, hi))
            self.assertGreaterEqual(
                lo, len(body) - 8 - int.from_bytes(body[-8:-4], "little")
            )
            yield Response(
                url,
                206,
                [
                    ("Content-Range", f"bytes {lo}-{hi}/{len(body)}"),
                    ("Content-Length", hi - lo + 1),
                ],
                body[lo : hi + 1],
            )

        with patch.object(worker, "get", side_effect=exact_range):
            _, filesize, count, footer_sha, strong = worker.footer(
                "fixture", "embeddings_train/fake.parquet", len(body), budget
            )
        self.assertEqual(len(requests), 2)
        self.assertEqual(filesize, len(body))
        self.assertEqual(count, 2)
        self.assertEqual(hashlib.sha256(body[requests[1][0] :]).hexdigest(), footer_sha)
        self.assertFalse(strong)
        self.assertEqual(budget.bytes_read, 8 + len(body) - requests[1][0])

    def test_unexpected_status_or_headers_never_read_body(self):
        for status, cr, length in (
            (200, "", 100),
            (206, "bytes 90-97/100", 8),
            (206, "bytes 92-99/100", 7),
        ):
            with self.subTest(status=status, cr=cr, length=length):
                response = Response(
                    "https://example.invalid",
                    status,
                    [("Content-Range", cr), ("Content-Length", length)],
                    b"x" * 100,
                )
                with (
                    patch.object(worker, "get", return_value=response),
                    self.assertRaises(ValueError),
                ):
                    worker.read_range(None, response.url, 100, 92, 8, worker.Budget())
                self.assertEqual(response.read_calls, 0)
                self.assertTrue(response.closed)

    def test_mapping_outcomes_and_held_paths_are_never_decoded(self):
        raw = (
            b"path,mammaprint_index,split\r\n"
            b'"/synthetic/train,B.tif",\xff,train\r\n'
            b"/synthetic/trainA.tif,\xff,train\n"
            b'/synthetic/valC.tif,"\xff,\x95",val\n'
            b'"\xff,\xff","\xff,\n""\x95""",test'
        )
        expected = {"train": {"train,B", "trainA"}, "val": {"valC"}}
        with patch.object(worker, "MAPPING_SHA", hashlib.sha256(raw).hexdigest()):
            result = worker.verify_mapping(raw, expected)
        self.assertEqual(result["train"], worker.canonical_sha(["train,B", "trainA"]))
        self.assertEqual(result["val"], worker.canonical_sha(["valC"]))

    def test_mapping_handles_bom_and_empty_final_field_without_newline(self):
        raw = b'\xef\xbb\xbf"path",split,mammaprint_index\nx.svs,train,\ny.svs,val,'
        expected = {"train": {"x"}, "val": {"y"}}
        with patch.object(worker, "MAPPING_SHA", hashlib.sha256(raw).hexdigest()):
            result = worker.verify_mapping(raw, expected)
        self.assertEqual(result["val"], worker.canonical_sha(["y"]))

    def test_mapping_wrong_split_duplicate_missing_and_unpinned_fail(self):
        checks = (
            b"path,mammaprint_index,split\nx.svs,z,val\ny.svs,z,val\n",
            b"path,mammaprint_index,split\nx.svs,z,train\nx.svs,z,train\ny.svs,z,val\n",
            b"path,mammaprint_index,split\nx.svs,z,train\n",
        )
        expected = {"train": {"x"}, "val": {"y"}}
        for raw in checks:
            with (
                patch.object(worker, "MAPPING_SHA", hashlib.sha256(raw).hexdigest()),
                self.assertRaises(ValueError),
            ):
                worker.verify_mapping(raw, expected)
        with self.assertRaisesRegex(ValueError, "mapping_digest"):
            worker.verify_mapping(checks[0], expected)

    def test_http_protocol_errors_are_sanitized(self):
        marker = "protected_fixture_marker"
        for error in (BadStatusLine(marker), IncompleteRead(marker.encode(), 10)):
            with (
                self.subTest(error=type(error).__name__),
                patch("sys.argv", ["worker", "--mapping", "/fixture-only.csv"]),
                patch.object(worker, "scan", side_effect=error),
                redirect_stdout(io.StringIO()) as out,
            ):
                self.assertEqual(worker.main(), 1)
            text = out.getvalue()
            self.assertNotIn(marker, text)
            self.assertEqual(
                json.loads(text.split("=", 1)[1])["diagnostic"], "http_protocol"
            )

    def test_scan_time_checked_after_last_receive(self):
        with (
            patch("sys.argv", ["worker", "--mapping", "/fixture-only.csv"]),
            patch.object(worker, "scan", return_value={"status": "verified_metadata"}),
            patch.object(
                worker,
                "monotonic",
                side_effect=[0, worker.SCAN_SECONDS + 1, worker.SCAN_SECONDS + 1],
            ),
            redirect_stdout(io.StringIO()) as out,
        ):
            self.assertEqual(worker.main(), 1)
        self.assertEqual(
            json.loads(out.getvalue().split("=", 1)[1])["diagnostic"], "wall_budget"
        )

    def test_redirect_handler_rejects_all_locations(self):
        self.assertIsNone(
            worker.NoRedirect().redirect_request(
                None, None, 302, "Found", None, "https://example.invalid"
            )
        )

    def test_manifest_has_only_one_exact_readonly_subpath(self):
        raw = renderer.WORKER.read_bytes()
        manifest = renderer.render(raw)
        spec = manifest["spec"]["template"]["spec"]
        (container,) = spec["containers"]
        self.assertFalse(spec["automountServiceAccountToken"])
        self.assertEqual(manifest["spec"]["activeDeadlineSeconds"], 3600)
        self.assertEqual(manifest["spec"]["backoffLimit"], 0)
        self.assertEqual(
            spec["volumes"],
            [
                {
                    "name": "results",
                    "persistentVolumeClaim": {
                        "claimName": "projects-rw",
                        "readOnly": True,
                    },
                },
                {"name": "scratch", "emptyDir": {"sizeLimit": "4Gi"}},
            ],
        )
        self.assertEqual(
            container["volumeMounts"],
            [
                {
                    "name": "results",
                    "mountPath": renderer.MAPPING_MOUNT,
                    "subPath": renderer.MAPPING_SUBPATH,
                    "readOnly": True,
                },
                {"name": "scratch", "mountPath": "/scratch"},
            ],
        )
        self.assertEqual(
            set(container["resources"]["limits"]),
            {"cpu", "memory", "ephemeral-storage"},
        )
        self.assertTrue(all("valueFrom" not in row for row in container["env"]))
        (worker_encoded,) = (
            row["value"] for row in container["env"] if row["name"] == "E529_WORKER_B64"
        )
        self.assertEqual(base64.b64decode(worker_encoded, validate=True), raw)


if __name__ == "__main__":
    unittest.main()
