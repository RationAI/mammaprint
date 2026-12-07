import base64
import hashlib
import io
import json
import socket
import ssl
import unittest
from contextlib import contextmanager, redirect_stdout
from http.client import BadStatusLine
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest.mock import patch
from urllib.error import URLError
from urllib.parse import parse_qs, urlsplit

from scripts.ml import e529_l3_readiness as frozen
from scripts.ml import e529_l3_readiness_recovery as worker
from scripts.ml import render_e529_l3_mapping_retry_job as renderer
from tests.test_e529_l3_readiness import Response


INVENTORIES = {
    "train": [("embeddings_train/a.parquet", 200), ("embeddings_train/b.parquet", 230)],
    "val": [("embeddings_val/c.parquet", 240)],
}
PINS = {key: frozen.canonical_sha(rows) for key, rows in INVENTORIES.items()}
SPLITS = {key: (f"synthetic-{key}", len(rows)) for key, rows in INVENTORIES.items()}


@contextmanager
def mock_listing(_opener, url, headers, budget, reserve):
    assert not headers
    budget.before_request(reserve)
    query = parse_qs(urlsplit(url).query)
    split = query["path"][0].removeprefix("embeddings_")
    assert query["run_id"] == [SPLITS[split][0]]
    body = json.dumps(
        {
            "files": [
                {"path": path, "file_size": size, "is_dir": False}
                for path, size in reversed(INVENTORIES[split])
            ]
        }
    ).encode()
    yield Response(
        url,
        200,
        [("Content-Type", "application/json"), ("Content-Length", len(body))],
        body,
    )


class RecoveryTest(unittest.TestCase):
    def test_two_phases_agree_on_listing_and_roster_hashes(self):
        raw = (
            b"path,mammaprint_index,split\n"
            b"b.svs,\xff,train\na.svs,\xff,train\nc.svs,\xff,val\n"
            b"\xff,\xff,test\n"
        )
        seen_paths = []

        def observe_listing(opener, url, headers, budget, reserve):
            seen_paths.append(urlsplit(url).netloc)
            return mock_listing(opener, url, headers, budget, reserve)

        def footer(run, path, total, budget):
            self.assertTrue(run.startswith("synthetic-"))
            for _ in range(2):
                budget.before_request(8)
            return path, total, 5, "footer-sha-fixture", False

        with (
            TemporaryDirectory() as work,
            patch.object(frozen, "SPLITS", SPLITS),
            patch.object(frozen, "LIST_SHA", PINS),
            patch.object(frozen, "MAX_ROWS", {"train": 5, "val": 5}),
            patch.object(frozen, "MAX_REQUESTS", 8),
            patch.object(frozen, "MAPPING_SHA", hashlib.sha256(raw).hexdigest()),
            patch.object(frozen, "get", side_effect=observe_listing),
        ):
            mapping = Path(work) / "mapping.csv"
            mapping.write_bytes(raw)
            mapping_budget = worker.MappingBudget()
            with patch.object(
                frozen, "footer", side_effect=AssertionError("Mapping launched footer")
            ):
                mapping_result = worker.mapping_phase(mapping, mapping_budget)
            with patch.object(frozen, "footer", side_effect=footer):
                footer_result = worker.footer_phase(frozen.Budget())

        self.assertEqual(mapping_budget.requests, 2)
        self.assertEqual(seen_paths[:2], ["mlflow-s3.rationai-mlflow"] * 2)
        self.assertEqual(
            seen_paths[2:], ["mlflow-s3.rationai.cloud.trusted.e-infra.cz"] * 2
        )
        self.assertEqual(mapping_result["status"], "verified_mapping_metadata")
        self.assertEqual(footer_result["status"], "verified_footer_metadata")
        for split in SPLITS:
            a = mapping_result["splits"][split]
            b = footer_result["splits"][split]
            for field in (
                "list_sha256",
                "listed_bytes",
                "ordered_listing_stems_sha256",
            ):
                self.assertEqual(a[field], b[field])
            self.assertIn("ordered_mapping_stems_sha256", a)
            self.assertIn("ordered_footer_inventory_sha256", b)
        self.assertNotEqual(
            mapping_result["splits"]["train"]["ordered_mapping_stems_sha256"],
            mapping_result["splits"]["train"]["ordered_listing_stems_sha256"],
        )

    def test_route_stage_and_untrusted_transport_details(self):
        suppressed = "protected_fixture_marker"
        errors = (
            (URLError(TimeoutError(suppressed)), "socket_timeout"),
            (URLError(socket.gaierror(suppressed)), "dns_error"),
            (URLError(ssl.SSLError(suppressed)), "tls_error"),
            (BadStatusLine(suppressed), "http_protocol"),
            (ValueError(suppressed), "invalid_metadata"),
        )
        for error, expected in errors:
            with (
                self.subTest(expected=expected),
                patch("sys.argv", ["worker", "mapping"]),
                patch.object(frozen, "get", side_effect=error),
                redirect_stdout(io.StringIO()) as out,
            ):
                self.assertEqual(worker.main(), 1)
            text = out.getvalue()
            self.assertNotIn(suppressed, text)
            result = json.loads(text.split("=", 1)[1])
            self.assertEqual(result["error_class"], expected)
            self.assertEqual(result["stage"], "listing")
            self.assertEqual(result["split"], "train")
            self.assertEqual(result["body_bytes"], 0)

    def test_mapping_request_budget_rejects_third_request(self):
        budget = worker.MappingBudget()
        for _ in range(2):
            budget.before_request(frozen.MAX_LISTING_BYTES)
        with self.assertRaisesRegex(ValueError, "mapping_request_budget"):
            budget.before_request(1)
        self.assertEqual(budget.requests, 2)

    def test_listing_rejects_noncanonical_private_path(self):
        url = worker.INTERNAL_MLFLOW
        body = json.dumps(
            {
                "files": [
                    {
                        "path": "embeddings_train/./a.parquet",
                        "file_size": 30,
                        "is_dir": False,
                    }
                ]
            }
        ).encode()
        response = Response(
            url,
            200,
            [("Content-Type", "application/json"), ("Content-Length", len(body))],
            body,
        )
        response.geturl = lambda: (
            worker.INTERNAL_MLFLOW + "?run_id=synthetic-train&path=embeddings_train"
        )
        with (
            patch.object(frozen, "SPLITS", {"train": ("synthetic-train", 1)}),
            patch.object(frozen, "get", return_value=response),
            self.assertRaisesRegex(ValueError, "listing_path_or_size"),
        ):
            worker.listing_inventory(None, url, "train", worker.MappingBudget())

    def test_exact_job_executes_only_mapping_and_pins_both_sources(self):
        recovery = renderer.RECOVERY.read_bytes()
        original = Path(frozen.__file__).read_bytes()
        job = renderer.render(recovery, original)
        pod = job["spec"]["template"]["spec"]
        (container,) = pod["containers"]
        self.assertEqual(job["metadata"]["name"], renderer.JOB)
        self.assertEqual(job["spec"]["backoffLimit"], 0)
        self.assertEqual(job["spec"]["activeDeadlineSeconds"], 600)
        self.assertFalse(pod["automountServiceAccountToken"])
        self.assertTrue(pod["volumes"][0]["persistentVolumeClaim"]["readOnly"])
        self.assertEqual(
            container["volumeMounts"][0]["subPath"], "mammaprint/data_mapping.csv"
        )
        self.assertTrue(container["volumeMounts"][0]["readOnly"])
        self.assertEqual(len(container["volumeMounts"]), 2)
        self.assertTrue(
            container["args"][0]
            .strip()
            .endswith("scripts.ml.e529_l3_readiness_recovery mapping")
        )
        self.assertEqual(
            set(container["resources"]["limits"]),
            {"cpu", "memory", "ephemeral-storage"},
        )
        self.assertTrue(all("valueFrom" not in row for row in container["env"]))
        env = {item["name"]: item["value"] for item in container["env"]}
        self.assertEqual(
            base64.b64decode(env["E529_ORIGINAL_B64"], validate=True), original
        )
        self.assertEqual(
            base64.b64decode(env["E529_RECOVERY_B64"], validate=True), recovery
        )
        with self.assertRaisesRegex(ValueError, "original metadata primitives changed"):
            renderer.render(recovery, original + b"\n")


if __name__ == "__main__":
    unittest.main()
