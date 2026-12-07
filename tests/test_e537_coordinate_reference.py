import io
import json
import re
import struct
import unittest
from contextlib import redirect_stdout
from email.message import Message
from pathlib import Path
from subprocess import TimeoutExpired
from tempfile import TemporaryDirectory
from types import SimpleNamespace
from unittest.mock import patch
from urllib.parse import parse_qs, urlsplit

import numpy as np
import pyarrow as pa
import pyarrow.parquet as pq

from scripts.ml import audit_e509_p1_pairing as e509
from scripts.ml import run_e537_coordinate_reference as e537


class Response(io.BytesIO):
    def __init__(self, value, url, status, headers):
        super().__init__(value)
        self.url = url
        self.status = status
        self.headers = Message()
        for name, header in headers.items():
            self.headers[name] = str(header)
        self.read_count = 0

    def geturl(self):
        return self.url

    def read1(self, size):
        value = super().read1(size)
        self.read_count += len(value)
        return value


class ArchiveStub:
    def __init__(
        self,
        raw,
        *,
        status=206,
        fail_range=0,
        strong=True,
        mutate_footer=False,
        mutate_time=False,
    ):
        self.raw = raw
        self.status = status
        self.fail_range = fail_range
        self.strong = strong
        self.mutate_footer = mutate_footer
        self.mutate_time = mutate_time
        self.spans = []
        self.responses = []

    def open(self, request, *, timeout):
        assert 0 < timeout <= e537.INACTIVITY_SECONDS
        assert parse_qs(urlsplit(request.full_url).query, strict_parsing=True) == {
            "path": [e537.PATH_ROOT + "fixture.parquet"]
        }
        assert request.get_header("Accept-encoding") == "identity"
        assert request.get_header("Authorization") is None
        assert request.get_header("Cookie") is None
        start, end = map(
            int,
            re.fullmatch(r"bytes=(\d+)-(\d+)", request.get_header("Range")).groups(),
        )
        self.spans.append((start, end + 1))
        raw = self.raw[start : end + 1]
        if self.strong and len(self.spans) > 1:
            assert request.get_header("If-match") == '"fixture-proof"'
            assert request.get_header("If-range") == '"fixture-proof"'
        else:
            assert request.get_header("If-match") is None
            assert request.get_header("If-range") is None
        repeated_footer = len(self.spans) > 2 and end == len(self.raw) - 1
        size = len(self.raw) + (len(self.spans) == self.fail_range)
        headers = {
            "Content-Length": len(raw),
            "Content-Range": f"bytes {start}-{end}/{size}",
            "Last-Modified": "Mon, 07 Dec 2026 18:01:00 GMT",
        }
        if self.strong:
            headers["ETag"] = '"fixture-proof"'
        if repeated_footer and self.mutate_footer:
            raw = bytes([raw[0] ^ 1]) + raw[1:]
        if repeated_footer and self.mutate_time:
            headers["Last-Modified"] = "Mon, 07 Dec 2026 18:02:00 GMT"
        response = Response(raw, request.full_url, self.status, headers)
        self.responses.append(response)
        return response


def bag(xy, *, row_group_size=2, embedding_type=None):
    if embedding_type is None:
        embedding_type = pa.list_(pa.float32())
    width = (
        embedding_type.list_size if pa.types.is_fixed_size_list(embedding_type) else 32
    )
    matrix = np.arange(len(xy) * width, dtype=np.float32).reshape(len(xy), width)
    t = pa.table(
        {
            "x": pa.array(xy[:, 0], type=pa.int32()),
            "y": pa.array(xy[:, 1], type=pa.int32()),
            "embedding": pa.array(matrix.tolist(), type=embedding_type),
        }
    )
    with io.BytesIO() as raw:
        pq.write_table(t, raw, row_group_size=row_group_size)
        return raw.getvalue()


def project(raw, opener):
    return e537.archive_bag(
        opener, e537.Budget(), {"name": "fixture.parquet", "bytes": len(raw)}
    )


class DirectReferenceTest(unittest.TestCase):
    def test_range_projection_matches_parquet_and_never_opens_feature_pages(self):
        xy = np.array([[112, 224], [0, 0], [112, 0], [336, 448], [112, 112]])
        raw = bag(xy)
        opener = ArchiveStub(raw)
        count, digest, footer_digest, has_validator = project(raw, opener)
        full = pq.read_table(pa.BufferReader(raw), columns=["x", "y"])
        full = np.column_stack(
            [full[col].combine_chunks().to_numpy() for col in ("x", "y")]
        )
        self.assertEqual(count, len(full))
        self.assertEqual(
            digest,
            e537.compiler.coordinate_digest(np.sort(e537.compiler.native_keys(full))),
        )
        self.assertEqual(len(footer_digest), 64)
        self.assertTrue(has_validator)
        footer_size = struct.unpack("<I4s", raw[-8:])[0]
        page_cut = len(raw) - footer_size - 8
        self.assertEqual(
            opener.spans[:2], [(len(raw) - 8, len(raw)), (page_cut, len(raw) - 8)]
        )
        self.assertEqual(len(opener.spans), 8)
        metadata = pq.read_metadata(pa.BufferReader(raw))
        for i in range(metadata.num_row_groups):
            vector = metadata.row_group(i).column(2)
            start = min(vector.dictionary_page_offset, vector.data_page_offset)
            end = start + vector.total_compressed_size
            self.assertTrue(all(b <= start or a >= end for a, b in opener.spans))

    def test_old_embedding_representations_and_fixed_width_metadata(self):
        xy = np.array([[112, 224], [0, 0]])
        for vector in (pa.large_list(pa.float32()), pa.list_(pa.float32(), e509.WIDTH)):
            raw = bag(xy, embedding_type=vector)
            self.assertEqual(project(raw, ArchiveStub(raw))[0], 2)
        raw = bag(xy, embedding_type=pa.list_(pa.float32(), 32))
        opener = ArchiveStub(raw)
        with self.assertRaisesRegex(e537.ReferenceError, "parquet_schema_or_rows"):
            project(raw, opener)
        self.assertEqual(len(opener.spans), 2)

    def test_no_strong_validator_rereads_footer_and_blocks_mutation_before_decode(self):
        raw = bag(np.array([[112, 224], [0, 0]]))
        stable = ArchiveStub(raw, strong=False)
        self.assertFalse(project(raw, stable)[3])
        self.assertEqual(len(stable.spans), 5)
        self.assertEqual(stable.spans[-1], (stable.spans[1][0], len(raw)))
        for change, reason in (
            ("mutate_footer", "parquet_footer_changed"),
            ("mutate_time", "range_validator"),
        ):
            opener = ArchiveStub(raw, strong=False, **{change: True})
            with (
                self.subTest(change=change),
                patch.object(e537, "ProjectedObject") as reader,
                self.assertRaisesRegex(e537.ReferenceError, reason),
            ):
                project(raw, opener)
            reader.assert_not_called()

    def test_invalid_span_and_declared_coordinate_size_fail_before_page_gets(self):
        raw = bag(np.array([[112, 224], [0, 0]]))
        metadata = pq.read_metadata(pa.BufferReader(raw))
        group = metadata.row_group(0)
        actual = [group.column(i) for i in range(3)]

        def modified(index, **properties):
            column = actual[index]
            names = (
                "path_in_schema",
                "file_path",
                "dictionary_page_offset",
                "data_page_offset",
                "total_compressed_size",
                "total_uncompressed_size",
            )
            return SimpleNamespace(
                **({k: getattr(column, k) for k in names} | properties)
            )

        for quality, reason in (
            (
                modified(
                    2,
                    dictionary_page_offset=actual[0].dictionary_page_offset,
                    data_page_offset=actual[0].data_page_offset,
                ),
                "overlapping_column_chunks",
            ),
            (
                modified(
                    0,
                    total_uncompressed_size=e537.MAX_UNCOMPRESSED_COORDINATE_CHUNK + 1,
                ),
                "coordinate_chunk_size",
            ),
        ):
            index = 0 if quality.path_in_schema == "x" else 2
            columns = actual.copy()
            columns[index] = quality
            changed_group = SimpleNamespace(
                num_rows=group.num_rows, num_columns=3, column=columns.__getitem__
            )
            changed = SimpleNamespace(
                schema=metadata.schema,
                num_rows=2,
                num_row_groups=1,
                row_group=lambda _, current=changed_group: current,
            )
            opener = ArchiveStub(raw)
            with (
                patch.object(e537.pq, "read_metadata", return_value=changed),
                self.assertRaisesRegex(e537.ReferenceError, reason),
            ):
                project(raw, opener)
            self.assertEqual(len(opener.spans), 2)

    def test_wrong_range_and_full_body_are_rejected_without_reading_that_body(self):
        raw = bag(np.array([[0, 0], [0, 112]]))
        for stub in (ArchiveStub(raw, status=200), ArchiveStub(raw, fail_range=2)):
            with (
                self.subTest(stub=stub),
                self.assertRaisesRegex(e537.ReferenceError, "range_framing"),
            ):
                project(raw, stub)
            self.assertEqual(stub.responses[-1].read_count, 0)

    def test_duplicate_and_off_grid_coordinates_fail(self):
        for xy, diagnostic in (
            ([[0, 0], [0, 0]], "unique order"),
            ([[0, 0], [0, 113]], "coordinate_lattice"),
        ):
            raw = bag(np.asarray(xy))
            with (
                self.subTest(xy=xy),
                self.assertRaisesRegex((e537.ReferenceError, ValueError), diagnostic),
            ):
                project(raw, ArchiveStub(raw))

    def test_tiler_match_checks_stem_alias_and_every_sorted_bag(self):
        with TemporaryDirectory() as temp:
            root = Path(temp)
            slides, tiles = root / "slides.parquet", root / "tiles.parquet"
            geometry = {
                "id": ["B", "X", "A"],
                "path": ["/source/b.tiff", "/source/x.tiff", "/source/a.mrxs"],
                "level": [2] * 3,
                "stride_x": [112] * 3,
                "stride_y": [112] * 3,
                "tile_extent_x": [224] * 3,
                "tile_extent_y": [224] * 3,
            }
            pq.write_table(pa.table(geometry), slides)
            pq.write_table(
                pa.table(
                    {
                        "slide_id": ["B", "X", "A", "B"],
                        "x": [224, -9, 112, 0],
                        "y": [448, -9, 112, 0],
                    }
                ),
                tiles,
            )
            ids = e537.compiler.train_tiler_keys(
                slides, e537.tiler_paths(slides, ["a", "b"])
            )
            self.assertEqual(ids, ["A", "B"])
            first = bag(np.array([[112, 112]]))
            second = bag(np.array([[0, 0], [224, 448]]))
            a = project(first, ArchiveStub(first))
            b = project(second, ArchiveStub(second))
            counts, digests = (
                np.array([a[0], b[0]], dtype="<i8"),
                np.array([a[1], b[1]], dtype="S64"),
            )
            offsets, keys = e537.compiler.project_tiles(tiles, ids, counts, digests)
            np.testing.assert_array_equal(offsets, [0, 1, 3])
            np.testing.assert_array_equal(
                keys,
                e537.compiler.native_keys(np.array([[112, 112], [0, 0], [224, 448]])),
            )
            with self.assertRaisesRegex(ValueError, "per-bag coordinate digest"):
                e537.compiler.project_tiles(tiles, ids, counts, digests[::-1])
            geometry["path"][1] = "/different/a.tiff"
            pq.write_table(pa.table(geometry), slides)
            with self.assertRaisesRegex(e537.ReferenceError, "tiler_stem_alias"):
                e537.tiler_paths(slides, ["a", "b"])

    def test_pinned_listing_excludes_the_off_roster_object(self):
        roster = {
            "a": {"split": "train"},
            "b": {"split": "train"},
            "held": {"split": "val"},
        }
        files = {
            stem: {"name": f"{stem}.parquet", "bytes": n}
            for stem, n in [("a", 100), ("b", 140), ("extra", 70)]
        }
        rows = [
            {
                "path": f"{e537.FOLDER}/{file['name']}",
                "file_size": file["bytes"],
                "is_dir": False,
            }
            for file in files.values()
        ]
        raw = json.dumps({"files": rows}).encode()

        def open_listing(request, *, timeout):
            self.assertEqual(
                parse_qs(urlsplit(request.full_url).query),
                {"run_id": [e537.RUN], "path": [e537.FOLDER]},
            )
            self.assertNotIn("Range", request.headers)
            self.assertIsNone(request.get_header("Authorization"))
            return Response(
                raw,
                request.full_url,
                200,
                {"Content-Type": "application/json", "Content-Length": len(raw)},
            )

        cm5 = e537.CM5 | {
            "inventory_sha256": e509.digest(files),
            "listed_bytes": 310,
            "largest_listed_file": 140,
        }
        with patch.object(e509, "TRAIN_ROWS", 2), patch.object(e537, "CM5", cm5):
            selected = e537.listing(
                SimpleNamespace(open=open_listing), e537.Budget(), roster
            )
        self.assertEqual(selected, {k: files[k] for k in ("a", "b")})

    def test_killed_worker_outputs_only_a_redacted_timeout_receipt(self):
        captured = io.StringIO()
        with (
            patch("sys.argv", ["worker", "--sources", "/owner-only"]),
            patch.object(
                e537.subprocess,
                "run",
                side_effect=TimeoutExpired("fixture", 1200, output="PRIVATE SENTINEL"),
            ) as watchdog,
            redirect_stdout(captured),
            self.assertRaises(SystemExit) as result,
        ):
            e537.main()
        self.assertEqual(result.exception.code, 124)
        self.assertEqual(watchdog.call_args.kwargs["timeout"], 1200)
        self.assertNotIn("PRIVATE SENTINEL", captured.getvalue())
        self.assertEqual(
            json.loads(captured.getvalue()),
            e537.RECEIPT_SCOPE | {"status": "blocked", "reason": "hard_deadline"},
        )

    def test_directory_custody_is_checked_before_files_or_http(self):
        with (
            TemporaryDirectory() as temp,
            patch.object(e537.compiler, "sealed") as seal,
            patch.object(e537, "build_opener") as open_http,
        ):
            root = Path(temp)
            public = root / "public"
            public.mkdir(mode=0o755)
            alias = root / "alias"
            alias.symlink_to(root, target_is_directory=True)
            for source in (Path("relative"), public, alias):
                with (
                    self.subTest(scope=source.name),
                    self.assertRaisesRegex(
                        e537.ReferenceError, "local_source_directory_custody"
                    ),
                ):
                    e537.run(source, e537.Budget())
            seal.assert_not_called()
            open_http.assert_not_called()

    def test_budget_and_local_projection_refuse_extra_io(self):
        budget = e537.Budget()
        budget.take(e537.MAX_BYTES)
        with self.assertRaisesRegex(e537.ReferenceError, "body_budget"):
            budget.take(1)
        budget.requests = e537.MAX_REQUESTS
        with self.assertRaisesRegex(e537.ReferenceError, "request_budget"):
            budget.take(0)
        projected = e537.ProjectedObject(300, [(0, b"PAR1"), (100, b"exact")])
        projected.seek(100)
        self.assertEqual(projected.read(5), b"exact")
        projected.seek(110)
        with self.assertRaisesRegex(e537.ReferenceError, "local_unprojected_page"):
            projected.read(1)


if __name__ == "__main__":
    unittest.main()
