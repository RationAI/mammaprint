import io
import json
import struct
import unittest
import zipfile
from email.message import Message
from unittest.mock import Mock, patch

from scripts.ml import audit_e464_tcga_focus_zip as audit


def small_zip(names=audit.PATHS):
    raw = io.BytesIO()
    with zipfile.ZipFile(raw, "w", zipfile.ZIP_DEFLATED) as archive:
        for name in names:
            archive.writestr(name, b"unread synthetic member")
    return raw.getvalue()


def reader(raw):
    return lambda start, size, purpose: raw[start:start + size]


def central_entry(name, local_offset):
    name = name.encode()
    extra = struct.pack("<HHQ", 1, 8, local_offset)
    header = audit.CENTRAL.pack(b"PK\x01\x02", 45, 45, 0, 0, 0, 0, 0x1234,
                                31, 31, len(name), len(extra), 0, 0, 0, 0, 0xFFFFFFFF)
    return header + name + extra


class TestArchive(unittest.TestCase):
    def test_classic_zip_roots_and_exact_targets(self):
        for prefix in audit.AUTHOR_ROOTS:
            raw = small_zip(tuple(prefix + path for path in audit.PATHS))
            fetch = Mock(side_effect=reader(raw))
            start, length, count, footer = audit.read_footer(len(raw), fetch)
            members, next_offsets = audit.project_directory(raw[start:start + length], footer, count, start)
            rows = audit.project_targets(members, next_offsets)
            self.assertEqual([row["archive_member"] for row in rows],
                             [prefix + path for path in audit.PATHS])
            fetch.assert_called_once_with(len(raw) - audit.EOCD.size, audit.EOCD.size, "fixed_eocd")

    def test_zip64_with_offsets_above_4gib(self):
        starts = [2**32 + 1024 * i for i in range(len(audit.PATHS))]
        directory = b"".join(
            central_entry(name, offset) for name, offset in zip(audit.PATHS, starts, strict=True)
        )
        start = starts[-1] + 1024
        end = start + len(directory)
        n = len(audit.PATHS)
        zip64 = audit.ZIP64_END.pack(b"PK\x06\x06", 44, 45, 45, 0, 0, n, n, len(directory), start)
        locator = audit.ZIP64_LOCATOR.pack(b"PK\x06\x07", 0, end, 1)
        eocd = audit.EOCD.pack(b"PK\x05\x06", 0, 0, n, n, len(directory), 0xFFFFFFFF, 0)
        tail = directory + zip64 + locator + eocd
        fetch = Mock(side_effect=lambda origin, size, purpose: tail[origin - start: origin - start + size])
        actual = audit.read_footer(start + len(tail), fetch)
        self.assertEqual(actual, (start, len(directory), n, zip64 + locator + eocd))
        members, next_offsets = audit.project_directory(directory, actual[-1], n, start)
        self.assertEqual([r["local_header_offset"] for r in audit.project_targets(members, next_offsets)], starts)
        self.assertEqual([c.args[2] for c in fetch.call_args_list], ["fixed_eocd", "zip64_locator", "fixed_zip64_eocd"])

    def test_archive_comment_fails_without_tail_search(self):
        raw = small_zip()[:-2] + b"\x05\0" + b"hello"
        fetch = Mock(side_effect=reader(raw))
        with self.assertRaisesRegex(ValueError, "no-comment"):
            audit.read_footer(len(raw), fetch)
        self.assertEqual(fetch.call_count, 1)

    def test_malicious_zip64_locator_fails_before_following(self):
        footer = audit.EOCD.pack(b"PK\x05\x06", 0, 0, 6, 6, 1000, 0xFFFFFFFF, 0)
        locator = audit.ZIP64_LOCATOR.pack(b"PK\x06\x07", 0, 1, 1)
        fetch = Mock(side_effect=[footer, locator])
        with self.assertRaisesRegex(ValueError, "adjacent"):
            audit.read_footer(5_000_000_000, fetch)
        self.assertEqual(fetch.call_count, 2)

    def test_unbounded_or_nonadjacent_directory(self):
        for length, offset in ((audit.DIRECTORY_LIMIT + 1, 100), (1000, 1)):
            with self.subTest(length=length, offset=offset):
                footer = audit.EOCD.pack(b"PK\x05\x06", 0, 0, 6, 6, length, offset, 0)
                fetch = Mock(return_value=footer)
                with self.assertRaisesRegex(ValueError, "cap|footer"):
                    audit.read_footer(length + offset + audit.EOCD.size + 10, fetch)
                self.assertEqual(fetch.call_count, 1)

    def test_truncated_central_record(self):
        raw = small_zip()
        start, length, count, footer = audit.read_footer(len(raw), reader(raw))
        with self.assertRaisesRegex(ValueError, "extent|Truncated"):
            audit.project_directory(raw[start:start + length - 1], footer, count, start)

    def test_duplicate_path_fails_even_with_unique_offsets(self):
        raw = small_zip((*audit.PATHS, audit.PATHS[0].swapcase()))
        start, length, count, footer = audit.read_footer(len(raw), reader(raw))
        index = raw[start:start + length].replace(audit.PATHS[0].swapcase().encode(), audit.PATHS[0].encode())
        with self.assertRaisesRegex(ValueError, "Duplicate"):
            audit.project_directory(index, footer, count, start)
        members, next_offsets = audit.project_directory(raw[start:start + length], footer, count, start)
        with self.assertRaisesRegex(ValueError, "unambiguous"):
            audit.project_targets(members, next_offsets)

    def test_mixed_target_roots_fail(self):
        raw = small_zip(("TCGA@Focus/" + audit.PATHS[0], *audit.PATHS[1:]))
        start, length, count, footer = audit.read_footer(len(raw), reader(raw))
        members, next_offsets = audit.project_directory(raw[start:start + length], footer, count, start)
        with self.assertRaisesRegex(ValueError, "root prefixes"):
            audit.project_targets(members, next_offsets)

    def test_unknown_root_fails(self):
        raw = small_zip(tuple("unexpected/" + path for path in audit.PATHS))
        start, length, count, footer = audit.read_footer(len(raw), reader(raw))
        members, next_offsets = audit.project_directory(raw[start:start + length], footer, count, start)
        with self.assertRaisesRegex(ValueError, "Unexpected archive root"):
            audit.project_targets(members, next_offsets)


def partial_response(status=206, omit=None, add=(), body=b"abcd"):
    response = Mock(status=status)
    response.headers = Message()
    headers = (("Content-Range", "bytes 200-203/1000"), ("Content-Length", "4"), ("ETag", '"locked"'))
    for key, value in (*headers, *add):
        if key != omit:
            response.headers[key] = value
    response.read.return_value = body
    return response


class TestTransport(unittest.TestCase):
    def read(self, response):
        return audit.read_archive_range(response, 1000, 200, 4, {"header": "ETag", "value": '"locked"'})

    def test_matching_response_read_exactly(self):
        response = partial_response()
        self.assertEqual(self.read(response), b"abcd")
        response.read.assert_called_once_with(4)

    def test_invalid_headers_never_read_body(self):
        for response in (
            partial_response(status=200),
            partial_response(status=302, add=(("Location", "https://different.example/a"),)),
            partial_response(add=(("Content-Encoding", "gzip"),)),
            partial_response(add=(("Transfer-Encoding", "chunked"),)),
            partial_response(add=(("Content-Type", "multipart/byteranges"),)),
            partial_response(add=(("Content-Range", "bytes 200-203/1000"),)),
            partial_response(add=(("Content-Length", "4"),)),
            partial_response(omit="ETag"),
            partial_response(omit="Content-Length"),
        ):
            with self.subTest(headers=response.headers, status=response.status):
                with self.assertRaises(ValueError):
                    self.read(response)
                response.read.assert_not_called()

    def test_wrong_range_or_validator_never_reads_body(self):
        for name, value in (("Content-Range", "bytes 200-203/1001"),
                            ("Content-Range", "bytes 201-204/1000"),
                            ("Content-Length", "5"), ("ETag", '"changed"')):
            with self.subTest(name=name, value=value):
                response = partial_response()
                response.headers.replace_header(name, value)
                with self.assertRaises(ValueError):
                    self.read(response)
                response.read.assert_not_called()

    def test_short_body_fails(self):
        response = partial_response(body=b"abc")
        with self.assertRaisesRegex(ValueError, "Truncated"):
            self.read(response)
        response.read.assert_called_once_with(4)

    def test_pin_opens_exact_routes_and_closes_plain_connections(self):
        version = "86f8eab2-3000-4098-8ff0-37f49a2009f4"
        source = json.dumps({"key": "TCGA@Focus.zip", "checksum": audit.PUBLISHER_MD5,
                             "status": "completed", "size": 23_700_000_000, "version_id": version,
                             "links": {"self": audit.PUBLISHER + audit.FILE_ROUTE,
                                       "content": audit.PUBLISHER + audit.CONTENT_ROUTE}}).encode()
        metadata = partial_response(status=200, omit="Content-Range", body=source)
        metadata.headers.replace_header("Content-Length", str(len(source)))
        metadata.headers["Content-Type"] = "application/json"
        head = partial_response(status=200, omit="Content-Range")
        head.headers.replace_header("Content-Length", str(23_700_000_000))
        metadata_connection, head_connection = Mock(), Mock()
        metadata_connection.getresponse.return_value.__enter__ = Mock(return_value=metadata)
        metadata_connection.getresponse.return_value.__exit__ = Mock(return_value=False)
        head_connection.getresponse.return_value.__enter__ = Mock(return_value=head)
        head_connection.getresponse.return_value.__exit__ = Mock(return_value=False)
        with patch.object(audit.http.client, "HTTPSConnection", side_effect=[metadata_connection, head_connection]) as factory:
            receipt = audit.pin_source()
        self.assertEqual(receipt["archive_length"], 23_700_000_000)
        self.assertEqual(receipt["publisher_file_version"], version)
        self.assertEqual(receipt["validator"]["value"], '"locked"')
        self.assertEqual([call.args for call in factory.call_args_list], [(audit.HOST,), (audit.HOST,)])
        self.assertEqual(metadata_connection.request.call_args.args, ("GET", audit.FILE_ROUTE))
        self.assertEqual(head_connection.request.call_args.args, ("HEAD", audit.CONTENT_ROUTE))
        metadata_connection.close.assert_called_once_with()
        head_connection.close.assert_called_once_with()
        head.read.assert_not_called()


if __name__ == "__main__":
    unittest.main()
