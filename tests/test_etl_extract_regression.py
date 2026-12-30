"""
Extraction regression tests: top-level JSON arrays, nested fields, and the
structured failure results. HTTP is mocked and output goes to a temp directory.
No LLM is called.

Run:  .venv/bin/python -B -m unittest discover -s tests -v
"""
import csv
import json
import os
import sys
import tempfile
import unittest
from pathlib import Path
from unittest import mock

PROJECT_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(PROJECT_ROOT / "src"))
os.environ.setdefault("OPENAI_API_KEY", "test-key-not-real")
os.environ["APP_API_KEY"] = "test-api-key"

import requests  # noqa: E402

from datavyn.utils.etl_tools import ETLTools  # noqa: E402

# Public IP literal: passes the SSRF check without DNS lookups.
PUBLIC_URL = "https://8.8.8.8/users"

USERS = [
    {"id": 1, "name": "Leanne Graham", "username": "Bret",
     "address": {"city": "Gwenborough", "geo": {"lat": "-37.3", "lng": "81.1"}},
     "company": {"name": "Romaguera-Crona"}},
    {"id": 2, "name": "Ervin Howell", "username": "Antonette",
     "address": {"city": "Wisokyburgh", "geo": {"lat": "-43.9", "lng": "-34.4"}},
     "company": {"name": "Deckow-Crist"}},
]


class FakeResponse:
    def __init__(self, body: bytes, status: int = 200, chunks=None):
        self.status_code = status
        self._chunks = chunks if chunks is not None else [body]

    # Raw-response interface used by utils/safe_http.py
    headers = {}

    @property
    def status(self):
        return self.status_code

    def stream(self, chunk_size=65536, decode_content=True):
        return self.iter_content(chunk_size)

    def drain_conn(self):
        pass

    def release_conn(self):
        pass

    def close(self):
        pass

    def iter_content(self, chunk_size):
        yield from self._chunks

    def raise_for_status(self):
        if self.status_code >= 400:
            raise requests.HTTPError(f"{self.status_code} error")

    def __enter__(self):
        return self

    def __exit__(self, *exc):
        return False


class ExtractionTests(unittest.TestCase):

    def setUp(self):
        self.tmp = Path(tempfile.mkdtemp())
        self.out_dir = str(self.tmp / "extract")  # absolute, inside the patched data dir
        patcher = mock.patch.dict(os.environ, {"DATA_AGENT_DATA_DIR": str(self.tmp.resolve())})
        patcher.start()
        self.addCleanup(patcher.stop)
        self.tool = ETLTools()

    def extract(self, payload, status=200, url=PUBLIC_URL, fmt="csv"):
        body = payload if isinstance(payload, bytes) else json.dumps(payload).encode()
        with mock.patch("datavyn.utils.safe_http._send_request", return_value=FakeResponse(body, status)):
            return self.tool.extract_load(url, self.out_dir, fmt)

    def outputs(self, ext="csv"):
        return sorted((self.tmp / "extract").glob(f"extracted_data_*.{ext}"))

    def output_file(self, ext="csv"):
        files = self.outputs(ext)
        self.assertEqual(len(files), 1)
        return files[0]

    def read_csv(self):
        with open(self.output_file("csv"), newline="", encoding="utf-8") as f:
            return list(csv.DictReader(f))

    # --- the reported bug: top-level JSON array ------------------------------------

    def test_top_level_array_is_extracted_to_csv(self):
        result = self.extract(USERS)
        self.assertTrue(result.success)
        self.assertEqual(len(self.read_csv()), 2)
        self.assertEqual(self.read_csv()[0]["name"], "Leanne Graham")

    def test_nested_objects_are_flattened_into_columns(self):
        self.extract(USERS)
        row = self.read_csv()[0]
        self.assertEqual(row["address.city"], "Gwenborough")
        self.assertEqual(row["address.geo.lat"], "-37.3")
        self.assertEqual(row["company.name"], "Romaguera-Crona")

    # --- other common structures ---------------------------------------------------

    def test_wrapped_results_object_still_supported(self):
        self.assertTrue(self.extract({"count": 2, "results": USERS}).success)
        self.assertEqual(len(self.read_csv()), 2)

    def test_other_wrapper_keys_supported(self):
        self.extract({"data": USERS})
        self.assertEqual(len(self.read_csv()), 2)

    def test_single_object_becomes_one_row(self):
        self.extract(USERS[0])
        rows = self.read_csv()
        self.assertEqual(len(rows), 1)
        self.assertEqual(rows[0]["username"], "Bret")

    def test_nested_list_stored_as_json_text(self):
        self.extract([{"id": 1, "tags": ["a", "b"]}])
        self.assertEqual(json.loads(self.read_csv()[0]["tags"]), ["a", "b"])

    def test_json_output_format(self):
        self.assertTrue(self.extract(USERS, fmt="json").success)
        lines = self.output_file("json").read_text().splitlines()
        self.assertEqual(json.loads(lines[0])["name"], "Leanne Graham")

    # --- structured result fields ----------------------------------------------------

    def test_success_result_reports_path_and_record_count(self):
        result = self.extract(USERS)
        self.assertTrue(result.success)
        self.assertEqual(result.record_count, 2)
        self.assertEqual(result.operation, "extract")
        self.assertIsNone(result.error)
        self.assertFalse(Path(result.output_path).is_absolute())  # relative to the project root
        self.assertRegex(result.output_path, r"^extracted_data_\d{8}T\d{12}Z_[0-9a-f]{32}\.csv$")

    def test_failure_result_has_error_and_no_path(self):
        result = self.extract([])
        self.assertFalse(result.success)
        self.assertIsNotNone(result.error)
        self.assertIsNone(result.output_path)
        self.assertIsNone(result.record_count)

    # --- failures ----------------------------------------------------------------------

    def test_empty_array_is_an_error(self):
        self.assertIn("no records", self.extract([]).error)

    def test_empty_results_object_is_an_error(self):
        self.assertIn("no records", self.extract({"results": []}).error)

    def test_array_of_scalars_is_an_error(self):
        result = self.extract([1, 2, 3])
        self.assertFalse(result.success)
        self.assertIn("must be JSON objects", result.error)

    def test_scalar_payload_is_an_error(self):
        self.assertFalse(self.extract("just a string").success)

    def test_invalid_json_is_an_error(self):
        self.assertIn("not valid JSON", self.extract(b"<html>not json</html>").error)

    def test_http_error_status_is_an_error(self):
        result = self.extract(USERS, status=500)
        self.assertFalse(result.success)
        self.assertEqual(self.outputs(), [])

    def test_redirect_is_refused(self):
        self.assertIn("refused", self.extract(USERS, status=301).error)  # no Location: never followed blindly

    def test_oversized_response_is_refused(self):
        chunks = [b"x" * (6 * 1024 * 1024), b"x" * (6 * 1024 * 1024)]
        with mock.patch("datavyn.utils.safe_http._send_request", return_value=FakeResponse(b"", chunks=chunks)):
            result = self.tool.extract_load(PUBLIC_URL, self.out_dir, "csv")
        self.assertIn("larger than the allowed size", result.error)

    def test_unsupported_format_is_an_error(self):
        self.assertFalse(self.extract(USERS, fmt="xlsx").success)

    # --- security protections still apply ------------------------------------------

    def test_private_address_is_blocked_and_never_fetched(self):
        with mock.patch("datavyn.utils.safe_http._send_request") as get:
            result = self.tool.extract_load("http://169.254.169.254/latest/meta-data", self.out_dir, "csv")
        get.assert_not_called()
        self.assertFalse(result.success)
        self.assertIn("Extraction refused", result.error)

    def test_output_outside_data_folder_is_blocked(self):
        with mock.patch("datavyn.utils.safe_http._send_request") as get:
            result = self.tool.extract_load(PUBLIC_URL, "/etc", "csv")
        get.assert_not_called()
        self.assertIn("Extraction refused", result.error)


if __name__ == "__main__":
    unittest.main()
