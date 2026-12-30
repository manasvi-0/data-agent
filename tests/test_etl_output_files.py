"""
Output file naming for ETL results: unique names by default, overwrite only when
explicitly requested, safe under concurrent requests, path traversal still refused.
HTTP is mocked and all output goes to a temp directory. No LLM is called.

Run:  .venv/bin/python -B -m unittest discover -s tests -v
"""
import csv
import json
import os
import re
import sys
import tempfile
import unittest
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from types import SimpleNamespace
from unittest import mock

PROJECT_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(PROJECT_ROOT / "src"))
os.environ["APP_API_KEY"] = "test-api-key"

from datavyn.agents.etl_analyst import make_tools  # noqa: E402
from datavyn.config import Settings  # noqa: E402
from datavyn.models.schema import TransformSpec, TransformStep  # noqa: E402
from datavyn.utils import etl_tools  # noqa: E402
from datavyn.utils.etl_tools import ETLTools, _reserve_output_path  # noqa: E402

PUBLIC_URL = "https://8.8.8.8/users"  # IP literal: no DNS lookup
USERS = [{"id": 1, "name": "Leanne"}, {"id": 2, "name": "Ervin"}]
ONE_USER = [{"id": 9, "name": "Only"}]
NAME_PATTERN = re.compile(r"^extracted_data_\d{8}T\d{12}Z_[0-9a-f]{32}\.csv$")


class FakeResponse:
    def __init__(self, payload):
        self.status_code = 200
        self._body = json.dumps(payload).encode()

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
        yield self._body

    def raise_for_status(self):
        pass

    def __enter__(self):
        return self

    def __exit__(self, *exc):
        return False


class OutputTestCase(unittest.TestCase):

    def setUp(self):
        self.tmp = Path(tempfile.mkdtemp()).resolve()
        self.out = self.tmp / "extract"
        self.tool = ETLTools(data_dir=self.tmp)

    def fetch(self, payload):
        get = mock.patch("datavyn.utils.safe_http._send_request",
                         side_effect=lambda *a, **k: FakeResponse(payload))
        get.start()
        self.addCleanup(get.stop)

    def extract(self, payload=USERS, overwrite=False):
        self.fetch(payload)
        return self.tool.extract_load(PUBLIC_URL, str(self.out), "csv", overwrite=overwrite)

    def files(self, pattern="extracted_data*"):
        return sorted(self.out.glob(pattern)) if self.out.exists() else []


class UniqueNameTests(OutputTestCase):

    def test_each_extraction_gets_a_timestamped_uuid_name(self):
        result = self.extract()
        self.assertTrue(result.success)
        self.assertRegex(result.output_path, NAME_PATTERN)

    def test_repeated_extractions_never_replace_each_other(self):
        first = self.extract(USERS)
        second = self.extract(ONE_USER)
        self.assertNotEqual(first.output_path, second.output_path)
        self.assertEqual(len(self.files("extracted_data_*.csv")), 2)
        with open(self.out / first.output_path, newline="", encoding="utf-8") as f:
            self.assertEqual(len(list(csv.DictReader(f))), 2)  # the first file is untouched

    def test_existing_file_with_the_fixed_name_is_left_alone(self):
        self.out.mkdir(parents=True)
        sentinel = self.out / "extracted_data.csv"
        sentinel.write_text("sentinel\n")
        self.extract(USERS)
        self.assertEqual(sentinel.read_text(), "sentinel\n")

    def test_transform_output_is_unique_too(self):
        source = self.tmp / "source.csv"
        source.write_text("id,name\n1,a\n2,b\n")
        spec = TransformSpec(steps=[TransformStep(operation="select_columns", columns=["id"])])
        names = {self.tool.transform_file(str(source), str(self.out), "csv", spec).output_path
                 for _ in range(3)}
        self.assertEqual(len(names), 3)
        self.assertEqual(len(self.files("transformed_data_*.csv")), 3)


class OverwriteTests(OutputTestCase):

    def test_overwrite_true_uses_the_fixed_name_and_replaces_the_file(self):
        first = self.extract(USERS, overwrite=True)
        self.assertEqual(first.output_path, "extracted_data.csv")
        self.extract(ONE_USER, overwrite=True)
        self.assertEqual(self.files(), [self.out / "extracted_data.csv"])
        with open(self.out / "extracted_data.csv", newline="", encoding="utf-8") as f:
            self.assertEqual(len(list(csv.DictReader(f))), 1)

    def test_llm_tools_do_not_expose_overwrite(self):
        tools = {tool.name: tool for tool in make_tools(Settings(data_dir=self.tmp))}
        self.assertNotIn("overwrite", tools["extract_load_tool"].args)
        self.assertNotIn("overwrite", tools["transform_load_tool"].args)

    def test_llm_tool_call_never_overwrites(self):
        tools = {tool.name: tool for tool in make_tools(Settings(data_dir=self.tmp))}
        self.out.mkdir(parents=True)
        (self.out / "extracted_data.csv").write_text("keep me\n")
        self.fetch(USERS)
        observation = json.loads(tools["extract_load_tool"].invoke(
            {"url": PUBLIC_URL, "output_folder": str(self.out), "format": "csv"}))
        self.assertTrue(observation["success"])
        self.assertEqual((self.out / "extracted_data.csv").read_text(), "keep me\n")


class ConcurrencyTests(OutputTestCase):

    def test_concurrent_extractions_create_distinct_complete_files(self):
        self.fetch(USERS)
        workers = 16

        def run(_):
            return ETLTools(data_dir=self.tmp).extract_load(PUBLIC_URL, str(self.out), "csv")

        with ThreadPoolExecutor(max_workers=workers) as pool:
            results = list(pool.map(run, range(workers)))

        self.assertTrue(all(r.success for r in results), [r.error for r in results if not r.success])
        paths = [r.output_path for r in results]
        self.assertEqual(len(set(paths)), workers)
        files = self.files("extracted_data_*.csv")
        self.assertEqual(len(files), workers)
        for path in files:  # every file is complete: no partial overwrite or truncation
            with open(path, newline="", encoding="utf-8") as f:
                self.assertEqual(len(list(csv.DictReader(f))), 2)

    def test_concurrent_transforms_create_distinct_files(self):
        source = self.tmp / "source.csv"
        source.write_text("id,name\n1,a\n2,b\n")
        spec = TransformSpec(steps=[TransformStep(operation="select_columns", columns=["id"])])
        workers = 8

        def run(_):
            return ETLTools(data_dir=self.tmp).transform_file(str(source), str(self.out), "csv", spec)

        with ThreadPoolExecutor(max_workers=workers) as pool:
            results = list(pool.map(run, range(workers)))
        self.assertTrue(all(r.success for r in results))
        self.assertEqual(len({r.output_path for r in results}), workers)

    def test_name_collision_retries_with_a_new_uuid(self):
        self.out.mkdir(parents=True)
        fixed_now = mock.MagicMock()
        fixed_now.strftime.return_value = "20260101T000000000000Z"
        uuids = [SimpleNamespace(hex="a" * 32), SimpleNamespace(hex="a" * 32), SimpleNamespace(hex="b" * 32)]
        with mock.patch.object(etl_tools, "datetime") as dt, \
                mock.patch.object(etl_tools.uuid, "uuid4", side_effect=uuids):
            dt.now.return_value = fixed_now
            first = _reserve_output_path(self.out, "extracted_data", "csv", overwrite=False)
            second = _reserve_output_path(self.out, "extracted_data", "csv", overwrite=False)
        self.assertNotEqual(first, second)
        self.assertTrue(second.name.endswith("_" + "b" * 32 + ".csv"))
        self.assertEqual(first.stat().st_size, 0)  # reserved, not written by the reservation itself

    def test_failed_write_removes_only_the_placeholder(self):
        with mock.patch("pandas.DataFrame.to_csv", side_effect=OSError("disk full")):
            self.fetch(USERS)
            with self.assertRaises(OSError):
                self.tool.extract_load(PUBLIC_URL, str(self.out), "csv")
        self.assertEqual(self.files(), [])

    def test_failed_write_never_deletes_a_file_when_overwriting(self):
        self.out.mkdir(parents=True)
        existing = self.out / "extracted_data.csv"
        existing.write_text("previous run\n")
        with mock.patch("pandas.DataFrame.to_csv", side_effect=OSError("disk full")):
            self.fetch(USERS)
            with self.assertRaises(OSError):
                self.tool.extract_load(PUBLIC_URL, str(self.out), "csv", overwrite=True)
        self.assertEqual(existing.read_text(), "previous run\n")


class PathSafetyTests(OutputTestCase):

    def test_traversal_out_of_data_folder_is_refused(self):
        self.fetch(USERS)
        result = self.tool.extract_load(PUBLIC_URL, "../escape_dir", "csv")
        self.assertFalse(result.success)
        self.assertFalse((self.tmp.parent / "escape_dir").exists())

    def test_absolute_folder_outside_data_is_refused(self):
        outside = Path(tempfile.mkdtemp()).resolve() / "outside"
        self.fetch(USERS)
        result = self.tool.extract_load(PUBLIC_URL, str(outside), "csv", overwrite=True)
        self.assertFalse(result.success)
        self.assertFalse(outside.exists())


if __name__ == "__main__":
    unittest.main()
