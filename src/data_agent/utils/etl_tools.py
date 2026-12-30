# in this file we will be creating tools or helper functions for agent
import json
import os
import uuid
from datetime import datetime, timezone

import pandas as pd
import requests

from data_agent.models.schema import TransformSpec
from pathlib import Path
from typing import Optional

from data_agent.config import default_data_dir
from data_agent.utils.security import UnsafePathError, UnsafeURLError, resolve_data_path, validate_public_http_url
from data_agent.utils.tool_result import ToolResult
from data_agent.utils.transform_ops import apply_transform_spec

REQUEST_TIMEOUT = (5, 20)            # (connect, read) seconds
MAX_RESPONSE_BYTES = 10 * 1024 * 1024  # 10 MB cap on downloaded payloads
EXTRACT_FORMATS = ("csv", "json", "parquet")
TRANSFORM_FORMATS = ("csv", "json")
# Keys that commonly wrap a list of records in an API response object.
RECORD_KEYS = ("results", "data", "items", "records")


def _display_path(path) -> str:
    """Path relative to the working directory, so the server's full filesystem layout is not exposed."""
    try:
        return str(path.relative_to(Path.cwd()))
    except ValueError:
        return path.name


MAX_NAME_ATTEMPTS = 5


def _fail(operation: str, error: str) -> ToolResult:
    return ToolResult(operation=operation, success=False, message=f"Failed: {error}", error=error)


def _reserve_output_path(out_dir: Path, stem: str, ext: str, overwrite: bool) -> Path:
    """
    Choose the file a result is written to.

    Without overwrite, the name carries a UTC timestamp and a random UUID, and the
    file is created with O_EXCL, so an existing file is never replaced even when
    requests run at the same time. With overwrite=True the fixed name is used and
    an existing file with that name is replaced.
    """
    if overwrite:
        return out_dir / f"{stem}.{ext}"
    for _ in range(MAX_NAME_ATTEMPTS):
        stamp = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%S%fZ")
        candidate = out_dir / f"{stem}_{stamp}_{uuid.uuid4().hex}.{ext}"
        try:
            os.close(os.open(candidate, os.O_CREAT | os.O_EXCL | os.O_WRONLY, 0o644))
        except FileExistsError:
            continue
        return candidate
    raise OSError("Could not reserve a unique output file name.")


def _write_result(target: Path, write, overwrite: bool) -> None:
    """Write the file. If writing fails, remove the empty placeholder reserved for it (never a file that existed before)."""
    try:
        write(target)
    except BaseException:
        if not overwrite:
            target.unlink(missing_ok=True)
        raise


class ETLTools:
    def __init__(self, data_dir: Optional[Path] = None):
        """`data_dir` is the only folder this tool may read from or write to."""
        self.data_dir = Path(data_dir).resolve() if data_dir else default_data_dir()

    def extract_load(self, url: str, output_folder: str, format: str, overwrite: bool = False) -> ToolResult:
        """
        Extract records from a public JSON API and save them under data/.

        Accepts a top-level JSON array, an object wrapping a list (for example
        {"results": [...]}), or a single JSON object (saved as one row).
        Nested objects are flattened into columns (address.city); nested lists
        are stored as JSON text in their cell.

        The file name is unique per call unless overwrite=True, which is an explicit
        choice for developers calling this class directly. The LLM tools never overwrite.
        """
        if format not in EXTRACT_FORMATS:
            return _fail("extract", f"Unsupported format: {format}. Use one of {', '.join(EXTRACT_FORMATS)}.")

        try:
            url = validate_public_http_url(url)
            out_dir = resolve_data_path(output_folder, base=self.data_dir)
        except (UnsafeURLError, ValueError) as e:
            return _fail("extract", f"Extraction refused: {e}")

        try:
            with requests.get(url, timeout=REQUEST_TIMEOUT, stream=True, allow_redirects=False) as response:
                if 300 <= response.status_code < 400:
                    return _fail("extract", "Extraction refused: redirects are not followed for security reasons.")
                response.raise_for_status()
                body = self._read_limited(response)
        except requests.exceptions.RequestException as e:
            return _fail("extract", f"Failed to fetch data: {type(e).__name__}.")
        except ValueError as e:  # raised by _read_limited when the payload is too large
            return _fail("extract", f"Failed to fetch data: {e}")

        try:
            data = json.loads(body)
        except ValueError:
            return _fail("extract", "The API response is not valid JSON.")

        try:
            records = self.records_from_payload(data)
        except ValueError as e:
            return _fail("extract", str(e))

        df = self.records_to_dataframe(records)

        out_dir.mkdir(parents=True, exist_ok=True)
        filename = _reserve_output_path(out_dir, "extracted_data", format, overwrite)

        def write(target: Path) -> None:
            if format == "csv":
                df.to_csv(target, index=False)
            elif format == "json":
                df.to_json(target, orient="records", lines=True)
            else:
                df.to_parquet(target, index=False)

        _write_result(filename, write, overwrite)

        return ToolResult(
            operation="extract",
            success=True,
            message=f"Extracted {len(df)} records and saved them to {_display_path(filename)}.",
            output_path=_display_path(filename),
            record_count=len(df),
        )

    @staticmethod
    def records_from_payload(data) -> list:
        """Return the list of record objects from a decoded JSON payload."""
        if isinstance(data, list):
            records = data
        elif isinstance(data, dict):
            wrapped = [data[key] for key in RECORD_KEYS if isinstance(data.get(key), list)]
            records = wrapped[0] if wrapped else [data]  # a single object becomes one row
        else:
            raise ValueError("The API returned a JSON value that is neither an object nor an array.")

        if not records:
            raise ValueError("The API returned no records.")
        if not all(isinstance(record, dict) for record in records):
            raise ValueError("The API records must be JSON objects.")
        return records

    @staticmethod
    def records_to_dataframe(records: list) -> pd.DataFrame:
        """Flatten nested objects into columns and store nested lists as JSON text."""
        df = pd.json_normalize(records, sep=".")
        for column in df.columns:
            df[column] = df[column].map(
                lambda value: json.dumps(value, ensure_ascii=False)
                if isinstance(value, (list, dict)) else value
            )
        return df

    @staticmethod
    def _read_limited(response) -> bytes:
        chunks, total = [], 0
        for chunk in response.iter_content(chunk_size=64 * 1024):
            total += len(chunk)
            if total > MAX_RESPONSE_BYTES:
                raise ValueError("The API response is larger than the allowed size.")
            chunks.append(chunk)
        return b"".join(chunks)

    def _read_table(self, file_path):
        suffix = file_path.suffix.lower()
        if suffix == ".csv":
            return pd.read_csv(file_path)
        if suffix == ".json":
            return pd.read_json(file_path)
        if suffix == ".parquet":
            return pd.read_parquet(file_path)
        raise ValueError(f"Unsupported file format: {suffix or '(none)'}")

    def transform_load_context(self,file_path:str,output_folder:str,output_format:str):
        """
        Return the column names and first 3 rows of a data file, for use as LLM context.

        Args:
        file_path :str = The path to the file containing the data to be transformed (must be inside data/).

        Returns :
        str: The first 3 rows as text.
        """
        path = resolve_data_path(file_path, must_exist=True, base=self.data_dir)
        df = self._read_table(path)
        return str(df.head(3))

    def transform_file(self, file_path: str, output_folder: str, output_format: str, spec: TransformSpec,
                       overwrite: bool = False) -> ToolResult:
        """
        Apply a validated TransformSpec to a data file and save the result. No code is executed.
        Output names are unique per call unless overwrite=True (see extract_load).
        """
        try:
            if output_format not in TRANSFORM_FORMATS:
                return _fail("transform", f"Unsupported output format: {output_format}. Use csv or json.")

            source = resolve_data_path(file_path, must_exist=True, base=self.data_dir)
            out_dir = resolve_data_path(output_folder, base=self.data_dir)

            df = self._read_table(source)
            result = apply_transform_spec(df, spec)

            out_dir.mkdir(parents=True, exist_ok=True)
            target = _reserve_output_path(out_dir, "transformed_data", output_format, overwrite)

            def write(path: Path) -> None:
                if output_format == "csv":
                    result.to_csv(path, index=False)
                else:
                    result.to_json(path, orient="records", lines=True)

            _write_result(target, write, overwrite)
        except (ValueError, FileNotFoundError, UnsafePathError) as e:
            return _fail("transform", str(e))

        return ToolResult(
            operation="transform",
            success=True,
            message=f"Read {len(df)} rows and saved {len(result)} transformed rows to {_display_path(target)}.",
            output_path=_display_path(target),
            record_count=len(result),
        )


if __name__ == "__main__":
    obj = ETLTools()
    print(obj.extract_load("https://pokeapi.co/api/v2/pokemon","data/extract","csv"))
