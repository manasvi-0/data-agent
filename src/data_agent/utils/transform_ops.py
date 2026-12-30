"""
Executor for predefined ETL transformation steps.

Replaces the previous design, where the LLM wrote pandas code that was run with
exec(). Here the LLM can only produce a TransformSpec (see models/schema.py),
and this module applies each step with fixed pandas calls. Column names are
checked against the DataFrame before use, and values are coerced explicitly.
"""
import pandas as pd

from data_agent.models.schema import FilterCondition, TransformSpec, TransformStep


def apply_transform_spec(df: pd.DataFrame, spec: TransformSpec) -> pd.DataFrame:
    """Apply each step in order and return the resulting DataFrame."""
    for step in spec.steps:
        df = _apply_step(df, step)
    return df


def _require_columns(df: pd.DataFrame, names) -> None:
    missing = [name for name in names if name not in df.columns]
    if missing:
        raise ValueError(
            f"Unknown column(s): {', '.join(map(str, missing))}. "
            f"Available columns: {', '.join(map(str, df.columns))}"
        )


def _apply_step(df: pd.DataFrame, step: TransformStep) -> pd.DataFrame:
    op = step.operation

    if op == "select_columns":
        if not step.columns:
            raise ValueError("select_columns requires 'columns'.")
        _require_columns(df, step.columns)
        return df[list(step.columns)]

    if op == "drop_columns":
        if not step.columns:
            raise ValueError("drop_columns requires 'columns'.")
        _require_columns(df, step.columns)
        return df.drop(columns=list(step.columns))

    if op == "rename_columns":
        if not step.renames:
            raise ValueError("rename_columns requires 'renames'.")
        _require_columns(df, [pair.old_name for pair in step.renames])
        return df.rename(columns={pair.old_name: pair.new_name for pair in step.renames})

    if op == "filter_rows":
        if step.condition is None:
            raise ValueError("filter_rows requires 'condition'.")
        return df[_build_mask(df, step.condition)]

    if op == "sort_rows":
        if not step.sort_by:
            raise ValueError("sort_rows requires 'sort_by'.")
        _require_columns(df, [step.sort_by])
        return df.sort_values(by=step.sort_by, ascending=step.ascending)

    if op == "limit_rows":
        if step.limit is None:
            raise ValueError("limit_rows requires 'limit'.")
        return df.head(step.limit)

    if op == "drop_duplicates":
        return df.drop_duplicates()

    if op == "dropna":
        return df.dropna()

    raise ValueError(f"Unsupported operation: {op}")  # unreachable with the Literal type


def _build_mask(df: pd.DataFrame, cond: FilterCondition) -> pd.Series:
    _require_columns(df, [cond.column])
    series = df[cond.column]
    value = cond.value

    if cond.operator in ("contains", "startswith", "endswith"):
        text = series.astype(str).str.lower()
        needle = str(value).lower()
        if cond.operator == "contains":
            return text.str.contains(needle, regex=False, na=False)
        if cond.operator == "startswith":
            return text.str.startswith(needle, na=False)
        return text.str.endswith(needle, na=False)

    ordering = cond.operator in ("gt", "ge", "lt", "le")

    if pd.api.types.is_numeric_dtype(series):
        try:
            right = float(value)
        except (TypeError, ValueError):
            raise ValueError(f"Value {value!r} is not numeric, but column '{cond.column}' is numeric.") from None
        left = series
    elif ordering and isinstance(value, (int, float)) and not isinstance(value, bool):
        left = pd.to_numeric(series, errors="coerce")
        right = float(value)
    else:
        left = series.astype(str)
        right = str(value)

    operators = {
        "eq": lambda a, b: a == b,
        "ne": lambda a, b: a != b,
        "gt": lambda a, b: a > b,
        "ge": lambda a, b: a >= b,
        "lt": lambda a, b: a < b,
        "le": lambda a, b: a <= b,
    }
    return operators[cond.operator](left, right).fillna(False).astype(bool)
