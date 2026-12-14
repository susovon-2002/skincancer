"""Resilient Streamlit tables and Plotly charts with privacy-safe diagnostics."""
from __future__ import annotations

import html
import json
import logging
import math
from numbers import Number
from collections.abc import Callable
import traceback

import numpy as np
import pandas as pd
import streamlit as st


_LOG = logging.getLogger(__name__)
_MAX_STATIC_ROWS = 500


def _log_failure(component: str, error: Exception) -> None:
    # Exception messages can include values; log the component and exception
    # class, never the image, table, or user-entered content.
    frames = traceback.extract_tb(error.__traceback__) if error.__traceback__ else []
    stack = " <- ".join(f"{frame.name}:{frame.lineno}" for frame in frames[-6:])
    _LOG.error("%s failed (%s); frames=%s", component, type(error).__name__, stack or "unavailable")


def log_optional_error(component: str, error: Exception) -> None:
    """Log an exception class and call frames without exception or patient text."""
    _log_failure(component, error)


def optional_value(name: str, action: Callable, fallback, errors: dict | None = None):
    """Run an optional feature in isolation and record a non-sensitive status."""
    try:
        return action()
    except Exception as exc:
        _log_failure(f"Optional examination component {name}", exc)
        if errors is not None:
            errors[name] = "Optional analysis unavailable."
        return fallback


def _frame_from(data) -> pd.DataFrame:
    # Streamlit accepts pandas Styler as well as DataFrame; use its underlying
    # frame for the static fallback without changing the normal rendering path.
    styled_frame = getattr(data, "data", None)
    if isinstance(styled_frame, pd.DataFrame):
        return styled_frame
    if isinstance(data, pd.DataFrame):
        return data
    return pd.DataFrame(data)


def _cell_text(value) -> str:
    if isinstance(value, np.generic):
        value = value.item()
    if value is None or value is pd.NA:
        return "—"
    if isinstance(value, Number) and not isinstance(value, bool):
        try:
            if math.isnan(float(value)):
                return "NaN"
            if math.isinf(float(value)):
                return "Infinity" if float(value) > 0 else "-Infinity"
        except (TypeError, ValueError, OverflowError):
            pass
        return str(value)
    if isinstance(value, (dict, list, tuple)):
        try:
            return json.dumps(value, ensure_ascii=False, default=str)
        except (TypeError, ValueError):
            return str(value)
    try:
        missing = pd.isna(value)
        if isinstance(missing, (bool, np.bool_)) and missing:
            return "NaN"
    except (TypeError, ValueError):
        pass
    return str(value)


def _static_table(frame: pd.DataFrame, *, hide_index: bool | None) -> str:
    show_index = hide_index is not True and not isinstance(frame.index, pd.RangeIndex)
    columns = list(frame.columns)
    header = (["Index"] if show_index else []) + [str(column) for column in columns]
    pieces = [
        '<div style="overflow-x:auto"><table style="border-collapse:collapse;width:100%;'
        'font-size:0.9rem"><thead><tr>'
    ]
    for label in header:
        pieces.append(
            '<th style="text-align:left;padding:.45rem;border-bottom:2px solid #0D9488;'
            'background:#F5F8FA">' + html.escape(label, quote=True) + "</th>"
        )
    pieces.append("</tr></thead><tbody>")
    for index, row in frame.head(_MAX_STATIC_ROWS).iterrows():
        pieces.append("<tr>")
        if show_index:
            pieces.append(
                '<td style="padding:.4rem;border-bottom:1px solid #DCE8ED">'
                + html.escape(_cell_text(index), quote=True)
                + "</td>"
            )
        for value in row.tolist():
            pieces.append(
                '<td style="padding:.4rem;border-bottom:1px solid #DCE8ED">'
                + html.escape(_cell_text(value), quote=True)
                + "</td>"
            )
        pieces.append("</tr>")
    pieces.append("</tbody></table></div>")
    return "".join(pieces)


def safe_dataframe(data, **kwargs):
    """Render a DataFrame, falling back to escaped static HTML if Arrow fails.

    Diagnostics include exception details and traceback but never dataframe
    contents, which may include patient-reported values.
    """
    try:
        frame = _frame_from(data)
    except Exception as exc:
        _log_failure("Could not prepare a Streamlit table input", exc)
        st.error("This table is unavailable because its data could not be prepared.")
        return None

    if frame.empty:
        st.info("No rows are available for this table.")
        return None

    try:
        return st.dataframe(data, **kwargs)
    except Exception as exc:
        _log_failure("Streamlit table rendering; using the static fallback", exc)
        st.warning("Interactive table rendering is unavailable; showing a static table instead.")
        try:
            st.markdown(
                _static_table(frame, hide_index=kwargs.get("hide_index")),
                unsafe_allow_html=True,
            )
            if len(frame) > _MAX_STATIC_ROWS:
                st.caption(
                    f"Static fallback shows {_MAX_STATIC_ROWS:,} of {len(frame):,} rows. "
                    "The source data and numerical values were not modified."
                )
            return None
        except Exception as exc:
            _log_failure("Static table fallback", exc)
            st.error("This table could not be displayed. Other examination sections remain available.")
            return None


def _as_list(value) -> list:
    if value is None:
        return []
    if hasattr(value, "tolist"):
        value = value.tolist()
    if isinstance(value, (list, tuple)):
        return list(value)
    return [value]


def _figure_rows(figure, limit: int = _MAX_STATIC_ROWS) -> pd.DataFrame:
    rows = []
    for trace_number, trace in enumerate(getattr(figure, "data", ())):
        item = trace.to_plotly_json() if hasattr(trace, "to_plotly_json") else dict(trace)
        x, y, z = (_as_list(item.get(key)) for key in ("x", "y", "z"))
        labels, values = (_as_list(item.get(key)) for key in ("labels", "values"))
        if z and any(isinstance(value, (list, tuple)) for value in z):
            for row_index, values_row in enumerate(z):
                if not isinstance(values_row, (list, tuple)):
                    continue
                for column_index, value in enumerate(values_row):
                    rows.append({
                        "Series": item.get("name") or f"Series {trace_number + 1}",
                        "Type": item.get("type", "trace"),
                        "X or category": x[column_index] if column_index < len(x) else column_index,
                        "Y or value": y[row_index] if row_index < len(y) else row_index,
                        "Z": value,
                    })
                    if len(rows) >= limit:
                        return pd.DataFrame(rows)
            continue
        size = max(len(x), len(y), len(labels), len(values), 1)
        for i in range(size):
            rows.append({
                "Series": item.get("name") or f"Series {trace_number + 1}",
                "Type": item.get("type", "trace"),
                "X or category": x[i] if i < len(x) else labels[i] if i < len(labels) else None,
                "Y or value": y[i] if i < len(y) else values[i] if i < len(values) else None,
                "Z": z[i] if i < len(z) and not isinstance(z[i], (list, tuple)) else None,
            })
            if len(rows) >= limit:
                return pd.DataFrame(rows)
    return pd.DataFrame(rows)


def safe_plotly_chart(figure, **kwargs):
    """Keep chart-renderer failures local and expose the actual plotted values."""
    try:
        return st.plotly_chart(figure, **kwargs)
    except Exception as exc:
        _log_failure("Plotly chart rendering; exposing the chart data", exc)
        st.warning("This interactive graph is unavailable; its source values are shown below.")
        try:
            rows = _figure_rows(figure)
            if rows.empty:
                st.info("No plotted values are available for this graph.")
            else:
                safe_dataframe(rows, hide_index=True, use_container_width=True)
            return None
        except Exception as exc:
            _log_failure("Plotly data fallback", exc)
            st.error("This graph could not be displayed. Other examination sections remain available.")
            return None
