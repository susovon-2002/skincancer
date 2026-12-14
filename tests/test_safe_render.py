import logging

import numpy as np
import pandas as pd
import plotly.graph_objects as go
import pyarrow as pa
from streamlit.testing.v1 import AppTest

from src import safe_render


def test_safe_dataframe_uses_normal_streamlit_path(monkeypatch):
    frame = pd.DataFrame({"Disease category": ["Melanoma"], "Score": [0.625]})
    calls = []
    monkeypatch.setattr(safe_render.st, "dataframe", lambda data, **kwargs: calls.append((data, kwargs)) or "shown")
    assert safe_render.safe_dataframe(frame, hide_index=True) == "shown"
    assert calls[0][0] is frame
    assert calls[0][1]["hide_index"] is True


def test_pinned_arrow_converts_pandas_frame():
    frame = pd.DataFrame({"Disease category": ["Melanoma", "Nevus"], "Score": [0.625, np.nan]})
    table = pa.Table.from_pandas(frame, preserve_index=False)
    assert pa.__version__ == "18.1.0"
    assert table.num_rows == 2
    assert table.to_pandas().iloc[0]["Score"] == 0.625


def test_safe_dataframe_renders_with_real_streamlit_and_pyarrow():
    app = AppTest.from_string(
        "import pandas as pd\n"
        "from src.safe_render import safe_dataframe\n"
        "safe_dataframe(pd.DataFrame({'Measure': [0.625, float('nan')]}), hide_index=True)"
    ).run()
    assert not app.exception


def test_safe_dataframe_falls_back_safely_for_import_and_arrow_errors(monkeypatch, caplog):
    frame = pd.DataFrame({
        "Patient note": ["<img src=x onerror=alert(1)>", "private note"],
        "Measured score": [0.625, np.nan],
        "Range": [np.inf, -np.inf],
    })
    monkeypatch.setattr(safe_render.st, "dataframe", lambda *_args, **_kwargs: (_ for _ in ()).throw(ImportError("pyarrow load failed")))
    rendered = []
    monkeypatch.setattr(safe_render.st, "markdown", lambda value, **_kwargs: rendered.append(value))
    monkeypatch.setattr(safe_render.st, "warning", lambda *_args, **_kwargs: None)

    with caplog.at_level(logging.ERROR, logger="src.safe_render"):
        safe_render.safe_dataframe(frame, hide_index=True)

    markup = rendered[0]
    assert "&lt;img src=x onerror=alert(1)&gt;" in markup
    assert "0.625" in markup and "NaN" in markup
    assert "Infinity" in markup and "-Infinity" in markup
    assert "private note" not in caplog.text
    assert "ImportError" in caplog.text


def test_safe_dataframe_handles_empty_data(monkeypatch):
    calls = []
    monkeypatch.setattr(safe_render.st, "info", lambda message: calls.append(message))
    monkeypatch.setattr(safe_render.st, "dataframe", lambda *_args, **_kwargs: (_ for _ in ()).throw(AssertionError()))
    safe_render.safe_dataframe(pd.DataFrame())
    assert calls and "No rows" in calls[0]


def test_safe_plotly_chart_exposes_real_trace_values_when_renderer_fails(monkeypatch):
    figure = go.Figure(go.Bar(x=["Melanoma", "Nevus"], y=[0.75, 0.25]))
    monkeypatch.setattr(safe_render.st, "plotly_chart", lambda *_args, **_kwargs: (_ for _ in ()).throw(ImportError("renderer unavailable")))
    monkeypatch.setattr(safe_render.st, "warning", lambda *_args, **_kwargs: None)
    monkeypatch.setattr(safe_render.st, "dataframe", lambda *_args, **_kwargs: (_ for _ in ()).throw(ImportError("arrow unavailable")))
    markup = []
    monkeypatch.setattr(safe_render.st, "markdown", lambda value, **_kwargs: markup.append(value))
    safe_render.safe_plotly_chart(figure)
    assert "Melanoma" in markup[0] and "Nevus" in markup[0]
    assert "0.75" in markup[0] and "0.25" in markup[0]


def test_optional_value_records_failure_without_exposing_payload(caplog):
    errors = {}
    def fail():
        raise RuntimeError("private value must not appear in logs")
    with caplog.at_level(logging.ERROR, logger="src.safe_render"):
        assert safe_render.optional_value("test section", fail, {"available": False}, errors) == {"available": False}
    assert errors["test section"] == "Optional analysis unavailable."
    assert "private value" not in caplog.text
