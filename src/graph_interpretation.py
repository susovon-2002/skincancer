"""Data-driven explanations for Plotly figures used by the research UI."""
from __future__ import annotations

from math import isfinite


def _numbers(values):
    result = []
    if values is None:
        return result
    if hasattr(values, "tolist"):
        values = values.tolist()
    if not isinstance(values, (list, tuple)):
        values = [values]
    for value in values:
        if isinstance(value, (int, float)) and isfinite(float(value)):
            result.append(float(value))
    return result


def _flatten_numbers(values):
    if values is None:
        return []
    if hasattr(values, "tolist"):
        values = values.tolist()
    if isinstance(values, (list, tuple)):
        return [number for value in values for number in _flatten_numbers(value)]
    return [float(values)] if isinstance(values, (int, float)) and isfinite(float(values)) else []


def interpret_figure(figure, *, data_source: str = "Recorded examination data",
                     limitation: str | None = None) -> dict:
    """Summarize the actual chart traces without inferring medical significance."""
    spec = figure.to_dict() if hasattr(figure, "to_dict") else (figure or {})
    layout = spec.get("layout", {}) or {}
    title_obj = layout.get("title", {}) or {}
    title = title_obj.get("text", "Research graph") if isinstance(title_obj, dict) else str(title_obj)
    x_title = (layout.get("xaxis", {}) or {}).get("title", {}) or {}
    y_title = (layout.get("yaxis", {}) or {}).get("title", {}) or {}
    x_label = x_title.get("text", "x values") if isinstance(x_title, dict) else str(x_title)
    y_label = y_title.get("text", "y values") if isinstance(y_title, dict) else str(y_title)
    traces = spec.get("data", []) or []
    if any(trace.get("type")=="pie" for trace in traces):
        x_label, y_label = "category label", "fraction or count"
    rows = []
    series_summaries = []
    for index, trace in enumerate(traces):
        name = str(trace.get("name") or trace.get("type") or f"Series {index + 1}")
        xs, ys = trace.get("x"), trace.get("y")
        labels, values = trace.get("labels"), trace.get("values")
        xnums, ynums = _numbers(xs), _numbers(ys)
        znums = _flatten_numbers(trace.get("z"))
        value_nums = _numbers(values)
        raw_x = xs.tolist() if hasattr(xs, "tolist") else xs
        raw_y = ys.tolist() if hasattr(ys, "tolist") else ys
        n = max(len(raw_x or []), len(raw_y or []), len(xnums), len(ynums)) if isinstance(raw_x, (list, tuple)) or isinstance(raw_y, (list, tuple)) else max(len(xnums), len(ynums))
        rows.append(f"{name}: {n:,} plotted values")
        raw_labels=labels.tolist() if hasattr(labels,"tolist") else labels
        raw_values=values.tolist() if hasattr(values,"tolist") else values
        if isinstance(raw_labels,(list,tuple)) and isinstance(raw_values,(list,tuple)) and len(raw_labels)==len(raw_values):
            rows[-1]=f"{name}: "+"; ".join(f"{label} = {value}" for label,value in zip(raw_labels[:8],raw_values[:8]))
        if isinstance(raw_x, (list, tuple)) and isinstance(raw_y, (list, tuple)):
            if raw_x and raw_y and len(raw_x) == len(raw_y) and (not xnums or not ynums):
                pairs = [(y, x) if xnums else (x, y) for x, y in zip(raw_x, raw_y) if isinstance(x, (str, int, float)) and isinstance(y, (str, int, float))]
                if pairs:
                    rows[-1] = f"{name}: " + "; ".join(f"{label} = {value}" for label, value in pairs[:7])
        matrix=trace.get("z")
        matrix=matrix.tolist() if hasattr(matrix,"tolist") else matrix
        if znums and isinstance(matrix,(list,tuple)) and matrix and isinstance(matrix[0],(list,tuple)):
            row_count=len(matrix); column_count=max((len(row) for row in matrix if isinstance(row,(list,tuple))),default=0)
            max_index=znums.index(max(znums)); max_row,max_column=divmod(max_index,max(column_count,1))
            true_label=raw_y[max_row] if isinstance(raw_y,(list,tuple)) and max_row<len(raw_y) else max_row
            predicted_label=raw_x[max_column] if isinstance(raw_x,(list,tuple)) and max_column<len(raw_x) else max_column
            rows[-1]=(f"{name}: {row_count} true categories × {column_count} predicted categories; "
                      f"largest cell {max(znums):.4g} at true={true_label}, predicted={predicted_label}; "
                      f"total cells={len(znums)}.")
        candidates = znums or ynums or xnums or value_nums
        if candidates:
            lo, hi = min(candidates), max(candidates)
            summary = f"{name}: range {lo:.4g} to {hi:.4g}; mean {sum(candidates)/len(candidates):.4g} ({len(candidates):,} numeric values)"
            if znums:
                indices = [i for i, value in enumerate(znums) if value == hi]
                summary = f"{name}: matrix range {lo:.4g} to {hi:.4g}; mean {sum(znums)/len(znums):.4g} ({len(znums):,} cells)"
            series_summaries.append((name, lo, hi, summary))
    if series_summaries:
        high = max(series_summaries, key=lambda item: item[2])
        low = min(series_summaries, key=lambda item: item[1])
        high_low = [f"Largest observed series maximum: {high[0]} at {high[2]:.4g}.",
                    f"Smallest observed series minimum: {low[0]} at {low[1]:.4g}."]
    else:
        high_low = ["No numeric trace values were available for a maximum/minimum summary."]
    trace_type = ", ".join(sorted({str(t.get("type", "scatter")) for t in traces})) or "no plotted traces"
    simple = f"This graph shows {title.lower()} using {x_label} and {y_label}. It summarizes the values listed in the chart, not a clinical finding."
    technical = f"Plot types: {trace_type}. " + ("; ".join(item[3] for item in series_summaries[:5]) if series_summaries else "No numeric series summary is available.")
    limit = limitation or "The visualization is descriptive. It does not establish diagnosis, individual-image correctness, or patient-level risk."
    return {
        "title": str(title),
        "what_it_measures": f"Values plotted against {x_label} and {y_label}.",
        "actual_results": rows or ["The figure contains no traces."],
        "highest_lowest": high_low,
        "observations": technical,
        "simple_meaning": simple,
        "technical_interpretation": technical,
        "limitations": limit,
        "data_source": data_source,
        "axis_labels": {"x": str(x_label), "y": str(y_label)},
    }


def graph_explanations(figures: dict, *, data_source: str,
                       limitation: str | None = None) -> dict[str, dict]:
    return {key: interpret_figure(fig, data_source=data_source, limitation=limitation)
            for key, fig in (figures or {}).items() if hasattr(fig, "to_dict")}
