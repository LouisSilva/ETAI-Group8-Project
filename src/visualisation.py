"""Plotting functions for the EDA notebook (Plotly).

Each function builds and returns a figure without showing it, so the notebook can display it as the
last line of a cell or adjust it first (`fig.update_layout(...)`). They are not used by the pipeline.
"""
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
from plotly.subplots import make_subplots


def donut_chart(counts: pd.Series, title: str) -> go.Figure:
    """Donut of `counts` (index = category names), with each category's share and count."""
    fig = go.Figure(go.Pie(
        labels=counts.index,
        values=counts.values,
        hole=0.5,
        textinfo="percent+value",
        sort=False,   # keep the order of `counts`
    ))
    fig.update_layout(title=title, height=400)
    return fig


def counts_and_rate(counts: pd.Series, rate: pd.Series, overall_rate: float, title: str,
                    x_label: str, count_label: str, rate_label: str) -> go.Figure:
    """
    Bars of `counts` and a line of `rate` (in %) on a second axis, sharing the same index (e.g. years),
    with the overall rate as a dashed reference line.
    """
    fig = make_subplots(specs=[[{"secondary_y": True}]])
    fig.add_trace(go.Bar(x=counts.index, y=counts.values, name=count_label, opacity=0.5),
                  secondary_y=False)
    fig.add_trace(go.Scatter(x=rate.index, y=rate.values, name=rate_label, mode="lines+markers"),
                  secondary_y=True)
    fig.add_hline(y=overall_rate, line_dash="dash", secondary_y=True, annotation_text="overall")

    fig.update_layout(title=title, xaxis_title=x_label, height=400)
    fig.update_yaxes(title_text=count_label, secondary_y=False)
    fig.update_yaxes(title_text=rate_label, range=[0, 100], secondary_y=True)
    return fig


def histograms(series: dict[str, pd.Series], title: str, nbins: int = 60) -> go.Figure:
    """One histogram per entry of `series` ({panel title: values}), side by side."""
    fig = make_subplots(rows=1, cols=len(series), subplot_titles=list(series))
    for col, values in enumerate(series.values(), start=1):
        fig.add_trace(go.Histogram(x=values, nbinsx=nbins), row=1, col=col)

    fig.update_layout(title=title, height=400, showlegend=False)
    return fig


def split_timeline(segments: pd.DataFrame, title: str) -> go.Figure:
    """Timeline of `segments` (columns: split, part, start, end): one row per split, one colour per part."""
    fig = px.timeline(segments, x_start="start", x_end="end", y="split", color="part", title=title)
    fig.update_yaxes(autorange="reversed", title_text="")   # first split on top
    fig.update_layout(height=350)
    return fig


def bar_chart(values: pd.Series, title: str, x_label: str) -> go.Figure:
    """Horizontal bars of `values` (index = labels), largest at the top."""
    values = values.sort_values()
    fig = go.Figure(go.Bar(x=values.values, y=values.index, orientation="h",
                           text=values.round(1), textposition="outside"))
    fig.update_layout(title=title, xaxis_title=x_label, height=max(300, 25 * len(values)))
    return fig


def line_chart(values: pd.Series, title: str, x_label: str, y_label: str) -> go.Figure:
    """Line of `values` against its index."""
    fig = go.Figure(go.Scatter(x=values.index, y=values.values, mode="lines"))
    fig.update_layout(title=title, xaxis_title=x_label, yaxis_title=y_label, height=350)
    return fig


def heatmap(matrix: pd.DataFrame, title: str) -> go.Figure:
    """Heatmap of a square matrix (e.g. correlations), with values from -1 to 1."""
    fig = px.imshow(matrix, color_continuous_scale="RdBu_r", zmin=-1, zmax=1, title=title, aspect="auto")
    fig.update_layout(height=800)
    return fig