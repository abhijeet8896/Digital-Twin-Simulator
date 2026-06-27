"""
Plotly chart generation module for the Digital Twin dashboard.

Provides all chart types needed for business analytics visualization:
time-series, KPI comparison, tornado, scatter, histogram, and heatmap charts.
"""

import logging
from typing import Any, Dict, List, Optional, Tuple, Union

import numpy as np
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
from plotly.subplots import make_subplots

logger = logging.getLogger(__name__)

CHART_HEIGHT = 400
CHART_COLORS = {
    "primary": "#3B82F6",
    "secondary": "#10B981",
    "accent": "#F59E0B",
    "danger": "#EF4444",
    "purple": "#8B5CF6",
    "gray": "#6B7280",
}
PLOTLY_TEMPLATE = "plotly_dark"


def time_series_chart(
    df: pd.DataFrame,
    x_col: str,
    y_cols: Union[str, List[str]],
    title: str,
    y_label: str = "",
    colors: Optional[List[str]] = None,
    height: int = CHART_HEIGHT,
    show_rangeslider: bool = False,
) -> go.Figure:
    """
    Create a multi-line time-series chart.

    Args:
        df: DataFrame with time and value columns.
        x_col: Name of the date/time column.
        y_cols: Column name(s) to plot as lines.
        title: Chart title.
        y_label: Y-axis label.
        colors: Optional list of hex color codes.
        height: Chart height in pixels.
        show_rangeslider: Whether to show a date range slider.

    Returns:
        Plotly Figure object.
    """
    if isinstance(y_cols, str):
        y_cols = [y_cols]

    default_colors = list(CHART_COLORS.values())
    colors = colors or default_colors

    fig = go.Figure()
    for i, col in enumerate(y_cols):
        if col not in df.columns:
            continue
        color = colors[i % len(colors)]
        fig.add_trace(go.Scatter(
            x=df[x_col],
            y=df[col],
            mode="lines",
            name=col.replace("_", " ").title(),
            line=dict(color=color, width=2),
            hovertemplate=f"<b>{col}</b>: %{{y:,.2f}}<br>Date: %{{x}}<extra></extra>",
        ))

    fig.update_layout(
        title=dict(text=title, font=dict(size=16)),
        xaxis_title="Date",
        yaxis_title=y_label,
        height=height,
        template=PLOTLY_TEMPLATE,
        legend=dict(orientation="h", yanchor="bottom", y=1.02, xanchor="right", x=1),
        hovermode="x unified",
        xaxis=dict(rangeslider=dict(visible=show_rangeslider)),
        margin=dict(l=60, r=20, t=60, b=60),
    )
    return fig


def forecast_chart(
    historical_df: pd.DataFrame,
    forecast_df: pd.DataFrame,
    target_col: str = "demand",
    title: str = "Demand Forecast",
    height: int = CHART_HEIGHT,
) -> go.Figure:
    """
    Create a forecast chart with historical data and confidence intervals.

    Args:
        historical_df: Historical data DataFrame with date and target columns.
        forecast_df: Forecast DataFrame with date, forecast, lower_ci, upper_ci.
        target_col: Column name for the historical target.
        title: Chart title.
        height: Chart height.

    Returns:
        Plotly Figure with historical actuals and forecast with CI band.
    """
    fig = go.Figure()

    if historical_df is not None and target_col in historical_df.columns:
        fig.add_trace(go.Scatter(
            x=historical_df["date"],
            y=historical_df[target_col],
            mode="lines",
            name="Historical",
            line=dict(color=CHART_COLORS["primary"], width=1.5),
            opacity=0.8,
        ))

    if "upper_ci" in forecast_df.columns and "lower_ci" in forecast_df.columns:
        fig.add_trace(go.Scatter(
            x=pd.concat([forecast_df["date"], forecast_df["date"].iloc[::-1]]),
            y=pd.concat([forecast_df["upper_ci"], forecast_df["lower_ci"].iloc[::-1]]),
            fill="toself",
            fillcolor="rgba(16, 185, 129, 0.15)",
            line=dict(color="rgba(0,0,0,0)"),
            name="95% Confidence Interval",
            showlegend=True,
        ))

    fig.add_trace(go.Scatter(
        x=forecast_df["date"],
        y=forecast_df["forecast"],
        mode="lines",
        name="Forecast",
        line=dict(color=CHART_COLORS["secondary"], width=2, dash="dot"),
    ))

    if historical_df is not None and not historical_df.empty:
        last_date = historical_df["date"].max()
        fig.add_vline(
            x=last_date,
            line_width=1,
            line_dash="dash",
            line_color=CHART_COLORS["accent"],
            annotation_text="Forecast Start",
            annotation_position="top right",
        )

    fig.update_layout(
        title=dict(text=title, font=dict(size=16)),
        xaxis_title="Date",
        yaxis_title=target_col.replace("_", " ").title(),
        height=height,
        template=PLOTLY_TEMPLATE,
        legend=dict(orientation="h", yanchor="bottom", y=1.02, xanchor="right", x=1),
        hovermode="x unified",
        margin=dict(l=60, r=20, t=60, b=60),
    )
    return fig


def kpi_comparison_bar(
    comparison_df: pd.DataFrame,
    kpi: str,
    title: str = "",
    baseline_id: str = "baseline",
    height: int = CHART_HEIGHT,
) -> go.Figure:
    """
    Create a bar chart comparing a KPI across scenarios.

    Args:
        comparison_df: Scenario comparison DataFrame (scenarios as index).
        kpi: KPI column to visualize.
        title: Chart title.
        baseline_id: Scenario to highlight as baseline.
        height: Chart height.

    Returns:
        Plotly Figure with color-coded scenario comparison bars.
    """
    if kpi not in comparison_df.columns:
        return go.Figure()

    df = comparison_df[[kpi]].copy().reset_index()
    df.columns = ["scenario", kpi]

    baseline_val = df.loc[df["scenario"] == baseline_id, kpi].values[0] if baseline_id in df["scenario"].values else 0

    colors = []
    for _, row in df.iterrows():
        if row["scenario"] == baseline_id:
            colors.append(CHART_COLORS["gray"])
        elif row[kpi] > baseline_val:
            colors.append(CHART_COLORS["secondary"])
        else:
            colors.append(CHART_COLORS["danger"])

    fig = go.Figure(go.Bar(
        x=df["scenario"],
        y=df[kpi],
        marker_color=colors,
        text=df[kpi].apply(lambda v: f"{v:,.1f}"),
        textposition="outside",
        hovertemplate="<b>%{x}</b><br>" + kpi.replace("_", " ").title() + ": %{y:,.2f}<extra></extra>",
    ))

    if baseline_val != 0:
        fig.add_hline(
            y=baseline_val,
            line_dash="dash",
            line_color=CHART_COLORS["accent"],
            annotation_text=f"Baseline: {baseline_val:,.1f}",
        )

    fig.update_layout(
        title=dict(text=title or f"{kpi.replace('_', ' ').title()} by Scenario", font=dict(size=16)),
        xaxis_title="Scenario",
        yaxis_title=kpi.replace("_", " ").title(),
        height=height,
        template=PLOTLY_TEMPLATE,
        showlegend=False,
        margin=dict(l=60, r=20, t=60, b=80),
    )
    return fig


def tornado_chart(
    tornado_data: Dict[str, Any],
    kpi: str = "revenue",
    title: str = "Sensitivity Tornado Chart",
    height: int = CHART_HEIGHT,
) -> go.Figure:
    """
    Create a tornado (horizontal bar) chart for sensitivity analysis.

    Args:
        tornado_data: Dictionary from SensitivityAnalyzer.run_oat_analysis()['tornado_data'].
        kpi: KPI to visualize.
        title: Chart title.
        height: Chart height.

    Returns:
        Plotly Figure with horizontal tornado bars.
    """
    if kpi not in tornado_data:
        return go.Figure()

    data = tornado_data[kpi]
    params = data.get("parameters", [])
    sensitivities = data.get("signed_sensitivity", [])

    if not params or not sensitivities:
        return go.Figure()

    colors = [CHART_COLORS["secondary"] if s > 0 else CHART_COLORS["danger"] for s in sensitivities]
    param_labels = [p.replace("_", " ").title() for p in params]

    fig = go.Figure(go.Bar(
        x=sensitivities,
        y=param_labels,
        orientation="h",
        marker_color=colors,
        text=[f"{s:+.1f}%" for s in sensitivities],
        textposition="outside",
        hovertemplate="<b>%{y}</b><br>Sensitivity: %{x:+.2f}%<extra></extra>",
    ))

    fig.add_vline(x=0, line_width=1, line_color="white", opacity=0.5)

    fig.update_layout(
        title=dict(text=title, font=dict(size=16)),
        xaxis_title="% Change in " + kpi.replace("_", " ").title() + " per 10% parameter change",
        yaxis_title="",
        height=height,
        template=PLOTLY_TEMPLATE,
        showlegend=False,
        margin=dict(l=150, r=60, t=60, b=60),
    )
    return fig


def feature_importance_chart(
    importance_df: pd.DataFrame,
    title: str = "Feature Importance",
    top_n: int = 15,
    height: int = CHART_HEIGHT,
) -> go.Figure:
    """
    Create a horizontal bar chart of feature importances.

    Args:
        importance_df: DataFrame with 'feature' and 'importance' columns.
        title: Chart title.
        top_n: Number of top features to show.
        height: Chart height.

    Returns:
        Plotly Figure with sorted feature importance bars.
    """
    if importance_df is None or importance_df.empty:
        return go.Figure()

    df = importance_df.head(top_n).copy()
    df["feature_label"] = df["feature"].str.replace("_", " ").str.title()
    df = df.sort_values("importance", ascending=True)

    n = len(df)
    colors = px.colors.sequential.Blues[max(1, 9 - n):][:n]

    fig = go.Figure(go.Bar(
        x=df["importance"],
        y=df["feature_label"],
        orientation="h",
        marker_color=colors,
        text=df["importance"].apply(lambda v: f"{v:.4f}"),
        textposition="outside",
        hovertemplate="<b>%{y}</b><br>Importance: %{x:.4f}<extra></extra>",
    ))

    fig.update_layout(
        title=dict(text=title, font=dict(size=16)),
        xaxis_title="Feature Importance",
        yaxis_title="",
        height=max(height, n * 25 + 100),
        template=PLOTLY_TEMPLATE,
        showlegend=False,
        margin=dict(l=180, r=80, t=60, b=40),
    )
    return fig


def monte_carlo_histogram(
    mc_results: Dict[str, Any],
    kpi: str = "revenue",
    title: str = "Monte Carlo Distribution",
    height: int = CHART_HEIGHT,
) -> go.Figure:
    """
    Create a histogram of Monte Carlo simulation outcomes.

    Args:
        mc_results: Output from MonteCarloSimulator.run().
        kpi: KPI distribution to visualize.
        title: Chart title.
        height: Chart height.

    Returns:
        Plotly Figure with distribution histogram and confidence interval markers.
    """
    distributions = mc_results.get("kpi_distributions", {})
    if kpi not in distributions:
        return go.Figure()

    values = np.array(distributions[kpi])
    stats = mc_results.get("statistics", {}).get(kpi, {})

    fig = go.Figure()

    fig.add_trace(go.Histogram(
        x=values,
        nbinsx=50,
        name="Simulated Outcomes",
        marker_color=CHART_COLORS["primary"],
        opacity=0.7,
        histnorm="probability density",
    ))

    ci_lower = stats.get("ci_lower", np.percentile(values, 2.5))
    ci_upper = stats.get("ci_upper", np.percentile(values, 97.5))
    mean_val = stats.get("mean", np.mean(values))

    fig.add_vline(x=mean_val, line_dash="solid", line_color=CHART_COLORS["accent"],
                  annotation_text=f"Mean: {mean_val:,.1f}", annotation_position="top right")
    fig.add_vline(x=ci_lower, line_dash="dash", line_color=CHART_COLORS["danger"],
                  annotation_text=f"P2.5: {ci_lower:,.1f}")
    fig.add_vline(x=ci_upper, line_dash="dash", line_color=CHART_COLORS["secondary"],
                  annotation_text=f"P97.5: {ci_upper:,.1f}")

    fig.update_layout(
        title=dict(text=title, font=dict(size=16)),
        xaxis_title=kpi.replace("_", " ").title(),
        yaxis_title="Probability Density",
        height=height,
        template=PLOTLY_TEMPLATE,
        showlegend=False,
        margin=dict(l=60, r=20, t=60, b=60),
    )
    return fig


def scenario_radar_chart(
    comparison_df: pd.DataFrame,
    kpis: List[str],
    title: str = "Scenario KPI Radar",
    height: int = 500,
) -> go.Figure:
    """
    Create a radar (spider) chart comparing scenarios across KPI dimensions.

    Args:
        comparison_df: Scenario comparison DataFrame.
        kpis: KPI columns to include in radar.
        title: Chart title.
        height: Chart height.

    Returns:
        Plotly Figure with radar chart.
    """
    available_kpis = [k for k in kpis if k in comparison_df.columns]
    if not available_kpis:
        return go.Figure()

    normalized = comparison_df[available_kpis].copy()
    for col in available_kpis:
        col_max = normalized[col].abs().max()
        if col_max > 0:
            normalized[col] = normalized[col] / col_max

    colors = list(CHART_COLORS.values())
    fig = go.Figure()

    for i, (scenario, row) in enumerate(normalized.iterrows()):
        values = row[available_kpis].tolist()
        values_closed = values + [values[0]]
        kpis_closed = available_kpis + [available_kpis[0]]

        fig.add_trace(go.Scatterpolar(
            r=values_closed,
            theta=[k.replace("_", " ").title() for k in kpis_closed],
            fill="toself",
            name=str(scenario).replace("_", " ").title(),
            line_color=colors[i % len(colors)],
            opacity=0.7,
        ))

    fig.update_layout(
        title=dict(text=title, font=dict(size=16)),
        polar=dict(
            radialaxis=dict(visible=True, range=[-0.1, 1.1]),
            bgcolor="rgba(0,0,0,0)",
        ),
        height=height,
        template=PLOTLY_TEMPLATE,
        legend=dict(orientation="h", yanchor="bottom", y=-0.2, xanchor="center", x=0.5),
        margin=dict(l=60, r=60, t=80, b=80),
    )
    return fig


def kpi_gauge(
    value: float,
    min_val: float,
    max_val: float,
    title: str,
    target: Optional[float] = None,
    higher_is_better: bool = True,
    height: int = 250,
) -> go.Figure:
    """
    Create a gauge chart for a single KPI.

    Args:
        value: Current KPI value.
        min_val: Minimum scale value.
        max_val: Maximum scale value.
        title: Chart title.
        target: Optional target line value.
        higher_is_better: Color logic direction.
        height: Chart height.

    Returns:
        Plotly Figure with gauge.
    """
    normalized = (value - min_val) / max(max_val - min_val, 1e-8)
    if higher_is_better:
        color = CHART_COLORS["secondary"] if normalized > 0.6 else (
            CHART_COLORS["accent"] if normalized > 0.3 else CHART_COLORS["danger"]
        )
    else:
        color = CHART_COLORS["secondary"] if normalized < 0.4 else (
            CHART_COLORS["accent"] if normalized < 0.7 else CHART_COLORS["danger"]
        )

    steps = [
        {"range": [min_val, min_val + (max_val - min_val) * 0.4], "color": "rgba(239,68,68,0.2)"},
        {"range": [min_val + (max_val - min_val) * 0.4, min_val + (max_val - min_val) * 0.7], "color": "rgba(245,158,11,0.2)"},
        {"range": [min_val + (max_val - min_val) * 0.7, max_val], "color": "rgba(16,185,129,0.2)"},
    ]

    threshold = dict(line=dict(color=CHART_COLORS["accent"], width=3), thickness=0.75, value=target) if target else None

    fig = go.Figure(go.Indicator(
        mode="gauge+number",
        value=value,
        title=dict(text=title, font=dict(size=14)),
        gauge=dict(
            axis=dict(range=[min_val, max_val], tickwidth=1),
            bar=dict(color=color),
            steps=steps,
            threshold=threshold,
        ),
        number=dict(font=dict(size=24)),
    ))

    fig.update_layout(
        height=height,
        template=PLOTLY_TEMPLATE,
        margin=dict(l=30, r=30, t=60, b=30),
    )
    return fig


def model_performance_chart(
    training_report: Dict[str, Any],
    height: int = CHART_HEIGHT,
) -> go.Figure:
    """
    Create a grouped bar chart of model performance metrics.

    Args:
        training_report: Dict from ModelTrainer.training_report.
        height: Chart height.

    Returns:
        Plotly Figure with model comparison bars.
    """
    metrics_to_show = ["test_rmse", "test_mae", "test_r2", "test_forecast_accuracy"]
    metric_labels = {"test_rmse": "RMSE", "test_mae": "MAE", "test_r2": "R²", "test_forecast_accuracy": "Accuracy"}

    models = []
    metric_values = {m: [] for m in metrics_to_show}

    for model_name, model_metrics in training_report.items():
        if not isinstance(model_metrics, dict):
            continue
        has_metrics = any(m in model_metrics for m in metrics_to_show)
        if not has_metrics:
            continue
        models.append(model_name.replace("_", " ").title())
        for metric in metrics_to_show:
            metric_values[metric].append(model_metrics.get(metric, 0))

    if not models:
        return go.Figure()

    fig = go.Figure()
    colors = list(CHART_COLORS.values())

    for i, metric in enumerate(metrics_to_show):
        if all(v == 0 for v in metric_values[metric]):
            continue
        fig.add_trace(go.Bar(
            name=metric_labels.get(metric, metric),
            x=models,
            y=metric_values[metric],
            marker_color=colors[i % len(colors)],
            text=[f"{v:.4f}" for v in metric_values[metric]],
            textposition="outside",
        ))

    fig.update_layout(
        title=dict(text="Model Performance Metrics", font=dict(size=16)),
        xaxis_title="Model",
        yaxis_title="Metric Value",
        height=height,
        template=PLOTLY_TEMPLATE,
        barmode="group",
        legend=dict(orientation="h", yanchor="bottom", y=1.02, xanchor="right", x=1),
        margin=dict(l=60, r=20, t=80, b=60),
    )
    return fig


def correlation_heatmap(
    df: pd.DataFrame,
    columns: Optional[List[str]] = None,
    title: str = "Feature Correlation Matrix",
    height: int = 500,
) -> go.Figure:
    """
    Create a correlation heatmap for selected columns.

    Args:
        df: DataFrame to compute correlations from.
        columns: Columns to include (defaults to numeric columns).
        title: Chart title.
        height: Chart height.

    Returns:
        Plotly Figure with annotated heatmap.
    """
    cols = columns or df.select_dtypes(include=[np.number]).columns.tolist()[:15]
    corr = df[cols].corr()

    fig = go.Figure(go.Heatmap(
        z=corr.values,
        x=[c.replace("_", " ").title() for c in corr.columns],
        y=[c.replace("_", " ").title() for c in corr.index],
        colorscale="RdBu",
        zmid=0,
        text=corr.values.round(2),
        texttemplate="%{text}",
        textfont=dict(size=9),
        hovertemplate="<b>%{x}</b> vs <b>%{y}</b><br>Correlation: %{z:.3f}<extra></extra>",
    ))

    fig.update_layout(
        title=dict(text=title, font=dict(size=16)),
        height=height,
        template=PLOTLY_TEMPLATE,
        margin=dict(l=100, r=20, t=60, b=100),
    )
    return fig
