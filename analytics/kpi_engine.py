"""
KPI computation and tracking engine for the Digital Twin Analytics System.

Computes, aggregates, and compares business KPIs across time periods,
scenarios, and simulation results.
"""

import logging
from typing import Any, Dict, List, Optional, Tuple

import numpy as np
import pandas as pd

from config.settings import get_config

logger = logging.getLogger(__name__)


class KPIEngine:
    """
    Computes and tracks business KPIs from raw data and simulation results.

    Provides:
    - Historical KPI computation from feature data
    - KPI target comparison and gap analysis
    - Period-over-period trend analysis
    - KPI aggregation at daily, weekly, monthly levels
    - Dashboard-ready KPI summaries
    """

    KPI_DEFINITIONS = {
        "revenue": {
            "label": "Revenue",
            "format": "currency",
            "higher_is_better": True,
            "unit": "$",
        },
        "profit": {
            "label": "Profit",
            "format": "currency",
            "higher_is_better": True,
            "unit": "$",
        },
        "demand": {
            "label": "Demand (Units)",
            "format": "number",
            "higher_is_better": True,
            "unit": "units",
        },
        "units_sold": {
            "label": "Units Sold",
            "format": "number",
            "higher_is_better": True,
            "unit": "units",
        },
        "customer_retention_rate": {
            "label": "Retention Rate",
            "format": "percent",
            "higher_is_better": True,
            "unit": "%",
        },
        "churn_rate": {
            "label": "Churn Rate",
            "format": "percent",
            "higher_is_better": False,
            "unit": "%",
        },
        "avg_order_value": {
            "label": "Avg Order Value",
            "format": "currency",
            "higher_is_better": True,
            "unit": "$",
        },
        "inventory_impact": {
            "label": "Inventory Impact",
            "format": "number",
            "higher_is_better": False,
            "unit": "index",
        },
        "roi": {
            "label": "Marketing ROI",
            "format": "number",
            "higher_is_better": True,
            "unit": "x",
        },
        "profit_margin": {
            "label": "Profit Margin",
            "format": "percent",
            "higher_is_better": True,
            "unit": "%",
        },
    }

    def __init__(self) -> None:
        """Initialize the KPI engine with configuration targets."""
        self.config = get_config()
        self._targets = self.config.kpis
        logger.info("KPIEngine initialized")

    def compute_historical_kpis(
        self,
        df: pd.DataFrame,
        period: str = "D",
    ) -> pd.DataFrame:
        """
        Compute KPIs from the historical feature dataset.

        Args:
            df: Feature-engineered DataFrame with date and KPI columns.
            period: Aggregation period ('D'=daily, 'W'=weekly, 'M'=monthly).

        Returns:
            DataFrame with KPI values aggregated to the specified period.
        """
        if "date" not in df.columns:
            return df

        df_ts = df.set_index("date")
        kpi_cols = [c for c in self.KPI_DEFINITIONS.keys() if c in df_ts.columns]

        if period == "D":
            kpi_df = df_ts[kpi_cols].copy()
        else:
            agg_dict = {col: "mean" for col in kpi_cols}
            for col in ["revenue", "profit", "demand", "units_sold"]:
                if col in kpi_cols:
                    agg_dict[col] = "sum"
            kpi_df = df_ts[kpi_cols].resample(period).agg(agg_dict)

        if "profit" in kpi_df.columns and "revenue" in kpi_df.columns:
            kpi_df["profit_margin"] = kpi_df["profit"] / kpi_df["revenue"].replace(0, np.nan)

        if "revenue" in kpi_df.columns and "marketing_spend" in df_ts.columns:
            if period != "D":
                marketing = df_ts["marketing_spend"].resample(period).sum()
            else:
                marketing = df_ts["marketing_spend"]
            kpi_df["roi"] = kpi_df["revenue"] / marketing.replace(0, np.nan)

        return kpi_df.reset_index()

    def compute_period_summary(
        self,
        df: pd.DataFrame,
        lookback_days: int = 30,
    ) -> Dict[str, Dict[str, Any]]:
        """
        Compute current period vs prior period KPI summary.

        Args:
            df: Historical DataFrame with date index.
            lookback_days: Days to include in current period.

        Returns:
            Dictionary mapping KPI names to summary dicts with value, change, trend.
        """
        if "date" not in df.columns:
            return {}

        df_sorted = df.sort_values("date")
        max_date = df_sorted["date"].max()
        current_start = max_date - pd.Timedelta(days=lookback_days)
        prior_start = current_start - pd.Timedelta(days=lookback_days)

        current = df_sorted[df_sorted["date"] > current_start]
        prior = df_sorted[(df_sorted["date"] > prior_start) & (df_sorted["date"] <= current_start)]

        summary = {}
        for kpi, meta in self.KPI_DEFINITIONS.items():
            if kpi not in df.columns:
                continue

            cur_val = float(current[kpi].mean()) if len(current) > 0 else 0
            pri_val = float(prior[kpi].mean()) if len(prior) > 0 else cur_val

            if meta["format"] in ("currency", "number") and kpi in ("revenue", "profit", "demand", "units_sold"):
                cur_val = float(current[kpi].sum()) if len(current) > 0 else 0
                pri_val = float(prior[kpi].sum()) if len(prior) > 0 else cur_val

            pct_change = ((cur_val - pri_val) / max(abs(pri_val), 1e-8)) * 100 if pri_val != 0 else 0

            summary[kpi] = {
                "current_value": round(cur_val, 2),
                "prior_value": round(pri_val, 2),
                "absolute_change": round(cur_val - pri_val, 2),
                "pct_change": round(pct_change, 2),
                "trend": "up" if pct_change > 0 else "down" if pct_change < 0 else "flat",
                "higher_is_better": meta["higher_is_better"],
                "is_improving": (pct_change > 0) == meta["higher_is_better"],
                "label": meta["label"],
                "format": meta["format"],
                "unit": meta["unit"],
            }

        return summary

    def compute_target_gaps(
        self,
        current_kpis: Dict[str, float],
    ) -> Dict[str, Dict[str, Any]]:
        """
        Compute gaps between current KPI values and configured targets.

        Args:
            current_kpis: Dictionary of current KPI values.

        Returns:
            Dictionary of target gap analysis per KPI.
        """
        target_mapping = {
            "revenue": ("revenue_target_growth", "growth_target"),
            "customer_retention_rate": ("customer_retention_min", "minimum"),
            "churn_rate": ("churn_rate_max", "maximum"),
            "roi": ("roi_minimum", "minimum"),
            "profit_margin": ("profit_margin_target", "target"),
        }

        gaps = {}
        for kpi, (config_key, gap_type) in target_mapping.items():
            if kpi not in current_kpis:
                continue

            target = self._targets.get(config_key)
            if target is None:
                continue

            current = current_kpis[kpi]
            meta = self.KPI_DEFINITIONS.get(kpi, {})
            higher_better = meta.get("higher_is_better", True)

            if gap_type == "growth_target":
                required = current * (1 + target)
                gap = current - required
                on_track = True
            elif gap_type == "minimum":
                gap = current - target
                on_track = current >= target
            elif gap_type == "maximum":
                gap = target - current
                on_track = current <= target
            else:
                gap = current - target
                on_track = gap >= 0

            gaps[kpi] = {
                "current": round(current, 4),
                "target": round(float(target), 4),
                "gap": round(float(gap), 4),
                "gap_pct": round(float(gap / max(abs(target), 1e-8) * 100), 2),
                "on_track": bool(on_track),
                "gap_type": gap_type,
                "label": meta.get("label", kpi),
            }

        return gaps

    def compute_model_accuracy_kpis(
        self,
        y_true: np.ndarray,
        y_pred: np.ndarray,
    ) -> Dict[str, float]:
        """
        Compute standard ML evaluation KPIs for model assessment.

        Args:
            y_true: True target values.
            y_pred: Model predicted values.

        Returns:
            Dictionary of forecast accuracy metrics.
        """
        from sklearn.metrics import mean_squared_error, mean_absolute_error, r2_score

        y_true = np.array(y_true)
        y_pred = np.array(y_pred)

        rmse = float(np.sqrt(mean_squared_error(y_true, y_pred)))
        mae = float(mean_absolute_error(y_true, y_pred))
        r2 = float(r2_score(y_true, y_pred))

        nonzero = y_true != 0
        mape = float(np.mean(np.abs((y_true[nonzero] - y_pred[nonzero]) / y_true[nonzero]))) if nonzero.sum() > 0 else 0.0

        return {
            "rmse": round(rmse, 4),
            "mae": round(mae, 4),
            "mape": round(mape, 4),
            "r2": round(r2, 4),
            "forecast_accuracy": round(max(0, 1 - mape), 4),
        }

    def aggregate_scenario_kpis(
        self,
        scenario_results: Dict[str, Dict[str, Any]],
        kpi_list: Optional[List[str]] = None,
    ) -> pd.DataFrame:
        """
        Aggregate KPI results across multiple scenarios into comparison DataFrame.

        Args:
            scenario_results: Dict mapping scenario names to KPI result dicts.
            kpi_list: KPIs to include (defaults to all defined KPIs).

        Returns:
            DataFrame with scenarios as rows and KPIs as columns.
        """
        kpis = kpi_list or list(self.KPI_DEFINITIONS.keys())
        rows = []

        for scenario_name, kpi_dict in scenario_results.items():
            row = {"scenario": scenario_name}
            for kpi in kpis:
                row[kpi] = round(float(kpi_dict.get(kpi, 0)), 4)
            rows.append(row)

        return pd.DataFrame(rows).set_index("scenario")

    def format_kpi_value(self, kpi: str, value: float) -> str:
        """
        Format a KPI value for display with appropriate units and precision.

        Args:
            kpi: KPI name.
            value: Raw numeric value.

        Returns:
            Formatted string representation.
        """
        meta = self.KPI_DEFINITIONS.get(kpi, {"format": "number", "unit": ""})
        fmt = meta.get("format", "number")

        if fmt == "currency":
            if abs(value) >= 1e6:
                return f"${value/1e6:.2f}M"
            elif abs(value) >= 1e3:
                return f"${value/1e3:.1f}K"
            else:
                return f"${value:.2f}"
        elif fmt == "percent":
            return f"{value * 100:.1f}%"
        else:
            if abs(value) >= 1e6:
                return f"{value/1e6:.2f}M"
            elif abs(value) >= 1e3:
                return f"{value/1e3:.1f}K"
            else:
                return f"{value:.2f}"
