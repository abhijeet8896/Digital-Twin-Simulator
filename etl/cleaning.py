"""
Data cleaning module for the Digital Twin ETL pipeline.

Handles outlier detection and removal, missing value imputation,
data consistency checks, and normalization preparation.
"""

import logging
from typing import Dict, List, Optional, Tuple

import numpy as np
import pandas as pd
from scipy import stats

from config.settings import get_config

logger = logging.getLogger(__name__)


class DataCleaner:
    """
    Comprehensive data cleaning pipeline for retail business data.

    Implements outlier detection using IQR and Z-score methods,
    multiple missing value imputation strategies, and business rule
    consistency validation.
    """

    OUTLIER_SENSITIVE_COLUMNS = [
        "demand", "revenue", "profit", "price", "marketing_spend",
        "avg_order_value", "inventory_impact",
    ]

    BOUNDED_COLUMNS = {
        "discount": (0.0, 1.0),
        "promotion": (0, 1),
        "is_holiday": (0, 1),
        "customer_retention_rate": (0.0, 1.0),
        "churn_rate": (0.0, 1.0),
        "inflation_rate": (-0.05, 0.20),
        "price_elasticity_index": (0.0, 10.0),
    }

    def __init__(self) -> None:
        """Initialize the data cleaner with configuration settings."""
        self.config = get_config()
        self._cleaning_report: Dict = {}
        logger.info("DataCleaner initialized")

    def clean(self, df: pd.DataFrame) -> pd.DataFrame:
        """
        Run the complete cleaning pipeline on input data.

        Args:
            df: Raw input DataFrame.

        Returns:
            Cleaned DataFrame ready for feature engineering.
        """
        logger.info(f"Starting data cleaning pipeline: {df.shape}")
        original_rows = len(df)

        df = df.copy()
        df = self._sort_by_date(df)
        df = self._remove_duplicates(df)
        df = self._enforce_bounds(df)
        df, outlier_report = self._handle_outliers(df)
        df = self._impute_missing_values(df)
        df = self._validate_consistency(df)

        self._cleaning_report = {
            "original_rows": original_rows,
            "cleaned_rows": len(df),
            "rows_removed": original_rows - len(df),
            "outliers": outlier_report,
        }

        logger.info(
            f"Cleaning complete: {original_rows} -> {len(df)} rows "
            f"({original_rows - len(df)} removed)"
        )
        return df

    def _sort_by_date(self, df: pd.DataFrame) -> pd.DataFrame:
        """Sort DataFrame by date column."""
        if "date" in df.columns:
            df = df.sort_values("date").reset_index(drop=True)
        return df

    def _remove_duplicates(self, df: pd.DataFrame) -> pd.DataFrame:
        """
        Remove duplicate rows, keeping the last occurrence.

        Args:
            df: Input DataFrame.

        Returns:
            DataFrame with duplicates removed.
        """
        n_before = len(df)

        if "date" in df.columns:
            df = df.drop_duplicates(subset=["date"], keep="last")
        else:
            df = df.drop_duplicates(keep="last")

        n_removed = n_before - len(df)
        if n_removed > 0:
            logger.warning(f"Removed {n_removed} duplicate rows")
        return df.reset_index(drop=True)

    def _enforce_bounds(self, df: pd.DataFrame) -> pd.DataFrame:
        """
        Clip column values to valid business bounds.

        Args:
            df: Input DataFrame.

        Returns:
            DataFrame with values clipped to valid ranges.
        """
        for col, (lower, upper) in self.BOUNDED_COLUMNS.items():
            if col in df.columns:
                out_of_bounds = ((df[col] < lower) | (df[col] > upper)).sum()
                if out_of_bounds > 0:
                    logger.debug(f"Clipping {out_of_bounds} out-of-bounds values in '{col}'")
                df[col] = df[col].clip(lower=lower, upper=upper)

        if "price" in df.columns:
            df["price"] = df["price"].clip(lower=0.01)
        if "demand" in df.columns:
            df["demand"] = df["demand"].clip(lower=0)
        if "marketing_spend" in df.columns:
            df["marketing_spend"] = df["marketing_spend"].clip(lower=0)

        return df

    def _handle_outliers(
        self, df: pd.DataFrame
    ) -> Tuple[pd.DataFrame, Dict]:
        """
        Detect and cap outliers using IQR-based Winsorization.

        Rather than removing outliers (which would break time-series continuity),
        values beyond the IQR fence are capped at the fence boundaries.

        Args:
            df: Input DataFrame.

        Returns:
            Tuple of (cleaned DataFrame, outlier report dictionary).
        """
        method = self.config.get("etl", "outlier_method", default="iqr")
        threshold = self.config.get("etl", "outlier_threshold", default=3.0)

        outlier_report = {}

        for col in self.OUTLIER_SENSITIVE_COLUMNS:
            if col not in df.columns:
                continue

            series = df[col].dropna()

            if method == "iqr":
                q1 = series.quantile(0.25)
                q3 = series.quantile(0.75)
                iqr = q3 - q1
                lower_fence = q1 - 1.5 * iqr
                upper_fence = q3 + 1.5 * iqr
            elif method == "zscore":
                mean = series.mean()
                std = series.std()
                lower_fence = mean - threshold * std
                upper_fence = mean + threshold * std
            else:
                continue

            n_lower = (df[col] < lower_fence).sum()
            n_upper = (df[col] > upper_fence).sum()
            n_total = n_lower + n_upper

            if n_total > 0:
                df[col] = df[col].clip(lower=lower_fence, upper=upper_fence)
                outlier_report[col] = {
                    "n_outliers": int(n_total),
                    "n_lower": int(n_lower),
                    "n_upper": int(n_upper),
                    "lower_fence": round(float(lower_fence), 4),
                    "upper_fence": round(float(upper_fence), 4),
                }
                logger.debug(f"Capped {n_total} outliers in '{col}'")

        return df, outlier_report

    def _impute_missing_values(self, df: pd.DataFrame) -> pd.DataFrame:
        """
        Impute missing values using time-appropriate strategies.

        Time-series columns use linear interpolation; categorical/binary
        columns use forward-fill followed by backward-fill.

        Args:
            df: Input DataFrame.

        Returns:
            DataFrame with missing values imputed.
        """
        strategy = self.config.get("etl", "missing_strategy", default="interpolate")

        numeric_cols = df.select_dtypes(include=[np.number]).columns.tolist()
        binary_cols = ["promotion", "is_holiday"]

        for col in binary_cols:
            if col in df.columns and df[col].isnull().any():
                df[col] = df[col].fillna(0).astype(int)

        time_series_cols = [c for c in numeric_cols if c not in binary_cols]

        for col in time_series_cols:
            if col in df.columns and df[col].isnull().any():
                n_missing = df[col].isnull().sum()
                if strategy == "interpolate":
                    df[col] = df[col].interpolate(method="linear", limit_direction="both")
                elif strategy == "forward_fill":
                    df[col] = df[col].fillna(method="ffill").fillna(method="bfill")
                elif strategy == "mean":
                    df[col] = df[col].fillna(df[col].mean())

                remaining = df[col].isnull().sum()
                if remaining > 0:
                    df[col] = df[col].fillna(df[col].median())

                logger.debug(f"Imputed {n_missing} missing values in '{col}'")

        return df

    def _validate_consistency(self, df: pd.DataFrame) -> pd.DataFrame:
        """
        Enforce business logic consistency across related columns.

        Ensures that derived columns are consistent with their source columns
        and flags/fixes logical contradictions.

        Args:
            df: Input DataFrame.

        Returns:
            DataFrame with consistent business logic.
        """
        if "customer_retention_rate" in df.columns and "churn_rate" in df.columns:
            inconsistent = (
                (df["customer_retention_rate"] + df["churn_rate"] - 1.0).abs() > 0.05
            ).sum()
            if inconsistent > 0:
                logger.debug(f"Fixing {inconsistent} retention/churn inconsistencies")
                df["churn_rate"] = 1.0 - df["customer_retention_rate"]

        if "revenue" in df.columns and "profit" in df.columns:
            negative_profit_excessive = (
                df["profit"] < df["revenue"] * (-0.5)
            ).sum()
            if negative_profit_excessive > 0:
                logger.debug(f"Capping {negative_profit_excessive} excessive negative profit rows")
                min_profit = df["revenue"] * (-0.50)
                df["profit"] = df["profit"].clip(lower=min_profit)

        if "price" in df.columns and "discount" in df.columns and "demand" in df.columns:
            zero_price_nonzero_demand = (
                (df["price"] <= 0) & (df["demand"] > 0)
            ).sum()
            if zero_price_nonzero_demand > 0:
                logger.warning(
                    f"Found {zero_price_nonzero_demand} rows with zero price but positive demand"
                )

        if "units_sold" in df.columns and "demand" in df.columns:
            df["units_sold"] = df["units_sold"].clip(upper=df["demand"])

        return df

    def get_cleaning_report(self) -> Dict:
        """
        Return the cleaning report from the last cleaning run.

        Returns:
            Dictionary containing cleaning operation statistics.
        """
        return self._cleaning_report.copy()

    def detect_anomalies(
        self, df: pd.DataFrame, columns: Optional[List[str]] = None
    ) -> pd.DataFrame:
        """
        Detect statistical anomalies in the dataset using Z-scores.

        Args:
            df: Input DataFrame.
            columns: Columns to check for anomalies. Defaults to sensitive columns.

        Returns:
            DataFrame with an 'is_anomaly' column added.
        """
        cols = columns or self.OUTLIER_SENSITIVE_COLUMNS
        cols = [c for c in cols if c in df.columns]

        df = df.copy()
        anomaly_flags = pd.Series(False, index=df.index)

        for col in cols:
            series = df[col].dropna()
            z_scores = np.abs(stats.zscore(series))
            high_z = z_scores > 3.0
            anomaly_flags.loc[series.index[high_z]] = True

        df["is_anomaly"] = anomaly_flags.astype(int)
        n_anomalies = anomaly_flags.sum()
        logger.info(f"Anomaly detection: {n_anomalies} anomalous rows identified")
        return df
