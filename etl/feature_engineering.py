"""
Feature engineering module for the Digital Twin ETL pipeline.

Creates lag features, rolling statistics, interaction terms, and
business-context features that enhance model predictive power.
"""

import logging
from typing import Dict, List, Optional, Tuple

import numpy as np
import pandas as pd
from sklearn.preprocessing import StandardScaler, MinMaxScaler

from config.settings import get_config

logger = logging.getLogger(__name__)


class FeatureEngineer:
    """
    Comprehensive feature engineering for retail business time-series data.

    Creates temporal features, rolling aggregates, lag variables,
    interaction terms, and scaled feature sets for model training.
    """

    LAG_PERIODS = [1, 3, 7, 14, 30]
    ROLLING_WINDOWS = [7, 14, 30]

    INTERACTION_PAIRS = [
        ("price", "discount"),
        ("price", "promotion"),
        ("marketing_spend", "promotion"),
        ("discount", "is_holiday"),
        ("price", "competitor_price_ratio"),
    ]

    def __init__(self) -> None:
        """Initialize the feature engineer with scalers."""
        self.config = get_config()
        self._feature_scaler = StandardScaler()
        self._target_scaler = MinMaxScaler()
        self._fitted = False
        self._feature_names: List[str] = []
        logger.info("FeatureEngineer initialized")

    def engineer_features(
        self,
        df: pd.DataFrame,
        fit_scalers: bool = True,
        target_col: str = "demand",
    ) -> pd.DataFrame:
        """
        Run the complete feature engineering pipeline.

        Args:
            df: Cleaned input DataFrame.
            fit_scalers: If True, fit scalers on this data (for training).
            target_col: Name of the target column for reference.

        Returns:
            DataFrame with all engineered features added.
        """
        logger.info(f"Starting feature engineering: {df.shape}")
        df = df.copy()

        df = self._add_temporal_features(df)
        df = self._add_lag_features(df, target_col)
        df = self._add_rolling_features(df, target_col)
        df = self._add_interaction_features(df)
        df = self._add_business_features(df)
        df = self._add_trend_features(df, target_col)

        df = df.dropna().reset_index(drop=True)

        self._feature_names = self._get_model_feature_names(df)
        logger.info(f"Feature engineering complete: {df.shape}, {len(self._feature_names)} model features")
        return df

    def _add_temporal_features(self, df: pd.DataFrame) -> pd.DataFrame:
        """
        Add calendar-based temporal features.

        Args:
            df: Input DataFrame with 'date' column.

        Returns:
            DataFrame with temporal features added.
        """
        if "date" not in df.columns:
            return df

        df["day_of_week"] = df["date"].dt.dayofweek
        df["day_of_month"] = df["date"].dt.day
        df["month"] = df["date"].dt.month
        df["quarter"] = df["date"].dt.quarter
        df["week_of_year"] = df["date"].dt.isocalendar().week.astype(int)
        df["year"] = df["date"].dt.year
        df["is_weekend"] = (df["day_of_week"] >= 5).astype(int)
        df["is_month_start"] = df["date"].dt.is_month_start.astype(int)
        df["is_month_end"] = df["date"].dt.is_month_end.astype(int)
        df["is_quarter_end"] = df["date"].dt.is_quarter_end.astype(int)

        df["day_of_year"] = df["date"].dt.dayofyear
        df["sin_day_of_year"] = np.sin(2 * np.pi * df["day_of_year"] / 365.25)
        df["cos_day_of_year"] = np.cos(2 * np.pi * df["day_of_year"] / 365.25)
        df["sin_day_of_week"] = np.sin(2 * np.pi * df["day_of_week"] / 7)
        df["cos_day_of_week"] = np.cos(2 * np.pi * df["day_of_week"] / 7)
        df["sin_month"] = np.sin(2 * np.pi * df["month"] / 12)
        df["cos_month"] = np.cos(2 * np.pi * df["month"] / 12)

        return df

    def _add_lag_features(self, df: pd.DataFrame, col: str) -> pd.DataFrame:
        """
        Add lagged values of the target variable and key business metrics.

        Args:
            df: Input DataFrame.
            col: Primary column to create lags for.

        Returns:
            DataFrame with lag features added.
        """
        lag_targets = [col]
        if "revenue" in df.columns and col != "revenue":
            lag_targets.append("revenue")
        if "price" in df.columns and col != "price":
            lag_targets.append("price")

        for target in lag_targets:
            if target not in df.columns:
                continue
            for lag in self.LAG_PERIODS:
                df[f"{target}_lag_{lag}d"] = df[target].shift(lag)

        for lag in self.LAG_PERIODS:
            if "price" in df.columns and "competitor_price" in df.columns:
                df[f"price_gap_lag_{lag}d"] = (
                    df["price"] - df["competitor_price"]
                ).shift(lag)

        return df

    def _add_rolling_features(self, df: pd.DataFrame, col: str) -> pd.DataFrame:
        """
        Add rolling mean, std, and min/max features.

        Args:
            df: Input DataFrame.
            col: Column to compute rolling statistics for.

        Returns:
            DataFrame with rolling features added.
        """
        rolling_targets = [col]
        additional = ["revenue", "price", "marketing_spend"]
        rolling_targets.extend([c for c in additional if c in df.columns and c != col])

        for target in rolling_targets:
            if target not in df.columns:
                continue
            for window in self.ROLLING_WINDOWS:
                df[f"{target}_rolling_mean_{window}d"] = (
                    df[target].rolling(window, min_periods=1).mean()
                )
                df[f"{target}_rolling_std_{window}d"] = (
                    df[target].rolling(window, min_periods=1).std().fillna(0)
                )
                df[f"{target}_rolling_max_{window}d"] = (
                    df[target].rolling(window, min_periods=1).max()
                )
                df[f"{target}_rolling_min_{window}d"] = (
                    df[target].rolling(window, min_periods=1).min()
                )

        if col in df.columns:
            df[f"{col}_trend_7d"] = (
                df[f"{col}_rolling_mean_7d"] / (df[f"{col}_rolling_mean_30d"] + 1e-8)
            )

        return df

    def _add_interaction_features(self, df: pd.DataFrame) -> pd.DataFrame:
        """
        Add multiplicative and ratio interaction features between key business variables.

        Args:
            df: Input DataFrame.

        Returns:
            DataFrame with interaction features added.
        """
        for col1, col2 in self.INTERACTION_PAIRS:
            if col1 in df.columns and col2 in df.columns:
                df[f"{col1}_x_{col2}"] = df[col1] * df[col2]

        if "price" in df.columns and "discount" in df.columns:
            df["effective_price"] = df["price"] * (1 - df["discount"])
        if "promotion" in df.columns and "is_holiday" in df.columns:
            df["promo_holiday_combo"] = df["promotion"] * df["is_holiday"]
        if "price" in df.columns and "competitor_price" in df.columns:
            df["price_gap"] = df["price"] - df["competitor_price"]
            df["price_premium_pct"] = (df["price"] - df["competitor_price"]) / (
                df["competitor_price"] + 1e-8
            )
        if "marketing_spend" in df.columns and "promotion" in df.columns:
            df["total_promotion_spend"] = df["marketing_spend"] * (1 + df["promotion"])

        if "discount" in df.columns and "promotion" in df.columns:
            df["discount_intensity"] = df["discount"] * (1 + df["promotion"])

        return df

    def _add_business_features(self, df: pd.DataFrame) -> pd.DataFrame:
        """
        Add higher-level business context features derived from raw data.

        Args:
            df: Input DataFrame.

        Returns:
            DataFrame with business context features added.
        """
        if "marketing_spend" in df.columns and "revenue" in df.columns:
            df["marketing_efficiency"] = df["revenue"] / (df["marketing_spend"] + 1e-8)

        if "profit" in df.columns and "revenue" in df.columns:
            df["profit_margin"] = df["profit"] / (df["revenue"] + 1e-8)

        if "loyalty_rewards" in df.columns:
            df["loyalty_momentum"] = df["loyalty_rewards"].rolling(14, min_periods=1).mean()

        if "inflation_rate" in df.columns:
            df["inflation_adjusted_price"] = (
                df["price"] / (1 + df["inflation_rate"])
                if "price" in df.columns
                else df["inflation_rate"]
            )

        if "promotion" in df.columns:
            df["promotion_streak"] = (
                df["promotion"]
                .groupby((df["promotion"] != df["promotion"].shift()).cumsum())
                .cumsum()
                .where(df["promotion"] == 1, 0)
            )
            df["promotion_fatigue"] = np.log1p(df["promotion_streak"]) * df["promotion"]

        if "price" in df.columns:
            reference_price = df["price"].rolling(30, min_periods=1).mean()
            df["price_position"] = (df["price"] - reference_price) / (reference_price + 1e-8)

        return df

    def _add_trend_features(self, df: pd.DataFrame, col: str) -> pd.DataFrame:
        """
        Add momentum and trend change features.

        Args:
            df: Input DataFrame.
            col: Column to compute trends for.

        Returns:
            DataFrame with trend features added.
        """
        if col not in df.columns:
            return df

        df[f"{col}_pct_change_1d"] = df[col].pct_change(1).replace([np.inf, -np.inf], 0).fillna(0)
        df[f"{col}_pct_change_7d"] = df[col].pct_change(7).replace([np.inf, -np.inf], 0).fillna(0)

        ma_short = df[col].rolling(7, min_periods=1).mean()
        ma_long = df[col].rolling(30, min_periods=1).mean()
        df[f"{col}_ma_cross"] = (ma_short - ma_long) / (ma_long + 1e-8)

        return df

    def get_feature_matrix(
        self, df: pd.DataFrame, target_col: str = "demand"
    ) -> Tuple[pd.DataFrame, pd.Series]:
        """
        Extract feature matrix and target vector for model training.

        Args:
            df: Feature-engineered DataFrame.
            target_col: Name of the target column.

        Returns:
            Tuple of (feature DataFrame X, target Series y).
        """
        feature_cols = self._get_model_feature_names(df)
        exclude_targets = ["demand", "revenue", "profit", "units_sold",
                           "customer_retention_rate", "churn_rate", "roi",
                           "avg_order_value", "inventory_impact", "date",
                           "is_anomaly", "holiday_multiplier"]

        feature_cols = [c for c in feature_cols if c not in exclude_targets and c != target_col]

        X = df[feature_cols].copy()
        y = df[target_col].copy()

        X = X.replace([np.inf, -np.inf], 0).fillna(0)

        return X, y

    def _get_model_feature_names(self, df: pd.DataFrame) -> List[str]:
        """Get the list of numeric feature column names."""
        non_feature = {"date", "is_anomaly", "holiday_multiplier"}
        return [
            col for col in df.columns
            if col not in non_feature and pd.api.types.is_numeric_dtype(df[col])
        ]

    def fit_transform_scalers(
        self,
        X_train: pd.DataFrame,
        y_train: pd.Series,
    ) -> Tuple[np.ndarray, np.ndarray]:
        """
        Fit scalers on training data and transform.

        Args:
            X_train: Training feature matrix.
            y_train: Training target series.

        Returns:
            Tuple of (scaled X_train array, scaled y_train array).
        """
        X_scaled = self._feature_scaler.fit_transform(X_train)
        y_scaled = self._target_scaler.fit_transform(y_train.values.reshape(-1, 1)).ravel()
        self._fitted = True
        return X_scaled, y_scaled

    def transform_features(self, X: pd.DataFrame) -> np.ndarray:
        """
        Transform features using fitted scaler.

        Args:
            X: Feature matrix to transform.

        Returns:
            Scaled feature array.

        Raises:
            RuntimeError: If scalers have not been fitted.
        """
        if not self._fitted:
            raise RuntimeError("Scalers must be fitted before calling transform_features()")
        return self._feature_scaler.transform(X)

    def inverse_transform_target(self, y_scaled: np.ndarray) -> np.ndarray:
        """
        Inverse transform scaled target values.

        Args:
            y_scaled: Scaled target values.

        Returns:
            Original-scale target values.
        """
        return self._target_scaler.inverse_transform(y_scaled.reshape(-1, 1)).ravel()

    @property
    def feature_names(self) -> List[str]:
        """Return the list of engineered feature names."""
        return self._feature_names.copy()
