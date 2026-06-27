"""
Statistical time-series forecasting model for the Digital Twin system.

Uses Facebook Prophet for multi-step-ahead demand forecasting with
holiday effects, seasonality decomposition, and trend change detection.
Falls back to statsmodels ExponentialSmoothing if Prophet is unavailable.
"""

import logging
from typing import Dict, List, Optional, Tuple, Union

import numpy as np
import pandas as pd

from config.settings import get_config

logger = logging.getLogger(__name__)

try:
    from prophet import Prophet
    PROPHET_AVAILABLE = True
except ImportError:
    PROPHET_AVAILABLE = False
    logger.warning("Prophet not available, using Exponential Smoothing fallback")

try:
    from statsmodels.tsa.holtwinters import ExponentialSmoothing
    from statsmodels.tsa.statespace.sarimax import SARIMAX
    STATSMODELS_AVAILABLE = True
except ImportError:
    STATSMODELS_AVAILABLE = False
    logger.warning("Statsmodels not available")


class StatisticalForecastingModel:
    """
    Multi-horizon time-series demand forecasting model.

    Primary implementation uses Facebook Prophet for its ability to handle:
    - Multiple seasonalities (weekly, yearly)
    - Holiday effects
    - Trend changepoints
    - Uncertainty intervals

    Falls back to Holt-Winters Exponential Smoothing when Prophet is unavailable.
    """

    def __init__(self) -> None:
        """Initialize the forecasting model with configuration."""
        self.config = get_config()
        self._model = None
        self._model_backend = "prophet" if PROPHET_AVAILABLE else "holtwinters"
        self._is_fitted = False
        self._last_date: Optional[pd.Timestamp] = None
        self._history: Optional[pd.DataFrame] = None
        self._forecast_df: Optional[pd.DataFrame] = None
        logger.info(f"StatisticalForecastingModel using backend: {self._model_backend}")

    def _build_prophet_holidays(self) -> pd.DataFrame:
        """
        Build a holiday DataFrame for Prophet covering major retail holidays.

        Returns:
            DataFrame with holiday name and date columns.
        """
        holidays = []
        for year in range(2020, 2028):
            holidays.extend([
                {"holiday": "christmas", "ds": f"{year}-12-25", "lower_window": -3, "upper_window": 1},
                {"holiday": "new_year", "ds": f"{year}-01-01", "lower_window": -1, "upper_window": 1},
                {"holiday": "black_friday", "ds": f"{year}-11-29" if year % 4 != 0 else f"{year}-11-28",
                 "lower_window": -1, "upper_window": 1},
                {"holiday": "thanksgiving", "ds": f"{year}-11-28" if year % 4 != 0 else f"{year}-11-27",
                 "lower_window": 0, "upper_window": 3},
                {"holiday": "easter_approx", "ds": f"{year}-04-09", "lower_window": -2, "upper_window": 1},
            ])

        holiday_df = pd.DataFrame(holidays)
        holiday_df["ds"] = pd.to_datetime(holiday_df["ds"])
        return holiday_df

    def train(
        self,
        df: pd.DataFrame,
        date_col: str = "date",
        target_col: str = "demand",
        regressors: Optional[List[str]] = None,
    ) -> Dict:
        """
        Train the forecasting model on historical time-series data.

        Args:
            df: Historical data with date and target columns.
            date_col: Name of the date column.
            target_col: Name of the target variable to forecast.
            regressors: Optional list of additional regressor column names (Prophet only).

        Returns:
            Dictionary of training metrics.
        """
        logger.info(f"Training StatisticalForecastingModel on {len(df)} observations")

        ts_df = df[[date_col, target_col]].copy()
        ts_df = ts_df.sort_values(date_col).dropna()
        ts_df = ts_df.rename(columns={date_col: "ds", target_col: "y"})
        ts_df["y"] = ts_df["y"].clip(lower=0)

        self._history = ts_df.copy()
        self._last_date = ts_df["ds"].max()

        if PROPHET_AVAILABLE:
            metrics = self._train_prophet(ts_df, df, regressors)
        elif STATSMODELS_AVAILABLE:
            metrics = self._train_holtwinters(ts_df)
        else:
            raise RuntimeError("Neither Prophet nor Statsmodels is available for forecasting")

        self._is_fitted = True
        logger.info(f"Forecasting model trained: {metrics}")
        return metrics

    def _train_prophet(
        self,
        ts_df: pd.DataFrame,
        original_df: pd.DataFrame,
        regressors: Optional[List[str]],
    ) -> Dict:
        """Train Prophet model."""
        prophet_params = self.config.get("models", "prophet_params", default={})
        holidays = self._build_prophet_holidays()

        self._model = Prophet(
            changepoint_prior_scale=prophet_params.get("changepoint_prior_scale", 0.05),
            seasonality_prior_scale=prophet_params.get("seasonality_prior_scale", 10),
            yearly_seasonality=prophet_params.get("yearly_seasonality", True),
            weekly_seasonality=prophet_params.get("weekly_seasonality", True),
            daily_seasonality=prophet_params.get("daily_seasonality", False),
            holidays=holidays,
            interval_width=0.95,
        )

        self._regressors = []
        if regressors:
            for reg in regressors:
                if reg in original_df.columns:
                    self._model.add_regressor(reg)
                    self._regressors.append(reg)
                    ts_df[reg] = original_df[reg].values[:len(ts_df)]

        self._model.fit(ts_df)

        fitted = self._model.predict(ts_df)
        y_true = ts_df["y"].values
        y_pred = np.clip(fitted["yhat"].values, 0, None)

        return self._compute_forecast_metrics(y_true, y_pred, prefix="train")

    def _train_holtwinters(self, ts_df: pd.DataFrame) -> Dict:
        """Train Holt-Winters Exponential Smoothing as fallback."""
        y = ts_df["y"].values

        self._model = ExponentialSmoothing(
            y,
            trend="add",
            seasonal="add",
            seasonal_periods=7,
            damped_trend=True,
        )
        self._hw_fit = self._model.fit(optimized=True, use_brute=False)
        self._model = self._hw_fit

        fitted_vals = self._hw_fit.fittedvalues
        return self._compute_forecast_metrics(y, fitted_vals, prefix="train")

    def forecast(
        self,
        horizon_days: int = 90,
        future_regressors: Optional[pd.DataFrame] = None,
    ) -> pd.DataFrame:
        """
        Generate multi-step-ahead forecasts.

        Args:
            horizon_days: Number of days to forecast ahead.
            future_regressors: DataFrame of future regressor values (Prophet only).

        Returns:
            DataFrame with date, forecast, lower_ci, upper_ci columns.
        """
        if not self._is_fitted:
            raise RuntimeError("Model must be trained before forecasting")

        if PROPHET_AVAILABLE and isinstance(self._model, Prophet):
            return self._forecast_prophet(horizon_days, future_regressors)
        else:
            return self._forecast_holtwinters(horizon_days)

    def _forecast_prophet(
        self,
        horizon_days: int,
        future_regressors: Optional[pd.DataFrame],
    ) -> pd.DataFrame:
        """Generate Prophet forecasts."""
        future = self._model.make_future_dataframe(periods=horizon_days, freq="D")

        if self._regressors and future_regressors is not None:
            for reg in self._regressors:
                if reg in future_regressors.columns:
                    future[reg] = np.concatenate([
                        self._history.get(reg, pd.Series(np.zeros(len(self._history)))).values,
                        future_regressors[reg].values[:horizon_days],
                    ])[:len(future)]
                else:
                    future[reg] = 0.0
        elif self._regressors:
            hist_mean = {reg: self._history.get(reg, pd.Series([0])).mean() for reg in self._regressors}
            for reg in self._regressors:
                future[reg] = hist_mean[reg]

        forecast = self._model.predict(future)
        forecast_future = forecast.tail(horizon_days)

        result = pd.DataFrame({
            "date": forecast_future["ds"].values,
            "forecast": np.clip(forecast_future["yhat"].values, 0, None),
            "lower_ci": np.clip(forecast_future["yhat_lower"].values, 0, None),
            "upper_ci": np.clip(forecast_future["yhat_upper"].values, 0, None),
            "trend": forecast_future["trend"].values,
        })

        self._forecast_df = result
        return result

    def _forecast_holtwinters(self, horizon_days: int) -> pd.DataFrame:
        """Generate Holt-Winters forecasts."""
        future_vals = self._model.forecast(horizon_days)
        future_vals = np.clip(future_vals, 0, None)

        std_dev = float(np.std(self._history["y"].values)) * 0.3
        future_dates = pd.date_range(
            start=self._last_date + pd.Timedelta(days=1),
            periods=horizon_days,
            freq="D",
        )

        result = pd.DataFrame({
            "date": future_dates,
            "forecast": future_vals,
            "lower_ci": np.clip(future_vals - 1.96 * std_dev, 0, None),
            "upper_ci": future_vals + 1.96 * std_dev,
            "trend": future_vals,
        })

        self._forecast_df = result
        return result

    def get_components(self) -> Optional[pd.DataFrame]:
        """
        Get forecast components (trend, seasonality) for visualization.

        Returns:
            DataFrame with component columns if using Prophet, else None.
        """
        if not self._is_fitted or not PROPHET_AVAILABLE:
            return None

        if not isinstance(self._model, Prophet):
            return None

        future = self._model.make_future_dataframe(periods=30)

        if hasattr(self, "_regressors") and self._regressors:
            for reg in self._regressors:
                future[reg] = 0.0

        components = self._model.predict(future)
        return components[["ds", "trend", "weekly", "yearly"]].copy() if "yearly" in components else \
               components[["ds", "trend", "weekly"]].copy()

    def _compute_forecast_metrics(
        self,
        y_true: np.ndarray,
        y_pred: np.ndarray,
        prefix: str,
    ) -> Dict:
        """Compute regression metrics for forecast evaluation."""
        from sklearn.metrics import mean_squared_error, mean_absolute_error, r2_score

        y_true = np.array(y_true)
        y_pred = np.clip(np.array(y_pred), 0, None)

        rmse = float(np.sqrt(mean_squared_error(y_true, y_pred)))
        mae = float(mean_absolute_error(y_true, y_pred))
        r2 = float(r2_score(y_true, y_pred))

        nonzero = y_true != 0
        mape = float(np.mean(np.abs((y_true[nonzero] - y_pred[nonzero]) / y_true[nonzero]))) if nonzero.sum() > 0 else 0.0

        return {
            f"{prefix}_rmse": round(rmse, 4),
            f"{prefix}_mae": round(mae, 4),
            f"{prefix}_mape": round(mape, 4),
            f"{prefix}_r2": round(r2, 4),
            f"{prefix}_forecast_accuracy": round(max(0, 1 - mape), 4),
        }

    @property
    def is_fitted(self) -> bool:
        """Return whether the model has been trained."""
        return self._is_fitted

    @property
    def forecast_data(self) -> Optional[pd.DataFrame]:
        """Return the most recent forecast DataFrame."""
        return self._forecast_df
