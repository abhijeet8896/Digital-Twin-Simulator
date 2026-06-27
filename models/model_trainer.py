"""
Model training orchestrator for the Digital Twin system.

Coordinates training of all models (demand, pricing, customer, forecasting)
with evaluation, persistence, and comprehensive reporting.
"""

import logging
from pathlib import Path
from typing import Dict, Optional, Tuple

import joblib
import numpy as np
import pandas as pd

from config.settings import get_config
from models.demand_model import DemandPredictionModel
from models.pricing_model import PricingPredictionModel
from models.customer_model import CustomerBehaviorModel
from models.forecasting_model import StatisticalForecastingModel

logger = logging.getLogger(__name__)


class ModelTrainer:
    """
    Orchestrates training, evaluation, and persistence of all Digital Twin models.

    Manages the lifecycle of:
    - DemandPredictionModel: predicts unit demand
    - PricingPredictionModel: predicts revenue given price
    - CustomerBehaviorModel: predicts churn probability
    - StatisticalForecastingModel: time-series demand forecast
    """

    TARGET_COLUMNS = {
        "demand": "demand",
        "pricing": "revenue",
        "customer": "churn_rate",
    }

    def __init__(self) -> None:
        """Initialize the model trainer."""
        self.config = get_config()
        self._demand_model = DemandPredictionModel()
        self._pricing_model = PricingPredictionModel()
        self._customer_model = CustomerBehaviorModel()
        self._forecast_model = StatisticalForecastingModel()

        self._training_report: Dict = {}
        self._models_trained = False
        logger.info("ModelTrainer initialized")

    def train_all(
        self,
        feature_df: pd.DataFrame,
        save_models: bool = True,
    ) -> Dict:
        """
        Train all models on the provided feature-engineered dataset.

        Args:
            feature_df: Feature-engineered DataFrame from ETL pipeline.
            save_models: If True, persist trained models to disk.

        Returns:
            Dictionary containing metrics for all trained models.
        """
        logger.info("=" * 60)
        logger.info("Starting Model Training")
        logger.info("=" * 60)

        train_df, val_df, test_df = self._split_data(feature_df)

        all_metrics = {}

        logger.info("Training Demand Prediction Model...")
        demand_metrics = self._train_demand_model(train_df, val_df, test_df)
        all_metrics["demand"] = demand_metrics

        logger.info("Training Pricing Prediction Model...")
        pricing_metrics = self._train_pricing_model(train_df, val_df, test_df)
        all_metrics["pricing"] = pricing_metrics

        logger.info("Training Customer Behavior Model...")
        customer_metrics = self._train_customer_model(train_df, val_df, test_df)
        all_metrics["customer"] = customer_metrics

        logger.info("Training Statistical Forecasting Model...")
        forecast_metrics = self._train_forecast_model(feature_df)
        all_metrics["forecasting"] = forecast_metrics

        if save_models:
            self._save_all_models()

        self._training_report = all_metrics
        self._models_trained = True

        logger.info("=" * 60)
        logger.info("Model Training Complete")
        logger.info("=" * 60)

        return all_metrics

    def _split_data(
        self, df: pd.DataFrame
    ) -> Tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
        """Split feature DataFrame into train/val/test by time order."""
        df_sorted = df.sort_values("date").reset_index(drop=True)
        n = len(df_sorted)

        train_ratio = self.config.get("data", "train_split", default=0.8)
        val_ratio = self.config.get("data", "validation_split", default=0.1)

        train_end = int(n * train_ratio)
        val_end = int(n * (train_ratio + val_ratio))

        return (
            df_sorted.iloc[:train_end].copy(),
            df_sorted.iloc[train_end:val_end].copy(),
            df_sorted.iloc[val_end:].copy(),
        )

    def _get_feature_matrix(
        self, df: pd.DataFrame, target_col: str
    ) -> Tuple[pd.DataFrame, pd.Series]:
        """Extract X, y from a feature DataFrame for a given target."""
        exclude_cols = {
            "date", "demand", "revenue", "profit", "units_sold",
            "customer_retention_rate", "churn_rate", "roi",
            "avg_order_value", "inventory_impact", "is_anomaly",
            "holiday_multiplier",
        }
        feature_cols = [
            c for c in df.columns
            if c not in exclude_cols and pd.api.types.is_numeric_dtype(df[c])
        ]

        X = df[feature_cols].fillna(0).replace([np.inf, -np.inf], 0)
        y = df[target_col].fillna(0)
        return X, y

    def _train_demand_model(
        self,
        train_df: pd.DataFrame,
        val_df: pd.DataFrame,
        test_df: pd.DataFrame,
    ) -> Dict:
        """Train and evaluate the demand prediction model."""
        X_train, y_train = self._get_feature_matrix(train_df, "demand")
        X_val, y_val = self._get_feature_matrix(val_df, "demand")
        X_test, y_test = self._get_feature_matrix(test_df, "demand")

        train_metrics = self._demand_model.train(X_train, y_train, X_val, y_val)
        test_metrics = self._demand_model.evaluate(X_test, y_test, prefix="test")
        return {**train_metrics, **test_metrics}

    def _train_pricing_model(
        self,
        train_df: pd.DataFrame,
        val_df: pd.DataFrame,
        test_df: pd.DataFrame,
    ) -> Dict:
        """Train and evaluate the pricing prediction model."""
        X_train, y_train = self._get_feature_matrix(train_df, "revenue")
        X_val, y_val = self._get_feature_matrix(val_df, "revenue")
        X_test, y_test = self._get_feature_matrix(test_df, "revenue")

        train_metrics = self._pricing_model.train(X_train, y_train, X_val, y_val)
        test_metrics = self._pricing_model.evaluate(X_test, y_test, prefix="test")
        return {**train_metrics, **test_metrics}

    def _train_customer_model(
        self,
        train_df: pd.DataFrame,
        val_df: pd.DataFrame,
        test_df: pd.DataFrame,
    ) -> Dict:
        """Train and evaluate the customer behavior model."""
        X_train, y_train = self._get_feature_matrix(train_df, "churn_rate")
        X_val, y_val = self._get_feature_matrix(val_df, "churn_rate")
        X_test, y_test = self._get_feature_matrix(test_df, "churn_rate")

        train_metrics = self._customer_model.train(X_train, y_train, X_val, y_val)
        test_metrics = self._customer_model.evaluate(X_test, y_test, prefix="test")
        return {**train_metrics, **test_metrics}

    def _train_forecast_model(self, df: pd.DataFrame) -> Dict:
        """Train the statistical forecasting model on full history."""
        try:
            metrics = self._forecast_model.train(
                df,
                date_col="date",
                target_col="demand",
            )
            return metrics
        except Exception as e:
            logger.warning(f"Forecasting model training failed: {e}")
            return {"error": str(e)}

    def _save_all_models(self) -> None:
        """Persist all trained models to disk."""
        save_dir = self.config.get("models", "save_path", default="outputs/models")

        models_to_save = [
            self._demand_model,
            self._pricing_model,
        ]

        for model in models_to_save:
            if model.is_fitted:
                model.save(save_dir)

        churn_path = Path(save_dir) / "customer_model.joblib"
        if self._customer_model.is_fitted:
            joblib.dump(self._customer_model, churn_path)
            logger.info(f"Customer model saved: {churn_path}")

        forecast_path = Path(save_dir) / "forecast_model.joblib"
        if self._forecast_model.is_fitted:
            joblib.dump(self._forecast_model, forecast_path)
            logger.info(f"Forecast model saved: {forecast_path}")

    def load_all_models(self, save_dir: Optional[str] = None) -> None:
        """
        Load all previously trained models from disk.

        Args:
            save_dir: Directory containing saved model files.
        """
        save_dir = save_dir or self.config.get("models", "save_path", default="outputs/models")
        path = Path(save_dir)

        try:
            self._demand_model.load(save_dir)
            logger.info("Demand model loaded")
        except FileNotFoundError:
            logger.warning("Demand model not found on disk")

        try:
            self._pricing_model.load(save_dir)
            logger.info("Pricing model loaded")
        except FileNotFoundError:
            logger.warning("Pricing model not found on disk")

        churn_path = path / "customer_model.joblib"
        if churn_path.exists():
            self._customer_model = joblib.load(churn_path)
            logger.info("Customer model loaded")

        forecast_path = path / "forecast_model.joblib"
        if forecast_path.exists():
            self._forecast_model = joblib.load(forecast_path)
            logger.info("Forecast model loaded")

        self._models_trained = True

    @property
    def demand_model(self) -> DemandPredictionModel:
        """Return the demand prediction model."""
        return self._demand_model

    @property
    def pricing_model(self) -> PricingPredictionModel:
        """Return the pricing prediction model."""
        return self._pricing_model

    @property
    def customer_model(self) -> CustomerBehaviorModel:
        """Return the customer behavior model."""
        return self._customer_model

    @property
    def forecast_model(self) -> StatisticalForecastingModel:
        """Return the statistical forecasting model."""
        return self._forecast_model

    @property
    def training_report(self) -> Dict:
        """Return the full training metrics report."""
        return self._training_report.copy()

    @property
    def models_trained(self) -> bool:
        """Return whether all models have been trained."""
        return self._models_trained
