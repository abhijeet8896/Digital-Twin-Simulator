"""
Demand prediction model for the Digital Twin Business Analytics System.

Trains an XGBoost (with RandomForest fallback) regressor to predict
daily demand based on price, promotions, marketing, and external factors.
"""

import logging
from typing import Dict, List, Optional, Tuple

import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestRegressor
from sklearn.model_selection import cross_val_score

from config.settings import get_config
from models.base_model import BaseModel

try:
    import xgboost as xgb
    XGBOOST_AVAILABLE = True
except ImportError:
    XGBOOST_AVAILABLE = False
    logging.warning("XGBoost not available, falling back to RandomForest")

logger = logging.getLogger(__name__)


class DemandPredictionModel(BaseModel):
    """
    Demand forecasting model using XGBoost or RandomForest.

    Predicts daily unit demand based on:
    - Price and discount levels
    - Promotion status and intensity
    - Marketing spend
    - Competitor pricing
    - Seasonal and holiday effects
    - Customer loyalty metrics
    - Macroeconomic indicators
    """

    def __init__(self) -> None:
        """Initialize the demand prediction model."""
        super().__init__(model_name="Demand Prediction Model", model_type="demand")
        self.config = get_config()
        self._model_backend = "xgboost" if XGBOOST_AVAILABLE else "random_forest"
        self._build_model()
        logger.info(f"DemandPredictionModel using backend: {self._model_backend}")

    def _build_model(self) -> None:
        """Build the underlying ML model with configured hyperparameters."""
        if XGBOOST_AVAILABLE:
            params = self.config.get("models", "xgboost_params", default={})
            self._model = xgb.XGBRegressor(
                n_estimators=params.get("n_estimators", 200),
                max_depth=params.get("max_depth", 6),
                learning_rate=params.get("learning_rate", 0.05),
                subsample=params.get("subsample", 0.8),
                colsample_bytree=params.get("colsample_bytree", 0.8),
                random_state=params.get("random_state", 42),
                tree_method="hist",
                eval_metric="rmse",
                verbosity=0,
            )
        else:
            params = self.config.get("models", "random_forest_params", default={})
            self._model = RandomForestRegressor(
                n_estimators=params.get("n_estimators", 150),
                max_depth=params.get("max_depth", 8),
                random_state=params.get("random_state", 42),
                n_jobs=-1,
            )

    def train(
        self,
        X_train: pd.DataFrame,
        y_train: pd.Series,
        X_val: Optional[pd.DataFrame] = None,
        y_val: Optional[pd.Series] = None,
    ) -> Dict:
        """
        Train the demand prediction model.

        Args:
            X_train: Training feature matrix.
            y_train: Training demand values.
            X_val: Optional validation feature matrix for early stopping.
            y_val: Optional validation demand values.

        Returns:
            Dictionary containing training and validation metrics.
        """
        logger.info(f"Training DemandPredictionModel: X_train={X_train.shape}")
        self._feature_names = list(X_train.columns)

        X_tr = X_train.fillna(0).replace([np.inf, -np.inf], 0)
        y_tr = y_train.fillna(0)

        if XGBOOST_AVAILABLE and X_val is not None and y_val is not None:
            X_v = X_val.fillna(0).replace([np.inf, -np.inf], 0)
            eval_set = [(X_tr, y_tr), (X_v, y_val)]
            self._model.fit(
                X_tr, y_tr,
                eval_set=eval_set,
                verbose=False,
            )
        else:
            self._model.fit(X_tr, y_tr)

        self._is_fitted = True

        train_metrics = self.evaluate(X_tr, y_tr, prefix="train")

        if X_val is not None and y_val is not None:
            X_v = X_val.fillna(0).replace([np.inf, -np.inf], 0)
            val_metrics = self.evaluate(X_v, y_val, prefix="val")
            train_metrics.update(val_metrics)

        cv_folds = self.config.get("models", "cv_folds", default=5)
        cv_scores = cross_val_score(
            self._build_cv_model(), X_tr, y_tr,
            cv=min(cv_folds, 5), scoring="r2", n_jobs=-1
        )
        train_metrics["cv_r2_mean"] = round(float(cv_scores.mean()), 4)
        train_metrics["cv_r2_std"] = round(float(cv_scores.std()), 4)

        self._training_metrics = train_metrics
        logger.info(f"DemandPredictionModel trained: {train_metrics}")
        return train_metrics

    def _build_cv_model(self):
        """Build a lightweight model for cross-validation."""
        if XGBOOST_AVAILABLE:
            return xgb.XGBRegressor(
                n_estimators=100, max_depth=4, learning_rate=0.1,
                random_state=42, verbosity=0, tree_method="hist"
            )
        return RandomForestRegressor(n_estimators=50, max_depth=6, random_state=42, n_jobs=-1)

    def predict(self, X: pd.DataFrame) -> np.ndarray:
        """
        Predict demand for the given feature matrix.

        Args:
            X: Feature matrix with the same columns as training data.

        Returns:
            Array of predicted demand values (clipped to non-negative).

        Raises:
            RuntimeError: If model has not been trained.
        """
        if not self._is_fitted:
            raise RuntimeError("Model must be trained before calling predict()")

        X_clean = X.reindex(columns=self._feature_names, fill_value=0)
        X_clean = X_clean.fillna(0).replace([np.inf, -np.inf], 0)

        predictions = self._model.predict(X_clean)
        return np.clip(predictions, 0, None)

    def predict_with_confidence(
        self,
        X: pd.DataFrame,
        n_iterations: int = 100,
    ) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
        """
        Generate predictions with confidence intervals using bootstrap.

        Args:
            X: Feature matrix for prediction.
            n_iterations: Number of bootstrap iterations.

        Returns:
            Tuple of (mean predictions, lower CI, upper CI).
        """
        base_preds = self.predict(X)
        noise_std = self._estimate_prediction_std(base_preds)

        rng = np.random.default_rng(42)
        bootstrap_preds = np.array([
            base_preds + rng.normal(0, noise_std, len(base_preds))
            for _ in range(n_iterations)
        ])

        lower = np.percentile(bootstrap_preds, 2.5, axis=0)
        upper = np.percentile(bootstrap_preds, 97.5, axis=0)

        return np.clip(base_preds, 0, None), np.clip(lower, 0, None), np.clip(upper, 0, None)

    def _estimate_prediction_std(self, predictions: np.ndarray) -> np.ndarray:
        """Estimate prediction standard deviation based on training error."""
        train_rmse = self._training_metrics.get("train_rmse", predictions.std() * 0.1)
        return np.full_like(predictions, fill_value=train_rmse * 0.5)
