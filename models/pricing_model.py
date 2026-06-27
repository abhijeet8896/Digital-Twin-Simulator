"""
Pricing optimization model for the Digital Twin Business Analytics System.

Predicts revenue and identifies optimal price points using gradient boosting,
with price elasticity estimation and revenue curve analysis.
"""

import logging
from typing import Dict, List, Optional, Tuple

import numpy as np
import pandas as pd
from sklearn.ensemble import GradientBoostingRegressor, RandomForestRegressor

from config.settings import get_config
from models.base_model import BaseModel

try:
    import xgboost as xgb
    XGBOOST_AVAILABLE = True
except ImportError:
    XGBOOST_AVAILABLE = False

logger = logging.getLogger(__name__)


class PricingPredictionModel(BaseModel):
    """
    Revenue prediction and pricing optimization model.

    Predicts revenue as a function of price and business parameters,
    enabling optimal price discovery through sweep analysis and
    price elasticity estimation.
    """

    def __init__(self) -> None:
        """Initialize the pricing prediction model."""
        super().__init__(model_name="Pricing Prediction Model", model_type="pricing")
        self.config = get_config()
        self._build_model()

    def _build_model(self) -> None:
        """Build the revenue prediction model."""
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
                verbosity=0,
            )
        else:
            self._model = GradientBoostingRegressor(
                n_estimators=150,
                max_depth=5,
                learning_rate=0.05,
                subsample=0.8,
                random_state=42,
            )

    def train(
        self,
        X_train: pd.DataFrame,
        y_train: pd.Series,
        X_val: Optional[pd.DataFrame] = None,
        y_val: Optional[pd.Series] = None,
    ) -> Dict:
        """
        Train the revenue prediction model.

        Args:
            X_train: Training feature matrix.
            y_train: Training revenue values.
            X_val: Optional validation feature matrix.
            y_val: Optional validation revenue values.

        Returns:
            Training metrics dictionary.
        """
        logger.info(f"Training PricingPredictionModel: X_train={X_train.shape}")
        self._feature_names = list(X_train.columns)

        X_tr = X_train.fillna(0).replace([np.inf, -np.inf], 0)
        y_tr = np.clip(y_train.fillna(0), 0, None)

        if XGBOOST_AVAILABLE and X_val is not None:
            X_v = X_val.fillna(0).replace([np.inf, -np.inf], 0)
            self._model.fit(
                X_tr, y_tr,
                eval_set=[(X_tr, y_tr), (X_v, y_val)],
                verbose=False,
            )
        else:
            self._model.fit(X_tr, y_tr)

        self._is_fitted = True
        metrics = self.evaluate(X_tr, y_tr, prefix="train")

        if X_val is not None and y_val is not None:
            X_v = X_val.fillna(0).replace([np.inf, -np.inf], 0)
            val_metrics = self.evaluate(X_v, y_val, prefix="val")
            metrics.update(val_metrics)

        self._training_metrics = metrics
        logger.info(f"PricingPredictionModel trained: R²={metrics.get('train_r2', 'N/A')}")
        return metrics

    def predict(self, X: pd.DataFrame) -> np.ndarray:
        """
        Predict revenue for the given feature matrix.

        Args:
            X: Feature matrix.

        Returns:
            Array of predicted revenue values.
        """
        if not self._is_fitted:
            raise RuntimeError("Model must be trained before calling predict()")

        X_clean = X.reindex(columns=self._feature_names, fill_value=0)
        X_clean = X_clean.fillna(0).replace([np.inf, -np.inf], 0)
        return np.clip(self._model.predict(X_clean), 0, None)

    def find_optimal_price(
        self,
        base_features: pd.DataFrame,
        price_range: Tuple[float, float] = (10.0, 100.0),
        n_steps: int = 100,
        price_col: str = "price",
    ) -> Dict:
        """
        Sweep across price points to find revenue-maximizing price.

        Args:
            base_features: Single-row DataFrame with baseline feature values.
            price_range: (min_price, max_price) to sweep.
            n_steps: Number of price points to evaluate.
            price_col: Name of the price column.

        Returns:
            Dictionary with optimal_price, max_revenue, price_curve data.
        """
        if not self._is_fitted:
            raise RuntimeError("Model must be trained before price optimization")

        prices = np.linspace(price_range[0], price_range[1], n_steps)
        revenues = []

        for price in prices:
            features = base_features.copy()
            features[price_col] = price

            if "effective_price" in features.columns:
                discount = features.get("discount", pd.Series([0])).iloc[0]
                features["effective_price"] = price * (1 - discount)

            if "price_x_discount" in features.columns and "discount" in features.columns:
                features["price_x_discount"] = price * features["discount"].iloc[0]

            rev = self.predict(features)[0]
            revenues.append(rev)

        revenues = np.array(revenues)
        optimal_idx = np.argmax(revenues)

        return {
            "optimal_price": round(float(prices[optimal_idx]), 2),
            "max_revenue": round(float(revenues[optimal_idx]), 2),
            "price_curve": {
                "prices": prices.tolist(),
                "revenues": revenues.tolist(),
            },
        }

    def estimate_price_elasticity(
        self,
        base_features: pd.DataFrame,
        current_price: float,
        demand_model,
        price_col: str = "price",
    ) -> float:
        """
        Estimate point price elasticity at the current price level.

        Uses finite difference approximation with ±5% price perturbation.

        Args:
            base_features: Baseline feature DataFrame.
            current_price: Current price to compute elasticity at.
            demand_model: Fitted DemandPredictionModel instance.
            price_col: Name of price column in features.

        Returns:
            Estimated price elasticity coefficient (typically negative).
        """
        delta = 0.05

        features_up = base_features.copy()
        features_up[price_col] = current_price * (1 + delta)
        demand_up = demand_model.predict(features_up)[0]

        features_down = base_features.copy()
        features_down[price_col] = current_price * (1 - delta)
        demand_down = demand_model.predict(features_down)[0]

        base_demand = demand_model.predict(base_features)[0]

        if base_demand > 0 and current_price > 0:
            pct_demand_change = (demand_up - demand_down) / (2 * base_demand)
            pct_price_change = 2 * delta
            elasticity = pct_demand_change / pct_price_change
        else:
            elasticity = -1.5

        return round(float(np.clip(elasticity, -5.0, 0.0)), 4)
