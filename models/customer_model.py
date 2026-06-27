"""
Customer behavior prediction model for the Digital Twin system.

Predicts customer churn probability and retention rates using
RandomForest classification with SHAP-compatible feature outputs.
"""

import logging
from typing import Dict, List, Optional, Tuple

import numpy as np
import pandas as pd
from sklearn.calibration import CalibratedClassifierCV
from sklearn.ensemble import RandomForestClassifier, GradientBoostingClassifier
from sklearn.metrics import (
    accuracy_score, classification_report, roc_auc_score, f1_score,
)

from config.settings import get_config
from models.base_model import BaseModel

logger = logging.getLogger(__name__)


class CustomerBehaviorModel(BaseModel):
    """
    Customer churn prediction model using RandomForest classifier.

    Predicts the probability of customer churn on each day based on
    pricing pressure, loyalty metrics, promotion effectiveness, and
    competitive positioning.
    """

    def __init__(self) -> None:
        """Initialize the customer behavior model."""
        super().__init__(
            model_name="Customer Behavior Model",
            model_type="customer"
        )
        self.config = get_config()
        self._churn_threshold = 0.5
        self._build_model()

    def _build_model(self) -> None:
        """Build the churn classification model with calibration."""
        params = self.config.get("models", "random_forest_params", default={})
        base_clf = RandomForestClassifier(
            n_estimators=params.get("n_estimators", 150),
            max_depth=params.get("max_depth", 8),
            min_samples_leaf=5,
            class_weight="balanced",
            random_state=params.get("random_state", 42),
            n_jobs=-1,
        )
        self._model = CalibratedClassifierCV(base_clf, method="isotonic", cv=3)

    def _create_churn_labels(self, df_or_series) -> np.ndarray:
        """
        Create binary churn labels from churn_rate column.

        Uses the median churn rate as the threshold: days with above-median
        churn are labeled as churn events.

        Args:
            df_or_series: DataFrame or Series containing churn_rate values.

        Returns:
            Binary array of churn labels (1=churn, 0=no churn).
        """
        if isinstance(df_or_series, pd.DataFrame):
            if "churn_rate" in df_or_series.columns:
                churn_rates = df_or_series["churn_rate"].values
            else:
                raise ValueError("DataFrame must contain 'churn_rate' column")
        else:
            churn_rates = np.array(df_or_series)

        threshold = np.median(churn_rates)
        return (churn_rates > threshold).astype(int)

    def train(
        self,
        X_train: pd.DataFrame,
        y_train: pd.Series,
        X_val: Optional[pd.DataFrame] = None,
        y_val: Optional[pd.Series] = None,
    ) -> Dict:
        """
        Train the churn prediction model.

        The y_train series is treated as churn_rate values and binarized
        using the median as threshold.

        Args:
            X_train: Training feature matrix.
            y_train: Churn rate values (continuous, will be binarized).
            X_val: Optional validation feature matrix.
            y_val: Optional validation churn rates.

        Returns:
            Dictionary of training metrics.
        """
        logger.info(f"Training CustomerBehaviorModel: X_train={X_train.shape}")
        self._feature_names = list(X_train.columns)

        X_tr = X_train.fillna(0).replace([np.inf, -np.inf], 0)
        y_binary = self._create_churn_labels(y_train)

        self._churn_threshold = float(np.median(y_train))

        self._model.fit(X_tr, y_binary)
        self._is_fitted = True

        y_pred_proba = self._model.predict_proba(X_tr)[:, 1]
        y_pred_binary = (y_pred_proba > 0.5).astype(int)

        train_auc = roc_auc_score(y_binary, y_pred_proba)
        train_f1 = f1_score(y_binary, y_pred_binary)
        train_acc = accuracy_score(y_binary, y_pred_binary)

        metrics = {
            "train_auc": round(float(train_auc), 4),
            "train_f1": round(float(train_f1), 4),
            "train_accuracy": round(float(train_acc), 4),
            "churn_rate_threshold": round(float(self._churn_threshold), 4),
            "churn_positive_rate": round(float(y_binary.mean()), 4),
        }

        if X_val is not None and y_val is not None:
            X_v = X_val.fillna(0).replace([np.inf, -np.inf], 0)
            y_val_binary = self._create_churn_labels(y_val)
            val_proba = self._model.predict_proba(X_v)[:, 1]
            val_pred = (val_proba > 0.5).astype(int)
            metrics["val_auc"] = round(float(roc_auc_score(y_val_binary, val_proba)), 4)
            metrics["val_f1"] = round(float(f1_score(y_val_binary, val_pred)), 4)
            metrics["val_accuracy"] = round(float(accuracy_score(y_val_binary, val_pred)), 4)

        self._training_metrics = metrics
        logger.info(f"CustomerBehaviorModel trained: AUC={train_auc:.4f}")
        return metrics

    def predict(self, X: pd.DataFrame) -> np.ndarray:
        """
        Predict churn probability for each observation.

        Args:
            X: Feature matrix.

        Returns:
            Array of churn probabilities (0-1).
        """
        if not self._is_fitted:
            raise RuntimeError("Model must be trained before calling predict()")

        X_clean = X.reindex(columns=self._feature_names, fill_value=0)
        X_clean = X_clean.fillna(0).replace([np.inf, -np.inf], 0)
        return self._model.predict_proba(X_clean)[:, 1]

    def predict_retention_rate(self, X: pd.DataFrame) -> np.ndarray:
        """
        Predict customer retention rate (1 - churn probability).

        Args:
            X: Feature matrix.

        Returns:
            Array of retention rate values (0-1).
        """
        churn_proba = self.predict(X)
        return 1.0 - churn_proba

    def evaluate(
        self,
        X_test: pd.DataFrame,
        y_test,
        prefix: str = "test",
    ) -> Dict:
        """
        Evaluate the churn model on test data.

        Overrides base evaluate() to use classification-appropriate metrics.

        Args:
            X_test: Test feature matrix.
            y_test: True churn rates or binary labels.
            prefix: Metric name prefix.

        Returns:
            Dictionary of classification metrics.
        """
        X_clean = X_test.reindex(columns=self._feature_names, fill_value=0)
        X_clean = X_clean.fillna(0).replace([np.inf, -np.inf], 0)

        y_binary = self._create_churn_labels(y_test)
        y_proba = self._model.predict_proba(X_clean)[:, 1]
        y_pred = (y_proba > 0.5).astype(int)

        auc = roc_auc_score(y_binary, y_proba)
        f1 = f1_score(y_binary, y_pred)
        acc = accuracy_score(y_binary, y_pred)

        metrics = {
            f"{prefix}_auc": round(float(auc), 4),
            f"{prefix}_f1": round(float(f1), 4),
            f"{prefix}_accuracy": round(float(acc), 4),
        }

        logger.info(
            f"[CustomerBehaviorModel] {prefix}: AUC={auc:.4f}, F1={f1:.4f}, Acc={acc:.4f}"
        )
        return metrics

    def get_feature_importance(self) -> Optional[pd.Series]:
        """
        Extract feature importances from the underlying RandomForest.

        Returns:
            Series of feature importances, sorted descending.
        """
        if not self._is_fitted:
            return None

        base_estimator = self._model.calibrated_classifiers_[0].estimator
        if hasattr(base_estimator, "feature_importances_"):
            importances = base_estimator.feature_importances_
            if self._feature_names:
                return pd.Series(
                    importances, index=self._feature_names
                ).sort_values(ascending=False)
        return None
