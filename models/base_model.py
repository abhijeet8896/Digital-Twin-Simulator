"""
Base model class for all Digital Twin predictive models.

Provides common interface for training, prediction, evaluation,
persistence, and metric computation across all model types.
"""

import logging
from abc import ABC, abstractmethod
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple, Union

import joblib
import numpy as np
import pandas as pd
from sklearn.metrics import (
    mean_absolute_error,
    mean_absolute_percentage_error,
    mean_squared_error,
    r2_score,
)

logger = logging.getLogger(__name__)


class BaseModel(ABC):
    """
    Abstract base class for all Digital Twin predictive models.

    Defines the interface for training, prediction, evaluation, and
    persistence that all concrete model implementations must follow.
    """

    def __init__(self, model_name: str, model_type: str) -> None:
        """
        Initialize the base model.

        Args:
            model_name: Human-readable name for this model instance.
            model_type: Type identifier (e.g., 'demand', 'pricing', 'churn').
        """
        self.model_name = model_name
        self.model_type = model_type
        self._model: Any = None
        self._feature_names: List[str] = []
        self._is_fitted: bool = False
        self._training_metrics: Dict = {}
        logger.info(f"Model initialized: {model_name} ({model_type})")

    @abstractmethod
    def train(
        self,
        X_train: pd.DataFrame,
        y_train: pd.Series,
        X_val: Optional[pd.DataFrame] = None,
        y_val: Optional[pd.Series] = None,
    ) -> Dict:
        """
        Train the model on the provided data.

        Args:
            X_train: Training feature matrix.
            y_train: Training target series.
            X_val: Optional validation feature matrix.
            y_val: Optional validation target series.

        Returns:
            Dictionary containing training metrics.
        """
        ...

    @abstractmethod
    def predict(self, X: pd.DataFrame) -> np.ndarray:
        """
        Generate predictions for input features.

        Args:
            X: Feature matrix for prediction.

        Returns:
            Array of predicted values.
        """
        ...

    def evaluate(
        self,
        X_test: pd.DataFrame,
        y_test: Union[pd.Series, np.ndarray],
        prefix: str = "test",
    ) -> Dict[str, float]:
        """
        Evaluate model performance on test data.

        Args:
            X_test: Test feature matrix.
            y_test: True target values.
            prefix: Prefix for metric names in output dictionary.

        Returns:
            Dictionary of evaluation metrics.
        """
        if not self._is_fitted:
            raise RuntimeError(f"Model '{self.model_name}' must be trained before evaluation")

        y_pred = self.predict(X_test)
        y_true = np.array(y_test)

        rmse = float(np.sqrt(mean_squared_error(y_true, y_pred)))
        mae = float(mean_absolute_error(y_true, y_pred))
        r2 = float(r2_score(y_true, y_pred))

        nonzero_mask = y_true != 0
        if nonzero_mask.sum() > 0:
            mape = float(mean_absolute_percentage_error(y_true[nonzero_mask], y_pred[nonzero_mask]))
        else:
            mape = 0.0

        forecast_accuracy = max(0.0, 1.0 - mape)

        metrics = {
            f"{prefix}_rmse": round(rmse, 4),
            f"{prefix}_mae": round(mae, 4),
            f"{prefix}_mape": round(mape, 4),
            f"{prefix}_r2": round(r2, 4),
            f"{prefix}_forecast_accuracy": round(forecast_accuracy, 4),
        }

        logger.info(
            f"[{self.model_name}] {prefix} metrics: "
            f"RMSE={rmse:.3f}, MAE={mae:.3f}, R²={r2:.3f}, MAPE={mape:.4f}"
        )
        return metrics

    def save(self, save_dir: str = "outputs/models") -> str:
        """
        Persist the trained model to disk using joblib.

        Args:
            save_dir: Directory to save model files.

        Returns:
            Path to the saved model file.

        Raises:
            RuntimeError: If model has not been trained.
        """
        if not self._is_fitted:
            raise RuntimeError(f"Model '{self.model_name}' must be trained before saving")

        save_path = Path(save_dir)
        save_path.mkdir(parents=True, exist_ok=True)

        model_path = save_path / f"{self.model_type}_model.joblib"
        metadata_path = save_path / f"{self.model_type}_metadata.joblib"

        joblib.dump(self._model, model_path)

        metadata = {
            "model_name": self.model_name,
            "model_type": self.model_type,
            "feature_names": self._feature_names,
            "training_metrics": self._training_metrics,
            "is_fitted": self._is_fitted,
        }
        joblib.dump(metadata, metadata_path)

        logger.info(f"Model saved: {model_path}")
        return str(model_path)

    def load(self, save_dir: str = "outputs/models") -> None:
        """
        Load a previously saved model from disk.

        Args:
            save_dir: Directory containing saved model files.

        Raises:
            FileNotFoundError: If model files are not found.
        """
        save_path = Path(save_dir)
        model_path = save_path / f"{self.model_type}_model.joblib"
        metadata_path = save_path / f"{self.model_type}_metadata.joblib"

        if not model_path.exists():
            raise FileNotFoundError(f"Model file not found: {model_path}")

        self._model = joblib.load(model_path)

        if metadata_path.exists():
            metadata = joblib.load(metadata_path)
            self._feature_names = metadata.get("feature_names", [])
            self._training_metrics = metadata.get("training_metrics", {})
            self._is_fitted = metadata.get("is_fitted", True)
        else:
            self._is_fitted = True

        logger.info(f"Model loaded from {model_path}")

    def get_feature_importance(self) -> Optional[pd.Series]:
        """
        Get feature importances if the underlying model supports them.

        Returns:
            Series of feature importances indexed by feature name, or None.
        """
        if self._model is None:
            return None

        importances = None
        if hasattr(self._model, "feature_importances_"):
            importances = self._model.feature_importances_
        elif hasattr(self._model, "coef_"):
            importances = np.abs(self._model.coef_)
            if importances.ndim > 1:
                importances = importances.mean(axis=0)

        if importances is not None and self._feature_names:
            return pd.Series(importances, index=self._feature_names).sort_values(ascending=False)

        return None

    @property
    def is_fitted(self) -> bool:
        """Return whether the model has been trained."""
        return self._is_fitted

    @property
    def feature_names(self) -> List[str]:
        """Return the list of training feature names."""
        return self._feature_names.copy()

    @property
    def training_metrics(self) -> Dict:
        """Return metrics from the last training run."""
        return self._training_metrics.copy()
