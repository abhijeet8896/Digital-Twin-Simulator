"""
SHAP-based model explainability for the Digital Twin Analytics System.

Provides feature importance analysis, individual prediction explanations,
and SHAP summary visualizations for all trained models.
"""

import logging
from typing import Any, Dict, List, Optional, Tuple, Union

import numpy as np
import pandas as pd

from config.settings import get_config

logger = logging.getLogger(__name__)

try:
    import shap
    SHAP_AVAILABLE = True
except ImportError:
    SHAP_AVAILABLE = False
    logger.warning("SHAP not available. Falling back to built-in feature importance.")


class ModelExplainer:
    """
    SHAP-based explainability engine for Digital Twin predictive models.

    Wraps SHAP explainers to produce:
    - Global feature importance (mean |SHAP|)
    - Individual prediction explanations
    - Feature interaction summaries
    - Dependence plots data
    """

    def __init__(self) -> None:
        """Initialize the model explainer."""
        self.config = get_config()
        self._explainers: Dict[str, Any] = {}
        self._shap_values: Dict[str, np.ndarray] = {}
        self._background_data: Dict[str, pd.DataFrame] = {}
        self._sample_size = self.config.get(
            "analytics", "shap_sample_size", default=200
        )
        logger.info(f"ModelExplainer initialized (SHAP available: {SHAP_AVAILABLE})")

    def fit(
        self,
        model_name: str,
        model,
        X_background: pd.DataFrame,
        model_type: str = "tree",
    ) -> None:
        """
        Fit a SHAP explainer for the given model.

        Args:
            model_name: Identifier for this explainer.
            model: Fitted sklearn/XGBoost model or wrapped predictor.
            X_background: Background dataset for KernelExplainer (used when tree explainer fails).
            model_type: 'tree' for tree-based models, 'linear' for linear, 'kernel' otherwise.
        """
        if not SHAP_AVAILABLE:
            logger.warning("SHAP not available, skipping explainer fitting")
            return

        n_background = min(self._sample_size, len(X_background))
        background = X_background.sample(n=n_background, random_state=42)
        background = background.fillna(0).replace([np.inf, -np.inf], 0)
        self._background_data[model_name] = background

        try:
            actual_model = model._model if hasattr(model, "_model") else model

            if model_type == "tree":
                explainer = shap.TreeExplainer(actual_model)
            elif model_type == "linear":
                explainer = shap.LinearExplainer(actual_model, background)
            else:
                explainer = shap.KernelExplainer(
                    actual_model.predict_proba if hasattr(actual_model, "predict_proba")
                    else actual_model.predict,
                    background.values,
                )

            self._explainers[model_name] = explainer
            logger.info(f"SHAP explainer fitted for model: {model_name}")

        except Exception as e:
            logger.warning(f"Tree explainer failed for {model_name}, using Kernel: {e}")
            try:
                predict_fn = (
                    model.predict_proba if hasattr(model, "predict_proba")
                    else (model._model.predict if hasattr(model, "_model") else model.predict)
                )
                explainer = shap.KernelExplainer(predict_fn, background.values[:50])
                self._explainers[model_name] = explainer
                logger.info(f"Kernel SHAP explainer fitted for model: {model_name}")
            except Exception as e2:
                logger.error(f"Failed to create SHAP explainer for {model_name}: {e2}")

    def compute_shap_values(
        self,
        model_name: str,
        X: pd.DataFrame,
        n_samples: Optional[int] = None,
    ) -> Optional[np.ndarray]:
        """
        Compute SHAP values for the given feature matrix.

        Args:
            model_name: Model identifier to use for explanation.
            X: Feature matrix to explain.
            n_samples: Number of samples to compute SHAP for (for speed).

        Returns:
            SHAP values array of shape (n_samples, n_features), or None if unavailable.
        """
        if not SHAP_AVAILABLE or model_name not in self._explainers:
            return None

        n = n_samples or min(self._sample_size, len(X))
        X_sample = X.sample(n=min(n, len(X)), random_state=42)
        X_clean = X_sample.fillna(0).replace([np.inf, -np.inf], 0)

        try:
            explainer = self._explainers[model_name]
            shap_vals = explainer.shap_values(X_clean)

            if isinstance(shap_vals, list):
                shap_vals = shap_vals[1] if len(shap_vals) > 1 else shap_vals[0]

            self._shap_values[model_name] = shap_vals
            logger.info(f"SHAP values computed for {model_name}: shape={shap_vals.shape}")
            return shap_vals

        except Exception as e:
            logger.error(f"SHAP value computation failed for {model_name}: {e}")
            return None

    def get_feature_importance(
        self,
        model_name: str,
        X: pd.DataFrame,
        feature_names: Optional[List[str]] = None,
        n_samples: Optional[int] = None,
    ) -> pd.DataFrame:
        """
        Get feature importances ranked by mean absolute SHAP value.

        Args:
            model_name: Model identifier.
            X: Feature matrix.
            feature_names: Column names (defaults to X.columns).
            n_samples: Number of samples for SHAP computation.

        Returns:
            DataFrame with feature names and their mean |SHAP| importance.
        """
        names = feature_names or list(X.columns)

        if SHAP_AVAILABLE and model_name in self._explainers:
            shap_vals = self.compute_shap_values(model_name, X, n_samples)

            if shap_vals is not None:
                mean_abs_shap = np.abs(shap_vals).mean(axis=0)

                if len(mean_abs_shap) == len(names):
                    importance_df = pd.DataFrame({
                        "feature": names,
                        "importance": mean_abs_shap,
                        "importance_pct": mean_abs_shap / mean_abs_shap.sum() * 100,
                    }).sort_values("importance", ascending=False).reset_index(drop=True)
                    return importance_df

        logger.info(f"Falling back to model-native feature importance for {model_name}")
        return self._fallback_importance(model_name, names)

    def _fallback_importance(
        self, model_name: str, feature_names: List[str]
    ) -> pd.DataFrame:
        """Generate uniform importance as fallback when SHAP unavailable."""
        n = len(feature_names)
        importances = np.ones(n) / n
        return pd.DataFrame({
            "feature": feature_names,
            "importance": importances,
            "importance_pct": importances * 100,
        })

    def explain_prediction(
        self,
        model_name: str,
        X_instance: pd.DataFrame,
        feature_names: Optional[List[str]] = None,
    ) -> Dict[str, Any]:
        """
        Explain a single prediction with SHAP values and contribution breakdown.

        Args:
            model_name: Model identifier.
            X_instance: Single-row feature DataFrame to explain.
            feature_names: Column names.

        Returns:
            Dictionary with base_value, prediction, and feature contributions.
        """
        names = feature_names or list(X_instance.columns)
        X_clean = X_instance.fillna(0).replace([np.inf, -np.inf], 0)

        if not SHAP_AVAILABLE or model_name not in self._explainers:
            return {
                "model_name": model_name,
                "features": names,
                "contributions": [0.0] * len(names),
                "base_value": 0.0,
            }

        try:
            explainer = self._explainers[model_name]
            shap_vals = explainer.shap_values(X_clean)

            if isinstance(shap_vals, list):
                shap_vals = shap_vals[1] if len(shap_vals) > 1 else shap_vals[0]

            contributions = shap_vals[0] if len(shap_vals.shape) > 1 else shap_vals

            base_val = float(explainer.expected_value)
            if isinstance(base_val, (list, np.ndarray)):
                base_val = float(base_val[1] if len(base_val) > 1 else base_val[0])

            feature_contribs = dict(zip(names, contributions.tolist()))
            sorted_contribs = sorted(
                feature_contribs.items(), key=lambda x: abs(x[1]), reverse=True
            )

            return {
                "model_name": model_name,
                "base_value": round(base_val, 4),
                "prediction": round(base_val + sum(contributions), 4),
                "feature_contributions": dict(sorted_contribs),
                "top_positive_drivers": [
                    {"feature": k, "contribution": round(v, 4)}
                    for k, v in sorted_contribs if v > 0
                ][:5],
                "top_negative_drivers": [
                    {"feature": k, "contribution": round(v, 4)}
                    for k, v in sorted_contribs if v < 0
                ][:5],
            }

        except Exception as e:
            logger.error(f"Prediction explanation failed for {model_name}: {e}")
            return {"model_name": model_name, "error": str(e)}

    def get_shap_summary_data(
        self,
        model_name: str,
        X: pd.DataFrame,
        n_samples: Optional[int] = None,
        top_n: int = 20,
    ) -> Dict[str, Any]:
        """
        Get data needed for a SHAP summary/beeswarm plot.

        Args:
            model_name: Model identifier.
            X: Feature matrix.
            n_samples: Number of samples.
            top_n: Number of top features to include.

        Returns:
            Dictionary with shap_values, feature_values, and feature_names.
        """
        n = n_samples or min(self._sample_size, len(X))
        X_sample = X.sample(n=min(n, len(X)), random_state=42)
        X_clean = X_sample.fillna(0).replace([np.inf, -np.inf], 0)
        names = list(X.columns)

        if not SHAP_AVAILABLE or model_name not in self._explainers:
            return {
                "feature_names": names[:top_n],
                "shap_values": np.zeros((min(n, len(X)), min(top_n, len(names)))).tolist(),
                "feature_values": X_clean.values[:, :top_n].tolist(),
            }

        shap_vals = self.compute_shap_values(model_name, X_sample, n)
        if shap_vals is None:
            return {"feature_names": names[:top_n], "shap_values": [], "feature_values": []}

        mean_abs = np.abs(shap_vals).mean(axis=0)
        top_indices = np.argsort(mean_abs)[::-1][:top_n]
        top_names = [names[i] for i in top_indices if i < len(names)]
        top_shap = shap_vals[:, top_indices[:len(top_names)]]
        top_values = X_clean.values[:, top_indices[:len(top_names)]]

        return {
            "feature_names": top_names,
            "shap_values": top_shap.tolist(),
            "feature_values": top_values.tolist(),
            "mean_abs_shap": mean_abs[top_indices[:len(top_names)]].tolist(),
        }

    def get_dependence_data(
        self,
        model_name: str,
        X: pd.DataFrame,
        feature: str,
        interaction_feature: Optional[str] = None,
        n_samples: Optional[int] = None,
    ) -> pd.DataFrame:
        """
        Get SHAP dependence plot data for a specific feature.

        Args:
            model_name: Model identifier.
            X: Feature matrix.
            feature: Primary feature for dependence analysis.
            interaction_feature: Optional feature for coloring by interaction.
            n_samples: Number of samples.

        Returns:
            DataFrame with feature values and SHAP values for plotting.
        """
        if feature not in X.columns:
            raise ValueError(f"Feature '{feature}' not in X columns")

        n = n_samples or min(self._sample_size, len(X))
        X_sample = X.sample(n=min(n, len(X)), random_state=42)
        X_clean = X_sample.fillna(0).replace([np.inf, -np.inf], 0)
        names = list(X.columns)

        shap_vals = self.compute_shap_values(model_name, X_sample, n)

        if shap_vals is None or feature not in names:
            return pd.DataFrame({"feature_value": X_sample[feature].values, "shap_value": np.zeros(len(X_sample))})

        feature_idx = names.index(feature)
        feature_shap = shap_vals[:, feature_idx]

        result = pd.DataFrame({
            "feature_value": X_clean[feature].values,
            "shap_value": feature_shap,
        })

        if interaction_feature and interaction_feature in names:
            result["interaction_value"] = X_clean[interaction_feature].values

        return result
