"""
Analytics orchestration engine for the Digital Twin system.

Coordinates KPI computation, SHAP explainability, sensitivity analysis,
Monte Carlo simulation, and recommendation generation into a unified interface.
"""

import logging
from typing import Any, Dict, List, Optional, Tuple

import numpy as np
import pandas as pd

from config.settings import get_config
from analytics.kpi_engine import KPIEngine
from analytics.explainability import ModelExplainer
from analytics.recommendations import RecommendationEngine
from simulation.monte_carlo import MonteCarloSimulator
from simulation.sensitivity_analysis import SensitivityAnalyzer
from simulation.digital_twin import BusinessDigitalTwin

logger = logging.getLogger(__name__)


class AnalyticsEngine:
    """
    Unified analytics orchestrator for the Digital Twin system.

    Provides a single entry point for all analytics operations:
    - KPI tracking and trend analysis
    - SHAP model explainability
    - Sensitivity and what-if analysis
    - Monte Carlo risk quantification
    - Business recommendations
    """

    def __init__(
        self,
        digital_twin: BusinessDigitalTwin,
        model_trainer=None,
    ) -> None:
        """
        Initialize the analytics engine.

        Args:
            digital_twin: Initialized BusinessDigitalTwin instance.
            model_trainer: Optional ModelTrainer with trained models.
        """
        self.config = get_config()
        self._twin = digital_twin
        self._trainer = model_trainer

        self._kpi_engine = KPIEngine()
        self._explainer = ModelExplainer()
        self._recommendation_engine = RecommendationEngine()
        self._monte_carlo = MonteCarloSimulator(digital_twin)
        self._sensitivity = SensitivityAnalyzer(digital_twin)

        self._explainers_fitted = False
        self._last_feature_df: Optional[pd.DataFrame] = None

        logger.info("AnalyticsEngine initialized")

    def setup_explainability(
        self,
        feature_df: pd.DataFrame,
    ) -> None:
        """
        Fit SHAP explainers for all available trained models.

        Args:
            feature_df: Feature-engineered DataFrame for background data.
        """
        self._last_feature_df = feature_df

        if self._trainer is None or not self._trainer.models_trained:
            logger.warning("No trained models available for explainability setup")
            return

        exclude_cols = {
            "date", "demand", "revenue", "profit", "units_sold",
            "customer_retention_rate", "churn_rate", "roi",
            "avg_order_value", "inventory_impact", "is_anomaly",
            "holiday_multiplier",
        }
        feature_cols = [
            c for c in feature_df.columns
            if c not in exclude_cols and pd.api.types.is_numeric_dtype(feature_df[c])
        ]
        X_background = feature_df[feature_cols].fillna(0).replace([np.inf, -np.inf], 0)

        demand_model = self._trainer.demand_model
        if demand_model.is_fitted:
            X_demand = X_background[demand_model.feature_names].copy() if demand_model.feature_names else X_background
            self._explainer.fit(
                "demand",
                demand_model,
                X_demand,
                model_type="tree",
            )

        pricing_model = self._trainer.pricing_model
        if pricing_model.is_fitted:
            X_pricing = X_background[pricing_model.feature_names].copy() if pricing_model.feature_names else X_background
            self._explainer.fit(
                "pricing",
                pricing_model,
                X_pricing,
                model_type="tree",
            )

        self._explainers_fitted = True
        logger.info("SHAP explainers fitted for demand and pricing models")

    def get_feature_importance(
        self,
        model_name: str = "demand",
        top_n: int = 20,
    ) -> pd.DataFrame:
        """
        Get top feature importances for the specified model.

        Args:
            model_name: Model to get importances for ('demand', 'pricing').
            top_n: Number of top features to return.

        Returns:
            DataFrame with feature names and importance values.
        """
        if self._trainer is None:
            return pd.DataFrame(columns=["feature", "importance", "importance_pct"])

        if model_name == "demand" and self._trainer.demand_model.is_fitted:
            model = self._trainer.demand_model
        elif model_name == "pricing" and self._trainer.pricing_model.is_fitted:
            model = self._trainer.pricing_model
        else:
            return pd.DataFrame(columns=["feature", "importance", "importance_pct"])

        built_in = model.get_feature_importance()
        if built_in is not None:
            df = built_in.reset_index()
            df.columns = ["feature", "importance"]
            df["importance_pct"] = df["importance"] / df["importance"].sum() * 100
            return df.head(top_n)

        if self._last_feature_df is not None and model.feature_names:
            X = self._last_feature_df[model.feature_names].fillna(0).replace([np.inf, -np.inf], 0)
            return self._explainer.get_feature_importance(model_name, X, model.feature_names)

        return pd.DataFrame(columns=["feature", "importance", "importance_pct"])

    def run_full_analysis(
        self,
        current_params: Dict[str, Any],
        historical_df: Optional[pd.DataFrame] = None,
        run_monte_carlo: bool = True,
        run_sensitivity: bool = True,
        n_mc_iterations: int = 500,
    ) -> Dict[str, Any]:
        """
        Execute the complete analytics workflow.

        Args:
            current_params: Current business parameter values.
            historical_df: Historical data for KPI context.
            run_monte_carlo: Whether to run Monte Carlo simulation.
            run_sensitivity: Whether to run sensitivity analysis.
            n_mc_iterations: Number of Monte Carlo iterations.

        Returns:
            Comprehensive analytics results dictionary.
        """
        logger.info("Running full analytics pipeline...")

        current_kpis = self._twin.simulate(current_params)

        kpi_summary = {}
        if historical_df is not None:
            kpi_summary = self._kpi_engine.compute_period_summary(historical_df, lookback_days=30)

        target_gaps = self._kpi_engine.compute_target_gaps(current_kpis)

        sensitivity_results = None
        if run_sensitivity:
            logger.info("Running sensitivity analysis...")
            try:
                sensitivity_results = self._sensitivity.run_oat_analysis(
                    current_params,
                    target_kpis=["revenue", "profit", "demand"],
                )
            except Exception as e:
                logger.warning(f"Sensitivity analysis failed: {e}")

        mc_results = None
        if run_monte_carlo:
            logger.info(f"Running Monte Carlo simulation ({n_mc_iterations} iterations)...")
            try:
                mc_results = self._monte_carlo.run(
                    current_params,
                    n_iterations=n_mc_iterations,
                )
            except Exception as e:
                logger.warning(f"Monte Carlo simulation failed: {e}")

        feature_importance = self.get_feature_importance("demand", top_n=15)

        recommendations = self._recommendation_engine.generate(
            current_kpis=current_kpis,
            current_params=current_params,
            sensitivity_results=sensitivity_results,
            feature_importance=feature_importance,
        )

        logger.info(f"Full analytics complete: {len(recommendations)} recommendations generated")

        return {
            "current_kpis": current_kpis,
            "kpi_summary": kpi_summary,
            "target_gaps": target_gaps,
            "sensitivity_results": sensitivity_results,
            "monte_carlo_results": mc_results,
            "feature_importance": feature_importance,
            "recommendations": recommendations,
        }

    def get_kpi_trends(
        self,
        historical_df: pd.DataFrame,
        period: str = "W",
        kpis: Optional[List[str]] = None,
    ) -> pd.DataFrame:
        """
        Compute KPI trends from historical data.

        Args:
            historical_df: Historical feature DataFrame.
            period: Aggregation period ('D', 'W', 'M').
            kpis: KPIs to include.

        Returns:
            DataFrame with aggregated KPI trends.
        """
        return self._kpi_engine.compute_historical_kpis(historical_df, period=period)

    def explain_single_prediction(
        self,
        model_name: str,
        params: Dict[str, Any],
    ) -> Dict[str, Any]:
        """
        Explain a single prediction for the given business parameters.

        Args:
            model_name: Which model to explain ('demand', 'pricing').
            params: Business parameter dictionary.

        Returns:
            Explanation dictionary with feature contributions.
        """
        if self._trainer is None:
            return {"error": "No trained models available"}

        if model_name == "demand" and self._trainer.demand_model.is_fitted:
            model = self._trainer.demand_model
        elif model_name == "pricing" and self._trainer.pricing_model.is_fitted:
            model = self._trainer.pricing_model
        else:
            return {"error": f"Model '{model_name}' not available"}

        feature_row = self._twin._build_feature_row(params)
        X = feature_row[model.feature_names].fillna(0).replace([np.inf, -np.inf], 0) if model.feature_names else feature_row

        return self._explainer.explain_prediction(model_name, X, model.feature_names)

    @property
    def kpi_engine(self) -> KPIEngine:
        """Return the KPI engine."""
        return self._kpi_engine

    @property
    def explainer(self) -> ModelExplainer:
        """Return the model explainer."""
        return self._explainer

    @property
    def recommendations_engine(self) -> RecommendationEngine:
        """Return the recommendation engine."""
        return self._recommendation_engine

    @property
    def monte_carlo(self) -> MonteCarloSimulator:
        """Return the Monte Carlo simulator."""
        return self._monte_carlo

    @property
    def sensitivity(self) -> SensitivityAnalyzer:
        """Return the sensitivity analyzer."""
        return self._sensitivity
