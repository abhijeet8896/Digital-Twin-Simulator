"""
BusinessDigitalTwin engine - the core simulation orchestrator.

Integrates ML models, business rules, and scenario parameters to produce
comprehensive KPI estimates for any business configuration.
"""

import logging
from typing import Any, Dict, List, Optional, Tuple

import numpy as np
import pandas as pd

from config.settings import get_config
from simulation.business_rules import BusinessRulesEngine

logger = logging.getLogger(__name__)


class BusinessDigitalTwin:
    """
    Core Digital Twin engine that simulates business KPIs for any scenario.

    Acts as the central integration point between:
    - ML predictive models (demand, pricing, customer behavior)
    - Business rules engine (price elasticity, promotions, holidays)
    - Historical data for baseline computation
    - Scenario parameter management

    The twin translates business input parameters into complete KPI sets
    including revenue, profit, demand, churn, retention, ROI, and inventory.
    """

    DEFAULT_PARAMS = {
        "price": 49.99,
        "discount": 0.0,
        "promotion": 0,
        "marketing_spend": 5000.0,
        "loyalty_rewards": 1000.0,
        "competitor_price": 52.0,
        "inflation_rate": 0.03,
        "is_holiday": 0,
    }

    def __init__(
        self,
        demand_model=None,
        pricing_model=None,
        customer_model=None,
        historical_data: Optional[pd.DataFrame] = None,
    ) -> None:
        """
        Initialize the Business Digital Twin.

        Args:
            demand_model: Trained DemandPredictionModel instance.
            pricing_model: Trained PricingPredictionModel instance.
            customer_model: Trained CustomerBehaviorModel instance.
            historical_data: Historical feature-engineered DataFrame for baseline stats.
        """
        self.config = get_config()
        self._demand_model = demand_model
        self._pricing_model = pricing_model
        self._customer_model = customer_model
        self._rules_engine = BusinessRulesEngine()
        self._historical_data = historical_data
        self._baseline_stats = self._compute_baseline_stats()
        logger.info("BusinessDigitalTwin initialized")

    def _compute_baseline_stats(self) -> Dict[str, float]:
        """
        Compute baseline statistics from historical data for normalization.

        Returns:
            Dictionary of baseline KPI statistics.
        """
        if self._historical_data is None or len(self._historical_data) == 0:
            return {
                "mean_demand": 500.0,
                "mean_revenue": 24000.0,
                "mean_profit": 6000.0,
                "mean_price": 49.99,
                "mean_churn_rate": 0.12,
                "mean_retention_rate": 0.88,
                "mean_roi": 5.0,
                "mean_marketing_spend": 5000.0,
                "mean_avg_order_value": 75.0,
            }

        df = self._historical_data
        return {
            "mean_demand": float(df["demand"].mean()) if "demand" in df.columns else 500.0,
            "mean_revenue": float(df["revenue"].mean()) if "revenue" in df.columns else 24000.0,
            "mean_profit": float(df["profit"].mean()) if "profit" in df.columns else 6000.0,
            "mean_price": float(df["price"].mean()) if "price" in df.columns else 49.99,
            "mean_churn_rate": float(df["churn_rate"].mean()) if "churn_rate" in df.columns else 0.12,
            "mean_retention_rate": float(df["customer_retention_rate"].mean()) if "customer_retention_rate" in df.columns else 0.88,
            "mean_roi": float(df["roi"].mean()) if "roi" in df.columns else 5.0,
            "mean_marketing_spend": float(df["marketing_spend"].mean()) if "marketing_spend" in df.columns else 5000.0,
            "mean_avg_order_value": float(df["avg_order_value"].mean()) if "avg_order_value" in df.columns else 75.0,
        }

    def _build_feature_row(self, params: Dict[str, Any]) -> pd.DataFrame:
        """
        Build a single-row feature DataFrame from scenario parameters.

        Fills in computed features (lag, rolling, interaction) using
        historical means as approximations for real-time simulation.

        Args:
            params: Scenario parameters dictionary.

        Returns:
            Single-row DataFrame with all model features populated.
        """
        if self._historical_data is None:
            return self._build_minimal_features(params)

        feature_row = {}
        numeric_cols = self._historical_data.select_dtypes(include=[np.number]).columns

        for col in numeric_cols:
            feature_row[col] = float(self._historical_data[col].mean())

        feature_row["price"] = params.get("price", self.DEFAULT_PARAMS["price"])
        feature_row["discount"] = params.get("discount", self.DEFAULT_PARAMS["discount"])
        feature_row["promotion"] = params.get("promotion", self.DEFAULT_PARAMS["promotion"])
        feature_row["marketing_spend"] = params.get("marketing_spend", self.DEFAULT_PARAMS["marketing_spend"])
        feature_row["loyalty_rewards"] = params.get("loyalty_rewards", self.DEFAULT_PARAMS["loyalty_rewards"])
        feature_row["competitor_price"] = params.get("competitor_price", self.DEFAULT_PARAMS["competitor_price"])
        feature_row["inflation_rate"] = params.get("inflation_rate", self.DEFAULT_PARAMS["inflation_rate"])
        feature_row["is_holiday"] = params.get("is_holiday", self.DEFAULT_PARAMS["is_holiday"])

        price = feature_row["price"]
        discount = feature_row["discount"]
        comp_price = feature_row["competitor_price"]

        feature_row["effective_price"] = price * (1 - discount)
        feature_row["price_gap"] = price - comp_price
        feature_row["competitor_price_ratio"] = comp_price / max(price, 0.01)
        feature_row["price_premium_pct"] = (price - comp_price) / max(comp_price, 0.01)
        feature_row["price_x_discount"] = price * discount
        feature_row["discount_intensity"] = discount * (1 + feature_row["promotion"])
        feature_row["price_x_promotion"] = price * feature_row["promotion"]
        feature_row["marketing_spend_x_promotion"] = feature_row["marketing_spend"] * feature_row["promotion"]
        feature_row["discount_x_is_holiday"] = discount * feature_row["is_holiday"]

        now = pd.Timestamp.now()
        feature_row["day_of_week"] = now.dayofweek
        feature_row["day_of_month"] = now.day
        feature_row["month"] = now.month
        feature_row["quarter"] = now.quarter
        feature_row["week_of_year"] = now.isocalendar()[1]
        feature_row["year"] = now.year
        feature_row["is_weekend"] = int(now.dayofweek >= 5)
        feature_row["sin_day_of_year"] = np.sin(2 * np.pi * now.dayofyear / 365.25)
        feature_row["cos_day_of_year"] = np.cos(2 * np.pi * now.dayofyear / 365.25)
        feature_row["sin_month"] = np.sin(2 * np.pi * now.month / 12)
        feature_row["cos_month"] = np.cos(2 * np.pi * now.month / 12)

        return pd.DataFrame([feature_row])

    def _build_minimal_features(self, params: Dict[str, Any]) -> pd.DataFrame:
        """Build minimal feature row when no historical data is available."""
        price = params.get("price", 49.99)
        discount = params.get("discount", 0.0)
        promotion = params.get("promotion", 0)
        marketing_spend = params.get("marketing_spend", 5000.0)
        competitor_price = params.get("competitor_price", 52.0)

        now = pd.Timestamp.now()
        return pd.DataFrame([{
            "price": price, "discount": discount, "promotion": promotion,
            "marketing_spend": marketing_spend,
            "loyalty_rewards": params.get("loyalty_rewards", 1000.0),
            "competitor_price": competitor_price,
            "inflation_rate": params.get("inflation_rate", 0.03),
            "is_holiday": params.get("is_holiday", 0),
            "effective_price": price * (1 - discount),
            "competitor_price_ratio": competitor_price / max(price, 0.01),
            "price_gap": price - competitor_price,
            "day_of_week": now.dayofweek, "month": now.month,
            "quarter": now.quarter, "is_weekend": int(now.dayofweek >= 5),
        }])

    def simulate(
        self,
        params: Dict[str, Any],
        simulation_date: Optional[pd.Timestamp] = None,
    ) -> Dict[str, Any]:
        """
        Run a single simulation with the given business parameters.

        Combines ML model predictions with business rules adjustments to
        produce a comprehensive set of KPIs.

        Args:
            params: Business parameter dictionary (price, discount, promotion, etc.).
            simulation_date: Date context for holiday and seasonal adjustments.

        Returns:
            Dictionary containing all simulated KPI values.
        """
        sim_date = simulation_date or pd.Timestamp.now()

        feature_row = self._build_feature_row(params)

        if self._demand_model is not None and self._demand_model.is_fitted:
            try:
                demand_cols = [c for c in self._demand_model.feature_names if c in feature_row.columns]
                X_demand = feature_row[demand_cols].fillna(0).replace([np.inf, -np.inf], 0)
                if len(demand_cols) == len(self._demand_model.feature_names):
                    ml_demand = float(self._demand_model.predict(X_demand)[0])
                else:
                    ml_demand = self._baseline_stats["mean_demand"]
            except Exception as e:
                logger.debug(f"ML demand prediction failed: {e}, using baseline")
                ml_demand = self._baseline_stats["mean_demand"]
        else:
            ml_demand = self._baseline_stats["mean_demand"]

        rules_params = {**params, "base_retention_rate": self._baseline_stats["mean_retention_rate"]}
        adjusted_kpis = self._rules_engine.compute_all_adjustments(
            rules_params,
            base_demand=ml_demand,
            base_revenue=self._baseline_stats["mean_revenue"],
            date=sim_date,
        )

        if self._pricing_model is not None and self._pricing_model.is_fitted:
            try:
                pricing_cols = [c for c in self._pricing_model.feature_names if c in feature_row.columns]
                if len(pricing_cols) >= len(self._pricing_model.feature_names) * 0.8:
                    X_pricing = feature_row[pricing_cols].fillna(0).replace([np.inf, -np.inf], 0)
                    ml_revenue = float(self._pricing_model.predict(X_pricing)[0])
                    adjusted_kpis["revenue"] = round(
                        0.6 * ml_revenue + 0.4 * adjusted_kpis["revenue"], 2
                    )
            except Exception as e:
                logger.debug(f"ML pricing prediction skipped: {e}")

        if self._customer_model is not None and self._customer_model.is_fitted:
            try:
                churn_cols = [c for c in self._customer_model.feature_names if c in feature_row.columns]
                if len(churn_cols) >= len(self._customer_model.feature_names) * 0.8:
                    X_churn = feature_row[churn_cols].fillna(0).replace([np.inf, -np.inf], 0)
                    ml_churn = float(self._customer_model.predict(X_churn)[0])
                    adjusted_kpis["churn_rate"] = round(
                        0.5 * ml_churn + 0.5 * adjusted_kpis["churn_rate"], 4
                    )
                    adjusted_kpis["customer_retention_rate"] = round(
                        1.0 - adjusted_kpis["churn_rate"], 4
                    )
            except Exception as e:
                logger.debug(f"ML churn prediction skipped: {e}")

        revenue = adjusted_kpis["revenue"]
        marketing_spend = params.get("marketing_spend", 5000.0)
        adjusted_kpis["profit"] = round(
            self._rules_engine.compute_profit(revenue, marketing_spend), 2
        )
        adjusted_kpis["profit_margin"] = round(
            adjusted_kpis["profit"] / max(revenue, 1), 4
        )
        adjusted_kpis["roi"] = round(revenue / max(marketing_spend, 1), 4)

        adjusted_kpis["params"] = params
        adjusted_kpis["simulation_date"] = str(sim_date.date())

        return adjusted_kpis

    def compare_scenarios(
        self,
        scenarios: Dict[str, Dict[str, Any]],
        simulation_date: Optional[pd.Timestamp] = None,
    ) -> pd.DataFrame:
        """
        Simulate multiple scenarios and return a comparison DataFrame.

        Args:
            scenarios: Dictionary mapping scenario names to parameter dictionaries.
            simulation_date: Date context for all scenarios.

        Returns:
            DataFrame with one row per scenario and columns for each KPI.
        """
        results = {}
        for name, params in scenarios.items():
            logger.info(f"Simulating scenario: {name}")
            result = self.simulate(params, simulation_date)
            results[name] = result

        kpi_cols = [
            "demand", "units_sold", "revenue", "profit", "profit_margin",
            "customer_retention_rate", "churn_rate", "roi", "avg_order_value",
            "marketing_spend", "effective_price",
        ]

        comparison_data = {}
        for scenario_name, kpis in results.items():
            comparison_data[scenario_name] = {
                col: kpis.get(col, 0) for col in kpi_cols
            }

        return pd.DataFrame(comparison_data).T

    def get_baseline_kpis(self) -> Dict[str, float]:
        """
        Return baseline KPIs for the default parameter configuration.

        Returns:
            Dictionary of baseline KPI values.
        """
        return self.simulate(self.DEFAULT_PARAMS)

    def update_models(
        self,
        demand_model=None,
        pricing_model=None,
        customer_model=None,
    ) -> None:
        """
        Update the twin's ML models without re-initializing.

        Args:
            demand_model: New demand model (if None, keeps existing).
            pricing_model: New pricing model (if None, keeps existing).
            customer_model: New customer model (if None, keeps existing).
        """
        if demand_model is not None:
            self._demand_model = demand_model
        if pricing_model is not None:
            self._pricing_model = pricing_model
        if customer_model is not None:
            self._customer_model = customer_model
        logger.info("BusinessDigitalTwin models updated")
