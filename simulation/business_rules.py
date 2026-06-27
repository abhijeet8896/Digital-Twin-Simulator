"""
Business rules engine for the Digital Twin simulation system.

Implements configurable YAML-driven business rules for price elasticity,
promotion uplift, holiday multipliers, seasonal demand, and competitor effects.
"""

import logging
from typing import Any, Dict, Optional, Union

import numpy as np
import pandas as pd

from config.settings import get_config

logger = logging.getLogger(__name__)


class BusinessRulesEngine:
    """
    Applies configurable business rules to simulation scenarios.

    Rules are loaded from config/config.yaml and applied to scenario
    parameters to produce adjusted KPI estimates that reflect real-world
    business dynamics without requiring ML model inference.
    """

    def __init__(self) -> None:
        """Initialize the business rules engine with configuration."""
        self.config = get_config()
        self._rules = self.config.business_rules
        logger.info("BusinessRulesEngine initialized")

    def apply_price_elasticity(
        self,
        base_demand: float,
        current_price: float,
        new_price: float,
        segment: str = "base",
    ) -> float:
        """
        Compute demand change from a price change using configured elasticity.

        Args:
            base_demand: Current/baseline demand level.
            current_price: Current price level.
            new_price: New price level to evaluate.
            segment: Customer segment ('base', 'premium', 'budget').

        Returns:
            Adjusted demand estimate after the price change.
        """
        rules = self._rules.get("price_elasticity", {})
        base_elasticity = rules.get("base_elasticity", -1.5)

        segment_multipliers = {
            "premium": rules.get("premium_segment_multiplier", 0.7),
            "budget": rules.get("budget_segment_multiplier", 1.3),
            "base": 1.0,
        }
        elasticity = base_elasticity * segment_multipliers.get(segment, 1.0)

        if current_price <= 0:
            return base_demand

        price_ratio = new_price / current_price
        demand_multiplier = price_ratio ** elasticity
        adjusted_demand = base_demand * demand_multiplier

        logger.debug(
            f"Price elasticity: {current_price:.2f} -> {new_price:.2f}, "
            f"elasticity={elasticity:.2f}, demand_mult={demand_multiplier:.4f}"
        )
        return max(0.0, float(adjusted_demand))

    def apply_promotion_uplift(
        self,
        base_demand: float,
        promotion_active: bool,
        discount_pct: float,
        consecutive_promo_days: int = 0,
    ) -> float:
        """
        Compute demand uplift from active promotions with fatigue decay.

        Args:
            base_demand: Baseline demand without promotion.
            promotion_active: Whether a promotion is currently running.
            discount_pct: Discount percentage (0-1).
            consecutive_promo_days: Number of consecutive promotion days (for fatigue).

        Returns:
            Adjusted demand with promotion effect applied.
        """
        if not promotion_active:
            return float(base_demand)

        rules = self._rules.get("promotion_uplift", {})
        base_uplift = rules.get("base_uplift", 0.20)
        max_uplift = rules.get("max_uplift", 0.50)
        fatigue_threshold = rules.get("fatigue_threshold", 4)
        fatigue_decay = rules.get("fatigue_decay", 0.10)

        discount_boost = discount_pct * 1.5
        raw_uplift = min(base_uplift + discount_boost, max_uplift)

        if consecutive_promo_days > fatigue_threshold:
            fatigue_days = consecutive_promo_days - fatigue_threshold
            fatigue_factor = max(0.5, 1.0 - fatigue_days * fatigue_decay)
            raw_uplift *= fatigue_factor

        adjusted_demand = base_demand * (1.0 + raw_uplift)
        return max(0.0, float(adjusted_demand))

    def apply_holiday_multiplier(
        self,
        base_demand: float,
        date: pd.Timestamp,
    ) -> float:
        """
        Apply holiday demand multiplier based on calendar date.

        Args:
            base_demand: Baseline demand.
            date: Date to check for holiday effects.

        Returns:
            Demand adjusted for holiday effects.
        """
        rules = self._rules.get("holiday_multipliers", {})
        month = date.month
        day = date.day

        multiplier = rules.get("default", 1.0)

        if month == 12 and 23 <= day <= 26:
            multiplier = rules.get("christmas", 2.0)
        elif month == 11:
            dow = date.dayofweek
            if dow == 3 and 22 <= day <= 28:
                multiplier = rules.get("thanksgiving", 1.8)
            elif dow == 4 and 23 <= day <= 29:
                multiplier = rules.get("black_friday", 2.5)
        elif month == 1 and day in (1, 2):
            multiplier = rules.get("new_year", 1.4)
        elif month == 4 and 1 <= day <= 15:
            multiplier = rules.get("easter", 1.2)

        return float(base_demand * multiplier)

    def apply_seasonal_demand(
        self,
        base_demand: float,
        month: int,
    ) -> float:
        """
        Apply monthly seasonal demand adjustment.

        Args:
            base_demand: Baseline demand.
            month: Calendar month (1-12).

        Returns:
            Seasonally adjusted demand.
        """
        rules = self._rules.get("seasonal_demand", {})
        quarter = (month - 1) // 3 + 1
        seasonal_factor = rules.get(f"Q{quarter}", 1.0)
        return float(base_demand * seasonal_factor)

    def apply_competitor_effect(
        self,
        base_demand: float,
        own_price: float,
        competitor_price: float,
    ) -> float:
        """
        Adjust demand based on relative competitor pricing.

        Args:
            base_demand: Baseline demand.
            own_price: Current selling price.
            competitor_price: Competitor's current price.

        Returns:
            Demand adjusted for competitive pricing dynamics.
        """
        if competitor_price <= 0:
            return float(base_demand)

        rules = self._rules.get("competitor_effects", {})
        price_sensitivity = rules.get("price_sensitivity", 0.30)
        quality_perception = rules.get("quality_perception", 0.20)

        price_ratio = own_price / competitor_price

        if price_ratio > 1.0:
            competitor_adj = 1.0 - price_sensitivity * (price_ratio - 1.0)
            competitor_adj += quality_perception * (price_ratio - 1.0) * 0.3
        else:
            competitor_adj = 1.0 + price_sensitivity * (1.0 - price_ratio) * 0.7

        competitor_adj = max(0.5, min(1.5, competitor_adj))
        return float(base_demand * competitor_adj)

    def apply_loyalty_effect(
        self,
        base_retention: float,
        loyalty_points: float,
    ) -> float:
        """
        Adjust customer retention rate based on loyalty reward points.

        Args:
            base_retention: Baseline retention rate (0-1).
            loyalty_points: Daily loyalty points issued.

        Returns:
            Adjusted retention rate (clipped to 0-1).
        """
        rules = self._rules.get("loyalty_rewards", {})
        boost_per_point = rules.get("retention_boost_per_point", 0.002)
        churn_reduction_cap = rules.get("churn_reduction_cap", 0.25)

        loyalty_boost = min(loyalty_points * boost_per_point / 1000, churn_reduction_cap)
        adjusted_retention = min(0.99, base_retention + loyalty_boost)
        return float(adjusted_retention)

    def compute_marketing_roi(
        self,
        marketing_spend: float,
        baseline_revenue: float,
    ) -> float:
        """
        Estimate marketing ROI with diminishing returns.

        Args:
            marketing_spend: Total marketing expenditure.
            baseline_revenue: Revenue without marketing spend.

        Returns:
            Estimated marketing ROI multiplier.
        """
        rules = self._rules.get("marketing_effectiveness", {})
        base_roi = rules.get("base_roi", 2.5)
        threshold = rules.get("diminishing_returns_threshold", 50000)
        saturation = rules.get("saturation_factor", 0.8)

        if marketing_spend <= 0:
            return 1.0

        if marketing_spend <= threshold:
            roi_multiplier = base_roi
        else:
            excess = marketing_spend - threshold
            roi_multiplier = base_roi * (saturation ** (excess / threshold))

        revenue_lift = 1.0 + (marketing_spend * roi_multiplier) / max(baseline_revenue, 1)
        return float(min(revenue_lift, 5.0))

    def compute_profit(
        self,
        revenue: float,
        marketing_spend: float,
        units_sold: float = 0,
        unit_cost: float = 0,
    ) -> float:
        """
        Compute profit using configured cost structure ratios.

        Args:
            revenue: Total revenue.
            marketing_spend: Marketing expenditure.
            units_sold: Units sold (for unit-cost calculation if provided).
            unit_cost: Per-unit cost (overrides ratio if > 0).

        Returns:
            Estimated profit.
        """
        rules = self._rules.get("cost_structure", {})
        cogs_ratio = rules.get("cogs_ratio", 0.55)
        op_expense_ratio = rules.get("operating_expense_ratio", 0.20)

        if unit_cost > 0 and units_sold > 0:
            cogs = unit_cost * units_sold
        else:
            cogs = revenue * cogs_ratio

        operating_expenses = revenue * op_expense_ratio + marketing_spend
        profit = revenue - cogs - operating_expenses
        return float(profit)

    def compute_all_adjustments(
        self,
        params: Dict[str, Any],
        base_demand: float,
        base_revenue: float,
        date: Optional[pd.Timestamp] = None,
    ) -> Dict[str, float]:
        """
        Apply all business rules in sequence to produce adjusted KPIs.

        Args:
            params: Scenario parameter dictionary with price, discount, promotion, etc.
            base_demand: Baseline demand estimate from ML models.
            base_revenue: Baseline revenue estimate.
            date: Simulation date (for holiday/seasonal effects).

        Returns:
            Dictionary with all adjusted KPI values.
        """
        price = params.get("price", 50.0)
        new_price = params.get("new_price", price)
        discount = params.get("discount", 0.0)
        promotion = bool(params.get("promotion", 0))
        marketing_spend = params.get("marketing_spend", 5000.0)
        loyalty_rewards = params.get("loyalty_rewards", 1000.0)
        competitor_price = params.get("competitor_price", 52.0)
        consecutive_promo_days = params.get("consecutive_promo_days", 0)
        base_retention = params.get("base_retention_rate", 0.88)

        sim_date = date or pd.Timestamp.now()

        demand = self.apply_price_elasticity(base_demand, price, new_price)
        demand = self.apply_promotion_uplift(demand, promotion, discount, consecutive_promo_days)
        demand = self.apply_competitor_effect(demand, new_price, competitor_price)
        demand = self.apply_seasonal_demand(demand, sim_date.month)
        demand = self.apply_holiday_multiplier(demand, sim_date)

        effective_price = new_price * (1 - discount)
        marketing_roi_mult = self.compute_marketing_roi(marketing_spend, base_revenue)
        revenue = demand * effective_price * marketing_roi_mult
        profit = self.compute_profit(revenue, marketing_spend)

        retention = self.apply_loyalty_effect(base_retention, loyalty_rewards)
        churn_rate = 1.0 - retention

        roi = revenue / max(marketing_spend, 1)
        avg_order_value = effective_price * np.random.uniform(1.2, 2.0)

        return {
            "demand": round(demand, 1),
            "units_sold": round(demand * 0.95, 1),
            "revenue": round(revenue, 2),
            "profit": round(profit, 2),
            "profit_margin": round(profit / max(revenue, 1), 4),
            "customer_retention_rate": round(retention, 4),
            "churn_rate": round(churn_rate, 4),
            "roi": round(roi, 4),
            "avg_order_value": round(avg_order_value, 2),
            "effective_price": round(effective_price, 2),
            "marketing_spend": round(marketing_spend, 2),
        }
