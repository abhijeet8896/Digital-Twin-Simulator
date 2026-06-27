"""
Business recommendations engine for the Digital Twin Analytics System.

Generates prioritized, actionable business recommendations based on
KPI gaps, sensitivity analysis, model insights, and scenario comparisons.
"""

import logging
from typing import Any, Dict, List, Optional, Tuple

import numpy as np
import pandas as pd

from config.settings import get_config

logger = logging.getLogger(__name__)


class RecommendationEngine:
    """
    Generates prioritized business recommendations from Digital Twin insights.

    Analyzes KPI gaps, sensitivity results, scenario comparisons, and
    model feature importances to produce actionable, prioritized recommendations
    with expected impact estimates.
    """

    RECOMMENDATION_TEMPLATES = {
        "price_too_high": {
            "category": "Pricing",
            "priority": "high",
            "title": "Reduce Price to Capture Demand",
            "description": "Current price is above optimal revenue-maximizing level. Price reduction could increase demand and total revenue through volume gains.",
            "kpi_impact": ["demand", "revenue"],
            "suggested_action": "Consider a {delta:.1f}% price reduction to approximately ${target_price:.2f}",
        },
        "low_marketing_roi": {
            "category": "Marketing",
            "priority": "high",
            "title": "Optimize Marketing Spend Allocation",
            "description": "Marketing ROI is below the target threshold. Reallocating budget to higher-performing channels or reducing spend could improve efficiency.",
            "kpi_impact": ["roi", "profit"],
            "suggested_action": "Reduce marketing spend by {delta:.0f}% or shift to higher-ROI channels",
        },
        "high_churn": {
            "category": "Customer Retention",
            "priority": "high",
            "title": "Implement Churn Reduction Strategy",
            "description": "Customer churn rate exceeds acceptable threshold. Targeted retention programs can recover significant revenue.",
            "kpi_impact": ["churn_rate", "customer_retention_rate", "revenue"],
            "suggested_action": "Launch loyalty rewards campaign targeting at-risk customers; increase rewards by {delta:.0f}%",
        },
        "promotion_opportunity": {
            "category": "Promotions",
            "priority": "medium",
            "title": "Launch Strategic Promotion",
            "description": "Current demand is below seasonal expectations. A targeted promotion can boost volume and clear inventory.",
            "kpi_impact": ["demand", "revenue"],
            "suggested_action": "Run a {discount:.0f}% discount promotion for {duration} days",
        },
        "competitor_price_gap": {
            "category": "Competitive Strategy",
            "priority": "medium",
            "title": "Address Competitor Price Disadvantage",
            "description": "Your price is significantly above competitor pricing. This is reducing demand through customer switching.",
            "kpi_impact": ["demand", "customer_retention_rate"],
            "suggested_action": "Close the ${gap:.2f} price gap with targeted price adjustment or value differentiation",
        },
        "seasonal_opportunity": {
            "category": "Seasonality",
            "priority": "medium",
            "title": "Capitalize on Seasonal Demand Surge",
            "description": "Upcoming seasonal uplift period identified. Pre-positioning inventory and marketing can maximize revenue capture.",
            "kpi_impact": ["demand", "revenue"],
            "suggested_action": "Increase marketing spend by {delta:.0f}% and pre-load inventory for Q{quarter} surge",
        },
        "low_margin": {
            "category": "Profitability",
            "priority": "high",
            "title": "Improve Profit Margin",
            "description": "Profit margin is below target. Either price optimization or cost reduction is needed.",
            "kpi_impact": ["profit", "profit_margin"],
            "suggested_action": "Increase effective price by {delta:.1f}% or reduce COGS through supplier negotiation",
        },
        "loyalty_underutilized": {
            "category": "Customer Loyalty",
            "priority": "low",
            "title": "Enhance Loyalty Program Effectiveness",
            "description": "Loyalty rewards spend is low relative to potential retention improvement. Increasing rewards can reduce churn cost-effectively.",
            "kpi_impact": ["customer_retention_rate", "churn_rate"],
            "suggested_action": "Increase daily loyalty rewards by {delta:.0f}% to boost retention by an estimated {retention_boost:.1f}%",
        },
    }

    def __init__(self) -> None:
        """Initialize the recommendation engine."""
        self.config = get_config()
        self._top_n = self.config.get("analytics", "recommendation_top_n", default=5)
        self._kpi_targets = self.config.kpis
        logger.info("RecommendationEngine initialized")

    def generate(
        self,
        current_kpis: Dict[str, float],
        current_params: Dict[str, Any],
        sensitivity_results: Optional[Dict] = None,
        scenario_comparison: Optional[pd.DataFrame] = None,
        feature_importance: Optional[pd.DataFrame] = None,
    ) -> List[Dict[str, Any]]:
        """
        Generate prioritized business recommendations.

        Args:
            current_kpis: Current KPI values.
            current_params: Current business parameter values.
            sensitivity_results: Output from SensitivityAnalyzer.run_oat_analysis().
            scenario_comparison: Output from ScenarioEngine.compare_scenarios().
            feature_importance: Top features from ModelExplainer.get_feature_importance().

        Returns:
            List of recommendation dictionaries sorted by priority and impact.
        """
        recommendations = []

        recommendations.extend(self._check_churn_rate(current_kpis, current_params))
        recommendations.extend(self._check_profit_margin(current_kpis, current_params))
        recommendations.extend(self._check_marketing_roi(current_kpis, current_params))
        recommendations.extend(self._check_competitor_gap(current_kpis, current_params))
        recommendations.extend(self._check_loyalty_utilization(current_kpis, current_params))
        recommendations.extend(self._check_seasonal_opportunity(current_kpis, current_params))

        if sensitivity_results:
            recommendations.extend(
                self._recommendations_from_sensitivity(sensitivity_results, current_kpis)
            )

        if scenario_comparison is not None and len(scenario_comparison) > 0:
            recommendations.extend(
                self._recommendations_from_scenarios(scenario_comparison, current_kpis)
            )

        recommendations = self._deduplicate_and_rank(recommendations)
        return recommendations[:self._top_n]

    def _check_churn_rate(
        self, kpis: Dict[str, float], params: Dict[str, Any]
    ) -> List[Dict]:
        """Generate churn-related recommendations."""
        recs = []
        churn = kpis.get("churn_rate", 0)
        churn_target = self._kpi_targets.get("churn_rate_max", 0.10)

        if churn > churn_target:
            excess = (churn - churn_target) / churn_target * 100
            loyalty = params.get("loyalty_rewards", 1000)
            loyalty_boost_needed = min(100, excess * 2)

            recs.append({
                "id": "high_churn",
                "category": "Customer Retention",
                "priority": "high",
                "priority_score": 90,
                "title": "Reduce Customer Churn Rate",
                "description": f"Churn rate ({churn:.1%}) exceeds target ({churn_target:.1%}). "
                               f"This represents {excess:.0f}% above threshold.",
                "action": f"Increase loyalty rewards by {loyalty_boost_needed:.0f}% "
                          f"(from {loyalty:.0f} to {loyalty * (1 + loyalty_boost_needed/100):.0f} points) "
                          f"and activate a retention campaign for high-value customers.",
                "expected_impact": f"Estimated churn reduction of {excess * 0.3:.1f}%",
                "kpis_affected": ["churn_rate", "customer_retention_rate", "revenue"],
                "urgency": "immediate",
            })

        return recs

    def _check_profit_margin(
        self, kpis: Dict[str, float], params: Dict[str, Any]
    ) -> List[Dict]:
        """Generate profit margin recommendations."""
        recs = []
        margin = kpis.get("profit_margin", kpis.get("profit", 0) / max(kpis.get("revenue", 1), 1))
        target_margin = self._kpi_targets.get("profit_margin_target", 0.20)

        if margin < target_margin:
            gap_pct = (target_margin - margin) * 100
            price_increase_needed = gap_pct * 0.5

            recs.append({
                "id": "low_margin",
                "category": "Profitability",
                "priority": "high",
                "priority_score": 85,
                "title": "Improve Profit Margin",
                "description": f"Current margin ({margin:.1%}) is {gap_pct:.1f}pp below "
                               f"the {target_margin:.1%} target.",
                "action": f"Consider a {price_increase_needed:.1f}% price increase to "
                          f"${params.get('price', 50) * (1 + price_increase_needed/100):.2f}, "
                          f"or reduce operational costs by {gap_pct:.1f}pp.",
                "expected_impact": f"Margin improvement of approximately {gap_pct * 0.4:.1f}pp",
                "kpis_affected": ["profit", "profit_margin"],
                "urgency": "short_term",
            })

        return recs

    def _check_marketing_roi(
        self, kpis: Dict[str, float], params: Dict[str, Any]
    ) -> List[Dict]:
        """Generate marketing ROI recommendations."""
        recs = []
        roi = kpis.get("roi", 0)
        roi_min = self._kpi_targets.get("roi_minimum", 2.0)

        if roi < roi_min and roi > 0:
            marketing_spend = params.get("marketing_spend", 5000)
            reduction_pct = min(30, (roi_min - roi) / roi_min * 100)

            recs.append({
                "id": "low_marketing_roi",
                "category": "Marketing",
                "priority": "medium",
                "priority_score": 70,
                "title": "Improve Marketing ROI",
                "description": f"Current marketing ROI ({roi:.2f}x) is below minimum target ({roi_min:.1f}x). "
                               f"Current spend is ${marketing_spend:,.0f}/day.",
                "action": f"Reduce marketing spend by {reduction_pct:.0f}% to "
                          f"${marketing_spend * (1 - reduction_pct/100):,.0f}/day, "
                          f"or reallocate to higher-performing channels.",
                "expected_impact": f"ROI improvement of approximately {(roi_min - roi):.2f}x",
                "kpis_affected": ["roi", "profit"],
                "urgency": "short_term",
            })
        elif roi > roi_min * 2:
            recs.append({
                "id": "marketing_scale_up",
                "category": "Marketing",
                "priority": "medium",
                "priority_score": 60,
                "title": "Scale Up High-ROI Marketing",
                "description": f"Marketing ROI ({roi:.2f}x) is well above minimum, indicating room to scale spend.",
                "action": f"Increase marketing spend by 20-30% to capture additional demand "
                          f"while ROI remains favorable.",
                "expected_impact": "Estimated 10-15% demand increase with maintained profitability",
                "kpis_affected": ["demand", "revenue", "roi"],
                "urgency": "medium_term",
            })

        return recs

    def _check_competitor_gap(
        self, kpis: Dict[str, float], params: Dict[str, Any]
    ) -> List[Dict]:
        """Generate competitive pricing recommendations."""
        recs = []
        price = params.get("price", 50)
        comp_price = params.get("competitor_price", 50)
        gap = price - comp_price

        if gap > comp_price * 0.10:
            recs.append({
                "id": "competitor_price_gap",
                "category": "Competitive Strategy",
                "priority": "medium",
                "priority_score": 65,
                "title": "Close Competitor Price Gap",
                "description": f"Your price (${price:.2f}) is ${gap:.2f} ({gap/comp_price:.1%}) "
                               f"above competitor (${comp_price:.2f}), reducing demand.",
                "action": f"Consider price reduction to ${price - gap * 0.5:.2f} or "
                          f"invest in differentiation to justify the premium.",
                "expected_impact": "Estimated 8-15% demand recovery from price-sensitive customers",
                "kpis_affected": ["demand", "customer_retention_rate"],
                "urgency": "short_term",
            })

        return recs

    def _check_loyalty_utilization(
        self, kpis: Dict[str, float], params: Dict[str, Any]
    ) -> List[Dict]:
        """Generate loyalty program recommendations."""
        recs = []
        retention = kpis.get("customer_retention_rate", 0.88)
        loyalty = params.get("loyalty_rewards", 1000)
        retention_target = self._kpi_targets.get("customer_retention_min", 0.85)

        if retention < retention_target and loyalty < 2000:
            recs.append({
                "id": "loyalty_underutilized",
                "category": "Customer Loyalty",
                "priority": "low",
                "priority_score": 50,
                "title": "Boost Loyalty Program Rewards",
                "description": f"Retention ({retention:.1%}) below target ({retention_target:.1%}), "
                               f"but loyalty spend (${loyalty:.0f}) is low.",
                "action": f"Double loyalty rewards to ${loyalty * 2:.0f}/day. "
                          f"Cost-effective compared to customer acquisition.",
                "expected_impact": f"Estimated {(retention_target - retention) * 0.5 * 100:.1f}pp retention improvement",
                "kpis_affected": ["customer_retention_rate", "churn_rate"],
                "urgency": "medium_term",
            })

        return recs

    def _check_seasonal_opportunity(
        self, kpis: Dict[str, float], params: Dict[str, Any]
    ) -> List[Dict]:
        """Generate seasonal opportunity recommendations."""
        recs = []
        now = pd.Timestamp.now()
        month = now.month

        seasonal_months = {
            10: ("Q4 Holiday Season", 4),
            11: ("Black Friday / Thanksgiving", 4),
            3: ("Spring Season", 2),
            6: ("Summer Kickoff", 3),
        }

        if month in seasonal_months:
            season_name, quarter = seasonal_months[month]
            marketing = params.get("marketing_spend", 5000)

            recs.append({
                "id": "seasonal_opportunity",
                "category": "Seasonality",
                "priority": "medium",
                "priority_score": 72,
                "title": f"Prepare for {season_name}",
                "description": f"Entering high-demand season ({season_name}). "
                               f"Historical data shows 20-40% demand uplift during this period.",
                "action": f"Increase marketing spend to ${marketing * 1.5:,.0f}/day, "
                          f"build inventory buffer, and prepare promotional campaigns.",
                "expected_impact": "Estimated 20-35% revenue uplift over seasonal period",
                "kpis_affected": ["demand", "revenue", "profit"],
                "urgency": "immediate",
            })

        return recs

    def _recommendations_from_sensitivity(
        self,
        sensitivity_results: Dict,
        current_kpis: Dict[str, float],
    ) -> List[Dict]:
        """Generate recommendations from sensitivity analysis results."""
        recs = []
        tornado_data = sensitivity_results.get("tornado_data", {})

        for kpi, data in tornado_data.items():
            parameters = data.get("parameters", [])
            sensitivities = data.get("signed_sensitivity", [])

            if not parameters or not sensitivities:
                continue

            pairs = sorted(zip(parameters, sensitivities), key=lambda x: abs(x[1]), reverse=True)

            for param, sensitivity in pairs[:2]:
                if abs(sensitivity) > 5:
                    direction = "increase" if sensitivity > 0 else "decrease"
                    impact_direction = "positive" if sensitivity > 0 else "negative"

                    recs.append({
                        "id": f"sensitivity_{param}_{kpi}",
                        "category": "Optimization",
                        "priority": "medium",
                        "priority_score": min(80, 40 + abs(sensitivity)),
                        "title": f"Leverage {param.replace('_', ' ').title()} Sensitivity",
                        "description": f"A 10% change in {param} leads to a {abs(sensitivity):.1f}% "
                                       f"{impact_direction} impact on {kpi}.",
                        "action": f"Strategically {direction} {param.replace('_', ' ')} "
                                  f"to optimize {kpi} performance.",
                        "expected_impact": f"{abs(sensitivity):.1f}% {kpi} improvement potential",
                        "kpis_affected": [kpi],
                        "urgency": "short_term",
                    })

        return recs

    def _recommendations_from_scenarios(
        self,
        scenario_comparison: pd.DataFrame,
        current_kpis: Dict[str, float],
    ) -> List[Dict]:
        """Generate recommendations from scenario comparison results."""
        recs = []

        if "profit" not in scenario_comparison.columns:
            return recs

        best_profit_idx = scenario_comparison["profit"].idxmax()
        best_revenue_idx = scenario_comparison["revenue"].idxmax() if "revenue" in scenario_comparison.columns else None

        baseline_profit = scenario_comparison.loc["baseline", "profit"] if "baseline" in scenario_comparison.index else 0
        best_profit = scenario_comparison.loc[best_profit_idx, "profit"]

        if best_profit_idx != "baseline" and best_profit > baseline_profit * 1.05:
            improvement = (best_profit - baseline_profit) / max(abs(baseline_profit), 1) * 100
            recs.append({
                "id": f"adopt_scenario_{best_profit_idx}",
                "category": "Strategy",
                "priority": "high",
                "priority_score": 88,
                "title": f"Implement '{best_profit_idx.replace('_', ' ').title()}' Strategy",
                "description": f"Scenario analysis shows '{best_profit_idx}' delivers "
                               f"{improvement:.1f}% higher profit than baseline.",
                "action": f"Transition to the '{best_profit_idx}' parameter configuration.",
                "expected_impact": f"Profit improvement of ${best_profit - baseline_profit:,.0f} ({improvement:.1f}%)",
                "kpis_affected": ["profit", "revenue"],
                "urgency": "short_term",
            })

        return recs

    def _deduplicate_and_rank(self, recommendations: List[Dict]) -> List[Dict]:
        """Remove duplicate recommendations and sort by priority score."""
        seen_ids = set()
        unique_recs = []
        for rec in recommendations:
            rec_id = rec.get("id", "")
            if rec_id not in seen_ids:
                seen_ids.add(rec_id)
                unique_recs.append(rec)

        priority_order = {"high": 3, "medium": 2, "low": 1}
        return sorted(
            unique_recs,
            key=lambda r: (
                priority_order.get(r.get("priority", "low"), 0),
                r.get("priority_score", 0),
            ),
            reverse=True,
        )

    def format_for_display(self, recommendations: List[Dict]) -> pd.DataFrame:
        """
        Format recommendations as a display-ready DataFrame.

        Args:
            recommendations: List of recommendation dictionaries.

        Returns:
            DataFrame with columns for display in dashboard.
        """
        if not recommendations:
            return pd.DataFrame(columns=["#", "Category", "Priority", "Title", "Action", "Impact"])

        rows = []
        for i, rec in enumerate(recommendations, 1):
            rows.append({
                "#": i,
                "Category": rec.get("category", "General"),
                "Priority": rec.get("priority", "medium").upper(),
                "Title": rec.get("title", ""),
                "Action": rec.get("action", ""),
                "Impact": rec.get("expected_impact", ""),
                "Urgency": rec.get("urgency", "medium_term"),
            })

        return pd.DataFrame(rows)
