"""
Scenario simulation engine for the Digital Twin Business Analytics System.

Provides scenario management, multi-scenario comparison, and parameter
sweep capabilities for business strategy evaluation.
"""

import logging
from typing import Any, Dict, List, Optional, Tuple

import numpy as np
import pandas as pd

from config.settings import get_config
from simulation.digital_twin import BusinessDigitalTwin

logger = logging.getLogger(__name__)


PREDEFINED_SCENARIOS = {
    "baseline": {
        "name": "Baseline",
        "description": "Current operating parameters with no changes",
        "params": {
            "price": 49.99,
            "discount": 0.0,
            "promotion": 0,
            "marketing_spend": 5000.0,
            "loyalty_rewards": 1000.0,
            "competitor_price": 52.0,
            "inflation_rate": 0.03,
            "is_holiday": 0,
        },
    },
    "aggressive_discount": {
        "name": "Aggressive Discount",
        "description": "20% discount with promotion to drive volume",
        "params": {
            "price": 49.99,
            "discount": 0.20,
            "promotion": 1,
            "marketing_spend": 8000.0,
            "loyalty_rewards": 1500.0,
            "competitor_price": 52.0,
            "inflation_rate": 0.03,
            "is_holiday": 0,
        },
    },
    "premium_pricing": {
        "name": "Premium Pricing",
        "description": "10% price increase targeting premium segment",
        "params": {
            "price": 54.99,
            "discount": 0.0,
            "promotion": 0,
            "marketing_spend": 6000.0,
            "loyalty_rewards": 2000.0,
            "competitor_price": 52.0,
            "inflation_rate": 0.03,
            "is_holiday": 0,
        },
    },
    "marketing_blitz": {
        "name": "Marketing Blitz",
        "description": "Triple marketing spend with moderate discount",
        "params": {
            "price": 49.99,
            "discount": 0.10,
            "promotion": 1,
            "marketing_spend": 15000.0,
            "loyalty_rewards": 1200.0,
            "competitor_price": 52.0,
            "inflation_rate": 0.03,
            "is_holiday": 0,
        },
    },
    "holiday_season": {
        "name": "Holiday Season",
        "description": "Holiday period with seasonal pricing and promotions",
        "params": {
            "price": 44.99,
            "discount": 0.15,
            "promotion": 1,
            "marketing_spend": 12000.0,
            "loyalty_rewards": 2500.0,
            "competitor_price": 48.0,
            "inflation_rate": 0.03,
            "is_holiday": 1,
        },
    },
    "competitive_response": {
        "name": "Competitive Response",
        "description": "Match competitor price cut with loyalty boost",
        "params": {
            "price": 45.99,
            "discount": 0.05,
            "promotion": 0,
            "marketing_spend": 7000.0,
            "loyalty_rewards": 3000.0,
            "competitor_price": 46.0,
            "inflation_rate": 0.03,
            "is_holiday": 0,
        },
    },
    "cost_optimization": {
        "name": "Cost Optimization",
        "description": "Reduce marketing spend while maintaining price",
        "params": {
            "price": 49.99,
            "discount": 0.0,
            "promotion": 0,
            "marketing_spend": 2500.0,
            "loyalty_rewards": 800.0,
            "competitor_price": 52.0,
            "inflation_rate": 0.03,
            "is_holiday": 0,
        },
    },
    "loyalty_focus": {
        "name": "Loyalty Focus",
        "description": "Maximize loyalty rewards to drive retention",
        "params": {
            "price": 49.99,
            "discount": 0.05,
            "promotion": 0,
            "marketing_spend": 5000.0,
            "loyalty_rewards": 5000.0,
            "competitor_price": 52.0,
            "inflation_rate": 0.03,
            "is_holiday": 0,
        },
    },
}


class ScenarioEngine:
    """
    Manages scenario definitions, simulation execution, and result aggregation.

    Provides:
    - Predefined scenario library
    - Custom scenario creation and management
    - Multi-scenario comparison with KPI delta computation
    - Scenario ranking by business objective
    - Time-series scenario projection
    """

    def __init__(self, digital_twin: BusinessDigitalTwin) -> None:
        """
        Initialize the scenario engine.

        Args:
            digital_twin: Initialized BusinessDigitalTwin instance.
        """
        self.config = get_config()
        self._twin = digital_twin
        self._scenarios: Dict[str, Dict] = dict(PREDEFINED_SCENARIOS)
        self._results_cache: Dict[str, Dict] = {}
        logger.info(f"ScenarioEngine initialized with {len(self._scenarios)} predefined scenarios")

    def add_scenario(
        self,
        scenario_id: str,
        name: str,
        params: Dict[str, Any],
        description: str = "",
    ) -> None:
        """
        Register a custom scenario.

        Args:
            scenario_id: Unique identifier for the scenario.
            name: Human-readable scenario name.
            params: Business parameter dictionary.
            description: Optional scenario description.
        """
        self._scenarios[scenario_id] = {
            "name": name,
            "description": description,
            "params": params,
        }
        if scenario_id in self._results_cache:
            del self._results_cache[scenario_id]
        logger.info(f"Scenario registered: {scenario_id} ({name})")

    def run_scenario(
        self,
        scenario_id: str,
        simulation_date: Optional[pd.Timestamp] = None,
        force_refresh: bool = False,
    ) -> Dict[str, Any]:
        """
        Execute a single scenario simulation.

        Args:
            scenario_id: ID of the scenario to run.
            simulation_date: Simulation date context.
            force_refresh: If True, bypass results cache.

        Returns:
            KPI results dictionary for the scenario.

        Raises:
            KeyError: If scenario_id is not registered.
        """
        if scenario_id not in self._scenarios:
            raise KeyError(f"Scenario '{scenario_id}' not found. Available: {list(self._scenarios.keys())}")

        cache_key = f"{scenario_id}_{simulation_date}"
        if not force_refresh and cache_key in self._results_cache:
            return self._results_cache[cache_key]

        scenario = self._scenarios[scenario_id]
        result = self._twin.simulate(scenario["params"], simulation_date)
        result["scenario_name"] = scenario["name"]
        result["scenario_id"] = scenario_id
        result["description"] = scenario.get("description", "")

        self._results_cache[cache_key] = result
        return result

    def run_all_scenarios(
        self,
        simulation_date: Optional[pd.Timestamp] = None,
    ) -> Dict[str, Dict[str, Any]]:
        """
        Execute all registered scenarios.

        Args:
            simulation_date: Simulation date context.

        Returns:
            Dictionary mapping scenario IDs to KPI result dictionaries.
        """
        results = {}
        for scenario_id in self._scenarios:
            logger.info(f"Running scenario: {scenario_id}")
            results[scenario_id] = self.run_scenario(scenario_id, simulation_date)
        return results

    def compare_scenarios(
        self,
        scenario_ids: Optional[List[str]] = None,
        baseline_id: str = "baseline",
        simulation_date: Optional[pd.Timestamp] = None,
    ) -> pd.DataFrame:
        """
        Compare scenarios against baseline with absolute and percentage deltas.

        Args:
            scenario_ids: List of scenario IDs to compare. Defaults to all.
            baseline_id: ID of the baseline scenario for delta computation.
            simulation_date: Simulation date context.

        Returns:
            DataFrame with KPI values and deltas for each scenario.
        """
        ids = scenario_ids or list(self._scenarios.keys())

        all_results = {}
        for sid in ids:
            all_results[sid] = self.run_scenario(sid, simulation_date)

        baseline = all_results.get(baseline_id, {})

        kpi_cols = [
            "demand", "units_sold", "revenue", "profit", "profit_margin",
            "customer_retention_rate", "churn_rate", "roi", "avg_order_value",
        ]

        rows = []
        for sid, result in all_results.items():
            row = {
                "scenario_id": sid,
                "scenario_name": self._scenarios[sid]["name"],
            }
            for col in kpi_cols:
                val = result.get(col, 0)
                base_val = baseline.get(col, 1)
                row[col] = round(float(val), 4)
                if base_val != 0:
                    row[f"{col}_delta_pct"] = round(
                        (float(val) - float(base_val)) / abs(float(base_val)) * 100, 2
                    )
                else:
                    row[f"{col}_delta_pct"] = 0.0
            rows.append(row)

        return pd.DataFrame(rows).set_index("scenario_id")

    def rank_scenarios(
        self,
        objective: str = "profit",
        scenario_ids: Optional[List[str]] = None,
        simulation_date: Optional[pd.Timestamp] = None,
    ) -> pd.DataFrame:
        """
        Rank scenarios by a specified business objective KPI.

        Args:
            objective: KPI column to rank by ('profit', 'revenue', 'roi', etc.).
            scenario_ids: Scenarios to rank. Defaults to all.
            simulation_date: Simulation date context.

        Returns:
            DataFrame ranked by objective, best scenario first.
        """
        comparison = self.compare_scenarios(
            scenario_ids=scenario_ids,
            simulation_date=simulation_date,
        )

        if objective not in comparison.columns:
            available = [c for c in comparison.columns if not c.endswith("_delta_pct")]
            raise ValueError(f"Objective '{objective}' not found. Available: {available}")

        ascending = objective in ("churn_rate",)
        return comparison.sort_values(objective, ascending=ascending)

    def project_scenario_timeseries(
        self,
        scenario_id: str,
        horizon_days: int = 90,
        start_date: Optional[pd.Timestamp] = None,
    ) -> pd.DataFrame:
        """
        Project a scenario's KPIs over a multi-day horizon.

        Applies day-of-week and seasonal variation to create realistic
        time-series projections from a single scenario configuration.

        Args:
            scenario_id: Scenario to project.
            horizon_days: Number of days to project.
            start_date: Start date (defaults to tomorrow).

        Returns:
            DataFrame with daily KPI projections.
        """
        if scenario_id not in self._scenarios:
            raise KeyError(f"Scenario '{scenario_id}' not found")

        scenario = self._scenarios[scenario_id]
        params = scenario["params"]

        start = start_date or (pd.Timestamp.now() + pd.Timedelta(days=1)).normalize()
        dates = pd.date_range(start=start, periods=horizon_days, freq="D")

        seasonal_factors = {
            1: 0.85, 2: 0.85, 3: 0.90, 4: 1.05, 5: 1.05, 6: 1.05,
            7: 1.10, 8: 1.10, 9: 1.05, 10: 1.20, 11: 1.30, 12: 1.40,
        }
        dow_factors = {0: 0.85, 1: 0.88, 2: 0.90, 3: 0.92, 4: 0.95, 5: 1.20, 6: 1.15}

        records = []
        rng = np.random.default_rng(42)

        for date in dates:
            is_holiday = 1 if (date.month == 12 and 23 <= date.day <= 26) else 0
            day_params = {
                **params,
                "is_holiday": is_holiday,
            }

            kpis = self._twin.simulate(day_params, simulation_date=date)

            seasonal = seasonal_factors.get(date.month, 1.0)
            dow = dow_factors.get(date.dayofweek, 1.0)
            noise = rng.uniform(0.92, 1.08)
            combined_factor = seasonal * dow * noise

            record = {
                "date": date,
                "demand": round(kpis["demand"] * combined_factor, 1),
                "revenue": round(kpis["revenue"] * combined_factor, 2),
                "profit": round(kpis["profit"] * combined_factor, 2),
                "units_sold": round(kpis["units_sold"] * combined_factor, 1),
                "churn_rate": kpis["churn_rate"],
                "customer_retention_rate": kpis["customer_retention_rate"],
                "roi": kpis["roi"],
                "avg_order_value": kpis["avg_order_value"],
                "marketing_spend": params.get("marketing_spend", 5000.0),
                "is_holiday": is_holiday,
                "scenario_id": scenario_id,
                "scenario_name": scenario["name"],
            }
            records.append(record)

        return pd.DataFrame(records)

    def get_scenario_params(self, scenario_id: str) -> Dict[str, Any]:
        """
        Return parameters for a registered scenario.

        Args:
            scenario_id: Scenario identifier.

        Returns:
            Parameter dictionary for the scenario.
        """
        if scenario_id not in self._scenarios:
            raise KeyError(f"Scenario '{scenario_id}' not found")
        return self._scenarios[scenario_id]["params"].copy()

    def list_scenarios(self) -> List[Dict[str, str]]:
        """
        Return metadata for all registered scenarios.

        Returns:
            List of dictionaries with id, name, and description.
        """
        return [
            {
                "id": sid,
                "name": info["name"],
                "description": info.get("description", ""),
            }
            for sid, info in self._scenarios.items()
        ]

    @property
    def scenario_ids(self) -> List[str]:
        """Return list of all registered scenario IDs."""
        return list(self._scenarios.keys())

    @property
    def scenario_names(self) -> Dict[str, str]:
        """Return mapping of scenario IDs to display names."""
        return {sid: info["name"] for sid, info in self._scenarios.items()}
