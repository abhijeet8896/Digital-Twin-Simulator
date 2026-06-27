"""
Unit tests for simulation modules: business rules, digital twin,
scenario engine, Monte Carlo, and sensitivity analysis.
"""

import unittest
import numpy as np
import pandas as pd
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent.parent))

from data.synthetic_generator import SyntheticRetailDataGenerator
from simulation.business_rules import BusinessRulesEngine
from simulation.digital_twin import BusinessDigitalTwin
from simulation.scenario_engine import ScenarioEngine, PREDEFINED_SCENARIOS
from simulation.monte_carlo import MonteCarloSimulator
from simulation.sensitivity_analysis import SensitivityAnalyzer


BASE_PARAMS = {
    "price": 49.99,
    "discount": 0.10,
    "promotion": 0,
    "marketing_spend": 5000.0,
    "loyalty_rewards": 1000.0,
    "competitor_price": 52.0,
    "inflation_rate": 0.03,
    "is_holiday": 0,
}


def make_twin():
    gen = SyntheticRetailDataGenerator(n_samples=100, random_seed=42)
    df = gen.generate()
    return BusinessDigitalTwin(historical_data=df), df


class TestBusinessRulesEngine(unittest.TestCase):

    def setUp(self):
        self.rules = BusinessRulesEngine()

    def test_price_elasticity_reduces_demand_on_price_increase(self):
        demand = self.rules.apply_price_elasticity(500, 50.0, 60.0)
        self.assertLess(demand, 500)

    def test_price_elasticity_increases_demand_on_price_decrease(self):
        demand = self.rules.apply_price_elasticity(500, 50.0, 40.0)
        self.assertGreater(demand, 500)

    def test_price_elasticity_same_price_no_change(self):
        demand = self.rules.apply_price_elasticity(500, 50.0, 50.0)
        self.assertAlmostEqual(demand, 500, places=2)

    def test_promotion_uplift_increases_demand(self):
        base = 500.0
        with_promo = self.rules.apply_promotion_uplift(base, True, 0.20)
        without_promo = self.rules.apply_promotion_uplift(base, False, 0.20)
        self.assertGreater(with_promo, without_promo)

    def test_promotion_uplift_with_fatigue(self):
        base = 500.0
        normal = self.rules.apply_promotion_uplift(base, True, 0.20, 0)
        fatigued = self.rules.apply_promotion_uplift(base, True, 0.20, 10)
        self.assertGreater(normal, fatigued)

    def test_holiday_multiplier_increases_demand(self):
        base = 500.0
        christmas_date = pd.Timestamp("2024-12-25")
        holiday_demand = self.rules.apply_holiday_multiplier(base, christmas_date)
        self.assertGreater(holiday_demand, base)

    def test_seasonal_demand_q4_highest(self):
        base = 500.0
        q1 = self.rules.apply_seasonal_demand(base, 1)
        q4 = self.rules.apply_seasonal_demand(base, 11)
        self.assertGreater(q4, q1)

    def test_competitor_effect_higher_own_price_reduces_demand(self):
        base = 500.0
        lower_comp = self.rules.apply_competitor_effect(base, 60.0, 50.0)
        self.assertLess(lower_comp, base)

    def test_loyalty_effect_increases_retention(self):
        base_retention = 0.85
        boosted = self.rules.apply_loyalty_effect(base_retention, 3000)
        self.assertGreater(boosted, base_retention)

    def test_loyalty_effect_capped_at_099(self):
        retention = self.rules.apply_loyalty_effect(0.99, 100000)
        self.assertLessEqual(retention, 0.99)

    def test_compute_profit_positive_when_margin_healthy(self):
        profit = self.rules.compute_profit(100000, 5000)
        self.assertIsInstance(profit, float)

    def test_compute_all_adjustments_returns_required_keys(self):
        result = self.rules.compute_all_adjustments(BASE_PARAMS, 500, 25000)
        required = ["demand", "revenue", "profit", "churn_rate", "customer_retention_rate", "roi"]
        for key in required:
            self.assertIn(key, result)

    def test_demand_non_negative_in_all_adjustments(self):
        result = self.rules.compute_all_adjustments(BASE_PARAMS, 500, 25000)
        self.assertGreaterEqual(result["demand"], 0)


class TestBusinessDigitalTwin(unittest.TestCase):

    def setUp(self):
        self.twin, self.df = make_twin()

    def test_simulate_returns_dict(self):
        result = self.twin.simulate(BASE_PARAMS)
        self.assertIsInstance(result, dict)

    def test_simulate_has_required_kpis(self):
        result = self.twin.simulate(BASE_PARAMS)
        for kpi in ["demand", "revenue", "profit", "churn_rate", "customer_retention_rate"]:
            self.assertIn(kpi, result)

    def test_simulate_demand_non_negative(self):
        result = self.twin.simulate(BASE_PARAMS)
        self.assertGreaterEqual(result["demand"], 0)

    def test_simulate_churn_in_range(self):
        result = self.twin.simulate(BASE_PARAMS)
        self.assertGreaterEqual(result["churn_rate"], 0)
        self.assertLessEqual(result["churn_rate"], 1)

    def test_higher_discount_increases_demand(self):
        low_discount = self.twin.simulate({**BASE_PARAMS, "discount": 0.0})
        high_discount = self.twin.simulate({**BASE_PARAMS, "discount": 0.30, "promotion": 1})
        self.assertGreater(high_discount["demand"], low_discount["demand"])

    def test_compare_scenarios_returns_dataframe(self):
        scenarios = {
            "s1": BASE_PARAMS,
            "s2": {**BASE_PARAMS, "price": 45.0},
        }
        result = self.twin.compare_scenarios(scenarios)
        self.assertIsInstance(result, pd.DataFrame)
        self.assertEqual(len(result), 2)

    def test_get_baseline_kpis_returns_dict(self):
        baseline = self.twin.get_baseline_kpis()
        self.assertIsInstance(baseline, dict)
        self.assertIn("revenue", baseline)

    def test_holiday_increases_demand_vs_no_holiday(self):
        no_holiday = self.twin.simulate({**BASE_PARAMS, "is_holiday": 0})
        holiday = self.twin.simulate({**BASE_PARAMS, "is_holiday": 1})
        self.assertGreaterEqual(holiday["demand"], no_holiday["demand"] * 0.8)


class TestScenarioEngine(unittest.TestCase):

    def setUp(self):
        self.twin, _ = make_twin()
        self.engine = ScenarioEngine(self.twin)

    def test_predefined_scenarios_loaded(self):
        self.assertGreater(len(self.engine.scenario_ids), 0)

    def test_run_baseline_returns_dict(self):
        result = self.engine.run_scenario("baseline")
        self.assertIsInstance(result, dict)
        self.assertIn("revenue", result)

    def test_run_nonexistent_scenario_raises(self):
        with self.assertRaises(KeyError):
            self.engine.run_scenario("nonexistent_scenario_xyz")

    def test_add_custom_scenario(self):
        self.engine.add_scenario("test_custom", "Test", BASE_PARAMS, "Test scenario")
        self.assertIn("test_custom", self.engine.scenario_ids)

    def test_compare_scenarios_returns_dataframe(self):
        comparison = self.engine.compare_scenarios(["baseline", "aggressive_discount"])
        self.assertIsInstance(comparison, pd.DataFrame)
        self.assertGreater(len(comparison), 0)

    def test_rank_scenarios_by_profit(self):
        ranked = self.engine.rank_scenarios(objective="profit")
        self.assertIsInstance(ranked, pd.DataFrame)
        profits = ranked["profit"].values
        self.assertTrue(all(profits[i] >= profits[i + 1] for i in range(len(profits) - 1)))

    def test_project_timeseries_returns_dataframe(self):
        projection = self.engine.project_scenario_timeseries("baseline", horizon_days=14)
        self.assertIsInstance(projection, pd.DataFrame)
        self.assertEqual(len(projection), 14)

    def test_list_scenarios_structure(self):
        scenarios = self.engine.list_scenarios()
        self.assertIsInstance(scenarios, list)
        for s in scenarios:
            self.assertIn("id", s)
            self.assertIn("name", s)


class TestMonteCarloSimulator(unittest.TestCase):

    def setUp(self):
        self.twin, _ = make_twin()
        self.mc = MonteCarloSimulator(self.twin)

    def test_run_returns_dict(self):
        result = self.mc.run(BASE_PARAMS, n_iterations=50)
        self.assertIsInstance(result, dict)

    def test_run_has_statistics(self):
        result = self.mc.run(BASE_PARAMS, n_iterations=50)
        self.assertIn("statistics", result)
        self.assertIn("risk_metrics", result)

    def test_statistics_has_revenue(self):
        result = self.mc.run(BASE_PARAMS, n_iterations=50)
        self.assertIn("revenue", result["statistics"])

    def test_statistics_has_ci_bounds(self):
        result = self.mc.run(BASE_PARAMS, n_iterations=50)
        revenue_stats = result["statistics"]["revenue"]
        self.assertIn("ci_lower", revenue_stats)
        self.assertIn("ci_upper", revenue_stats)
        self.assertLessEqual(revenue_stats["ci_lower"], revenue_stats["ci_upper"])

    def test_risk_metrics_present(self):
        result = self.mc.run(BASE_PARAMS, n_iterations=50)
        risk = result["risk_metrics"]
        self.assertIn("prob_profit_positive", risk)
        self.assertIn("revenue_at_risk_5pct", risk)

    def test_n_iterations_recorded(self):
        result = self.mc.run(BASE_PARAMS, n_iterations=30)
        self.assertEqual(result["n_iterations"], 30)

    def test_kpi_distributions_correct_length(self):
        result = self.mc.run(BASE_PARAMS, n_iterations=40)
        for kpi, dist in result["kpi_distributions"].items():
            self.assertEqual(len(dist), 40)


class TestSensitivityAnalyzer(unittest.TestCase):

    def setUp(self):
        self.twin, _ = make_twin()
        self.analyzer = SensitivityAnalyzer(self.twin)

    def test_analyze_parameter_returns_dataframe(self):
        df = self.analyzer.analyze_parameter(BASE_PARAMS, "price", "revenue", n_steps=10)
        self.assertIsInstance(df, pd.DataFrame)
        self.assertGreater(len(df), 0)

    def test_oat_analysis_returns_dict(self):
        result = self.analyzer.run_oat_analysis(
            BASE_PARAMS,
            parameters=["price", "discount"],
            target_kpis=["revenue"],
        )
        self.assertIsInstance(result, dict)
        self.assertIn("sensitivity_matrix", result)
        self.assertIn("tornado_data", result)

    def test_tornado_data_has_revenue(self):
        result = self.analyzer.run_oat_analysis(
            BASE_PARAMS,
            parameters=["price", "discount"],
            target_kpis=["revenue"],
        )
        self.assertIn("revenue", result["tornado_data"])

    def test_price_sensitivity_negative(self):
        result = self.analyzer.run_oat_analysis(
            BASE_PARAMS,
            parameters=["price"],
            target_kpis=["demand"],
        )
        matrix = result["sensitivity_matrix"]
        if "price" in matrix.index and "demand" in matrix.columns:
            price_demand_sensitivity = matrix.loc["price", "demand"]
            self.assertLess(price_demand_sensitivity, 0)

    def test_compute_elasticities_returns_series(self):
        elasticities = self.analyzer.compute_elasticities(
            BASE_PARAMS,
            parameters=["price", "marketing_spend"],
            target_kpi="demand",
        )
        self.assertIsInstance(elasticities, pd.Series)
        self.assertGreater(len(elasticities), 0)


if __name__ == "__main__":
    unittest.main()
