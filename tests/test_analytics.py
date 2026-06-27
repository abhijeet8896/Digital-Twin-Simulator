"""
Unit tests for analytics modules: KPI engine, explainability, recommendations.
"""

import unittest
import numpy as np
import pandas as pd
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent.parent))

from data.synthetic_generator import SyntheticRetailDataGenerator
from simulation.digital_twin import BusinessDigitalTwin
from analytics.kpi_engine import KPIEngine
from analytics.recommendations import RecommendationEngine
from analytics.explainability import ModelExplainer


def make_sample_df(n=150):
    gen = SyntheticRetailDataGenerator(n_samples=n, random_seed=42)
    return gen.generate()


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


class TestKPIEngine(unittest.TestCase):

    def setUp(self):
        self.engine = KPIEngine()
        self.df = make_sample_df()

    def test_compute_historical_kpis_daily(self):
        result = self.engine.compute_historical_kpis(self.df, period="D")
        self.assertIsInstance(result, pd.DataFrame)
        self.assertGreater(len(result), 0)

    def test_compute_historical_kpis_weekly(self):
        result = self.engine.compute_historical_kpis(self.df, period="W")
        self.assertIsInstance(result, pd.DataFrame)
        self.assertLess(len(result), len(self.df))

    def test_compute_historical_kpis_monthly(self):
        result = self.engine.compute_historical_kpis(self.df, period="ME")
        self.assertIsInstance(result, pd.DataFrame)
        self.assertLess(len(result), len(self.df))

    def test_compute_period_summary_structure(self):
        summary = self.engine.compute_period_summary(self.df, lookback_days=30)
        self.assertIsInstance(summary, dict)
        if "revenue" in summary:
            self.assertIn("current_value", summary["revenue"])
            self.assertIn("pct_change", summary["revenue"])
            self.assertIn("trend", summary["revenue"])

    def test_compute_period_summary_trend_values(self):
        summary = self.engine.compute_period_summary(self.df, lookback_days=30)
        for kpi, info in summary.items():
            self.assertIn(info["trend"], ["up", "down", "flat"])

    def test_compute_target_gaps_structure(self):
        current_kpis = {
            "revenue": 20000,
            "customer_retention_rate": 0.82,
            "churn_rate": 0.15,
            "roi": 1.5,
            "profit_margin": 0.15,
        }
        gaps = self.engine.compute_target_gaps(current_kpis)
        self.assertIsInstance(gaps, dict)
        for kpi, gap_info in gaps.items():
            self.assertIn("current", gap_info)
            self.assertIn("target", gap_info)
            self.assertIn("on_track", gap_info)

    def test_compute_model_accuracy_kpis(self):
        y_true = np.array([100, 200, 150, 300, 250])
        y_pred = np.array([110, 190, 160, 290, 240])
        metrics = self.engine.compute_model_accuracy_kpis(y_true, y_pred)
        self.assertIn("rmse", metrics)
        self.assertIn("mae", metrics)
        self.assertIn("r2", metrics)
        self.assertIn("mape", metrics)
        self.assertGreater(metrics["r2"], 0.9)

    def test_format_kpi_value_currency(self):
        formatted = self.engine.format_kpi_value("revenue", 1500000)
        self.assertIn("M", formatted)

    def test_format_kpi_value_percent(self):
        formatted = self.engine.format_kpi_value("churn_rate", 0.12)
        self.assertIn("%", formatted)

    def test_aggregate_scenario_kpis(self):
        scenario_results = {
            "s1": {"revenue": 10000, "profit": 2000, "demand": 200},
            "s2": {"revenue": 12000, "profit": 2500, "demand": 250},
        }
        agg = self.engine.aggregate_scenario_kpis(scenario_results, ["revenue", "profit"])
        self.assertIsInstance(agg, pd.DataFrame)
        self.assertEqual(len(agg), 2)


class TestRecommendationEngine(unittest.TestCase):

    def setUp(self):
        self.engine = RecommendationEngine()

    def test_generate_returns_list(self):
        kpis = {
            "churn_rate": 0.20,
            "customer_retention_rate": 0.80,
            "profit_margin": 0.10,
            "roi": 1.5,
            "revenue": 20000,
            "profit": 2000,
        }
        recs = self.engine.generate(kpis, BASE_PARAMS)
        self.assertIsInstance(recs, list)

    def test_high_churn_triggers_recommendation(self):
        kpis = {
            "churn_rate": 0.25,
            "customer_retention_rate": 0.75,
            "profit_margin": 0.20,
            "roi": 3.0,
            "revenue": 20000,
            "profit": 4000,
        }
        recs = self.engine.generate(kpis, BASE_PARAMS)
        categories = [r.get("category") for r in recs]
        self.assertIn("Customer Retention", categories)

    def test_low_margin_triggers_recommendation(self):
        kpis = {
            "churn_rate": 0.08,
            "customer_retention_rate": 0.92,
            "profit_margin": 0.05,
            "roi": 3.0,
            "revenue": 20000,
            "profit": 1000,
        }
        recs = self.engine.generate(kpis, BASE_PARAMS)
        categories = [r.get("category") for r in recs]
        self.assertIn("Profitability", categories)

    def test_recommendations_have_required_fields(self):
        kpis = {"churn_rate": 0.20, "profit_margin": 0.05, "roi": 1.0, "revenue": 20000, "profit": 1000}
        recs = self.engine.generate(kpis, BASE_PARAMS)
        for rec in recs:
            self.assertIn("title", rec)
            self.assertIn("action", rec)
            self.assertIn("priority", rec)
            self.assertIn("category", rec)

    def test_recommendations_sorted_by_priority(self):
        kpis = {"churn_rate": 0.20, "profit_margin": 0.05, "roi": 1.0, "revenue": 20000, "profit": 1000}
        recs = self.engine.generate(kpis, BASE_PARAMS)
        if len(recs) >= 2:
            priority_order = {"high": 3, "medium": 2, "low": 1}
            for i in range(len(recs) - 1):
                p1 = priority_order.get(recs[i].get("priority", "low"), 0)
                p2 = priority_order.get(recs[i + 1].get("priority", "low"), 0)
                self.assertGreaterEqual(p1, p2)

    def test_format_for_display_returns_dataframe(self):
        kpis = {"churn_rate": 0.20, "profit_margin": 0.05, "roi": 1.0, "revenue": 20000, "profit": 1000}
        recs = self.engine.generate(kpis, BASE_PARAMS)
        df = self.engine.format_for_display(recs)
        self.assertIsInstance(df, pd.DataFrame)

    def test_empty_recommendations_format_for_display(self):
        df = self.engine.format_for_display([])
        self.assertIsInstance(df, pd.DataFrame)
        self.assertEqual(len(df), 0)

    def test_max_recommendations_respected(self):
        kpis = {"churn_rate": 0.20, "profit_margin": 0.05, "roi": 1.0,
                "customer_retention_rate": 0.75, "revenue": 20000, "profit": 1000}
        recs = self.engine.generate(kpis, BASE_PARAMS)
        self.assertLessEqual(len(recs), self.engine._top_n)


class TestModelExplainer(unittest.TestCase):

    def setUp(self):
        self.explainer = ModelExplainer()

    def test_fallback_importance_returns_dataframe(self):
        names = ["price", "discount", "promotion", "marketing_spend"]
        result = self.explainer._fallback_importance("test_model", names)
        self.assertIsInstance(result, pd.DataFrame)
        self.assertEqual(len(result), len(names))
        self.assertIn("feature", result.columns)
        self.assertIn("importance", result.columns)

    def test_fallback_importance_sums_to_one(self):
        names = ["a", "b", "c", "d"]
        result = self.explainer._fallback_importance("test_model", names)
        self.assertAlmostEqual(result["importance"].sum(), 1.0, places=5)

    def test_compute_shap_without_explainer(self):
        X = pd.DataFrame({"a": [1, 2, 3], "b": [4, 5, 6]})
        result = self.explainer.compute_shap_values("nonexistent_model", X)
        self.assertIsNone(result)

    def test_explain_prediction_without_explainer(self):
        X = pd.DataFrame({"price": [50.0], "discount": [0.1]})
        result = self.explainer.explain_prediction("nonexistent", X, ["price", "discount"])
        self.assertIsInstance(result, dict)
        self.assertIn("model_name", result)


if __name__ == "__main__":
    unittest.main()
