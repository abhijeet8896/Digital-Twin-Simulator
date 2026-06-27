"""
Unit tests for the SyntheticRetailDataGenerator module.
"""

import unittest
import numpy as np
import pandas as pd
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent.parent))

from data.synthetic_generator import SyntheticRetailDataGenerator


class TestSyntheticRetailDataGenerator(unittest.TestCase):
    """Tests for synthetic data generation."""

    def setUp(self):
        self.generator = SyntheticRetailDataGenerator(n_samples=100, random_seed=42)

    def test_generate_returns_dataframe(self):
        df = self.generator.generate()
        self.assertIsInstance(df, pd.DataFrame)

    def test_generate_correct_length(self):
        df = self.generator.generate()
        self.assertEqual(len(df), 100)

    def test_required_columns_present(self):
        df = self.generator.generate()
        required = [
            "date", "price", "discount", "promotion", "marketing_spend",
            "loyalty_rewards", "competitor_price", "inflation_rate",
            "is_holiday", "demand", "revenue", "profit",
        ]
        for col in required:
            self.assertIn(col, df.columns, f"Missing column: {col}")

    def test_demand_non_negative(self):
        df = self.generator.generate()
        self.assertTrue((df["demand"] >= 0).all(), "Demand contains negative values")

    def test_price_positive(self):
        df = self.generator.generate()
        self.assertTrue((df["price"] > 0).all(), "Price contains non-positive values")

    def test_discount_in_range(self):
        df = self.generator.generate()
        self.assertTrue((df["discount"] >= 0).all(), "Discount below 0")
        self.assertTrue((df["discount"] <= 1).all(), "Discount above 1")

    def test_promotion_binary(self):
        df = self.generator.generate()
        unique_vals = set(df["promotion"].unique())
        self.assertTrue(unique_vals.issubset({0, 1}), "Promotion is not binary")

    def test_is_holiday_binary(self):
        df = self.generator.generate()
        unique_vals = set(df["is_holiday"].unique())
        self.assertTrue(unique_vals.issubset({0, 1}), "is_holiday is not binary")

    def test_date_sorted(self):
        df = self.generator.generate()
        self.assertTrue(df["date"].is_monotonic_increasing, "Dates are not sorted")

    def test_churn_rate_in_range(self):
        df = self.generator.generate()
        self.assertTrue((df["churn_rate"] >= 0).all())
        self.assertTrue((df["churn_rate"] <= 1).all())

    def test_retention_rate_in_range(self):
        df = self.generator.generate()
        self.assertTrue((df["customer_retention_rate"] >= 0).all())
        self.assertTrue((df["customer_retention_rate"] <= 1).all())

    def test_reproducibility(self):
        gen1 = SyntheticRetailDataGenerator(n_samples=50, random_seed=42)
        gen2 = SyntheticRetailDataGenerator(n_samples=50, random_seed=42)
        df1 = gen1.generate()
        df2 = gen2.generate()
        pd.testing.assert_frame_equal(df1, df2)

    def test_summary_stats_keys(self):
        df = self.generator.generate()
        stats = self.generator.get_summary_stats(df)
        self.assertIn("n_samples", stats)
        self.assertIn("avg_daily_revenue", stats)
        self.assertIn("total_revenue", stats)

    def test_different_seeds_produce_different_data(self):
        gen1 = SyntheticRetailDataGenerator(n_samples=50, random_seed=1)
        gen2 = SyntheticRetailDataGenerator(n_samples=50, random_seed=2)
        df1 = gen1.generate()
        df2 = gen2.generate()
        self.assertFalse(df1["demand"].equals(df2["demand"]))

    def test_save_creates_file(self):
        import tempfile, os
        with tempfile.TemporaryDirectory() as tmpdir:
            path = os.path.join(tmpdir, "test_data.csv")
            result_path = self.generator.save(path)
            self.assertTrue(os.path.exists(result_path))

    def test_revenue_positive_when_demand_positive(self):
        df = self.generator.generate()
        pos_demand = df[df["demand"] > 0]
        self.assertTrue((pos_demand["revenue"] > 0).all())


class TestDataGeneratorEdgeCases(unittest.TestCase):
    """Edge case tests for the data generator."""

    def test_small_dataset(self):
        gen = SyntheticRetailDataGenerator(n_samples=10, random_seed=0)
        df = gen.generate()
        self.assertEqual(len(df), 10)

    def test_large_dataset(self):
        gen = SyntheticRetailDataGenerator(n_samples=500, random_seed=0)
        df = gen.generate()
        self.assertEqual(len(df), 500)

    def test_no_nan_in_output(self):
        gen = SyntheticRetailDataGenerator(n_samples=100, random_seed=42)
        df = gen.generate()
        numeric_cols = df.select_dtypes(include=[np.number]).columns
        nan_count = df[numeric_cols].isna().sum().sum()
        self.assertEqual(nan_count, 0, f"Found {nan_count} NaN values in numeric columns")


if __name__ == "__main__":
    unittest.main()
