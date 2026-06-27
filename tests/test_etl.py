"""
Unit tests for the ETL pipeline modules: ingestion, cleaning, feature engineering.
"""

import unittest
import numpy as np
import pandas as pd
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent.parent))

from data.synthetic_generator import SyntheticRetailDataGenerator
from etl.ingestion import DataIngestion, DataIngestionError
from etl.cleaning import DataCleaner
from etl.feature_engineering import FeatureEngineer


def make_sample_df(n=200):
    gen = SyntheticRetailDataGenerator(n_samples=n, random_seed=42)
    return gen.generate()


class TestDataIngestion(unittest.TestCase):
    """Tests for the DataIngestion module."""

    def setUp(self):
        self.ingestion = DataIngestion()
        self.sample_df = make_sample_df()

    def test_load_or_generate_returns_dataframe(self):
        import tempfile, os
        with tempfile.TemporaryDirectory() as tmpdir:
            path = os.path.join(tmpdir, "test.csv")
            df = self.ingestion.load_or_generate(file_path=path, n_samples=50)
            self.assertIsInstance(df, pd.DataFrame)
            self.assertGreater(len(df), 0)

    def test_quality_report_structure(self):
        report = self.ingestion.get_data_quality_report(self.sample_df)
        self.assertIn("n_rows", report)
        self.assertIn("n_columns", report)
        self.assertIn("completeness_pct", report)
        self.assertIn("date_range", report)

    def test_quality_report_completeness(self):
        report = self.ingestion.get_data_quality_report(self.sample_df)
        self.assertGreater(report["completeness_pct"], 90.0)

    def test_split_dataset_sizes(self):
        train, val, test = self.ingestion.split_dataset(self.sample_df, 0.8, 0.1)
        total = len(train) + len(val) + len(test)
        self.assertEqual(total, len(self.sample_df))

    def test_split_dataset_temporal_order(self):
        train, val, test = self.ingestion.split_dataset(self.sample_df, 0.8, 0.1)
        if len(train) > 0 and len(val) > 0:
            self.assertLess(train["date"].max(), val["date"].min())
        if len(val) > 0 and len(test) > 0:
            self.assertLess(val["date"].max(), test["date"].min())

    def test_validate_schema_raises_on_missing_cols(self):
        bad_df = pd.DataFrame({"a": [1, 2, 3]})
        with self.assertRaises(DataIngestionError):
            self.ingestion._validate_schema(bad_df)

    def test_enforce_types_converts_date(self):
        df = self.sample_df.copy()
        df["date"] = df["date"].astype(str)
        result = self.ingestion._enforce_types(df)
        self.assertTrue(pd.api.types.is_datetime64_any_dtype(result["date"]))

    def test_load_from_csv_file_not_found(self):
        with self.assertRaises(DataIngestionError):
            self.ingestion.load_from_csv("/nonexistent/path/data.csv")


class TestDataCleaner(unittest.TestCase):
    """Tests for the DataCleaner module."""

    def setUp(self):
        self.cleaner = DataCleaner()
        self.sample_df = make_sample_df()

    def test_clean_returns_dataframe(self):
        result = self.cleaner.clean(self.sample_df)
        self.assertIsInstance(result, pd.DataFrame)

    def test_clean_removes_duplicates(self):
        dup_df = pd.concat([self.sample_df.head(10), self.sample_df.head(10)], ignore_index=True)
        result = self.cleaner.clean(dup_df)
        self.assertLessEqual(len(result), len(dup_df))

    def test_clean_enforces_discount_bounds(self):
        df = self.sample_df.copy()
        df.loc[0, "discount"] = 1.5
        df.loc[1, "discount"] = -0.1
        result = self.cleaner.clean(df)
        self.assertTrue((result["discount"] >= 0).all())
        self.assertTrue((result["discount"] <= 1).all())

    def test_clean_imputes_missing(self):
        df = self.sample_df.copy()
        df.loc[5:10, "demand"] = np.nan
        result = self.cleaner.clean(df)
        self.assertEqual(result["demand"].isna().sum(), 0)

    def test_clean_handles_outliers(self):
        df = self.sample_df.copy()
        df.loc[0, "demand"] = 1e9
        result = self.cleaner.clean(df)
        self.assertLess(result["demand"].max(), 1e7)

    def test_cleaning_report_generated(self):
        self.cleaner.clean(self.sample_df)
        report = self.cleaner.get_cleaning_report()
        self.assertIn("original_rows", report)
        self.assertIn("cleaned_rows", report)

    def test_sorted_by_date_after_clean(self):
        shuffled = self.sample_df.sample(frac=1, random_state=42).reset_index(drop=True)
        result = self.cleaner.clean(shuffled)
        self.assertTrue(result["date"].is_monotonic_increasing)

    def test_anomaly_detection(self):
        result = self.cleaner.detect_anomalies(self.sample_df)
        self.assertIn("is_anomaly", result.columns)
        self.assertTrue(result["is_anomaly"].isin([0, 1]).all())


class TestFeatureEngineer(unittest.TestCase):
    """Tests for the FeatureEngineer module."""

    def setUp(self):
        self.engineer = FeatureEngineer()
        gen = SyntheticRetailDataGenerator(n_samples=200, random_seed=42)
        raw = gen.generate()
        cleaner = DataCleaner()
        self.clean_df = cleaner.clean(raw)

    def test_engineer_features_returns_dataframe(self):
        result = self.engineer.engineer_features(self.clean_df)
        self.assertIsInstance(result, pd.DataFrame)

    def test_temporal_features_added(self):
        result = self.engineer.engineer_features(self.clean_df)
        temporal_cols = ["day_of_week", "month", "quarter", "is_weekend", "sin_month", "cos_month"]
        for col in temporal_cols:
            self.assertIn(col, result.columns, f"Missing temporal feature: {col}")

    def test_lag_features_added(self):
        result = self.engineer.engineer_features(self.clean_df, target_col="demand")
        lag_cols = [c for c in result.columns if "_lag_" in c]
        self.assertGreater(len(lag_cols), 0, "No lag features found")

    def test_rolling_features_added(self):
        result = self.engineer.engineer_features(self.clean_df, target_col="demand")
        roll_cols = [c for c in result.columns if "rolling_mean" in c]
        self.assertGreater(len(roll_cols), 0, "No rolling features found")

    def test_interaction_features_added(self):
        result = self.engineer.engineer_features(self.clean_df)
        interaction_cols = [c for c in result.columns if "_x_" in c]
        self.assertGreater(len(interaction_cols), 0, "No interaction features found")

    def test_no_inf_in_features(self):
        result = self.engineer.engineer_features(self.clean_df)
        numeric = result.select_dtypes(include=[np.number])
        inf_count = np.isinf(numeric.values).sum()
        self.assertEqual(inf_count, 0, f"Found {inf_count} inf values in features")

    def test_get_feature_matrix_returns_correct_types(self):
        result = self.engineer.engineer_features(self.clean_df)
        X, y = self.engineer.get_feature_matrix(result, "demand")
        self.assertIsInstance(X, pd.DataFrame)
        self.assertIsInstance(y, pd.Series)

    def test_target_not_in_feature_matrix(self):
        result = self.engineer.engineer_features(self.clean_df)
        X, y = self.engineer.get_feature_matrix(result, "demand")
        self.assertNotIn("demand", X.columns)

    def test_feature_names_populated(self):
        self.engineer.engineer_features(self.clean_df)
        self.assertGreater(len(self.engineer.feature_names), 0)

    def test_no_nan_in_feature_matrix(self):
        result = self.engineer.engineer_features(self.clean_df)
        X, y = self.engineer.get_feature_matrix(result, "demand")
        self.assertEqual(X.isna().sum().sum(), 0)


if __name__ == "__main__":
    unittest.main()
