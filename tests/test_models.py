"""
Unit tests for ML model modules: demand, pricing, customer, forecasting.
"""

import unittest
import numpy as np
import pandas as pd
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent.parent))

from data.synthetic_generator import SyntheticRetailDataGenerator
from etl.cleaning import DataCleaner
from etl.feature_engineering import FeatureEngineer
from models.demand_model import DemandPredictionModel
from models.pricing_model import PricingPredictionModel
from models.customer_model import CustomerBehaviorModel
from models.forecasting_model import StatisticalForecastingModel


def prepare_feature_data(n=300):
    gen = SyntheticRetailDataGenerator(n_samples=n, random_seed=42)
    raw = gen.generate()
    cleaner = DataCleaner()
    clean = cleaner.clean(raw)
    engineer = FeatureEngineer()
    return engineer.engineer_features(clean)


def get_xy(feature_df, target_col):
    exclude = {
        "date", "demand", "revenue", "profit", "units_sold",
        "customer_retention_rate", "churn_rate", "roi",
        "avg_order_value", "inventory_impact", "is_anomaly", "holiday_multiplier",
    }
    feat_cols = [
        c for c in feature_df.columns
        if c not in exclude and pd.api.types.is_numeric_dtype(feature_df[c])
    ]
    X = feature_df[feat_cols].fillna(0).replace([np.inf, -np.inf], 0)
    y = feature_df[target_col].fillna(0)
    return X, y


class TestDemandPredictionModel(unittest.TestCase):

    @classmethod
    def setUpClass(cls):
        cls.feature_df = prepare_feature_data(200)
        n = len(cls.feature_df)
        split = int(n * 0.8)
        cls.train_df = cls.feature_df.iloc[:split]
        cls.test_df = cls.feature_df.iloc[split:]
        cls.X_train, cls.y_train = get_xy(cls.train_df, "demand")
        cls.X_test, cls.y_test = get_xy(cls.test_df, "demand")

    def test_model_initializes(self):
        model = DemandPredictionModel()
        self.assertFalse(model.is_fitted)

    def test_train_returns_metrics(self):
        model = DemandPredictionModel()
        metrics = model.train(self.X_train, self.y_train)
        self.assertIsInstance(metrics, dict)
        self.assertIn("train_rmse", metrics)
        self.assertIn("train_r2", metrics)

    def test_is_fitted_after_train(self):
        model = DemandPredictionModel()
        model.train(self.X_train, self.y_train)
        self.assertTrue(model.is_fitted)

    def test_predict_returns_array(self):
        model = DemandPredictionModel()
        model.train(self.X_train, self.y_train)
        preds = model.predict(self.X_test)
        self.assertIsInstance(preds, np.ndarray)
        self.assertEqual(len(preds), len(self.X_test))

    def test_predict_non_negative(self):
        model = DemandPredictionModel()
        model.train(self.X_train, self.y_train)
        preds = model.predict(self.X_test)
        self.assertTrue((preds >= 0).all())

    def test_evaluate_returns_metrics(self):
        model = DemandPredictionModel()
        model.train(self.X_train, self.y_train)
        metrics = model.evaluate(self.X_test, self.y_test, prefix="test")
        self.assertIn("test_rmse", metrics)
        self.assertIn("test_r2", metrics)
        self.assertIn("test_mape", metrics)

    def test_predict_raises_if_not_fitted(self):
        model = DemandPredictionModel()
        with self.assertRaises(RuntimeError):
            model.predict(self.X_test)

    def test_feature_importance_available(self):
        model = DemandPredictionModel()
        model.train(self.X_train, self.y_train)
        imp = model.get_feature_importance()
        self.assertIsNotNone(imp)
        self.assertGreater(len(imp), 0)

    def test_save_and_load(self):
        import tempfile
        model = DemandPredictionModel()
        model.train(self.X_train, self.y_train)
        preds_before = model.predict(self.X_test)

        with tempfile.TemporaryDirectory() as tmpdir:
            model.save(tmpdir)
            model2 = DemandPredictionModel()
            model2.load(tmpdir)
            preds_after = model2.predict(self.X_test)
            np.testing.assert_array_almost_equal(preds_before, preds_after, decimal=3)

    def test_predict_with_confidence(self):
        model = DemandPredictionModel()
        model.train(self.X_train, self.y_train)
        mean, lower, upper = model.predict_with_confidence(self.X_test.head(10), n_iterations=20)
        self.assertEqual(len(mean), 10)
        self.assertTrue((upper >= lower).all())


class TestPricingPredictionModel(unittest.TestCase):

    @classmethod
    def setUpClass(cls):
        cls.feature_df = prepare_feature_data(200)
        n = len(cls.feature_df)
        split = int(n * 0.8)
        cls.X_train, cls.y_train = get_xy(cls.feature_df.iloc[:split], "revenue")
        cls.X_test, cls.y_test = get_xy(cls.feature_df.iloc[split:], "revenue")

    def test_train_and_predict(self):
        model = PricingPredictionModel()
        model.train(self.X_train, self.y_train)
        preds = model.predict(self.X_test)
        self.assertEqual(len(preds), len(self.X_test))
        self.assertTrue((preds >= 0).all())

    def test_evaluate_metrics(self):
        model = PricingPredictionModel()
        model.train(self.X_train, self.y_train)
        metrics = model.evaluate(self.X_test, self.y_test, prefix="test")
        self.assertIn("test_r2", metrics)

    def test_r2_reasonable(self):
        model = PricingPredictionModel()
        model.train(self.X_train, self.y_train)
        metrics = model.evaluate(self.X_test, self.y_test, prefix="test")
        self.assertGreater(metrics["test_r2"], -5.0)


class TestCustomerBehaviorModel(unittest.TestCase):

    @classmethod
    def setUpClass(cls):
        cls.feature_df = prepare_feature_data(200)
        n = len(cls.feature_df)
        split = int(n * 0.8)
        cls.X_train, cls.y_train = get_xy(cls.feature_df.iloc[:split], "churn_rate")
        cls.X_test, cls.y_test = get_xy(cls.feature_df.iloc[split:], "churn_rate")

    def test_train_returns_auc(self):
        model = CustomerBehaviorModel()
        metrics = model.train(self.X_train, self.y_train)
        self.assertIn("train_auc", metrics)
        self.assertGreaterEqual(metrics["train_auc"], 0.4)

    def test_predict_probabilities(self):
        model = CustomerBehaviorModel()
        model.train(self.X_train, self.y_train)
        proba = model.predict(self.X_test)
        self.assertTrue((proba >= 0).all())
        self.assertTrue((proba <= 1).all())

    def test_retention_rate_complement(self):
        model = CustomerBehaviorModel()
        model.train(self.X_train, self.y_train)
        churn = model.predict(self.X_test)
        retention = model.predict_retention_rate(self.X_test)
        np.testing.assert_array_almost_equal(churn + retention, np.ones(len(churn)), decimal=5)


class TestStatisticalForecastingModel(unittest.TestCase):

    @classmethod
    def setUpClass(cls):
        gen = SyntheticRetailDataGenerator(n_samples=180, random_seed=42)
        cls.df = gen.generate()

    def test_train_returns_metrics(self):
        model = StatisticalForecastingModel()
        metrics = model.train(self.df, date_col="date", target_col="demand")
        self.assertIsInstance(metrics, dict)
        self.assertTrue(model.is_fitted)

    def test_forecast_returns_dataframe(self):
        model = StatisticalForecastingModel()
        model.train(self.df, date_col="date", target_col="demand")
        forecast = model.forecast(horizon_days=30)
        self.assertIsInstance(forecast, pd.DataFrame)
        self.assertEqual(len(forecast), 30)

    def test_forecast_has_required_columns(self):
        model = StatisticalForecastingModel()
        model.train(self.df, date_col="date", target_col="demand")
        forecast = model.forecast(horizon_days=14)
        self.assertIn("date", forecast.columns)
        self.assertIn("forecast", forecast.columns)

    def test_forecast_non_negative(self):
        model = StatisticalForecastingModel()
        model.train(self.df, date_col="date", target_col="demand")
        forecast = model.forecast(horizon_days=14)
        self.assertTrue((forecast["forecast"] >= 0).all())

    def test_confidence_intervals_ordered(self):
        model = StatisticalForecastingModel()
        model.train(self.df, date_col="date", target_col="demand")
        forecast = model.forecast(horizon_days=14)
        if "upper_ci" in forecast.columns and "lower_ci" in forecast.columns:
            self.assertTrue((forecast["upper_ci"] >= forecast["lower_ci"]).all())


if __name__ == "__main__":
    unittest.main()
