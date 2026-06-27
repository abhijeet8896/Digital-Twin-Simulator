"""
ETL pipeline orchestrator for the Digital Twin system.

Coordinates ingestion, cleaning, and feature engineering into a
unified pipeline with logging, validation, and artifact persistence.
"""

import logging
from pathlib import Path
from typing import Dict, Optional, Tuple

import pandas as pd

from config.settings import get_config
from etl.ingestion import DataIngestion
from etl.cleaning import DataCleaner
from etl.feature_engineering import FeatureEngineer

logger = logging.getLogger(__name__)


class ETLPipeline:
    """
    Orchestrates the complete ETL workflow from raw data to model-ready features.

    Coordinates:
    1. Data ingestion (load or generate synthetic data)
    2. Data cleaning (deduplication, outlier handling, imputation)
    3. Feature engineering (temporal, lag, interaction, business features)
    4. Dataset persistence for downstream model training
    """

    def __init__(self) -> None:
        """Initialize ETL pipeline components."""
        self.config = get_config()
        self.ingestion = DataIngestion()
        self.cleaner = DataCleaner()
        self.engineer = FeatureEngineer()

        self._raw_df: Optional[pd.DataFrame] = None
        self._clean_df: Optional[pd.DataFrame] = None
        self._feature_df: Optional[pd.DataFrame] = None
        self._pipeline_report: Dict = {}

        logger.info("ETLPipeline initialized")

    def run(
        self,
        raw_path: str = "data/raw/retail_data.csv",
        processed_path: str = "data/processed/features.csv",
        force_regenerate: bool = False,
        target_col: str = "demand",
    ) -> pd.DataFrame:
        """
        Execute the complete ETL pipeline.

        Args:
            raw_path: Path to raw input CSV or generation target.
            processed_path: Path to save processed feature CSV.
            force_regenerate: If True, regenerate synthetic data.
            target_col: Primary target column name.

        Returns:
            Fully processed and feature-engineered DataFrame.
        """
        logger.info("=" * 60)
        logger.info("Starting ETL Pipeline")
        logger.info("=" * 60)

        logger.info("Step 1: Data Ingestion")
        self._raw_df = self.ingestion.load_or_generate(
            file_path=raw_path,
            force_regenerate=force_regenerate,
        )
        quality_report = self.ingestion.get_data_quality_report(self._raw_df)
        logger.info(f"Raw data: {self._raw_df.shape}, completeness={quality_report['completeness_pct']}%")

        logger.info("Step 2: Data Cleaning")
        self._clean_df = self.cleaner.clean(self._raw_df)
        cleaning_report = self.cleaner.get_cleaning_report()
        logger.info(f"Cleaned data: {self._clean_df.shape}")

        logger.info("Step 3: Feature Engineering")
        self._feature_df = self.engineer.engineer_features(
            self._clean_df,
            fit_scalers=True,
            target_col=target_col,
        )
        logger.info(f"Feature data: {self._feature_df.shape}")

        logger.info("Step 4: Saving processed data")
        processed_path_obj = Path(processed_path)
        processed_path_obj.parent.mkdir(parents=True, exist_ok=True)
        self._feature_df.to_csv(processed_path_obj, index=False)
        logger.info(f"Processed data saved to {processed_path}")

        self._pipeline_report = {
            "raw_shape": self._raw_df.shape,
            "clean_shape": self._clean_df.shape,
            "feature_shape": self._feature_df.shape,
            "quality_report": quality_report,
            "cleaning_report": cleaning_report,
            "n_features": len(self.engineer.feature_names),
            "feature_names": self.engineer.feature_names,
        }

        logger.info("=" * 60)
        logger.info(f"ETL Pipeline complete: {self._feature_df.shape}")
        logger.info("=" * 60)

        return self._feature_df

    def get_train_val_test_splits(
        self,
        target_col: str = "demand",
    ) -> Tuple[
        Tuple[pd.DataFrame, pd.Series],
        Tuple[pd.DataFrame, pd.Series],
        Tuple[pd.DataFrame, pd.Series],
    ]:
        """
        Return train/val/test splits as (X, y) tuples.

        Args:
            target_col: Name of the target variable.

        Returns:
            Tuple of ((X_train, y_train), (X_val, y_val), (X_test, y_test)).

        Raises:
            RuntimeError: If the pipeline has not been run yet.
        """
        if self._feature_df is None:
            raise RuntimeError("Pipeline must be run before accessing splits. Call run() first.")

        train_df, val_df, test_df = self.ingestion.split_dataset(
            self._feature_df,
            train_ratio=self.config.get("data", "train_split", default=0.8),
            val_ratio=self.config.get("data", "validation_split", default=0.1),
        )

        X_train, y_train = self.engineer.get_feature_matrix(train_df, target_col)
        X_val, y_val = self.engineer.get_feature_matrix(val_df, target_col)
        X_test, y_test = self.engineer.get_feature_matrix(test_df, target_col)

        logger.info(
            f"Splits: train={X_train.shape}, val={X_val.shape}, test={X_test.shape}"
        )
        return (X_train, y_train), (X_val, y_val), (X_test, y_test)

    def get_pipeline_report(self) -> Dict:
        """Return the pipeline execution report."""
        return self._pipeline_report.copy()

    @property
    def raw_data(self) -> Optional[pd.DataFrame]:
        """Return the raw ingested data."""
        return self._raw_df

    @property
    def clean_data(self) -> Optional[pd.DataFrame]:
        """Return the cleaned data."""
        return self._clean_df

    @property
    def feature_data(self) -> Optional[pd.DataFrame]:
        """Return the feature-engineered data."""
        return self._feature_df
