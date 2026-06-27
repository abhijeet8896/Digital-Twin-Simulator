"""
Data ingestion module for the Digital Twin ETL pipeline.

Handles loading data from various sources including CSV files, databases,
and synthetic generation, with validation and schema enforcement.
"""

import logging
from pathlib import Path
from typing import Dict, List, Optional, Tuple, Union

import numpy as np
import pandas as pd

from config.settings import get_config
from data.synthetic_generator import SyntheticRetailDataGenerator

logger = logging.getLogger(__name__)


class DataIngestionError(Exception):
    """Raised when data ingestion fails."""
    pass


class DataIngestion:
    """
    Handles all data ingestion operations for the Digital Twin system.

    Supports loading from CSV files with automatic synthetic data generation
    when source data is unavailable, along with schema validation and
    initial quality checks.
    """

    REQUIRED_COLUMNS = [
        "date", "price", "discount", "promotion", "marketing_spend",
        "loyalty_rewards", "competitor_price", "inflation_rate", "is_holiday",
        "demand", "revenue", "profit",
    ]

    NUMERIC_COLUMNS = [
        "price", "discount", "promotion", "marketing_spend", "loyalty_rewards",
        "competitor_price", "inflation_rate", "demand", "revenue", "profit",
        "customer_retention_rate", "churn_rate", "avg_order_value",
        "inventory_impact", "roi", "units_sold",
    ]

    def __init__(self) -> None:
        """Initialize the data ingestion module."""
        self.config = get_config()
        self._loaded_df: Optional[pd.DataFrame] = None
        logger.info("DataIngestion initialized")

    def load_from_csv(self, file_path: str, parse_dates: bool = True) -> pd.DataFrame:
        """
        Load data from a CSV file with validation.

        Args:
            file_path: Path to the CSV file.
            parse_dates: Whether to parse the date column automatically.

        Returns:
            Validated DataFrame loaded from the CSV file.

        Raises:
            DataIngestionError: If the file does not exist or fails validation.
        """
        path = Path(file_path)
        if not path.exists():
            raise DataIngestionError(f"Data file not found: {file_path}")

        logger.info(f"Loading data from {file_path}")
        try:
            df = pd.read_csv(
                path,
                parse_dates=["date"] if parse_dates else False,
                low_memory=False,
            )
            logger.info(f"Loaded {len(df)} rows from {file_path}")
        except Exception as e:
            raise DataIngestionError(f"Failed to read CSV file {file_path}: {e}") from e

        df = self._validate_schema(df)
        df = self._enforce_types(df)
        self._loaded_df = df
        return df

    def load_or_generate(
        self,
        file_path: str = "data/raw/retail_data.csv",
        n_samples: Optional[int] = None,
        force_regenerate: bool = False,
    ) -> pd.DataFrame:
        """
        Load data from file if available, otherwise generate synthetic data.

        Args:
            file_path: Path to the data CSV file.
            n_samples: Number of synthetic samples to generate if needed.
            force_regenerate: If True, regenerate synthetic data even if file exists.

        Returns:
            DataFrame containing retail business data.
        """
        path = Path(file_path)

        if path.exists() and not force_regenerate:
            logger.info(f"Loading existing data from {file_path}")
            return self.load_from_csv(file_path)

        logger.info("Generating synthetic retail dataset...")
        n = n_samples or self.config.get("data", "synthetic_samples", default=1000)
        seed = self.config.get("data", "random_seed", default=42)

        generator = SyntheticRetailDataGenerator(n_samples=n, random_seed=seed)
        df = generator.generate()

        path.parent.mkdir(parents=True, exist_ok=True)
        df.to_csv(path, index=False)
        logger.info(f"Synthetic data saved to {file_path}")

        self._loaded_df = df
        return df

    def _validate_schema(self, df: pd.DataFrame) -> pd.DataFrame:
        """
        Validate that the DataFrame contains all required columns.

        Args:
            df: Input DataFrame to validate.

        Returns:
            Validated DataFrame.

        Raises:
            DataIngestionError: If required columns are missing.
        """
        missing_cols = [col for col in self.REQUIRED_COLUMNS if col not in df.columns]
        if missing_cols:
            raise DataIngestionError(
                f"Missing required columns: {missing_cols}. "
                f"Available columns: {list(df.columns)}"
            )
        logger.debug(f"Schema validation passed: {len(df.columns)} columns found")
        return df

    def _enforce_types(self, df: pd.DataFrame) -> pd.DataFrame:
        """
        Enforce correct data types for all columns.

        Args:
            df: Input DataFrame.

        Returns:
            DataFrame with corrected data types.
        """
        if "date" in df.columns and not pd.api.types.is_datetime64_any_dtype(df["date"]):
            df["date"] = pd.to_datetime(df["date"])

        for col in self.NUMERIC_COLUMNS:
            if col in df.columns:
                df[col] = pd.to_numeric(df[col], errors="coerce")

        binary_cols = ["promotion", "is_holiday"]
        for col in binary_cols:
            if col in df.columns:
                df[col] = df[col].fillna(0).astype(int)

        return df

    def get_data_quality_report(self, df: pd.DataFrame) -> Dict:
        """
        Generate a data quality report for the loaded dataset.

        Args:
            df: DataFrame to assess.

        Returns:
            Dictionary containing data quality metrics.
        """
        n_rows, n_cols = df.shape
        missing_counts = df.isnull().sum()
        missing_pct = (missing_counts / n_rows * 100).round(2)

        numeric_df = df.select_dtypes(include=[np.number])

        report = {
            "n_rows": n_rows,
            "n_columns": n_cols,
            "date_range": {
                "start": str(df["date"].min().date()) if "date" in df.columns else "N/A",
                "end": str(df["date"].max().date()) if "date" in df.columns else "N/A",
            },
            "missing_values": {
                col: {"count": int(cnt), "pct": float(pct)}
                for col, cnt, pct in zip(
                    missing_counts.index, missing_counts.values, missing_pct.values
                )
                if cnt > 0
            },
            "total_missing_cells": int(missing_counts.sum()),
            "completeness_pct": round(
                100 * (1 - missing_counts.sum() / (n_rows * n_cols)), 2
            ),
            "numeric_columns": len(numeric_df.columns),
            "categorical_columns": len(df.select_dtypes(include=["object", "category"]).columns),
            "duplicate_rows": int(df.duplicated().sum()),
            "stats": {
                col: {
                    "mean": round(float(df[col].mean()), 4),
                    "std": round(float(df[col].std()), 4),
                    "min": round(float(df[col].min()), 4),
                    "max": round(float(df[col].max()), 4),
                }
                for col in ["demand", "revenue", "profit", "price"]
                if col in df.columns
            },
        }

        logger.info(
            f"Data quality report: {n_rows} rows, {n_cols} cols, "
            f"{report['total_missing_cells']} missing cells"
        )
        return report

    def split_dataset(
        self,
        df: pd.DataFrame,
        train_ratio: float = 0.8,
        val_ratio: float = 0.1,
    ) -> Tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
        """
        Split dataset into train, validation, and test sets by time order.

        Args:
            df: Full dataset to split.
            train_ratio: Fraction of data for training.
            val_ratio: Fraction of data for validation.

        Returns:
            Tuple of (train_df, val_df, test_df).
        """
        df_sorted = df.sort_values("date").reset_index(drop=True)
        n = len(df_sorted)

        train_end = int(n * train_ratio)
        val_end = int(n * (train_ratio + val_ratio))

        train_df = df_sorted.iloc[:train_end].copy()
        val_df = df_sorted.iloc[train_end:val_end].copy()
        test_df = df_sorted.iloc[val_end:].copy()

        logger.info(
            f"Dataset split: train={len(train_df)}, val={len(val_df)}, test={len(test_df)}"
        )
        return train_df, val_df, test_df

    @property
    def loaded_data(self) -> Optional[pd.DataFrame]:
        """Return the most recently loaded DataFrame."""
        return self._loaded_df
