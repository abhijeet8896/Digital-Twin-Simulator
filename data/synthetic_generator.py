"""
Synthetic retail dataset generator for Digital Twin Business Analytics System.

Generates realistic time-series retail data with business seasonality, promotions,
holidays, competitor dynamics, and customer behavior patterns.
"""

import logging
from pathlib import Path
from typing import Dict, Optional, Tuple

import numpy as np
import pandas as pd

logger = logging.getLogger(__name__)


class SyntheticRetailDataGenerator:
    """
    Generates synthetic retail business datasets for training and testing
    the Digital Twin simulation system.

    Produces data that reflects realistic business dynamics including:
    - Seasonal demand patterns
    - Price elasticity effects
    - Promotion uplift
    - Holiday spikes
    - Competitor pricing dynamics
    - Customer churn and retention
    - Macroeconomic factors (inflation)
    """

    def __init__(self, n_samples: int = 1000, random_seed: int = 42) -> None:
        """
        Initialize the synthetic data generator.

        Args:
            n_samples: Number of daily observations to generate.
            random_seed: Random seed for reproducibility.
        """
        self.n_samples = n_samples
        self.random_seed = random_seed
        self.rng = np.random.default_rng(random_seed)
        logger.info(f"SyntheticRetailDataGenerator initialized: {n_samples} samples, seed={random_seed}")

    def _generate_date_range(self) -> pd.DatetimeIndex:
        """Generate a date range for the dataset."""
        end_date = pd.Timestamp.now().normalize()
        start_date = end_date - pd.Timedelta(days=self.n_samples - 1)
        return pd.date_range(start=start_date, periods=self.n_samples, freq="D")

    def _generate_seasonal_pattern(self, dates: pd.DatetimeIndex) -> np.ndarray:
        """
        Generate seasonal demand multipliers based on calendar month.

        Args:
            dates: DatetimeIndex to generate seasonality for.

        Returns:
            Array of seasonal multiplier values.
        """
        quarterly_factors = {1: 0.85, 2: 0.85, 3: 0.85, 4: 1.05, 5: 1.05, 6: 1.05,
                             7: 1.10, 8: 1.10, 9: 1.10, 10: 1.30, 11: 1.30, 12: 1.30}
        seasonal = np.array([quarterly_factors[d.month] for d in dates])

        yearly_cycle = 0.05 * np.sin(2 * np.pi * np.arange(len(dates)) / 365.25)
        return seasonal + yearly_cycle

    def _generate_holiday_flags(self, dates: pd.DatetimeIndex) -> Tuple[np.ndarray, np.ndarray]:
        """
        Generate holiday indicator and multiplier arrays.

        Args:
            dates: DatetimeIndex to identify holidays in.

        Returns:
            Tuple of (holiday_flag array, holiday_multiplier array).
        """
        is_holiday = np.zeros(len(dates), dtype=int)
        holiday_multiplier = np.ones(len(dates))

        for i, date in enumerate(dates):
            month, day = date.month, date.day
            dow = date.dayofweek

            if month == 12 and day in range(23, 27):
                is_holiday[i] = 1
                holiday_multiplier[i] = 2.0
            elif month == 11 and dow == 3 and 22 <= day <= 28:
                is_holiday[i] = 1
                holiday_multiplier[i] = 1.8
            elif month == 11 and dow == 4 and 23 <= day <= 29:
                is_holiday[i] = 1
                holiday_multiplier[i] = 2.5
            elif month == 1 and day in (1, 2):
                is_holiday[i] = 1
                holiday_multiplier[i] = 1.4
            elif month == 4 and day in range(1, 16):
                week_easter = (date.isocalendar()[1] % 52)
                if week_easter in range(13, 17):
                    is_holiday[i] = 1
                    holiday_multiplier[i] = 1.2

        return is_holiday, holiday_multiplier

    def _generate_price_series(self, n: int) -> np.ndarray:
        """
        Generate realistic price series with gradual drift and promotional dips.

        Args:
            n: Number of periods.

        Returns:
            Array of price values.
        """
        base_price = 49.99
        trend = np.linspace(0, 5.0, n)
        noise = self.rng.normal(0, 0.5, n)
        price = base_price + trend + noise

        for _ in range(int(n * 0.05)):
            idx = self.rng.integers(0, n)
            duration = self.rng.integers(3, 14)
            end_idx = min(idx + duration, n)
            discount_pct = self.rng.uniform(0.10, 0.30)
            price[idx:end_idx] *= (1 - discount_pct)

        return np.clip(price, 19.99, 89.99)

    def _generate_competitor_price(self, price: np.ndarray) -> np.ndarray:
        """
        Generate competitor price series correlated with own price.

        Args:
            price: Own price series.

        Returns:
            Array of competitor price values.
        """
        competitor_base_ratio = self.rng.uniform(0.90, 1.10)
        competitor_price = price * competitor_base_ratio
        competitor_noise = self.rng.normal(0, 2.0, len(price))
        competitor_reaction = np.convolve(price - price.mean(), np.ones(7) / 7, mode="same") * 0.15
        return np.clip(competitor_price + competitor_noise + competitor_reaction, 15.0, 99.99)

    def _generate_marketing_spend(self, n: int, dates: pd.DatetimeIndex) -> np.ndarray:
        """
        Generate marketing spend series with seasonal budget allocation.

        Args:
            n: Number of periods.
            dates: DatetimeIndex for seasonal adjustments.

        Returns:
            Array of daily marketing spend values.
        """
        base_spend = 5000.0
        seasonal_boost = np.array([
            1.5 if d.month in (11, 12) else (1.2 if d.month in (3, 4, 6, 7) else 1.0)
            for d in dates
        ])
        noise = self.rng.lognormal(0, 0.3, n)
        spend = base_spend * seasonal_boost * noise

        for _ in range(int(n * 0.03)):
            idx = self.rng.integers(0, n)
            duration = self.rng.integers(7, 30)
            end_idx = min(idx + duration, n)
            spend[idx:end_idx] *= self.rng.uniform(2.0, 4.0)

        return np.clip(spend, 500, 80000)

    def _generate_promotions(self, n: int, is_holiday: np.ndarray) -> np.ndarray:
        """
        Generate promotion flags with higher probability during holidays.

        Args:
            n: Number of periods.
            is_holiday: Holiday indicator array.

        Returns:
            Binary array indicating active promotions.
        """
        promotion = np.zeros(n, dtype=int)
        base_prob = 0.12
        for i in range(n):
            prob = base_prob * 3 if is_holiday[i] else base_prob
            if self.rng.random() < prob:
                duration = self.rng.integers(3, 14)
                end = min(i + duration, n)
                promotion[i:end] = 1
        return promotion

    def _generate_discount(self, price: np.ndarray, promotion: np.ndarray) -> np.ndarray:
        """
        Generate discount percentages aligned with promotions and price gaps.

        Args:
            price: Price series.
            promotion: Promotion indicator array.

        Returns:
            Array of discount percentage values (0-1).
        """
        discount = np.zeros(len(price))
        for i in range(len(price)):
            if promotion[i] == 1:
                discount[i] = self.rng.uniform(0.10, 0.40)
            else:
                discount[i] = self.rng.uniform(0, 0.08)
        return discount

    def _generate_loyalty_rewards(self, n: int) -> np.ndarray:
        """
        Generate loyalty reward points distributed per day.

        Args:
            n: Number of periods.

        Returns:
            Array of daily loyalty points issued.
        """
        base = 1000
        trend = np.linspace(0, 500, n)
        noise = self.rng.normal(0, 100, n)
        return np.clip(base + trend + noise, 0, 5000)

    def _generate_inflation_rate(self, n: int, dates: pd.DatetimeIndex) -> np.ndarray:
        """
        Generate monthly inflation rate series.

        Args:
            n: Number of periods.
            dates: DatetimeIndex for aligning monthly values.

        Returns:
            Array of daily inflation rate values.
        """
        monthly_inflation = {}
        base_rate = 0.03
        for date in dates:
            key = (date.year, date.month)
            if key not in monthly_inflation:
                base_rate = base_rate + self.rng.normal(0, 0.002)
                base_rate = np.clip(base_rate, 0.01, 0.10)
                monthly_inflation[key] = base_rate

        return np.array([monthly_inflation[(d.year, d.month)] for d in dates])

    def _compute_demand(
        self,
        price: np.ndarray,
        competitor_price: np.ndarray,
        discount: np.ndarray,
        promotion: np.ndarray,
        marketing_spend: np.ndarray,
        loyalty_rewards: np.ndarray,
        seasonal: np.ndarray,
        holiday_multiplier: np.ndarray,
        inflation: np.ndarray,
    ) -> np.ndarray:
        """
        Compute synthetic demand based on business rules and economic factors.

        Args:
            price: Price series.
            competitor_price: Competitor price series.
            discount: Discount series.
            promotion: Promotion indicator.
            marketing_spend: Marketing spend series.
            loyalty_rewards: Loyalty points series.
            seasonal: Seasonal multiplier series.
            holiday_multiplier: Holiday multiplier series.
            inflation: Inflation rate series.

        Returns:
            Array of demand (units sold) values.
        """
        base_demand = 500.0

        price_elasticity = -1.5
        price_effect = (price / price.mean()) ** price_elasticity

        competitor_ratio = competitor_price / price
        competitor_effect = 1.0 + 0.30 * (competitor_ratio - 1.0)

        discount_effect = 1.0 + 1.2 * discount
        promotion_effect = 1.0 + 0.20 * promotion

        marketing_effect = 1.0 + 0.15 * np.log1p(marketing_spend / 5000)

        loyalty_effect = 1.0 + 0.001 * loyalty_rewards / 1000

        inflation_effect = 1.0 - 0.5 * (inflation - 0.03)

        demand = (
            base_demand
            * price_effect
            * competitor_effect
            * discount_effect
            * promotion_effect
            * marketing_effect
            * loyalty_effect
            * seasonal
            * holiday_multiplier
            * inflation_effect
        )

        noise = self.rng.normal(1.0, 0.08, len(price))
        demand = demand * noise

        return np.clip(np.round(demand), 0, 5000).astype(float)

    def _compute_revenue_profit(
        self,
        demand: np.ndarray,
        price: np.ndarray,
        discount: np.ndarray,
        marketing_spend: np.ndarray,
    ) -> Tuple[np.ndarray, np.ndarray]:
        """
        Compute revenue and profit from demand and cost structure.

        Args:
            demand: Units sold.
            price: Selling price.
            discount: Discount percentage.
            marketing_spend: Daily marketing spend.

        Returns:
            Tuple of (revenue array, profit array).
        """
        effective_price = price * (1 - discount)
        revenue = demand * effective_price

        cogs_ratio = 0.55
        operating_ratio = 0.20

        cogs = revenue * cogs_ratio
        operating_expenses = revenue * operating_ratio + marketing_spend
        profit = revenue - cogs - operating_expenses

        return revenue, profit

    def _generate_customer_metrics(
        self,
        demand: np.ndarray,
        loyalty_rewards: np.ndarray,
        price: np.ndarray,
        promotion: np.ndarray,
    ) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
        """
        Generate customer retention, churn, and average order value.

        Args:
            demand: Units sold series.
            loyalty_rewards: Loyalty points series.
            price: Price series.
            promotion: Promotion indicator.

        Returns:
            Tuple of (retention_rate, churn_rate, avg_order_value).
        """
        base_retention = 0.88
        loyalty_boost = np.clip(loyalty_rewards / 100000, 0, 0.08)
        promo_effect = 0.02 * promotion
        price_pressure = -0.05 * (price / price.mean() - 1)
        noise = self.rng.normal(0, 0.01, len(demand))

        retention_rate = np.clip(
            base_retention + loyalty_boost + promo_effect + price_pressure + noise, 0.60, 0.99
        )
        churn_rate = 1.0 - retention_rate

        avg_order_value = price * self.rng.uniform(1.2, 2.5, len(demand))
        avg_order_value = avg_order_value * (1 + 0.15 * promotion)

        return retention_rate, churn_rate, avg_order_value

    def _compute_inventory_impact(
        self,
        demand: np.ndarray,
        promotion: np.ndarray,
    ) -> np.ndarray:
        """
        Compute inventory depletion impact index.

        Args:
            demand: Units sold.
            promotion: Promotion indicator.

        Returns:
            Array representing inventory pressure (1=normal, >1=high depletion).
        """
        base_inventory = 2000
        inventory_level = base_inventory - np.cumsum(demand - demand.mean())
        inventory_level = np.clip(inventory_level, 100, 10000)
        impact_index = demand / (inventory_level / 100)
        return np.clip(impact_index, 0, 5)

    def generate(self) -> pd.DataFrame:
        """
        Generate the complete synthetic retail dataset.

        Returns:
            DataFrame containing all features, targets, and metadata columns.
        """
        logger.info(f"Generating synthetic dataset with {self.n_samples} samples...")

        dates = self._generate_date_range()

        seasonal = self._generate_seasonal_pattern(dates)
        is_holiday, holiday_multiplier = self._generate_holiday_flags(dates)
        price = self._generate_price_series(self.n_samples)
        competitor_price = self._generate_competitor_price(price)
        marketing_spend = self._generate_marketing_spend(self.n_samples, dates)
        promotion = self._generate_promotions(self.n_samples, is_holiday)
        discount = self._generate_discount(price, promotion)
        loyalty_rewards = self._generate_loyalty_rewards(self.n_samples)
        inflation = self._generate_inflation_rate(self.n_samples, dates)

        demand = self._compute_demand(
            price, competitor_price, discount, promotion,
            marketing_spend, loyalty_rewards, seasonal,
            holiday_multiplier, inflation
        )

        revenue, profit = self._compute_revenue_profit(demand, price, discount, marketing_spend)

        retention_rate, churn_rate, avg_order_value = self._generate_customer_metrics(
            demand, loyalty_rewards, price, promotion
        )

        inventory_impact = self._compute_inventory_impact(demand, promotion)

        roi = np.where(marketing_spend > 0, revenue / (marketing_spend + 1), 0)

        competitor_price_ratio = competitor_price / price
        price_elasticity_index = np.abs(
            np.gradient(np.log(demand + 1)) / (np.gradient(np.log(price + 1)) + 1e-8)
        )
        promotion_uplift_factor = np.where(promotion == 1, 1.0 + discount * 1.2, 1.0)

        df = pd.DataFrame({
            "date": dates,
            "price": np.round(price, 2),
            "discount": np.round(discount, 4),
            "promotion": promotion,
            "marketing_spend": np.round(marketing_spend, 2),
            "loyalty_rewards": np.round(loyalty_rewards, 0),
            "competitor_price": np.round(competitor_price, 2),
            "inflation_rate": np.round(inflation, 4),
            "is_holiday": is_holiday,
            "holiday_multiplier": np.round(holiday_multiplier, 2),
            "seasonal_index": np.round(seasonal, 4),
            "competitor_price_ratio": np.round(competitor_price_ratio, 4),
            "price_elasticity_index": np.round(np.clip(price_elasticity_index, 0, 10), 4),
            "promotion_uplift_factor": np.round(promotion_uplift_factor, 4),
            "day_of_week": dates.dayofweek,
            "month": dates.month,
            "quarter": dates.quarter,
            "week_of_year": dates.isocalendar().week.astype(int).values,
            "demand": np.round(demand, 0),
            "units_sold": np.round(demand * self.rng.uniform(0.85, 1.0, self.n_samples), 0),
            "revenue": np.round(revenue, 2),
            "profit": np.round(profit, 2),
            "customer_retention_rate": np.round(retention_rate, 4),
            "churn_rate": np.round(churn_rate, 4),
            "avg_order_value": np.round(avg_order_value, 2),
            "inventory_impact": np.round(inventory_impact, 4),
            "roi": np.round(roi, 4),
        })

        df = df.sort_values("date").reset_index(drop=True)
        logger.info(f"Synthetic dataset generated: shape={df.shape}")
        return df

    def save(self, output_path: str = "data/raw/retail_data.csv") -> str:
        """
        Generate and save the dataset to disk.

        Args:
            output_path: Path to save the CSV file.

        Returns:
            Absolute path to the saved file.
        """
        df = self.generate()
        path = Path(output_path)
        path.parent.mkdir(parents=True, exist_ok=True)
        df.to_csv(path, index=False)
        logger.info(f"Dataset saved to {path.resolve()}")
        return str(path.resolve())

    def get_summary_stats(self, df: Optional[pd.DataFrame] = None) -> Dict:
        """
        Compute summary statistics for the generated dataset.

        Args:
            df: DataFrame to summarize. If None, generates a new one.

        Returns:
            Dictionary containing key summary statistics.
        """
        if df is None:
            df = self.generate()

        return {
            "n_samples": len(df),
            "date_range": f"{df['date'].min().date()} to {df['date'].max().date()}",
            "avg_daily_demand": round(df["demand"].mean(), 1),
            "avg_daily_revenue": round(df["revenue"].mean(), 2),
            "avg_daily_profit": round(df["profit"].mean(), 2),
            "avg_price": round(df["price"].mean(), 2),
            "promotion_rate": round(df["promotion"].mean(), 3),
            "holiday_rate": round(df["is_holiday"].mean(), 3),
            "avg_churn_rate": round(df["churn_rate"].mean(), 4),
            "avg_retention_rate": round(df["customer_retention_rate"].mean(), 4),
            "avg_roi": round(df["roi"].mean(), 2),
            "total_revenue": round(df["revenue"].sum(), 2),
            "total_profit": round(df["profit"].sum(), 2),
        }
