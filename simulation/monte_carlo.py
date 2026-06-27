"""
Monte Carlo simulation engine for the Digital Twin system.

Provides stochastic uncertainty quantification for KPI estimates by
sampling from parameter distributions and aggregating outcome statistics.
"""

import logging
from typing import Any, Dict, List, Optional, Tuple

import numpy as np
import pandas as pd
from scipy import stats

from config.settings import get_config
from simulation.digital_twin import BusinessDigitalTwin

logger = logging.getLogger(__name__)


class MonteCarloSimulator:
    """
    Monte Carlo simulation engine for business KPI uncertainty quantification.

    Samples business parameters from configurable probability distributions
    and runs the Digital Twin engine repeatedly to produce:
    - KPI probability distributions
    - Confidence intervals
    - Risk metrics (VaR, CVaR)
    - Scenario probability estimates
    """

    PARAMETER_DISTRIBUTIONS = {
        "price": {"type": "normal", "mean_factor": 1.0, "std_factor": 0.05},
        "discount": {"type": "uniform", "low_offset": -0.05, "high_offset": 0.05},
        "marketing_spend": {"type": "lognormal", "mean_factor": 1.0, "std_factor": 0.20},
        "loyalty_rewards": {"type": "normal", "mean_factor": 1.0, "std_factor": 0.10},
        "competitor_price": {"type": "normal", "mean_factor": 1.0, "std_factor": 0.08},
        "inflation_rate": {"type": "normal", "mean_factor": 1.0, "std_factor": 0.15},
    }

    def __init__(self, digital_twin: BusinessDigitalTwin) -> None:
        """
        Initialize the Monte Carlo simulator.

        Args:
            digital_twin: Initialized BusinessDigitalTwin instance.
        """
        self.config = get_config()
        self._twin = digital_twin
        self._n_iterations = self.config.get("simulation", "monte_carlo_iterations", default=1000)
        self._confidence = self.config.get("simulation", "confidence_interval", default=0.95)
        self._rng = np.random.default_rng(
            self.config.get("simulation", "random_seed", default=42)
        )
        logger.info(
            f"MonteCarloSimulator initialized: {self._n_iterations} iterations, "
            f"CI={self._confidence:.0%}"
        )

    def _sample_parameters(
        self,
        base_params: Dict[str, Any],
        n_samples: int,
    ) -> List[Dict[str, Any]]:
        """
        Generate random parameter samples around the base configuration.

        Args:
            base_params: Central parameter values to sample around.
            n_samples: Number of samples to generate.

        Returns:
            List of parameter dictionaries, one per simulation run.
        """
        samples = []

        for _ in range(n_samples):
            sample = dict(base_params)

            for param, dist_config in self.PARAMETER_DISTRIBUTIONS.items():
                if param not in base_params:
                    continue

                base_val = float(base_params[param])
                dist_type = dist_config["type"]

                if dist_type == "normal":
                    std = base_val * dist_config["std_factor"]
                    sampled = self._rng.normal(
                        loc=base_val * dist_config["mean_factor"],
                        scale=max(std, 1e-6),
                    )
                elif dist_type == "lognormal":
                    log_mean = np.log(max(base_val * dist_config["mean_factor"], 1e-6))
                    log_std = dist_config["std_factor"]
                    sampled = self._rng.lognormal(mean=log_mean, sigma=log_std)
                elif dist_type == "uniform":
                    low = max(0, base_val + dist_config["low_offset"])
                    high = base_val + dist_config["high_offset"]
                    sampled = self._rng.uniform(low=low, high=max(low + 1e-6, high))
                else:
                    sampled = base_val

                sample[param] = float(sampled)

            sample["discount"] = float(np.clip(sample.get("discount", 0), 0.0, 0.70))
            sample["price"] = max(sample.get("price", 1.0), 1.0)
            sample["marketing_spend"] = max(sample.get("marketing_spend", 0), 0)
            sample["inflation_rate"] = float(
                np.clip(sample.get("inflation_rate", 0.03), 0.0, 0.20)
            )

            samples.append(sample)

        return samples

    def run(
        self,
        base_params: Dict[str, Any],
        n_iterations: Optional[int] = None,
        simulation_date: Optional[pd.Timestamp] = None,
        target_kpis: Optional[List[str]] = None,
    ) -> Dict[str, Any]:
        """
        Execute the Monte Carlo simulation.

        Args:
            base_params: Central parameter values.
            n_iterations: Number of simulation runs (overrides config).
            simulation_date: Date context for seasonal/holiday effects.
            target_kpis: KPIs to track (defaults to all).

        Returns:
            Dictionary containing:
            - 'kpi_distributions': Dict of KPI -> array of simulated values
            - 'statistics': Dict of KPI -> {mean, std, CI bounds, VaR, CVaR}
            - 'risk_metrics': Portfolio-level risk metrics
            - 'n_iterations': Number of iterations run
        """
        n = n_iterations or self._n_iterations
        sim_date = simulation_date or pd.Timestamp.now()
        kpis_to_track = target_kpis or [
            "demand", "revenue", "profit", "roi",
            "customer_retention_rate", "churn_rate", "avg_order_value",
        ]

        logger.info(f"Running Monte Carlo simulation: {n} iterations")

        parameter_samples = self._sample_parameters(base_params, n)

        kpi_arrays = {kpi: np.zeros(n) for kpi in kpis_to_track}

        for i, sample_params in enumerate(parameter_samples):
            try:
                result = self._twin.simulate(sample_params, sim_date)
                for kpi in kpis_to_track:
                    kpi_arrays[kpi][i] = float(result.get(kpi, 0))
            except Exception as e:
                logger.debug(f"MC iteration {i} failed: {e}")
                for kpi in kpis_to_track:
                    kpi_arrays[kpi][i] = kpi_arrays[kpi][max(0, i - 1)]

        statistics = {}
        alpha = 1.0 - self._confidence
        for kpi, values in kpi_arrays.items():
            values = values[np.isfinite(values)]
            if len(values) == 0:
                continue

            lower_pct = (alpha / 2) * 100
            upper_pct = (1 - alpha / 2) * 100

            sorted_vals = np.sort(values)
            var_idx = int(alpha * len(sorted_vals))
            var_value = sorted_vals[var_idx] if var_idx < len(sorted_vals) else sorted_vals[-1]

            worst_5pct_mask = values <= np.percentile(values, 5)
            cvar = float(values[worst_5pct_mask].mean()) if worst_5pct_mask.sum() > 0 else float(values.min())

            statistics[kpi] = {
                "mean": round(float(np.mean(values)), 4),
                "median": round(float(np.median(values)), 4),
                "std": round(float(np.std(values)), 4),
                "min": round(float(np.min(values)), 4),
                "max": round(float(np.max(values)), 4),
                "ci_lower": round(float(np.percentile(values, lower_pct)), 4),
                "ci_upper": round(float(np.percentile(values, upper_pct)), 4),
                "p10": round(float(np.percentile(values, 10)), 4),
                "p25": round(float(np.percentile(values, 25)), 4),
                "p75": round(float(np.percentile(values, 75)), 4),
                "p90": round(float(np.percentile(values, 90)), 4),
                "var_5pct": round(float(var_value), 4),
                "cvar_5pct": round(cvar, 4),
                "skewness": round(float(stats.skew(values)), 4),
                "kurtosis": round(float(stats.kurtosis(values)), 4),
            }

        revenue_vals = kpi_arrays.get("revenue", np.array([0]))
        profit_vals = kpi_arrays.get("profit", np.array([0]))

        risk_metrics = {
            "prob_profit_positive": round(
                float((profit_vals > 0).mean()), 4
            ),
            "prob_revenue_above_target": round(
                float((revenue_vals > revenue_vals.mean()).mean()), 4
            ),
            "revenue_at_risk_5pct": round(
                float(np.percentile(revenue_vals, 5)) if len(revenue_vals) > 0 else 0, 2
            ),
            "profit_at_risk_5pct": round(
                float(np.percentile(profit_vals, 5)) if len(profit_vals) > 0 else 0, 2
            ),
            "downside_std_revenue": round(
                float(revenue_vals[revenue_vals < revenue_vals.mean()].std())
                if len(revenue_vals) > 0 else 0, 2
            ),
        }

        logger.info(
            f"Monte Carlo complete: mean_revenue={statistics.get('revenue', {}).get('mean', 'N/A')}, "
            f"prob_profit_positive={risk_metrics['prob_profit_positive']:.2%}"
        )

        return {
            "kpi_distributions": {k: v.tolist() for k, v in kpi_arrays.items()},
            "statistics": statistics,
            "risk_metrics": risk_metrics,
            "n_iterations": n,
            "base_params": base_params,
            "confidence_level": self._confidence,
        }

    def run_comparison(
        self,
        scenarios: Dict[str, Dict[str, Any]],
        n_iterations: Optional[int] = None,
    ) -> pd.DataFrame:
        """
        Run Monte Carlo for multiple scenarios and compare results.

        Args:
            scenarios: Dict mapping scenario names to parameter dicts.
            n_iterations: Number of iterations per scenario.

        Returns:
            DataFrame comparing mean KPIs and risk metrics across scenarios.
        """
        results = {}
        for name, params in scenarios.items():
            logger.info(f"MC simulation for scenario: {name}")
            mc_result = self.run(params, n_iterations)
            stats_dict = mc_result["statistics"]
            risk = mc_result["risk_metrics"]

            row = {}
            for kpi, kpi_stats in stats_dict.items():
                row[f"{kpi}_mean"] = kpi_stats["mean"]
                row[f"{kpi}_ci_lower"] = kpi_stats["ci_lower"]
                row[f"{kpi}_ci_upper"] = kpi_stats["ci_upper"]
                row[f"{kpi}_std"] = kpi_stats["std"]
            row.update(risk)
            results[name] = row

        return pd.DataFrame(results).T

    def compute_probability_targets(
        self,
        mc_result: Dict[str, Any],
        targets: Dict[str, float],
    ) -> Dict[str, float]:
        """
        Compute probability of achieving each KPI target from MC results.

        Args:
            mc_result: Result from run() method.
            targets: Dict mapping KPI names to target thresholds.

        Returns:
            Dict mapping KPI names to probability of exceeding target.
        """
        distributions = mc_result["kpi_distributions"]
        probabilities = {}

        for kpi, target in targets.items():
            if kpi in distributions:
                values = np.array(distributions[kpi])
                prob = float((values >= target).mean())
                probabilities[f"prob_{kpi}_above_{target}"] = round(prob, 4)

        return probabilities
