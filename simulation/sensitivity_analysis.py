"""
Sensitivity analysis engine for the Digital Twin system.

Computes how KPI outputs respond to individual parameter perturbations,
enabling identification of the most impactful business levers.
"""

import logging
from typing import Any, Dict, List, Optional, Tuple

import numpy as np
import pandas as pd

from config.settings import get_config
from simulation.digital_twin import BusinessDigitalTwin

logger = logging.getLogger(__name__)


class SensitivityAnalyzer:
    """
    One-at-a-time (OAT) and global sensitivity analysis for business KPIs.

    Computes sensitivity coefficients that quantify how a 1% change in
    each input parameter translates to percentage KPI changes, enabling
    prioritization of business optimization efforts.
    """

    def __init__(self, digital_twin: BusinessDigitalTwin) -> None:
        """
        Initialize the sensitivity analyzer.

        Args:
            digital_twin: Initialized BusinessDigitalTwin instance.
        """
        self.config = get_config()
        self._twin = digital_twin
        self._perturbation = self.config.get(
            "simulation", "sensitivity_perturbation", default=0.10
        )
        logger.info(
            f"SensitivityAnalyzer initialized: perturbation={self._perturbation:.1%}"
        )

    def analyze_parameter(
        self,
        base_params: Dict[str, Any],
        parameter: str,
        target_kpi: str = "revenue",
        n_steps: int = 20,
        range_pct: float = 0.50,
        simulation_date: Optional[pd.Timestamp] = None,
    ) -> pd.DataFrame:
        """
        Sweep a single parameter across a range and record KPI response.

        Args:
            base_params: Baseline parameter dictionary.
            parameter: Parameter name to sweep.
            target_kpi: KPI to measure sensitivity for.
            n_steps: Number of steps in the sweep.
            range_pct: Fractional range around base value to sweep (±range_pct).
            simulation_date: Date context for simulation.

        Returns:
            DataFrame with parameter values and corresponding KPI values.
        """
        if parameter not in base_params:
            raise ValueError(f"Parameter '{parameter}' not in base_params")

        base_val = float(base_params[parameter])
        sim_date = simulation_date or pd.Timestamp.now()

        low = base_val * (1 - range_pct)
        high = base_val * (1 + range_pct)

        if parameter == "discount":
            low = max(0.0, low)
            high = min(0.80, high)
        elif parameter == "promotion":
            return self._analyze_binary_parameter(base_params, parameter, target_kpi, sim_date)
        elif parameter in ("is_holiday",):
            return self._analyze_binary_parameter(base_params, parameter, target_kpi, sim_date)

        param_values = np.linspace(low, high, n_steps)
        kpi_values = []

        for val in param_values:
            test_params = {**base_params, parameter: float(val)}
            try:
                result = self._twin.simulate(test_params, sim_date)
                kpi_values.append(float(result.get(target_kpi, 0)))
            except Exception as e:
                logger.debug(f"Sensitivity simulation failed for {parameter}={val}: {e}")
                kpi_values.append(np.nan)

        df = pd.DataFrame({
            "parameter_value": param_values,
            "parameter_pct_change": (param_values - base_val) / max(abs(base_val), 1e-8) * 100,
            target_kpi: kpi_values,
        })

        base_kpi = self._twin.simulate(base_params, sim_date).get(target_kpi, 1)
        df[f"{target_kpi}_pct_change"] = (
            (df[target_kpi] - base_kpi) / max(abs(base_kpi), 1e-8) * 100
        )
        df["parameter"] = parameter
        df["base_value"] = base_val
        df["base_kpi"] = base_kpi

        return df.dropna()

    def _analyze_binary_parameter(
        self,
        base_params: Dict[str, Any],
        parameter: str,
        target_kpi: str,
        sim_date: pd.Timestamp,
    ) -> pd.DataFrame:
        """Analyze a binary (0/1) parameter by comparing both states."""
        results = []
        for val in [0, 1]:
            test_params = {**base_params, parameter: val}
            result = self._twin.simulate(test_params, sim_date)
            results.append({
                "parameter_value": val,
                "parameter_pct_change": (val - base_params.get(parameter, 0)) * 100,
                target_kpi: float(result.get(target_kpi, 0)),
                "parameter": parameter,
                "base_value": base_params.get(parameter, 0),
            })
        return pd.DataFrame(results)

    def run_oat_analysis(
        self,
        base_params: Dict[str, Any],
        parameters: Optional[List[str]] = None,
        target_kpis: Optional[List[str]] = None,
        simulation_date: Optional[pd.Timestamp] = None,
    ) -> Dict[str, Any]:
        """
        Run One-At-a-Time (OAT) sensitivity analysis for all parameters.

        Each parameter is perturbed by ±perturbation while all others
        are held at their baseline values.

        Args:
            base_params: Baseline parameter dictionary.
            parameters: Parameters to analyze (defaults to config list).
            target_kpis: KPIs to measure (defaults to revenue, profit, demand).
            simulation_date: Date context.

        Returns:
            Dictionary containing:
            - 'sensitivity_matrix': DataFrame of sensitivity coefficients
            - 'tornado_data': Sorted data for tornado chart
            - 'parameter_sweeps': Per-parameter sweep DataFrames
        """
        params_to_analyze = parameters or self.config.get(
            "analytics", "sensitivity_parameters",
            default=["price", "discount", "marketing_spend", "promotion"]
        )
        kpis = target_kpis or ["revenue", "profit", "demand"]
        sim_date = simulation_date or pd.Timestamp.now()

        base_result = self._twin.simulate(base_params, sim_date)
        perturbation = self._perturbation

        sensitivity_matrix = {}
        parameter_sweeps = {}

        for param in params_to_analyze:
            if param not in base_params:
                logger.warning(f"Parameter '{param}' not in base_params, skipping")
                continue

            logger.info(f"Analyzing sensitivity for: {param}")
            sensitivity_matrix[param] = {}

            base_val = float(base_params[param])

            if param in ("promotion", "is_holiday"):
                for kpi in kpis:
                    off_result = self._twin.simulate({**base_params, param: 0}, sim_date)
                    on_result = self._twin.simulate({**base_params, param: 1}, sim_date)
                    off_kpi = float(off_result.get(kpi, 0))
                    on_kpi = float(on_result.get(kpi, 0))
                    base_kpi = float(base_result.get(kpi, 1))
                    sensitivity_matrix[param][kpi] = round(
                        (on_kpi - off_kpi) / max(abs(base_kpi), 1e-8) * 100, 4
                    )
            else:
                high_val = base_val * (1 + perturbation)
                low_val = max(0.0, base_val * (1 - perturbation))
                if param == "discount":
                    high_val = min(high_val, 0.80)

                high_result = self._twin.simulate({**base_params, param: high_val}, sim_date)
                low_result = self._twin.simulate({**base_params, param: low_val}, sim_date)

                for kpi in kpis:
                    high_kpi = float(high_result.get(kpi, 0))
                    low_kpi = float(low_result.get(kpi, 0))
                    base_kpi = float(base_result.get(kpi, 1))
                    sensitivity = (high_kpi - low_kpi) / (2 * max(abs(base_kpi), 1e-8)) * 100
                    sensitivity_matrix[param][kpi] = round(float(sensitivity), 4)

            sweep_df = self.analyze_parameter(base_params, param, kpis[0], simulation_date=sim_date)
            parameter_sweeps[param] = sweep_df

        sensitivity_df = pd.DataFrame(sensitivity_matrix).T

        tornado_data = {}
        for kpi in kpis:
            if kpi in sensitivity_df.columns:
                kpi_sens = sensitivity_df[kpi].abs().sort_values(ascending=True)
                tornado_data[kpi] = {
                    "parameters": kpi_sens.index.tolist(),
                    "sensitivity": kpi_sens.values.tolist(),
                    "signed_sensitivity": [
                        sensitivity_df.loc[p, kpi] for p in kpi_sens.index
                    ],
                }

        return {
            "sensitivity_matrix": sensitivity_df,
            "tornado_data": tornado_data,
            "parameter_sweeps": parameter_sweeps,
            "base_params": base_params,
            "base_kpis": {kpi: float(base_result.get(kpi, 0)) for kpi in kpis},
            "perturbation_pct": perturbation * 100,
        }

    def compute_elasticities(
        self,
        base_params: Dict[str, Any],
        parameters: Optional[List[str]] = None,
        target_kpi: str = "demand",
        simulation_date: Optional[pd.Timestamp] = None,
    ) -> pd.Series:
        """
        Compute point elasticities for all specified parameters.

        Elasticity = (% change in KPI) / (% change in parameter)

        Args:
            base_params: Baseline parameter values.
            parameters: Parameters to compute elasticities for.
            target_kpi: KPI to measure elasticity against.
            simulation_date: Simulation date context.

        Returns:
            Series of elasticity coefficients indexed by parameter name.
        """
        params_list = parameters or ["price", "discount", "marketing_spend", "loyalty_rewards"]
        sim_date = simulation_date or pd.Timestamp.now()
        delta = 0.05

        base_result = self._twin.simulate(base_params, sim_date)
        base_kpi = float(base_result.get(target_kpi, 1))

        elasticities = {}
        for param in params_list:
            if param not in base_params or param in ("promotion", "is_holiday"):
                continue

            base_val = float(base_params[param])
            if base_val == 0:
                continue

            high_result = self._twin.simulate(
                {**base_params, param: base_val * (1 + delta)}, sim_date
            )
            low_result = self._twin.simulate(
                {**base_params, param: max(0, base_val * (1 - delta))}, sim_date
            )

            high_kpi = float(high_result.get(target_kpi, base_kpi))
            low_kpi = float(low_result.get(target_kpi, base_kpi))

            if base_kpi != 0:
                pct_kpi_change = (high_kpi - low_kpi) / (2 * abs(base_kpi))
                pct_param_change = 2 * delta
                elasticities[param] = round(pct_kpi_change / pct_param_change, 4)

        return pd.Series(elasticities).sort_values(key=abs, ascending=False)
