"""
Scenario simulation and comparison notebook (as Python script).

Runs all predefined scenarios, compares KPIs, projects timeseries,
and saves charts to outputs/reports/.
"""

import sys
from pathlib import Path
import numpy as np
import pandas as pd
import plotly.graph_objects as go
import plotly.express as px
from plotly.subplots import make_subplots

sys.path.insert(0, str(Path(__file__).parent.parent))

from config.settings import get_config, setup_logging
from etl.pipeline import ETLPipeline
from models.model_trainer import ModelTrainer
from simulation.digital_twin import BusinessDigitalTwin
from simulation.scenario_engine import ScenarioEngine
from simulation.monte_carlo import MonteCarloSimulator
from simulation.sensitivity_analysis import SensitivityAnalyzer
from dashboard.charts import (
    kpi_comparison_bar, tornado_chart,
    monte_carlo_histogram, scenario_radar_chart,
)

setup_logging()
OUTPUT_DIR = Path("outputs/reports")
OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

print("=" * 60)
print("Digital Twin — Scenario Simulation & Analysis")
print("=" * 60)

pipeline = ETLPipeline()
feature_df = pipeline.run()
trainer = ModelTrainer()
trainer.train_all(feature_df, save_models=False)

twin = BusinessDigitalTwin(
    demand_model=trainer.demand_model,
    pricing_model=trainer.pricing_model,
    customer_model=trainer.customer_model,
    historical_data=feature_df,
)
scenario_engine = ScenarioEngine(twin)

print("\nRunning all scenarios...")
comparison = scenario_engine.compare_scenarios()
print("\nScenario Comparison (top KPIs):")
display_cols = ["revenue", "profit", "demand", "roi", "churn_rate"]
available = [c for c in display_cols if c in comparison.columns]
print(comparison[available].round(2).to_string())

ranked = scenario_engine.rank_scenarios(objective="profit")
print(f"\nBest Scenario (by Profit): {ranked.index[0]}")
print(f"  Profit: ${ranked['profit'].iloc[0]:,.2f}")

for kpi in ["revenue", "profit", "demand"]:
    if kpi in comparison.columns:
        fig = kpi_comparison_bar(
            comparison, kpi,
            title=f"{kpi.replace('_', ' ').title()} by Scenario",
        )
        fname = OUTPUT_DIR / f"scenario_{kpi}_comparison.html"
        fig.write_html(fname)
        print(f"Saved: {fname}")

radar_kpis = [k for k in ["revenue", "profit", "demand", "roi", "customer_retention_rate"] if k in comparison.columns]
radar_df = comparison[radar_kpis]
radar_fig = scenario_radar_chart(radar_df, radar_kpis, "Scenario KPI Radar")
radar_fig.write_html(OUTPUT_DIR / "scenario_radar.html")
print(f"Saved: {OUTPUT_DIR / 'scenario_radar.html'}")

print("\nProjecting scenarios over 90 days...")
baseline_params = scenario_engine.get_scenario_params("baseline")
base_proj = scenario_engine.project_scenario_timeseries("baseline", 90)
promo_proj = scenario_engine.project_scenario_timeseries("aggressive_discount", 90)

fig_proj = go.Figure()
fig_proj.add_trace(go.Scatter(x=base_proj["date"], y=base_proj["revenue"],
                               mode="lines", name="Baseline", line=dict(color="#3B82F6", width=2)))
fig_proj.add_trace(go.Scatter(x=promo_proj["date"], y=promo_proj["revenue"],
                               mode="lines", name="Aggressive Discount", line=dict(color="#10B981", width=2)))
fig_proj.update_layout(title="90-Day Revenue Projection: Baseline vs Aggressive Discount",
                       template="plotly_dark", height=400,
                       xaxis_title="Date", yaxis_title="Projected Revenue ($)",
                       legend=dict(orientation="h"))
fig_proj.write_html(OUTPUT_DIR / "scenario_projection.html")
print(f"Saved: {OUTPUT_DIR / 'scenario_projection.html'}")

print("\nRunning Monte Carlo simulation (500 iterations)...")
mc = MonteCarloSimulator(twin)
mc_result = mc.run(baseline_params, n_iterations=500)
print("MC Statistics (Revenue):")
rev_stats = mc_result["statistics"].get("revenue", {})
for k in ["mean", "std", "ci_lower", "ci_upper", "var_5pct"]:
    print(f"  {k}: {rev_stats.get(k, 'N/A')}")
print("Risk Metrics:")
for k, v in mc_result["risk_metrics"].items():
    print(f"  {k}: {v}")

mc_fig = monte_carlo_histogram(mc_result, "revenue", "Revenue Monte Carlo Distribution (500 iterations)")
mc_fig.write_html(OUTPUT_DIR / "monte_carlo_revenue.html")
print(f"Saved: {OUTPUT_DIR / 'monte_carlo_revenue.html'}")

print("\nRunning sensitivity analysis...")
sa = SensitivityAnalyzer(twin)
oat_result = sa.run_oat_analysis(
    baseline_params,
    parameters=["price", "discount", "marketing_spend", "promotion", "loyalty_rewards"],
    target_kpis=["revenue", "profit", "demand"],
)
print("\nSensitivity Matrix (Revenue):")
matrix = oat_result["sensitivity_matrix"]
if "revenue" in matrix.columns:
    print(matrix["revenue"].sort_values(key=abs, ascending=False).to_string())

tornado_rev = tornado_chart(oat_result["tornado_data"], "revenue",
                             "Revenue Sensitivity Tornado Chart")
tornado_rev.write_html(OUTPUT_DIR / "sensitivity_tornado.html")
print(f"Saved: {OUTPUT_DIR / 'sensitivity_tornado.html'}")

print("\nScenario simulation analysis complete.")
