"""
Exploratory Data Analysis notebook (as Python script).

Generates comprehensive EDA charts and statistics for the
synthetic retail dataset and saves outputs to outputs/reports/.
"""

import sys
from pathlib import Path
import numpy as np
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
from plotly.subplots import make_subplots

sys.path.insert(0, str(Path(__file__).parent.parent))

from config.settings import get_config, setup_logging
from data.synthetic_generator import SyntheticRetailDataGenerator

setup_logging()

OUTPUT_DIR = Path("outputs/reports")
OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

print("=" * 60)
print("Digital Twin — Exploratory Data Analysis")
print("=" * 60)

config = get_config()
generator = SyntheticRetailDataGenerator(
    n_samples=config.get("data", "synthetic_samples", default=1000),
    random_seed=config.get("data", "random_seed", default=42),
)
df = generator.generate()

print(f"\nDataset Shape: {df.shape}")
print(f"Date Range: {df['date'].min().date()} to {df['date'].max().date()}")
print(f"\nBasic Statistics:")
print(df[["demand", "revenue", "profit", "price", "discount", "churn_rate"]].describe().round(3))

stats = generator.get_summary_stats(df)
print("\nSummary Statistics:")
for k, v in stats.items():
    print(f"  {k}: {v}")

numeric_cols = ["demand", "revenue", "profit", "price", "discount",
                "marketing_spend", "churn_rate", "customer_retention_rate",
                "roi", "avg_order_value"]
corr = df[numeric_cols].corr()
print("\nTop Correlations with Demand:")
demand_corr = corr["demand"].drop("demand").sort_values(key=abs, ascending=False)
print(demand_corr.head(8).to_string())

fig1 = make_subplots(rows=2, cols=2, subplot_titles=[
    "Daily Revenue", "Daily Demand", "Price Distribution", "Discount vs Demand"
])
fig1.add_trace(go.Scatter(x=df["date"], y=df["revenue"], mode="lines", name="Revenue",
                           line=dict(color="#3B82F6", width=1)), row=1, col=1)
fig1.add_trace(go.Scatter(x=df["date"], y=df["demand"], mode="lines", name="Demand",
                           line=dict(color="#10B981", width=1)), row=1, col=2)
fig1.add_trace(go.Histogram(x=df["price"], name="Price", marker_color="#F59E0B",
                              nbinsx=30), row=2, col=1)
fig1.add_trace(go.Scatter(x=df["discount"], y=df["demand"], mode="markers", name="Discount vs Demand",
                           marker=dict(color="#8B5CF6", size=3, opacity=0.5)), row=2, col=2)
fig1.update_layout(height=600, template="plotly_dark", title="Dataset Overview",
                   showlegend=False, margin=dict(t=60))
fig1.write_html(OUTPUT_DIR / "eda_overview.html")
print(f"\nSaved: {OUTPUT_DIR / 'eda_overview.html'}")

fig2 = go.Figure(go.Heatmap(
    z=corr.values, x=corr.columns, y=corr.index,
    colorscale="RdBu", zmid=0,
    text=corr.values.round(2), texttemplate="%{text}",
    textfont=dict(size=8),
))
fig2.update_layout(height=600, template="plotly_dark", title="Feature Correlation Matrix",
                   margin=dict(l=100, b=100, t=60))
fig2.write_html(OUTPUT_DIR / "eda_correlation.html")
print(f"Saved: {OUTPUT_DIR / 'eda_correlation.html'}")

monthly = df.set_index("date").resample("ME").agg({
    "demand": "sum", "revenue": "sum", "profit": "sum",
    "promotion": "mean", "is_holiday": "mean",
}).reset_index()
fig3 = px.bar(monthly, x="date", y=["demand", "revenue", "profit"],
               barmode="group", template="plotly_dark",
               title="Monthly KPI Aggregates")
fig3.write_html(OUTPUT_DIR / "eda_monthly.html")
print(f"Saved: {OUTPUT_DIR / 'eda_monthly.html'}")

promo_comparison = df.groupby("promotion")[["demand", "revenue", "profit"]].mean().reset_index()
promo_comparison["promotion"] = promo_comparison["promotion"].map({0: "No Promotion", 1: "Promotion Active"})
fig4 = px.bar(promo_comparison, x="promotion", y=["demand", "revenue", "profit"],
               barmode="group", template="plotly_dark",
               title="KPI Comparison: Promotion vs No Promotion")
fig4.write_html(OUTPUT_DIR / "eda_promotion_impact.html")
print(f"Saved: {OUTPUT_DIR / 'eda_promotion_impact.html'}")

print("\nEDA complete. Charts saved to outputs/reports/")
