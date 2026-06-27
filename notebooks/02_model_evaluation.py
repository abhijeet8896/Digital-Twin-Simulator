"""
Model training and evaluation notebook (as Python script).

Trains all models, evaluates performance, and saves charts
and a comprehensive model report to outputs/reports/.
"""

import sys
from pathlib import Path
import numpy as np
import pandas as pd
import plotly.graph_objects as go
from plotly.subplots import make_subplots

sys.path.insert(0, str(Path(__file__).parent.parent))

from config.settings import get_config, setup_logging
from etl.pipeline import ETLPipeline
from models.model_trainer import ModelTrainer
from analytics.kpi_engine import KPIEngine

setup_logging()
OUTPUT_DIR = Path("outputs/reports")
OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

print("=" * 60)
print("Digital Twin — Model Training & Evaluation")
print("=" * 60)

pipeline = ETLPipeline()
feature_df = pipeline.run()
print(f"\nFeature data shape: {feature_df.shape}")

trainer = ModelTrainer()
report = trainer.train_all(feature_df, save_models=True)

print("\nTraining Report:")
for model_name, metrics in report.items():
    print(f"\n  [{model_name.upper()}]")
    for key, val in metrics.items():
        if isinstance(val, (int, float)):
            print(f"    {key}: {val:.4f}")

kpi_engine = KPIEngine()

n = len(feature_df)
split = int(n * 0.8)
test_df = feature_df.iloc[split:].copy()

exclude = {
    "date", "demand", "revenue", "profit", "units_sold",
    "customer_retention_rate", "churn_rate", "roi",
    "avg_order_value", "inventory_impact", "is_anomaly", "holiday_multiplier",
}
feat_cols = [c for c in test_df.columns if c not in exclude
             and pd.api.types.is_numeric_dtype(test_df[c])
             and c in trainer.demand_model.feature_names]

if feat_cols and len(feat_cols) == len(trainer.demand_model.feature_names):
    X_test = test_df[feat_cols].fillna(0).replace([float("inf"), float("-inf")], 0)
    y_test = test_df["demand"].fillna(0).values
    y_pred = trainer.demand_model.predict(X_test)

    accuracy_kpis = kpi_engine.compute_model_accuracy_kpis(y_test, y_pred)
    print(f"\nDemand Model Test Performance:")
    for k, v in accuracy_kpis.items():
        print(f"  {k}: {v:.4f}")

    fig = go.Figure()
    dates = test_df["date"].values if "date" in test_df.columns else np.arange(len(y_test))
    fig.add_trace(go.Scatter(x=dates, y=y_test, mode="lines", name="Actual",
                              line=dict(color="#3B82F6", width=1.5)))
    fig.add_trace(go.Scatter(x=dates, y=np.clip(y_pred, 0, None), mode="lines", name="Predicted",
                              line=dict(color="#10B981", width=1.5, dash="dot")))
    fig.update_layout(title="Demand: Actual vs Predicted (Test Set)",
                      template="plotly_dark", height=400,
                      xaxis_title="Date", yaxis_title="Units",
                      legend=dict(orientation="h"))
    fig.write_html(OUTPUT_DIR / "model_demand_actual_vs_pred.html")
    print(f"\nSaved: {OUTPUT_DIR / 'model_demand_actual_vs_pred.html'}")

    residuals = y_test - np.clip(y_pred, 0, None)
    fig2 = go.Figure()
    fig2.add_trace(go.Histogram(x=residuals, nbinsx=40, name="Residuals",
                                 marker_color="#8B5CF6", opacity=0.75))
    fig2.add_vline(x=0, line_dash="dash", line_color="white")
    fig2.update_layout(title="Demand Model Residual Distribution",
                       template="plotly_dark", height=350,
                       xaxis_title="Residual (Actual - Predicted)")
    fig2.write_html(OUTPUT_DIR / "model_demand_residuals.html")
    print(f"Saved: {OUTPUT_DIR / 'model_demand_residuals.html'}")

imp = trainer.demand_model.get_feature_importance()
if imp is not None:
    top_imp = imp.head(15).reset_index()
    top_imp.columns = ["Feature", "Importance"]
    top_imp = top_imp.sort_values("Importance", ascending=True)
    fig3 = go.Figure(go.Bar(
        x=top_imp["Importance"],
        y=top_imp["Feature"].str.replace("_", " ").str.title(),
        orientation="h",
        marker_color="#F59E0B",
    ))
    fig3.update_layout(title="Top 15 Feature Importances (Demand Model)",
                       template="plotly_dark", height=500,
                       xaxis_title="Importance Score",
                       margin=dict(l=200))
    fig3.write_html(OUTPUT_DIR / "model_feature_importance.html")
    print(f"Saved: {OUTPUT_DIR / 'model_feature_importance.html'}")

print("\nModel evaluation complete.")
