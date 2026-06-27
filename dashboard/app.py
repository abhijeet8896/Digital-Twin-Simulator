"""
Digital Twin Business Analytics Dashboard - Main Streamlit Application.

Seven-page dashboard providing comprehensive business analytics visualization:
Home, Scenario Builder, Forecasting, Scenario Comparison, Feature Importance,
Model Performance, and Business Recommendations.
"""

import logging
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import streamlit as st


ROOT = Path(__file__).parent.parent
sys.path.insert(0, str(ROOT))

from config.settings import get_config, setup_logging
from data.synthetic_generator import SyntheticRetailDataGenerator
from etl.pipeline import ETLPipeline
from models.model_trainer import ModelTrainer
from simulation.digital_twin import BusinessDigitalTwin
from simulation.scenario_engine import ScenarioEngine, PREDEFINED_SCENARIOS
from simulation.monte_carlo import MonteCarloSimulator
from simulation.sensitivity_analysis import SensitivityAnalyzer
from analytics.analytics_engine import AnalyticsEngine
from analytics.kpi_engine import KPIEngine
from dashboard.charts import (
    time_series_chart, forecast_chart, kpi_comparison_bar,
    tornado_chart, feature_importance_chart, monte_carlo_histogram,
    scenario_radar_chart, model_performance_chart, kpi_gauge,
    correlation_heatmap,
)

setup_logging()
logger = logging.getLogger(__name__)

st.set_page_config(
    page_title="Digital Twin Business Analytics",
    page_icon="🏭",
    layout="wide",
    initial_sidebar_state="expanded",
)

st.markdown("""
<style>
    .metric-card {
        background: linear-gradient(135deg, #1e293b 0%, #0f172a 100%);
        border: 1px solid #334155;
        border-radius: 12px;
        padding: 1rem 1.2rem;
        margin-bottom: 0.5rem;
    }
    .metric-title { color: #94a3b8; font-size: 0.8rem; font-weight: 500; text-transform: uppercase; letter-spacing: 0.05em; }
    .metric-value { color: #f1f5f9; font-size: 1.6rem; font-weight: 700; line-height: 1.2; }
    .metric-delta-pos { color: #10b981; font-size: 0.85rem; }
    .metric-delta-neg { color: #ef4444; font-size: 0.85rem; }
    .section-header { color: #e2e8f0; font-size: 1.1rem; font-weight: 600; margin: 1rem 0 0.5rem; }
    .rec-card { background: #1e293b; border-left: 4px solid #3b82f6; border-radius: 8px; padding: 0.8rem 1rem; margin: 0.4rem 0; }
    .rec-high { border-left-color: #ef4444; }
    .rec-medium { border-left-color: #f59e0b; }
    .rec-low { border-left-color: #10b981; }
    .stSelectbox label { color: #94a3b8 !important; }
    div[data-testid="metric-container"] { background: #1e293b; border-radius: 8px; padding: 0.5rem; }
</style>
""", unsafe_allow_html=True)


def initialize_system():
    """Initialize all system components."""

    print("=" * 60)
    print("INITIALIZING DIGITAL TWIN")
    print("=" * 60)

    print("Step 1: Loading config...")
    config = get_config()
    print("✓ Config loaded")

    print("Step 2: Creating ETL pipeline...")
    pipeline = ETLPipeline()
    print("✓ Pipeline created")

    print("Step 3: Running ETL...")
    feature_df = pipeline.run(force_regenerate=False)
    print(f"✓ ETL complete. Shape: {feature_df.shape}")

    print("Step 4: Creating ModelTrainer...")
    trainer = ModelTrainer()
    print("✓ ModelTrainer created")

    print("Step 5: Training models...")
    trainer.train_all(feature_df, save_models=True)
    print("✓ Model training complete")

    print("Step 6: Creating Business Digital Twin...")
    twin = BusinessDigitalTwin(
        demand_model=trainer.demand_model,
        pricing_model=trainer.pricing_model,
        customer_model=trainer.customer_model,
        historical_data=feature_df,
    )
    print("✓ Digital Twin created")

    print("Step 7: Creating Scenario Engine...")
    scenario_engine = ScenarioEngine(twin)
    print("✓ Scenario Engine created")

    print("Step 8: Creating Analytics Engine...")
    analytics = AnalyticsEngine(twin, trainer)
    print("✓ Analytics Engine created")

    print("Step 9: Setting up explainability...")
    analytics.setup_explainability(feature_df)
    print("✓ Explainability ready")

    print("Step 10: Creating KPI Engine...")
    kpi_engine = KPIEngine()
    print("✓ KPI Engine created")

    print("SYSTEM INITIALIZATION COMPLETE")

    return {
        "config": config,
        "feature_df": feature_df,
        "trainer": trainer,
        "twin": twin,
        "scenario_engine": scenario_engine,
        "analytics": analytics,
        "kpi_engine": kpi_engine,
        "pipeline": pipeline,
    }


def render_sidebar(system: dict) -> dict:
    """Render navigation sidebar and return selected page."""

    with st.sidebar:
        st.markdown("# 🏭 Digital Twin")
        st.markdown("### Business Analytics System")
        st.divider()

        # Navigation
        pages = {
            "🏠 Home": "home",
            "🎛️ Scenario Builder": "scenario_builder",
            "📈 Forecasting": "forecasting",
            "⚖️ Scenario Comparison": "scenario_comparison",
            "🔍 Feature Importance": "feature_importance",
            "📊 Model Performance": "model_performance",
            "💡 Recommendations": "recommendations",
        }

        selected_label = st.radio(
            "Navigate to",
            list(pages.keys()),
            label_visibility="collapsed",
        )
        selected_page = pages[selected_label]

        st.divider()
        st.markdown("### ⚙️ System Status")

        trainer = system["trainer"]

        st.success("✅ Demand Model" if trainer.demand_model.is_fitted else "❌ Demand Model")
        st.success("✅ Pricing Model" if trainer.pricing_model.is_fitted else "❌ Pricing Model")
        st.success("✅ Forecast Model" if trainer.forecast_model.is_fitted else "❌ Forecast Model")
        st.success("✅ Customer Model" if trainer.customer_model.is_fitted else "❌ Customer Model")

        st.divider()

        feature_df = system["feature_df"]

        st.metric("Training Samples", f"{len(feature_df):,}")

        if "date" in feature_df.columns:
            st.caption(
                f"Data Range:\n"
                f"{feature_df['date'].min().date()} → {feature_df['date'].max().date()}"
            )

        st.divider()

        # Reset System Button
        if st.button("🔄 Reinitialize System", use_container_width=True):
            if "system" in st.session_state:
                del st.session_state["system"]
            st.success("System cache cleared.")
            st.rerun()

    return {"page": selected_page}

def render_home_page(system: dict):
    """Render the Home KPI overview page."""
    st.title("🏭 Digital Twin Business Analytics")
    st.markdown("Real-time business simulation and KPI monitoring powered by AI")
    st.divider()

    feature_df = system["feature_df"]
    kpi_engine = system["kpi_engine"]
    twin = system["twin"]

    kpi_summary = kpi_engine.compute_period_summary(feature_df, lookback_days=30)
    baseline_kpis = twin.get_baseline_kpis()

    st.markdown("### 📊 Current Period KPIs (Last 30 Days)")

    kpis_to_show = [
        ("revenue", "$", 2), ("profit", "$", 2),
        ("demand", "", 0), ("customer_retention_rate", "%", 1),
        ("churn_rate", "%", 1), ("roi", "x", 2),
    ]

    cols = st.columns(3)
    for i, (kpi, unit, decimals) in enumerate(kpis_to_show):
        if kpi not in kpi_summary:
            continue
        summary = kpi_summary[kpi]
        val = summary["current_value"]
        pct = summary["pct_change"]
        improving = summary["is_improving"]

        with cols[i % 3]:
            if unit == "$":
                if abs(val) >= 1e6:
                    display_val = f"${val/1e6:.2f}M"
                elif abs(val) >= 1e3:
                    display_val = f"${val/1e3:.1f}K"
                else:
                    display_val = f"${val:.{decimals}f}"
            elif unit == "%":
                display_val = f"{val*100:.{decimals}f}%"
            else:
                display_val = f"{val:,.{decimals}f}{unit}"

            delta_color = "normal" if improving else "inverse"
            st.metric(
                label=summary["label"],
                value=display_val,
                delta=f"{pct:+.1f}% vs prior period",
                delta_color=delta_color,
            )

    st.divider()
    st.markdown("### 📈 Revenue & Profit Trends")

    col1, col2 = st.columns(2)
    with col1:
        rev_fig = time_series_chart(
            feature_df.tail(90), "date", ["revenue"],
            "Daily Revenue (Last 90 Days)", "Revenue ($)"
        )
        st.plotly_chart(rev_fig, use_container_width=True)

    with col2:
        demand_fig = time_series_chart(
            feature_df.tail(90), "date", ["demand"],
            "Daily Demand (Last 90 Days)", "Units"
        )
        st.plotly_chart(demand_fig, use_container_width=True)

    col3, col4 = st.columns(2)
    with col3:
        churn_fig = time_series_chart(
            feature_df.tail(90), "date", ["churn_rate", "customer_retention_rate"],
            "Customer Metrics (Last 90 Days)", "Rate"
        )
        st.plotly_chart(churn_fig, use_container_width=True)

    with col4:
        margin_cols = ["profit"]
        if "profit_margin" in feature_df.columns:
            margin_cols.append("profit_margin")
        margin_fig = time_series_chart(
            feature_df.tail(90), "date", ["profit"],
            "Daily Profit (Last 90 Days)", "Profit ($)"
        )
        st.plotly_chart(margin_fig, use_container_width=True)

    st.divider()
    st.markdown("### 🎯 Target Gap Analysis")

    target_gaps = kpi_engine.compute_target_gaps(baseline_kpis)
    gap_cols = st.columns(len(target_gaps) if target_gaps else 1)

    for i, (kpi, gap_info) in enumerate(target_gaps.items()):
        with gap_cols[i % len(gap_cols)]:
            on_track = gap_info["on_track"]
            icon = "✅" if on_track else "⚠️"
            st.metric(
                label=f"{icon} {gap_info['label']}",
                value=f"{gap_info['current']:.2%}" if gap_info["current"] < 2 else f"{gap_info['current']:,.2f}",
                delta=f"Target: {gap_info['target']:.2%}" if gap_info["target"] < 2 else f"Target: {gap_info['target']:,.2f}",
                delta_color="normal" if on_track else "inverse",
            )


def render_scenario_builder(system: dict):
    """Render the interactive Scenario Builder page."""
    st.title("🎛️ Scenario Builder")
    st.markdown("Configure business parameters and simulate KPI outcomes in real time")
    st.divider()

    twin = system["twin"]
    kpi_engine = system["kpi_engine"]

    col_params, col_results = st.columns([1, 2])

    with col_params:
        st.markdown("### Business Parameters")

        with st.expander("💰 Pricing", expanded=True):
            price = st.slider("Price ($)", 15.0, 100.0, 49.99, 0.50)
            discount = st.slider("Discount (%)", 0.0, 50.0, 0.0, 0.5) / 100
            competitor_price = st.slider("Competitor Price ($)", 15.0, 100.0, 52.0, 0.50)

        with st.expander("📢 Promotions & Marketing", expanded=True):
            promotion = int(st.checkbox("Promotion Active", value=False))
            marketing_spend = st.slider("Daily Marketing Spend ($)", 500, 50000, 5000, 500)

        with st.expander("🎁 Customer & Macro", expanded=True):
            loyalty_rewards = st.slider("Daily Loyalty Points", 0, 5000, 1000, 100)
            is_holiday = int(st.checkbox("Holiday Period", value=False))
            inflation_rate = st.slider("Inflation Rate (%)", 0.0, 15.0, 3.0, 0.1) / 100

        scenario_name = st.text_input("Save as Scenario", placeholder="My Custom Scenario")
        if st.button("💾 Save Scenario", use_container_width=True) and scenario_name:
            custom_params = {
                "price": price, "discount": discount, "promotion": promotion,
                "marketing_spend": marketing_spend, "loyalty_rewards": loyalty_rewards,
                "competitor_price": competitor_price, "inflation_rate": inflation_rate,
                "is_holiday": is_holiday,
            }
            scenario_id = scenario_name.lower().replace(" ", "_")
            system["scenario_engine"].add_scenario(scenario_id, scenario_name, custom_params)
            st.success(f"Scenario '{scenario_name}' saved!")

    with col_results:
        params = {
            "price": price, "discount": discount, "promotion": promotion,
            "marketing_spend": marketing_spend, "loyalty_rewards": loyalty_rewards,
            "competitor_price": competitor_price, "inflation_rate": inflation_rate,
            "is_holiday": is_holiday,
        }

        with st.spinner("Simulating..."):
            kpis = twin.simulate(params)
            baseline_kpis = system["scenario_engine"].run_scenario("baseline")

        st.markdown("### Simulated KPI Results")

        metric_cols = st.columns(3)
        kpi_display = [
            ("revenue", "Revenue", "$"),
            ("profit", "Profit", "$"),
            ("demand", "Demand", ""),
            ("units_sold", "Units Sold", ""),
            ("customer_retention_rate", "Retention Rate", "%"),
            ("churn_rate", "Churn Rate", "%"),
        ]

        for i, (kpi, label, unit) in enumerate(kpi_display):
            val = kpis.get(kpi, 0)
            base_val = baseline_kpis.get(kpi, val)
            delta_pct = (val - base_val) / max(abs(base_val), 1e-8) * 100

            if unit == "$":
                display = f"${val:,.0f}"
            elif unit == "%":
                display = f"{val*100:.1f}%"
            else:
                display = f"{val:,.0f}"

            higher_better = kpi != "churn_rate"
            delta_color = "normal" if (delta_pct > 0) == higher_better else "inverse"

            with metric_cols[i % 3]:
                st.metric(label, display, f"{delta_pct:+.1f}% vs baseline", delta_color=delta_color)

        st.divider()
        st.markdown("### Additional KPIs")
        kpi_col1, kpi_col2 = st.columns(2)
        with kpi_col1:
            st.metric("Marketing ROI", f"{kpis.get('roi', 0):.2f}x")
            st.metric("Avg Order Value", f"${kpis.get('avg_order_value', 0):.2f}")
        with kpi_col2:
            st.metric("Profit Margin", f"{kpis.get('profit_margin', 0)*100:.1f}%")
            st.metric("Effective Price", f"${kpis.get('effective_price', 0):.2f}")

        st.divider()
        st.markdown("### Sensitivity Preview")
        with st.spinner("Computing sensitivity..."):
            sensitivity = system["analytics"].sensitivity
            try:
                oat = sensitivity.run_oat_analysis(params, target_kpis=["revenue"])
                tornado_fig = tornado_chart(
                    oat["tornado_data"], "revenue",
                    "Parameter Impact on Revenue (±10%)"
                )
                st.plotly_chart(tornado_fig, use_container_width=True)
            except Exception as e:
                st.info(f"Sensitivity preview unavailable: {e}")


def render_forecasting_page(system: dict):
    """Render the Forecasting page."""
    st.title("📈 Business Forecasting")
    st.markdown("Multi-horizon demand and revenue forecasting with statistical models")
    st.divider()

    trainer = system["trainer"]
    feature_df = system["feature_df"]

    col1, col2 = st.columns([1, 3])
    with col1:
        horizon = st.selectbox("Forecast Horizon", [30, 60, 90, 120, 180], index=2)
        target_var = st.selectbox("Target Variable", ["demand", "revenue", "profit"], index=0)

    if not trainer.forecast_model.is_fitted:
        st.warning("Forecasting model is not trained. Please run the full pipeline first.")
        return

    with st.spinner(f"Generating {horizon}-day forecast..."):
        try:
            forecast_df = trainer.forecast_model.forecast(horizon_days=horizon)
        except Exception as e:
            st.error(f"Forecasting failed: {e}")
            return

    historical_tail = feature_df.tail(180)[["date", target_var]].copy() if target_var in feature_df.columns else None

    if "demand" not in forecast_df.columns:
        forecast_df = forecast_df.rename(columns={"forecast": "demand"}) if "forecast" in forecast_df.columns else forecast_df

    st.markdown(f"### {target_var.replace('_', ' ').title()} Forecast — Next {horizon} Days")
    fig = forecast_chart(
        historical_tail,
        forecast_df,
        target_col=target_var,
        title=f"{target_var.replace('_', ' ').title()} Forecast ({horizon} Days)",
        height=450,
    )
    st.plotly_chart(fig, use_container_width=True)

    st.divider()
    st.markdown("### Forecast Summary Statistics")

    if "forecast" in forecast_df.columns:
        fc_vals = forecast_df["forecast"]
    elif target_var in forecast_df.columns:
        fc_vals = forecast_df[target_var]
    else:
        fc_vals = pd.Series([0])

    stat_cols = st.columns(4)
    with stat_cols[0]:
        st.metric("Forecast Mean", f"{fc_vals.mean():,.1f}")
    with stat_cols[1]:
        st.metric("Forecast Peak", f"{fc_vals.max():,.1f}")
    with stat_cols[2]:
        st.metric("Forecast Min", f"{fc_vals.min():,.1f}")
    with stat_cols[3]:
        if "upper_ci" in forecast_df.columns and "lower_ci" in forecast_df.columns:
            ci_width = (forecast_df["upper_ci"] - forecast_df["lower_ci"]).mean()
            st.metric("Avg CI Width", f"{ci_width:,.1f}")

    st.divider()
    st.markdown("### Model Accuracy Metrics (Training)")
    metrics = trainer.training_report.get("forecasting", {})
    if metrics and "error" not in metrics:
        m_cols = st.columns(4)
        with m_cols[0]:
            st.metric("RMSE", f"{metrics.get('train_rmse', 0):,.2f}")
        with m_cols[1]:
            st.metric("MAE", f"{metrics.get('train_mae', 0):,.2f}")
        with m_cols[2]:
            st.metric("R²", f"{metrics.get('train_r2', 0):.4f}")
        with m_cols[3]:
            st.metric("Forecast Accuracy", f"{metrics.get('train_forecast_accuracy', 0):.1%}")

    st.divider()
    st.markdown("### Forecast Data Table")
    display_df = forecast_df.copy()
    if "date" in display_df.columns:
        display_df["date"] = display_df["date"].astype(str)
    for col in display_df.select_dtypes(include=[np.number]).columns:
        display_df[col] = display_df[col].round(2)
    st.dataframe(display_df.head(30), use_container_width=True)


def render_scenario_comparison(system: dict):
    """Render the Scenario Comparison page."""
    st.title("⚖️ Scenario Comparison")
    st.markdown("Compare business outcomes across multiple strategy scenarios")
    st.divider()

    scenario_engine = system["scenario_engine"]
    all_scenarios = scenario_engine.list_scenarios()
    scenario_names = {s["id"]: s["name"] for s in all_scenarios}

    selected = st.multiselect(
        "Select Scenarios to Compare",
        options=list(scenario_names.keys()),
        default=["baseline", "aggressive_discount", "premium_pricing", "marketing_blitz"],
        format_func=lambda x: scenario_names.get(x, x),
    )

    if len(selected) < 2:
        st.info("Please select at least 2 scenarios to compare.")
        return

    kpi_to_compare = st.selectbox(
        "Primary KPI for Comparison",
        ["revenue", "profit", "demand", "roi", "churn_rate", "customer_retention_rate"],
        index=0,
    )

    with st.spinner("Running scenario simulations..."):
        comparison_df = scenario_engine.compare_scenarios(
            scenario_ids=selected,
            baseline_id="baseline" if "baseline" in selected else selected[0],
        )

    st.markdown("### KPI Comparison Chart")
    bar_fig = kpi_comparison_bar(
        comparison_df, kpi_to_compare,
        title=f"{kpi_to_compare.replace('_', ' ').title()} by Scenario",
        baseline_id="baseline" if "baseline" in selected else selected[0],
    )
    st.plotly_chart(bar_fig, use_container_width=True)

    st.divider()
    st.markdown("### Radar KPI Comparison")
    radar_kpis = ["revenue", "profit", "demand", "roi", "customer_retention_rate"]
    radar_df = comparison_df[[k for k in radar_kpis if k in comparison_df.columns]]
    radar_fig = scenario_radar_chart(radar_df, list(radar_df.columns), "Scenario KPI Radar")
    st.plotly_chart(radar_fig, use_container_width=True)

    st.divider()
    st.markdown("### Full Scenario Comparison Table")

    display_cols = [c for c in comparison_df.columns if not c.endswith("_delta_pct")]
    table_df = comparison_df[display_cols].copy()
    table_df.index = [scenario_names.get(i, i) for i in table_df.index]

    for col in table_df.select_dtypes(include=[np.number]).columns:
        table_df[col] = table_df[col].round(3)

    st.dataframe(table_df, use_container_width=True)

    st.divider()
    st.markdown("### Scenario Time-Series Projection")
    proj_scenario = st.selectbox(
        "Project scenario over time",
        options=selected,
        format_func=lambda x: scenario_names.get(x, x),
    )

    proj_days = st.slider("Projection horizon (days)", 30, 180, 90)
    with st.spinner("Projecting scenario..."):
        projection = scenario_engine.project_scenario_timeseries(proj_scenario, proj_days)

    proj_fig = time_series_chart(
        projection, "date", ["revenue", "profit"],
        f"Projected Revenue & Profit — {scenario_names.get(proj_scenario, proj_scenario)}",
        "Amount ($)",
    )
    st.plotly_chart(proj_fig, use_container_width=True)


def render_feature_importance(system: dict):
    """Render the Feature Importance page."""
    st.title("🔍 Feature Importance & SHAP Analysis")
    st.markdown("Understand which business factors drive model predictions")
    st.divider()

    analytics = system["analytics"]
    feature_df = system["feature_df"]

    model_choice = st.selectbox("Select Model", ["demand", "pricing"], index=0)
    top_n = st.slider("Number of Features to Show", 5, 30, 15)

    with st.spinner(f"Computing feature importance for {model_choice} model..."):
        importance_df = analytics.get_feature_importance(model_choice, top_n=top_n)

    if importance_df.empty:
        st.warning("Feature importance not available. Ensure models are trained.")
        return

    col1, col2 = st.columns([2, 1])

    with col1:
        st.markdown(f"### Top {top_n} Features — {model_choice.title()} Model")
        imp_fig = feature_importance_chart(
            importance_df,
            title=f"Feature Importance ({model_choice.title()} Model)",
            top_n=top_n,
        )
        st.plotly_chart(imp_fig, use_container_width=True)

    with col2:
        st.markdown("### Feature Importance Table")
        display_df = importance_df[["feature", "importance_pct"]].copy()
        display_df.columns = ["Feature", "Importance (%)"]
        display_df["Feature"] = display_df["Feature"].str.replace("_", " ").str.title()
        display_df["Importance (%)"] = display_df["Importance (%)"].round(2)
        st.dataframe(display_df, use_container_width=True, height=400)

    st.divider()
    st.markdown("### Key Business Feature Analysis")

    business_features = [
        "price", "discount", "promotion", "marketing_spend",
        "loyalty_rewards", "competitor_price", "is_holiday"
    ]
    available_features = [f for f in business_features if f in feature_df.columns]

    if available_features:
        feat_to_plot = st.selectbox("Feature trend to visualize", available_features)
        feat_fig = time_series_chart(
            feature_df.tail(90), "date", [feat_to_plot],
            f"{feat_to_plot.replace('_', ' ').title()} — Last 90 Days",
            feat_to_plot.replace("_", " ").title(),
        )
        st.plotly_chart(feat_fig, use_container_width=True)

    st.divider()
    st.markdown("### Feature Correlation Analysis")

    corr_features = [f for f in [
        "price", "discount", "promotion", "marketing_spend",
        "loyalty_rewards", "demand", "revenue", "profit", "churn_rate",
    ] if f in feature_df.columns]

    corr_fig = correlation_heatmap(feature_df, corr_features, "Business KPI Correlation Matrix")
    st.plotly_chart(corr_fig, use_container_width=True)


def render_model_performance(system: dict):
    """Render the Model Performance page."""
    st.title("📊 Model Performance")
    st.markdown("Evaluate predictive model accuracy and diagnostics")
    st.divider()

    trainer = system["trainer"]
    feature_df = system["feature_df"]
    report = trainer.training_report

    if not report:
        st.warning("No training report available. Please train models first.")
        return

    st.markdown("### Model Accuracy Summary")
    perf_fig = model_performance_chart(report)
    st.plotly_chart(perf_fig, use_container_width=True)

    st.divider()
    st.markdown("### Detailed Metrics by Model")

    tabs = st.tabs(["Demand Model", "Pricing Model", "Customer Model", "Forecast Model"])

    model_keys = ["demand", "pricing", "customer", "forecasting"]
    model_labels = ["Demand Model", "Pricing Model", "Customer Model", "Forecast Model"]

    for tab, model_key, model_label in zip(tabs, model_keys, model_labels):
        with tab:
            metrics = report.get(model_key, {})
            if not metrics:
                st.info(f"No metrics available for {model_label}")
                continue

            metric_items = {k: v for k, v in metrics.items() if isinstance(v, (int, float))}
            if not metric_items:
                st.info(f"No numeric metrics for {model_label}")
                continue

            cols = st.columns(min(4, len(metric_items)))
            for i, (key, val) in enumerate(list(metric_items.items())[:8]):
                with cols[i % len(cols)]:
                    label = key.replace("_", " ").replace("train ", "Train ").replace("test ", "Test ").replace("val ", "Val ").title()
                    if isinstance(val, float) and abs(val) < 2:
                        display = f"{val:.4f}"
                    else:
                        display = f"{val:,.4f}"
                    st.metric(label, display)

    st.divider()
    st.markdown("### Predicted vs Actual (Demand Model)")

    if trainer.demand_model.is_fitted:
        n = len(feature_df)
        split_idx = int(n * 0.8)
        test_df = feature_df.iloc[split_idx:].copy()

        exclude = {
            "date", "demand", "revenue", "profit", "units_sold",
            "customer_retention_rate", "churn_rate", "roi",
            "avg_order_value", "inventory_impact", "is_anomaly", "holiday_multiplier",
        }
        feat_cols = [
            c for c in test_df.columns
            if c not in exclude and pd.api.types.is_numeric_dtype(test_df[c])
            and c in trainer.demand_model.feature_names
        ]

        if feat_cols:
            X_test = test_df[feat_cols].fillna(0).replace([np.inf, -np.inf], 0)
            y_test = test_df["demand"].fillna(0)
            try:
                y_pred = trainer.demand_model.predict(X_test)
                pred_df = pd.DataFrame({
                    "date": test_df["date"].values,
                    "actual": y_test.values,
                    "predicted": np.clip(y_pred, 0, None),
                })
                pred_fig = time_series_chart(
                    pred_df, "date", ["actual", "predicted"],
                    "Demand: Actual vs Predicted (Test Set)",
                    "Units",
                    colors=["#3B82F6", "#10B981"],
                )
                st.plotly_chart(pred_fig, use_container_width=True)
            except Exception as e:
                st.info(f"Prediction plot unavailable: {e}")


def render_recommendations(system: dict):
    """Render the Business Recommendations page."""
    st.title("💡 Business Recommendations")
    st.markdown("AI-powered actionable insights to optimize business performance")
    st.divider()

    twin = system["twin"]
    analytics = system["analytics"]
    feature_df = system["feature_df"]

    col_params, col_recs = st.columns([1, 2])

    with col_params:
        st.markdown("### Configure Current State")
        price = st.number_input("Current Price ($)", 10.0, 200.0, 49.99, 0.50)
        marketing = st.number_input("Marketing Spend ($)", 500, 100000, 5000, 500)
        discount = st.slider("Discount (%)", 0.0, 50.0, 0.0, 1.0) / 100
        competitor = st.number_input("Competitor Price ($)", 10.0, 200.0, 52.0, 0.50)
        loyalty = st.number_input("Daily Loyalty Points", 0, 10000, 1000, 100)
        promotion = int(st.checkbox("Promotion Active", False))

        run_mc = st.checkbox("Include Monte Carlo Risk Analysis", value=True)
        n_mc = st.select_slider("MC Iterations", [100, 250, 500, 1000], value=250)

    with col_recs:
        current_params = {
            "price": price, "discount": discount, "promotion": promotion,
            "marketing_spend": marketing, "loyalty_rewards": loyalty,
            "competitor_price": competitor, "inflation_rate": 0.03, "is_holiday": 0,
        }

        with st.spinner("Generating recommendations..."):
            full_analysis = analytics.run_full_analysis(
                current_params=current_params,
                historical_df=feature_df,
                run_monte_carlo=run_mc,
                run_sensitivity=True,
                n_mc_iterations=n_mc,
            )

        recommendations = full_analysis["recommendations"]

        st.markdown(f"### Top {len(recommendations)} Recommendations")

        priority_colors = {"high": "🔴", "medium": "🟡", "low": "🟢"}
        for i, rec in enumerate(recommendations, 1):
            priority = rec.get("priority", "medium")
            icon = priority_colors.get(priority, "⚪")
            category = rec.get("category", "General")

            with st.expander(f"{i}. {icon} [{category}] {rec.get('title', '')}", expanded=i <= 3):
                st.markdown(f"**Description:** {rec.get('description', '')}")
                st.markdown(f"**Recommended Action:** {rec.get('action', '')}")
                st.markdown(f"**Expected Impact:** {rec.get('expected_impact', '')}")

                kpis_affected = rec.get("kpis_affected", [])
                if kpis_affected:
                    st.markdown(f"**KPIs Affected:** {', '.join(kpis_affected)}")

                urgency = rec.get("urgency", "medium_term")
                urgency_label = urgency.replace("_", " ").title()
                st.caption(f"Urgency: {urgency_label} | Priority: {priority.upper()}")

        if full_analysis.get("monte_carlo_results"):
            st.divider()
            st.markdown("### Monte Carlo Risk Analysis")
            mc = full_analysis["monte_carlo_results"]

            risk = mc.get("risk_metrics", {})
            risk_cols = st.columns(3)
            with risk_cols[0]:
                st.metric("Prob. Positive Profit", f"{risk.get('prob_profit_positive', 0):.1%}")
            with risk_cols[1]:
                st.metric("Revenue at Risk (5%)", f"${risk.get('revenue_at_risk_5pct', 0):,.0f}")
            with risk_cols[2]:
                st.metric("Profit at Risk (5%)", f"${risk.get('profit_at_risk_5pct', 0):,.0f}")

            mc_tab1, mc_tab2 = st.tabs(["Revenue Distribution", "Profit Distribution"])
            with mc_tab1:
                rev_hist = monte_carlo_histogram(mc, "revenue", "Revenue Distribution (Monte Carlo)")
                st.plotly_chart(rev_hist, use_container_width=True)
            with mc_tab2:
                profit_hist = monte_carlo_histogram(mc, "profit", "Profit Distribution (Monte Carlo)")
                st.plotly_chart(profit_hist, use_container_width=True)

        if full_analysis.get("sensitivity_results"):
            st.divider()
            st.markdown("### Parameter Sensitivity Analysis")
            sens = full_analysis["sensitivity_results"]
            tornado_kpi = "revenue"
            tornado_fig = tornado_chart(
                sens.get("tornado_data", {}),
                tornado_kpi,
                f"Revenue Sensitivity to Business Parameters",
            )
            st.plotly_chart(tornado_fig, use_container_width=True)


def main():
    """Main entry point for the Streamlit dashboard."""

    # Initialize once per browser session
    if "system" not in st.session_state:
        try:
            with st.spinner("Initializing Digital Twin system..."):
                st.session_state.system = initialize_system()
        except Exception as e:
            st.error(f"System initialization failed: {e}")
            st.exception(e)
            st.stop()

    system = st.session_state.system

    # Sidebar navigation
    nav = render_sidebar(system)
    page = nav["page"]

    # Render selected page
    if page == "home":
        render_home_page(system)
    elif page == "scenario_builder":
        render_scenario_builder(system)
    elif page == "forecasting":
        render_forecasting_page(system)
    elif page == "scenario_comparison":
        render_scenario_comparison(system)
    elif page == "feature_importance":
        render_feature_importance(system)
    elif page == "model_performance":
        render_model_performance(system)
    elif page == "recommendations":
        render_recommendations(system)


if __name__ == "__main__":
    print("MAIN CALLED")
    main()