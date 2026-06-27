# Digital Twin Business Analytics System

A production-quality **Business Digital Twin** simulation platform that uses machine learning, statistical forecasting, Monte Carlo simulation, and SHAP explainability to model, predict, and optimize retail business KPIs.

---

## Features

| Module | Description |
|--------|-------------|
| **ETL Pipeline** | Modular ingestion → cleaning → feature engineering |
| **Synthetic Data** | Realistic retail dataset generator with seasonality, holidays, competition |
| **Demand Model** | XGBoost/RandomForest demand forecasting |
| **Pricing Model** | Revenue prediction & optimal price discovery |
| **Customer Model** | Churn probability classification with calibration |
| **Forecast Model** | Facebook Prophet / Holt-Winters multi-horizon forecasting |
| **Digital Twin** | BusinessDigitalTwin engine integrating ML + business rules |
| **Scenario Engine** | 8 predefined scenarios + custom scenario management |
| **Monte Carlo** | Stochastic KPI uncertainty quantification (1000+ iterations) |
| **Sensitivity Analysis** | One-at-a-time (OAT) parameter sensitivity & tornado charts |
| **Business Rules** | YAML-configurable price elasticity, promotions, seasonality |
| **SHAP Explainability** | Feature importance and individual prediction explanations |
| **Recommendations** | AI-powered prioritized business action recommendations |
| **Dashboard** | 7-page Streamlit dashboard with full interactivity |

---

## Project Structure

```
DigitalTwin/
├── config/
│   ├── config.yaml          # All system configuration (YAML)
│   └── settings.py          # Configuration manager (singleton)
├── data/
│   ├── raw/                 # Raw CSV data (auto-generated)
│   ├── processed/           # Feature-engineered data
│   └── synthetic_generator.py
├── etl/
│   ├── ingestion.py         # Data loading and validation
│   ├── cleaning.py          # Outlier handling, imputation
│   ├── feature_engineering.py  # Lag, rolling, interaction features
│   └── pipeline.py          # ETL orchestrator
├── models/
│   ├── base_model.py        # Abstract base class
│   ├── demand_model.py      # Demand prediction (XGBoost)
│   ├── pricing_model.py     # Revenue/pricing model (XGBoost)
│   ├── customer_model.py    # Churn model (RandomForest + calibration)
│   ├── forecasting_model.py # Prophet / Holt-Winters forecasting
│   └── model_trainer.py     # Training orchestrator
├── simulation/
│   ├── business_rules.py    # YAML-driven business logic engine
│   ├── digital_twin.py      # Core BusinessDigitalTwin engine
│   ├── scenario_engine.py   # Scenario management & comparison
│   ├── monte_carlo.py       # Monte Carlo risk simulation
│   └── sensitivity_analysis.py  # OAT sensitivity & elasticities
├── analytics/
│   ├── kpi_engine.py        # KPI computation, trends, targets
│   ├── explainability.py    # SHAP explainability engine
│   ├── recommendations.py   # Business recommendation engine
│   └── analytics_engine.py  # Analytics orchestrator
├── dashboard/
│   ├── app.py               # Streamlit dashboard (7 pages)
│   └── charts.py            # Plotly chart library
├── notebooks/
│   ├── 01_exploratory_analysis.py
│   ├── 02_model_evaluation.py
│   └── 03_scenario_simulation.py
├── tests/
│   ├── test_data_generator.py
│   ├── test_etl.py
│   ├── test_models.py
│   ├── test_simulation.py
│   └── test_analytics.py
├── outputs/
│   ├── models/              # Saved model artifacts
│   ├── logs/                # Application logs
│   └── reports/             # Generated HTML charts
├── run.py                   # CLI entry point
└── requirements.txt
```

---

## Quick Start

### 1. Install Dependencies

```bash
pip install -r requirements.txt
```

### 2. Train All Models

```bash
python run.py train
```

This will:
- Generate 1000 days of synthetic retail data
- Run the ETL pipeline (clean + feature engineer)
- Train Demand, Pricing, Customer, and Forecasting models
- Save models to `outputs/models/`

### 3. Run Simulations

```bash
python run.py simulate
```

Outputs:
- Scenario comparison table (8 predefined scenarios)
- Monte Carlo risk analysis (500 iterations)
- Sensitivity analysis & top business levers
- Prioritized recommendations

### 4. Launch Dashboard

```bash
python run.py dashboard
```

Opens the Streamlit dashboard at **http://localhost:8501**

### 5. Run Unit Tests

```bash
python run.py test --verbose
```

### 6. Run Full Pipeline

```bash
python run.py all
```

---

## Dashboard Pages

| Page | Description |
|------|-------------|
| 🏠 **Home** | KPI overview, trend charts, target gap analysis |
| 🎛️ **Scenario Builder** | Interactive parameter sliders with real-time KPI simulation |
| 📈 **Forecasting** | Multi-horizon demand forecast with confidence intervals |
| ⚖️ **Scenario Comparison** | Compare up to 8 scenarios with radar and bar charts |
| 🔍 **Feature Importance** | SHAP-based feature importance and correlation analysis |
| 📊 **Model Performance** | Accuracy metrics, actual vs predicted, residual analysis |
| 💡 **Recommendations** | AI-generated prioritized business actions with Monte Carlo |

---

## Business Parameters

| Parameter | Description | Range |
|-----------|-------------|-------|
| `price` | Product selling price | $10–$200 |
| `discount` | Discount percentage | 0–50% |
| `promotion` | Promotion active flag | 0/1 |
| `marketing_spend` | Daily marketing budget | $500–$50K |
| `loyalty_rewards` | Daily loyalty points issued | 0–5000 |
| `competitor_price` | Competitor's price | $10–$200 |
| `inflation_rate` | Macro inflation rate | 0–15% |
| `is_holiday` | Holiday period indicator | 0/1 |

---

## KPIs Tracked

| KPI | Description |
|-----|-------------|
| Revenue | Total daily revenue |
| Profit | Net profit after COGS + marketing |
| Demand | Predicted unit demand |
| Units Sold | Actual units transacted |
| Customer Retention Rate | % customers retained |
| Churn Rate | % customers churned |
| Avg Order Value | Average transaction value |
| ROI | Marketing spend ROI |
| Profit Margin | Profit as % of revenue |
| Forecast Accuracy | 1 - MAPE |
| RMSE / MAE / R² | Model evaluation metrics |

---

## Configuration

All parameters are configurable in `config/config.yaml`:

```yaml
business_rules:
  price_elasticity:
    base_elasticity: -1.5
  promotion_uplift:
    base_uplift: 0.20
    max_uplift: 0.50
  holiday_multipliers:
    black_friday: 2.5
    christmas: 2.0
  seasonal_demand:
    Q4: 1.30
```

---

## CLI Reference

```bash
python run.py train           # ETL + train models
python run.py train --regenerate  # Force regenerate synthetic data
python run.py simulate        # Run all simulations
python run.py simulate --mc-iterations 1000
python run.py dashboard       # Launch Streamlit UI
python run.py dashboard --port 8502
python run.py test            # Run unit tests
python run.py test --verbose --failfast
python run.py notebooks       # Run analysis scripts
python run.py all             # Full pipeline
```

---

## Architecture

```
Raw Data (CSV / Synthetic)
        │
        ▼
   ETL Pipeline
   (Ingestion → Cleaning → Feature Engineering)
        │
        ▼
   ML Models
   (Demand │ Pricing │ Churn │ Forecast)
        │
        ▼
   BusinessDigitalTwin Engine
   (ML Predictions + Business Rules)
        │
        ├──► Scenario Engine  ──► Comparison & Ranking
        ├──► Monte Carlo      ──► Risk Quantification
        ├──► Sensitivity      ──► Tornado Charts
        ├──► SHAP Explainer   ──► Feature Importance
        └──► Recommendations  ──► Action Prioritization
                                        │
                                        ▼
                              Streamlit Dashboard
```

---

## License

MIT License — see LICENSE file for details.
