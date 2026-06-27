"""
Main entry point for the Digital Twin Business Analytics System.

Supports three execution modes:
  - train:     Run ETL pipeline and train all models
  - simulate:  Run scenario simulations and generate reports
  - dashboard: Launch the Streamlit dashboard
  - test:      Run all unit tests
  - all:       Run full pipeline (train + simulate + dashboard)
"""

import argparse
import logging
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).parent
sys.path.insert(0, str(ROOT))

from config.settings import get_config, setup_logging


def run_training(args):
    """Execute the ETL pipeline and train all models."""
    from etl.pipeline import ETLPipeline
    from models.model_trainer import ModelTrainer

    logger = logging.getLogger(__name__)
    logger.info("Starting ETL pipeline and model training...")

    pipeline = ETLPipeline()
    feature_df = pipeline.run(
        raw_path="data/raw/retail_data.csv",
        processed_path="data/processed/features.csv",
        force_regenerate=args.regenerate,
    )

    logger.info(f"Feature data ready: {feature_df.shape}")

    trainer = ModelTrainer()
    report = trainer.train_all(feature_df, save_models=True)

    logger.info("Training complete. Report:")
    for model_name, metrics in report.items():
        logger.info(f"  [{model_name}]: {metrics}")

    print("\n" + "=" * 60)
    print("MODEL TRAINING COMPLETE")
    print("=" * 60)
    for model_name, metrics in report.items():
        print(f"\n[{model_name.upper()}]")
        for k, v in metrics.items():
            if isinstance(v, (int, float)):
                print(f"  {k}: {v:.4f}")

    return feature_df, trainer


def run_simulation(args):
    """Run scenario simulations and sensitivity analysis."""
    import pandas as pd
    from etl.pipeline import ETLPipeline
    from models.model_trainer import ModelTrainer
    from simulation.digital_twin import BusinessDigitalTwin
    from simulation.scenario_engine import ScenarioEngine
    from simulation.monte_carlo import MonteCarloSimulator
    from simulation.sensitivity_analysis import SensitivityAnalyzer
    from analytics.recommendations import RecommendationEngine

    logger = logging.getLogger(__name__)
    logger.info("Starting simulation and analysis pipeline...")

    pipeline = ETLPipeline()
    feature_df = pipeline.run(force_regenerate=False)

    trainer = ModelTrainer()

    save_dir = "outputs/models"
    try:
        trainer.load_all_models(save_dir)
        logger.info("Loaded existing trained models")
    except Exception:
        logger.info("Training models from scratch...")
        trainer.train_all(feature_df, save_models=True)

    twin = BusinessDigitalTwin(
        demand_model=trainer.demand_model,
        pricing_model=trainer.pricing_model,
        customer_model=trainer.customer_model,
        historical_data=feature_df,
    )

    scenario_engine = ScenarioEngine(twin)

    print("\n" + "=" * 60)
    print("SCENARIO COMPARISON")
    print("=" * 60)
    comparison = scenario_engine.compare_scenarios()
    display_cols = [c for c in ["revenue", "profit", "demand", "roi", "churn_rate"]
                    if c in comparison.columns]
    print(comparison[display_cols].round(2).to_string())

    ranked = scenario_engine.rank_scenarios("profit")
    print(f"\nBest scenario by profit: {ranked.index[0]}")

    baseline_params = scenario_engine.get_scenario_params("baseline")

    print("\n" + "=" * 60)
    print("MONTE CARLO SIMULATION (1000 iterations)")
    print("=" * 60)
    mc = MonteCarloSimulator(twin)
    mc_result = mc.run(baseline_params, n_iterations=args.mc_iterations)
    risk = mc_result["risk_metrics"]
    print(f"  Prob. positive profit: {risk.get('prob_profit_positive', 0):.1%}")
    print(f"  Revenue at risk (5%): ${risk.get('revenue_at_risk_5pct', 0):,.0f}")
    print(f"  Profit at risk (5%): ${risk.get('profit_at_risk_5pct', 0):,.0f}")

    print("\n" + "=" * 60)
    print("SENSITIVITY ANALYSIS")
    print("=" * 60)
    sa = SensitivityAnalyzer(twin)
    oat = sa.run_oat_analysis(
        baseline_params,
        parameters=["price", "discount", "marketing_spend", "promotion"],
        target_kpis=["revenue", "profit"],
    )
    matrix = oat["sensitivity_matrix"]
    if "revenue" in matrix.columns:
        print("Revenue Sensitivity (per 10% param change):")
        print(matrix["revenue"].sort_values(key=abs, ascending=False).to_string())

    print("\n" + "=" * 60)
    print("BUSINESS RECOMMENDATIONS")
    print("=" * 60)
    baseline_kpis = twin.simulate(baseline_params)
    rec_engine = RecommendationEngine()
    recommendations = rec_engine.generate(baseline_kpis, baseline_params)
    for i, rec in enumerate(recommendations, 1):
        print(f"\n{i}. [{rec['priority'].upper()}] {rec['title']}")
        print(f"   Action: {rec['action']}")
        print(f"   Impact: {rec['expected_impact']}")


def run_dashboard(args):
    """Launch the Streamlit dashboard."""
    import subprocess
    dashboard_path = str(ROOT / "dashboard" / "app.py")
    cmd = [sys.executable, "-m", "streamlit", "run", dashboard_path,
           "--server.port", str(args.port),
           "--server.headless", "false" if not args.headless else "true",
           "--theme.base", "dark"]
    print(f"\nLaunching dashboard on http://localhost:{args.port}")
    subprocess.run(cmd)


def run_tests(args):
    """Run the full test suite."""
    import unittest
    loader = unittest.TestLoader()
    test_dir = str(ROOT / "tests")
    suite = loader.discover(test_dir, pattern="test_*.py")

    runner = unittest.TextTestRunner(
        verbosity=2 if args.verbose else 1,
        failfast=args.failfast,
    )
    result = runner.run(suite)
    sys.exit(0 if result.wasSuccessful() else 1)


def run_notebooks(args):
    """Run all analysis notebooks (as Python scripts)."""
    notebooks = [
        ROOT / "notebooks" / "01_exploratory_analysis.py",
        ROOT / "notebooks" / "02_model_evaluation.py",
        ROOT / "notebooks" / "03_scenario_simulation.py",
    ]
    for nb in notebooks:
        print(f"\nRunning: {nb.name}")
        print("-" * 40)
        result = subprocess.run([sys.executable, str(nb)], capture_output=False)
        if result.returncode != 0:
            print(f"WARNING: {nb.name} exited with code {result.returncode}")


def main():
    config = get_config()
    setup_logging(config)

    parser = argparse.ArgumentParser(
        description="Digital Twin Business Analytics System",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog="""
Commands:
  train      Run ETL + train all ML models
  simulate   Run scenario simulations and analysis
  dashboard  Launch Streamlit dashboard
  test       Run unit test suite
  notebooks  Run EDA and analysis notebooks
  all        Run train + simulate + notebooks
        """,
    )
    subparsers = parser.add_subparsers(dest="command", help="Command to run")

    train_parser = subparsers.add_parser("train", help="Train all models")
    train_parser.add_argument("--regenerate", action="store_true",
                               help="Regenerate synthetic data even if it exists")

    sim_parser = subparsers.add_parser("simulate", help="Run scenario simulations")
    sim_parser.add_argument("--mc-iterations", type=int, default=500,
                             help="Number of Monte Carlo iterations (default: 500)")

    dash_parser = subparsers.add_parser("dashboard", help="Launch Streamlit dashboard")
    dash_parser.add_argument("--port", type=int, default=8501, help="Dashboard port (default: 8501)")
    dash_parser.add_argument("--headless", action="store_true", help="Run in headless mode")

    test_parser = subparsers.add_parser("test", help="Run unit tests")
    test_parser.add_argument("--verbose", "-v", action="store_true", help="Verbose output")
    test_parser.add_argument("--failfast", "-f", action="store_true", help="Stop on first failure")

    subparsers.add_parser("notebooks", help="Run analysis notebooks")

    all_parser = subparsers.add_parser("all", help="Run train + simulate + notebooks")
    all_parser.add_argument("--regenerate", action="store_true")
    all_parser.add_argument("--mc-iterations", type=int, default=500)

    args = parser.parse_args()

    if args.command is None:
        parser.print_help()
        print("\nNo command specified. Defaulting to: train")
        args.command = "train"
        args.regenerate = False

    logger = logging.getLogger(__name__)
    logger.info(f"Digital Twin System — command: {args.command}")

    if args.command == "train":
        run_training(args)

    elif args.command == "simulate":
        run_simulation(args)

    elif args.command == "dashboard":
        run_dashboard(args)

    elif args.command == "test":
        run_tests(args)

    elif args.command == "notebooks":
        run_notebooks(args)

    elif args.command == "all":
        print("Step 1: Training models...")
        run_training(args)

        print("\nStep 2: Running simulations...")
        run_simulation(args)

        print("\nStep 3: Running notebooks...")
        run_notebooks(args)

        print("\n" + "=" * 60)
        print("FULL PIPELINE COMPLETE")
        print("=" * 60)
        print("Launch the dashboard with: python run.py dashboard")

    else:
        parser.print_help()
        sys.exit(1)


if __name__ == "__main__":
    main()
