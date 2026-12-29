"""Main pipeline orchestrator for the AI Stock Market Analyzer Platform."""

import subprocess
import sys
from pathlib import Path

BASE_DIR = Path(__file__).resolve().parent
sys.path.insert(0, str(BASE_DIR))


def run_step(args):
    """Run a pipeline command using the active Python interpreter."""
    result = subprocess.run(args, cwd=str(BASE_DIR), check=False)
    return result.returncode


def main():
    """Interactive menu to orchestrate data collection, Spark ETL, ML training, and UI."""
    py = sys.executable

    while True:
        print(
            """
==================================================
AI STOCK MARKET ANALYZER PLATFORM
==================================================
1. Data Collection (Yahoo Finance)
2. PySpark Preprocessing & Feature Engineering
3. SQLite Database Setup
4. Train ML Models (Spark GBT + Random Forest)
5. Run CLI Chatbot
6. Launch Streamlit Dashboard
7. Run Complete End-to-End Pipeline + Tests
0. Exit
==================================================
"""
        )

        choice = input("Select option: ").strip()

        if choice == "1":
            run_step([py, "data_collection/stock_downloader.py"])
        elif choice == "2":
            run_step([py, "preprocessing/spark_preprocessor.py"])
        elif choice == "3":
            run_step([py, "sql_interface/database_manager.py"])
        elif choice == "4":
            if run_step([py, "ml_models/spark_gbt_forecaster.py"]) == 0:
                run_step([py, "ml_models/investment_classifier.py"])
        elif choice == "5":
            run_step([py, "chatbot/ai_prediction_chatbot.py"])
        elif choice == "6":
            run_step([py, "-m", "streamlit", "run", "dashboard/dashboard_app.py"])
        elif choice == "7":
            commands = [
                [py, "data_collection/stock_downloader.py"],
                [py, "preprocessing/spark_preprocessor.py"],
                [py, "sql_interface/database_manager.py"],
                [py, "ml_models/spark_gbt_forecaster.py"],
                [py, "ml_models/investment_classifier.py"],
                [py, "-m", "pytest", "tests/test_pipeline.py", "-v"],
            ]
            for cmd in commands:
                if run_step(cmd) != 0:
                    print(f"\nPipeline failed on: {' '.join(cmd)}")
                    return
            print("\nComplete pipeline finished successfully.")
        elif choice == "0":
            print("\nExiting...")
            break
        else:
            print("\nInvalid choice. Please select 0-7.")


if __name__ == "__main__":
    try:
        main()
    except KeyboardInterrupt:
        print("\n\nInterrupted by user.")
