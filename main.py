"""
Main Pipeline Orchestrator - AI Financial Analysis Platform

STUDENT TASK:
Complete this main pipeline file to orchestrate all components

USAGE:
    python main.py

Then select from menu:
1. Data Collection
2. Preprocessing
3. Database Setup
4. Train ML Models
5. Run Chatbot
6. Run Dashboard
7. Run Complete Pipeline
"""

import os
import sys
from pyspark.sql import SparkSession

# Add project root to path
sys.path.append(os.path.dirname(os.path.abspath(__file__)))

from config.config import *


def initialize_spark():
    """
    Initialize Spark session

    TODO: Students - Create Spark session with proper configuration
    """
    print("\nInitializing Spark session...")

    spark = (
        SparkSession.builder
        .appName("FinancialAnalysisPlatform")
        .config("spark.driver.memory", "4g")
        .getOrCreate()
    )

    print("\nTODO: Complete the menu logic in main()")
    
    return spark

def main():
    """
    Main menu to orchestrate all project components

    TODO: Students - Complete menu logic
    """

    spark = None

    while True:

        print("""

==================================================
AI FINANCIAL ANALYSIS PLATFORM
==================================================

1. Data Collection
2. Preprocessing
3. Database Setup
4. Train ML Models
5. Run Chatbot
6. Run Dashboard
7. Run Complete Pipeline
0. Exit

==================================================

""")

        choice = input("Select option: ")


        if choice == "1":

            os.system(
                "python data_collection/stock_downloader.py"
            )


        elif choice == "2":

            if spark is None:

                spark = initialize_spark()

            os.system(
                "python preprocessing/spark_preprocessor.py"
            )


        elif choice == "3":

            os.system(
                "python sql_interface/database_manager.py"
            )


        elif choice == "4":

            os.system(
                "python ml_models/spark_gbt_forecaster.py"
            )

            os.system(
                "python ml_models/investment_classifier.py"
            )


        elif choice == "5":

            os.system(
                "python chatbot/ai_prediction_chatbot.py"
            )


        elif choice == "6":

            os.system(
                "streamlit run dashboard/dashboard_app.py"
            )


        elif choice == "7":

            commands = [

                "python data_collection/stock_downloader.py",

                "python preprocessing/spark_preprocessor.py",

                "python sql_interface/database_manager.py",

                "python ml_models/spark_gbt_forecaster.py",

                "python ml_models/investment_classifier.py",

                "pytest tests/test_pipeline.py"

            ]

            for cmd in commands:

                status = os.system(cmd)

                if status != 0:

                    print(
                        f"\n❌ Failed: {cmd}"
                    )

                    return

            print(
                "\n✓ Pipeline complete"
            )


        elif choice == "0":

            print(
                "\nExiting..."
            )

            if spark:

                spark.stop()

            break


        else:

            print(
                "\nInvalid choice"
            )


if __name__ == "__main__":
    """
    Entry point

    Usage: python main.py
    """
    try:
        main()
    except KeyboardInterrupt:
        print("\n\nInterrupted by user")
    except Exception as e:
        print(f"\n❌ Error: {e}")
        import traceback
        traceback.print_exc()
