"""
Configuration settings for the AI-Powered Financial Analysis Platform

STUDENT TASK:
- Review all configuration settings
- Modify paths if needed for your system
- Add any additional configuration you need
- DO NOT hardcode sensitive information (API keys, passwords)
"""

import os
import sys
from datetime import datetime

# Configure HADOOP_HOME for PySpark on Windows
if sys.platform == 'win32':
    os.environ['HADOOP_HOME'] = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), 'hadoop')
    os.environ['PATH'] += os.pathsep + os.path.join(os.environ['HADOOP_HOME'], 'bin')

# ============================================================================
# BASE PATHS
# ============================================================================

BASE_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))

DATA_DIR = os.path.join(BASE_DIR, "data")

STOCK_DATA_DIR = os.path.join(DATA_DIR, "stock_data")

PROCESSED_DATA_DIR = os.path.join(DATA_DIR, "processed_stocks.parquet")

MODEL_DIR = os.path.join(DATA_DIR, "models")

DB_PATH = os.path.join(DATA_DIR, "financial_data.db")

# Create directories automatically
os.makedirs(DATA_DIR, exist_ok=True)
os.makedirs(STOCK_DATA_DIR, exist_ok=True)
os.makedirs(MODEL_DIR, exist_ok=True)

# ============================================================================
# STOCK DATA CONFIG
# ============================================================================

DEFAULT_TICKERS = [
    "AAPL",
    "MSFT",
    "GOOGL",
    "AMZN",
    "TSLA"
]

DEFAULT_START_DATE = "2020-01-01"

DEFAULT_END_DATE = datetime.now().strftime("%Y-%m-%d")

# ============================================================================
# FEATURE ENGINEERING
# ============================================================================

MA_WINDOWS = [7, 30, 90]

RSI_WINDOW = 14

VOLATILITY_WINDOW = 30

LOOKBACK_DAYS = 30

FORECAST_DAYS = 7

# ============================================================================
# GBT MODEL CONFIG
# ============================================================================

GBT_MAX_ITER = 100

GBT_MAX_DEPTH = 6

GBT_LEARNING_RATE = 0.1

GBT_SUBSAMPLING_RATE = 0.8

# ============================================================================
# SPARK CONFIG
# ============================================================================

SPARK_DRIVER_MEMORY = "4g"
SPARK_EXECUTOR_MEMORY = "4g"


# ============================================================================
# OLLAMA CONFIG
# ============================================================================

OLLAMA_HOST = "http://localhost:11434"
OLLAMA_MODEL = "llama3.2"


# ============================================================================
# MODEL PATHS
# ============================================================================

GBT_MODEL_PATH = os.path.join(
    MODEL_DIR,
    "spark_gbt_forecaster"
)

CLASSIFIER_MODEL_PATH = os.path.join(
    MODEL_DIR,
    "investment_classifier"
)


def validate_config():
    assert LOOKBACK_DAYS > 0
    assert FORECAST_DAYS > 0
    assert GBT_MAX_ITER > 0
    assert len(DEFAULT_TICKERS) > 0

    print("✅ Configuration validated")


if __name__ == "__main__":
    validate_config()