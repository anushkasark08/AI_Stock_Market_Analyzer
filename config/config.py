"""Configuration settings for the AI Stock Market Analyzer Platform."""

import os
import sys
from datetime import datetime
from pathlib import Path

BASE_DIR = Path(__file__).resolve().parent.parent

# Configure HADOOP_HOME and PySpark Python executable on Windows
if sys.platform == "win32":
    hadoop_dir = BASE_DIR / "hadoop"
    hadoop_bin = hadoop_dir / "bin"
    os.environ.setdefault("HADOOP_HOME", str(hadoop_dir))
    if str(hadoop_bin) not in os.environ.get("PATH", ""):
        os.environ["PATH"] = os.environ.get("PATH", "") + os.pathsep + str(hadoop_bin)

os.environ.setdefault("PYSPARK_PYTHON", sys.executable)
os.environ.setdefault("PYSPARK_DRIVER_PYTHON", sys.executable)

# ============================================================================
# BASE PATHS
# ============================================================================

DATA_DIR = BASE_DIR / "data"
STOCK_DATA_DIR = DATA_DIR / "stock_data"
PROCESSED_DATA_DIR = DATA_DIR / "processed_stocks.parquet"
MODEL_DIR = DATA_DIR / "models"
DB_PATH = DATA_DIR / "financial_data.db"

for directory in (DATA_DIR, STOCK_DATA_DIR, MODEL_DIR):
    directory.mkdir(parents=True, exist_ok=True)

# ============================================================================
# STOCK DATA CONFIG
# ============================================================================

DEFAULT_TICKERS = ["AAPL", "MSFT", "GOOGL", "AMZN", "TSLA"]

TICKER_NAMES = {
    "AAPL": "Apple Inc.",
    "MSFT": "Microsoft Corp.",
    "GOOGL": "Alphabet Inc.",
    "AMZN": "Amazon.com Inc.",
    "TSLA": "Tesla Inc.",
}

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

GBT_MAX_ITER = 50
GBT_MAX_DEPTH = 5
GBT_LEARNING_RATE = 0.08
GBT_SUBSAMPLING_RATE = 0.8

# ============================================================================
# SPARK CONFIG
# ============================================================================

SPARK_DRIVER_MEMORY = "4g"
SPARK_EXECUTOR_MEMORY = "4g"
SPARK_SHUFFLE_PARTITIONS = "8"

# ============================================================================
# MODEL PATHS
# ============================================================================

GBT_MODEL_PATH = MODEL_DIR / "spark_gbt_forecaster"
CLASSIFIER_MODEL_PATH = MODEL_DIR / "investment_classifier.pkl"

# ============================================================================
# DATABASE SCHEMA EXPECTATIONS
# ============================================================================

REQUIRED_STOCK_COLUMNS = [
    "ticker",
    "date",
    "open",
    "high",
    "low",
    "close",
    "volume",
    "ma_7",
    "ma_30",
    "ma_90",
    "rsi",
    "volatility",
    "daily_return",
    "sharpe_ratio",
]


def validate_config():
    """Validate critical configuration values."""
    assert LOOKBACK_DAYS > 0
    assert FORECAST_DAYS > 0
    assert GBT_MAX_ITER > 0
    assert len(DEFAULT_TICKERS) > 0
    return True


if __name__ == "__main__":
    validate_config()
    print("Configuration validated successfully.")
