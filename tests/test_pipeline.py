"""Unit and integration test suite for the AI Stock Market Analyzer Platform."""

import sqlite3
import sys
from pathlib import Path

import joblib
import numpy as np
import pandas as pd

BASE_DIR = Path(__file__).resolve().parent.parent
if str(BASE_DIR) not in sys.path:
    sys.path.insert(0, str(BASE_DIR))

from chatbot.ai_prediction_chatbot import AIPredictionChatbot
from config.config import (
    CLASSIFIER_MODEL_PATH,
    DB_PATH,
    DEFAULT_TICKERS,
    FORECAST_DAYS,
    GBT_MODEL_PATH,
    PROCESSED_DATA_DIR,
    REQUIRED_STOCK_COLUMNS,
)
from data_collection.stock_downloader import StockDownloader
from ml_models.investment_classifier import FEATURE_COLUMNS, build_latest_features
from sql_interface.database_manager import DatabaseManager


def test_stock_downloader_validation():
    """Verify StockDownloader.validate_data catches invalid inputs and passes valid ones."""
    downloader = StockDownloader(tickers=["TEST"])
    assert downloader.validate_data({}) is False

    dates = pd.date_range("2023-01-01", periods=220, freq="B").strftime("%Y-%m-%d")
    rng = np.random.default_rng(42)
    closes = 100.0 + np.cumsum(rng.normal(0.0, 0.5, size=len(dates)))
    valid_df = pd.DataFrame(
        {
            "Ticker": "TEST",
            "Date": dates,
            "Open": closes * 0.99,
            "High": closes * 1.01,
            "Low": closes * 0.98,
            "Close": closes,
            "Volume": 1_000_000,
        }
    )
    assert downloader.validate_data({"TEST": valid_df}) is True

    bad_df = valid_df.copy()
    bad_df.loc[50, "Close"] = -10.0
    assert downloader.validate_data({"TEST": bad_df}) is False

    dup_df = pd.concat([valid_df, valid_df.iloc[[0]]], ignore_index=True)
    assert downloader.validate_data({"TEST": dup_df}) is False


def test_database_schema_and_contents():
    """Verify SQLite DB exists, passes schema validation, and has clean non-null stock rows."""
    assert Path(DB_PATH).exists(), f"Database missing at {DB_PATH}"

    with DatabaseManager(DB_PATH) as db:
        ok, msg = db.validate_schema()
        assert ok, msg

        df = pd.read_sql("SELECT * FROM stock_data", db.conn)
        assert len(df) > 0
        assert set(DEFAULT_TICKERS).issubset(set(df["ticker"].unique()))
        for col in REQUIRED_STOCK_COLUMNS:
            assert col in df.columns
            assert df[col].isnull().sum() == 0, f"Null values found in column {col}"


def test_parquet_and_columns():
    """Verify PySpark Parquet output exists with expected columns."""
    assert Path(PROCESSED_DATA_DIR).exists()
    df = pd.read_parquet(str(PROCESSED_DATA_DIR))
    required = ["Ticker", "Date", "Close", "RSI", "Volatility", "MA_7", "MA_30", "MA_90"]
    for col in required:
        assert col in df.columns
    assert len(df) > 0


def test_forecaster_artifacts_and_predictions():
    """Verify Spark GBT model directory, 7-day forecasts, backtests, and metrics exist."""
    assert Path(GBT_MODEL_PATH).exists()

    with sqlite3.connect(str(DB_PATH)) as conn:
        forecasts = pd.read_sql("SELECT * FROM price_forecasts", conn)
        backtest = pd.read_sql("SELECT * FROM forecast_backtest", conn)
        metrics = pd.read_sql(
            "SELECT * FROM model_metrics WHERE model_name='spark_gbt_forecaster'", conn
        )

    assert len(forecasts) == len(DEFAULT_TICKERS) * FORECAST_DAYS
    assert sorted(forecasts["day_ahead"].unique().tolist()) == list(range(1, FORECAST_DAYS + 1))
    assert (forecasts["predicted_close"] > 0).all()
    assert len(backtest) > 0
    assert {"R2", "RMSE", "MAE"}.issubset(set(metrics["metric_name"].tolist()))


def test_classifier_loading_and_inference():
    """Verify saved RandomForestClassifier loads cleanly and predicts valid categories."""
    assert Path(CLASSIFIER_MODEL_PATH).exists()
    model = joblib.load(str(CLASSIFIER_MODEL_PATH))
    assert model is not None

    with sqlite3.connect(str(DB_PATH)) as conn:
        stock_df = pd.read_sql("SELECT * FROM stock_data ORDER BY ticker, date", conn)
        metrics = pd.read_sql(
            "SELECT * FROM model_metrics WHERE model_name='investment_classifier'", conn
        )

    latest = build_latest_features(stock_df)
    assert len(latest) == len(DEFAULT_TICKERS)
    preds = model.predict(latest[FEATURE_COLUMNS])
    assert set(preds).issubset({"High", "Medium", "Low"})
    assert {"accuracy", "f1", "precision", "recall"}.issubset(set(metrics["metric_name"].tolist()))


def test_chatbot_queries():
    """Verify CLI chatbot handles price, recommend, help, and unknown queries."""
    bot = AIPredictionChatbot()
    try:
        price_out = bot.answer("price AAPL")
        assert "AAPL" in price_out and "Close:" in price_out

        rec_out = bot.answer("recommend")
        for ticker in DEFAULT_TICKERS:
            assert ticker in rec_out

        missing_out = bot.answer("price INVALIDTICKER")
        assert missing_out == "Ticker not found"
    finally:
        bot.close()


def test_streamlit_dashboard_startup():
    """Verify the Streamlit dashboard renders without exceptions or runtime errors."""
    from streamlit.testing.v1 import AppTest

    app_path = BASE_DIR / "dashboard" / "dashboard_app.py"
    at = AppTest.from_file(str(app_path), default_timeout=30)
    at.run()

    assert not at.exception, f"Dashboard raised exception: {at.exception}"
    assert not at.error, f"Dashboard rendered error: {at.error}"
    assert len(at.tabs) == 6
    assert len(at.dataframe) >= 1


def test_dashboard_graceful_missing_artifacts(tmp_path):
    """Verify dashboard validators handle missing DB, bad schema, and missing model gracefully."""
    from dashboard.dashboard_app import load_classifier, validate_database

    missing_db = tmp_path / "missing.db"
    ok, msg = validate_database(missing_db)
    assert ok is False and "not found" in msg.lower()

    empty_db = tmp_path / "empty.db"
    sqlite3.connect(str(empty_db)).close()
    ok, msg = validate_database(empty_db)
    assert ok is False and "stock_data" in msg

    model, err = load_classifier(str(tmp_path / "missing.pkl"), 0.0)
    assert model is None and err is not None
