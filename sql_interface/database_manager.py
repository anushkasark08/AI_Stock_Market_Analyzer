"""SQLite database management for stock data, forecasts, backtests, and model metrics."""

import json
import sqlite3
import sys
from datetime import datetime, timezone
from pathlib import Path

import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from config.config import (
    DB_PATH,
    PROCESSED_DATA_DIR,
    REQUIRED_STOCK_COLUMNS,
    SPARK_DRIVER_MEMORY,
)


class DatabaseManager:
    """Manages SQLite persistence and queries for the analytics platform."""

    REQUIRED_TABLES = ["stock_data"]

    def __init__(self, db_path=None):
        self.db_path = Path(db_path) if db_path else Path(DB_PATH)
        self.db_path.parent.mkdir(parents=True, exist_ok=True)
        self.conn = sqlite3.connect(str(self.db_path))
        self.cursor = self.conn.cursor()

    def close(self):
        """Close the SQLite connection."""
        if self.conn is not None:
            self.conn.close()
            self.conn = None

    def __enter__(self):
        return self

    def __exit__(self, exc_type, exc_val, exc_tb):
        self.close()

    def create_tables(self):
        """Create normalized tables and indexes if they do not exist."""
        self.cursor.execute(
            """
            CREATE TABLE IF NOT EXISTS stock_data (
                ticker TEXT NOT NULL,
                date TEXT NOT NULL,
                open REAL,
                high REAL,
                low REAL,
                close REAL,
                volume REAL,
                ma_7 REAL,
                ma_30 REAL,
                ma_90 REAL,
                rsi REAL,
                volatility REAL,
                daily_return REAL,
                sharpe_ratio REAL,
                PRIMARY KEY (ticker, date)
            )
            """
        )
        self.cursor.execute(
            "CREATE INDEX IF NOT EXISTS idx_ticker ON stock_data(ticker)"
        )
        self.cursor.execute(
            "CREATE INDEX IF NOT EXISTS idx_date ON stock_data(date)"
        )

        self.cursor.execute(
            """
            CREATE TABLE IF NOT EXISTS price_forecasts (
                ticker TEXT NOT NULL,
                forecast_date TEXT NOT NULL,
                day_ahead INTEGER NOT NULL,
                predicted_close REAL NOT NULL,
                predicted_return REAL,
                base_close REAL NOT NULL,
                base_date TEXT NOT NULL,
                model_name TEXT NOT NULL,
                created_at TEXT NOT NULL,
                PRIMARY KEY (ticker, forecast_date)
            )
            """
        )

        self.cursor.execute(
            """
            CREATE TABLE IF NOT EXISTS forecast_backtest (
                ticker TEXT NOT NULL,
                date TEXT NOT NULL,
                horizon INTEGER NOT NULL,
                target_date TEXT NOT NULL,
                actual_close REAL NOT NULL,
                predicted_close REAL NOT NULL,
                actual_return REAL,
                predicted_return REAL,
                dataset_split TEXT NOT NULL,
                PRIMARY KEY (ticker, date, horizon)
            )
            """
        )

        self.cursor.execute(
            """
            CREATE TABLE IF NOT EXISTS model_metrics (
                model_name TEXT NOT NULL,
                split TEXT NOT NULL,
                metric_name TEXT NOT NULL,
                metric_value REAL,
                details_json TEXT,
                updated_at TEXT NOT NULL,
                PRIMARY KEY (model_name, split, metric_name)
            )
            """
        )

        self.conn.commit()
        print("Database tables and indexes verified.")

    def load_from_dataframe(self, pdf):
        """Load a pandas DataFrame into stock_data while preserving table schema and indexes."""
        self.create_tables()
        df = pdf.copy()
        df.columns = [c.lower() for c in df.columns]

        missing = [c for c in REQUIRED_STOCK_COLUMNS if c not in df.columns]
        if missing:
            raise ValueError(f"Missing required stock columns: {missing}")

        df = df[REQUIRED_STOCK_COLUMNS].copy()
        df["date"] = pd.to_datetime(df["date"]).dt.strftime("%Y-%m-%d")
        df = df.drop_duplicates(subset=["ticker", "date"]).sort_values(["ticker", "date"])

        self.cursor.execute("DELETE FROM stock_data")
        df.to_sql("stock_data", self.conn, if_exists="append", index=False)
        self.conn.commit()
        print(f"Loaded {len(df)} rows into stock_data")
        return len(df)

    def load_from_parquet(self, parquet_path=None):
        """Read Parquet output via PySpark (or pandas fallback) and persist into SQLite."""
        target_path = Path(parquet_path) if parquet_path else Path(PROCESSED_DATA_DIR)
        if not target_path.exists():
            raise FileNotFoundError(f"Processed Parquet path not found: {target_path}")

        from pyspark.sql import SparkSession

        spark = (
            SparkSession.builder.appName("DBLoader")
            .config("spark.driver.memory", SPARK_DRIVER_MEMORY)
            .getOrCreate()
        )
        try:
            df = spark.read.parquet(str(target_path))
            pdf = df.toPandas()
        finally:
            spark.stop()

        return self.load_from_dataframe(pdf)

    def save_forecasts(self, forecasts_df):
        """Store 7-day price forecasts in SQLite."""
        self.create_tables()
        df = forecasts_df.copy()
        df["forecast_date"] = pd.to_datetime(df["forecast_date"]).dt.strftime("%Y-%m-%d")
        df["base_date"] = pd.to_datetime(df["base_date"]).dt.strftime("%Y-%m-%d")
        if "created_at" not in df.columns:
            df["created_at"] = datetime.now(timezone.utc).strftime("%Y-%m-%d %H:%M:%S UTC")

        self.cursor.execute("DELETE FROM price_forecasts")
        df.to_sql("price_forecasts", self.conn, if_exists="append", index=False)
        self.conn.commit()
        print(f"Saved {len(df)} forecast rows into price_forecasts")

    def save_backtest(self, backtest_df):
        """Store out-of-sample forecast backtest predictions in SQLite."""
        self.create_tables()
        df = backtest_df.copy()
        df["date"] = pd.to_datetime(df["date"]).dt.strftime("%Y-%m-%d")
        df["target_date"] = pd.to_datetime(df["target_date"]).dt.strftime("%Y-%m-%d")

        self.cursor.execute("DELETE FROM forecast_backtest")
        df.to_sql("forecast_backtest", self.conn, if_exists="append", index=False)
        self.conn.commit()
        print(f"Saved {len(df)} backtest rows into forecast_backtest")

    def save_model_metrics(self, model_name, split, metrics_dict, details=None):
        """Upsert evaluation metrics for a model and dataset split."""
        self.create_tables()
        now_str = datetime.now(timezone.utc).strftime("%Y-%m-%d %H:%M:%S UTC")
        details_json = json.dumps(details) if details is not None else None

        self.cursor.execute(
            "DELETE FROM model_metrics WHERE model_name=? AND split=?",
            (model_name, split),
        )
        rows = [
            (
                model_name,
                split,
                str(metric_name),
                float(metric_value) if metric_value is not None else None,
                details_json if idx == 0 else None,
                now_str,
            )
            for idx, (metric_name, metric_value) in enumerate(metrics_dict.items())
        ]
        self.cursor.executemany(
            """
            INSERT INTO model_metrics
            (model_name, split, metric_name, metric_value, details_json, updated_at)
            VALUES (?, ?, ?, ?, ?, ?)
            """,
            rows,
        )
        self.conn.commit()
        print(f"Saved {len(rows)} metrics for {model_name} ({split})")

    def get_stock_data(self, ticker):
        """Return historical rows for a ticker sorted by date."""
        query = """
        SELECT *
        FROM stock_data
        WHERE ticker = ?
        ORDER BY date
        """
        return self.conn.execute(query, (ticker,)).fetchall()

    def get_latest_prices(self):
        """Return the latest available close price per ticker."""
        query = """
        SELECT s1.ticker, s1.date, s1.close
        FROM stock_data s1
        INNER JOIN (
            SELECT ticker, MAX(date) AS max_date
            FROM stock_data
            GROUP BY ticker
        ) s2
        ON s1.ticker = s2.ticker AND s1.date = s2.max_date
        ORDER BY s1.ticker
        """
        return self.conn.execute(query).fetchall()

    def validate_schema(self):
        """Verify required tables and columns exist."""
        tables = {
            row[0]
            for row in self.conn.execute(
                "SELECT name FROM sqlite_master WHERE type='table'"
            ).fetchall()
        }
        if "stock_data" not in tables:
            return False, "Missing table: stock_data"

        cols = {
            row[1]
            for row in self.conn.execute("PRAGMA table_info(stock_data)").fetchall()
        }
        missing_cols = [c for c in REQUIRED_STOCK_COLUMNS if c not in cols]
        if missing_cols:
            return False, f"Missing columns in stock_data: {missing_cols}"

        count = self.conn.execute("SELECT COUNT(*) FROM stock_data").fetchone()[0]
        if count == 0:
            return False, "Table stock_data is empty"

        return True, "OK"


def run_database_setup():
    """Initialize SQLite tables and load processed Parquet data."""
    with DatabaseManager() as db:
        db.create_tables()
        db.load_from_parquet()
        print("Latest prices:", db.get_latest_prices())


if __name__ == "__main__":
    run_database_setup()
