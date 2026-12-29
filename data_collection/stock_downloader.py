"""Stock Data Downloader using Yahoo Finance API."""

import sys
from datetime import datetime
from pathlib import Path

import pandas as pd
import yfinance as yf

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from config.config import DEFAULT_START_DATE, DEFAULT_TICKERS, STOCK_DATA_DIR


class StockDownloader:
    """Downloads and validates historical OHLCV stock data from Yahoo Finance."""

    REQUIRED_COLUMNS = ["Ticker", "Date", "Open", "High", "Low", "Close", "Volume"]

    def __init__(self, tickers=None, start_date=None, end_date=None):
        self.tickers = tickers or DEFAULT_TICKERS
        self.start_date = start_date or DEFAULT_START_DATE
        self.end_date = end_date or datetime.now().strftime("%Y-%m-%d")
        Path(STOCK_DATA_DIR).mkdir(parents=True, exist_ok=True)

    def download_stock_data(self, ticker):
        """Download historical OHLCV data for a single ticker."""
        print(f"Downloading {ticker}...")
        try:
            df = yf.download(
                ticker,
                start=self.start_date,
                end=self.end_date,
                progress=False,
                threads=False,
                auto_adjust=False,
            )

            if df is None or df.empty:
                print(f"No data returned for {ticker}")
                return None

            if isinstance(df.columns, pd.MultiIndex):
                df.columns = df.columns.get_level_values(0)

            df = df.reset_index()
            df = df.rename(columns={"index": "Date", "Datetime": "Date"})
            df["Date"] = pd.to_datetime(df["Date"]).dt.strftime("%Y-%m-%d")
            df["Ticker"] = ticker

            for col_name in ["Open", "High", "Low", "Close", "Volume"]:
                df[col_name] = pd.to_numeric(df[col_name], errors="coerce")

            df = df[self.REQUIRED_COLUMNS].sort_values("Date").drop_duplicates(subset=["Date"])
            return df.reset_index(drop=True)
        except Exception as exc:
            print(f"Failed to download {ticker}: {exc}")
            return None

    def download_all(self):
        """Download historical data for all configured tickers."""
        stock_data = {}
        for ticker in self.tickers:
            df = self.download_stock_data(ticker)
            if df is not None and not df.empty:
                stock_data[ticker] = df
        return stock_data

    def save_to_csv(self, stock_data):
        """Persist downloaded DataFrames as per-ticker CSV files."""
        saved_paths = []
        for ticker, df in stock_data.items():
            filepath = Path(STOCK_DATA_DIR) / f"{ticker}_stock_data.csv"
            df.to_csv(filepath, index=False)
            saved_paths.append(filepath)
            print(f"Saved {filepath}")
        return saved_paths

    def validate_data(self, stock_data, min_rows=200):
        """Validate downloaded stock data quality across all tickers."""
        if not stock_data:
            print("Validation failed: no stock datasets to validate.")
            return False

        critical = ["Open", "High", "Low", "Close", "Volume"]

        for ticker, df in stock_data.items():
            if df is None or df.empty:
                print(f"{ticker}: empty DataFrame")
                return False

            missing_cols = [c for c in self.REQUIRED_COLUMNS if c not in df.columns]
            if missing_cols:
                print(f"{ticker}: missing columns {missing_cols}")
                return False

            if len(df) < min_rows:
                print(f"{ticker}: fewer than {min_rows} rows ({len(df)})")
                return False

            if df[critical].isnull().any().any():
                print(f"{ticker}: missing values in critical columns")
                return False

            if df["Date"].duplicated().any():
                print(f"{ticker}: duplicate dates detected")
                return False

            if (df[["Open", "High", "Low", "Close"]] <= 0).any().any():
                print(f"{ticker}: non-positive prices detected")
                return False

            if (df["Volume"] < 0).any():
                print(f"{ticker}: negative volume detected")
                return False

            returns = df["Close"].pct_change().abs().dropna()
            if (returns > 0.5).any():
                max_move = returns.max()
                print(f"{ticker}: extreme daily move detected ({max_move:.2%})")
                return False

        return True


def run_data_collection():
    """Orchestrate stock download, validation, and CSV export."""
    print("=" * 60)
    print("STOCK DATA COLLECTION")
    print("=" * 60)

    downloader = StockDownloader()
    stock_data = downloader.download_all()

    if not downloader.validate_data(stock_data):
        print("Data validation failed. Aborting CSV export.")
        return None

    downloader.save_to_csv(stock_data)
    print(f"Collection complete for {len(stock_data)} tickers.")
    return stock_data


if __name__ == "__main__":
    run_data_collection()
