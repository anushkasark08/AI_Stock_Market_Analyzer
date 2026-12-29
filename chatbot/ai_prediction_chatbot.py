"""Natural-language CLI chatbot for stock prices, charts, and ML recommendations."""

import re
import sqlite3
import sys
from pathlib import Path

import joblib
import matplotlib.pyplot as plt
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from config.config import CLASSIFIER_MODEL_PATH, DB_PATH
from ml_models.investment_classifier import FEATURE_COLUMNS, build_latest_features


class AIPredictionChatbot:
    """CLI chatbot backed by SQLite historical data and the trained classifier."""

    def __init__(self, db_path=None, model_path=None):
        self.db_path = Path(db_path) if db_path else Path(DB_PATH)
        self.model_path = Path(model_path) if model_path else Path(CLASSIFIER_MODEL_PATH)

        if not self.db_path.exists():
            raise FileNotFoundError(f"Database not found: {self.db_path}")
        if not self.model_path.exists():
            raise FileNotFoundError(f"Classifier model not found: {self.model_path}")

        self.conn = sqlite3.connect(str(self.db_path))
        self.classifier = joblib.load(str(self.model_path))

    def close(self):
        """Close the SQLite connection."""
        if self.conn is not None:
            self.conn.close()
            self.conn = None

    def get_stock_history(self, ticker):
        """Fetch historical stock records for a single ticker."""
        query = """
        SELECT *
        FROM stock_data
        WHERE ticker = ?
        ORDER BY date
        """
        return pd.read_sql(query, self.conn, params=[ticker])

    def plot_stock(self, ticker):
        """Plot historical closing prices for a ticker."""
        df = self.get_stock_history(ticker)
        if df.empty:
            return False

        plt.figure(figsize=(8, 4))
        plt.plot(df["date"], df["close"])
        plt.title(f"{ticker} Price")
        plt.xticks(rotation=45)
        plt.tight_layout()
        plt.show()
        return True

    def get_recommendations(self):
        """Run trained Random Forest classifier on latest indicators for all tickers."""
        query = """
        SELECT ticker, date, close, rsi, volatility, sharpe_ratio, ma_7, ma_30, ma_90
        FROM stock_data
        ORDER BY ticker, date
        """
        df = pd.read_sql(query, self.conn)
        latest = build_latest_features(df)
        if latest.empty:
            return pd.DataFrame(columns=["ticker", "prediction", "confidence"])

        X = latest[FEATURE_COLUMNS]
        preds = self.classifier.predict(X)
        probas = self.classifier.predict_proba(X)

        latest["prediction"] = preds
        latest["confidence"] = probas.max(axis=1)
        return latest[["ticker", "prediction", "confidence"]]

    @staticmethod
    def _extract_ticker(query, command_keyword):
        tokens = re.findall(r"[A-Za-z0-9.\-]+", query.upper())
        filtered = [t for t in tokens if t != command_keyword.upper()]
        return filtered[-1] if filtered else None

    def answer(self, query):
        """Respond to a user text query."""
        q = query.strip().lower()

        if "price" in q:
            ticker = self._extract_ticker(query, "price")
            if not ticker:
                return "Please specify a ticker, e.g. 'price AAPL'."
            df = self.get_stock_history(ticker)
            if df.empty:
                return "Ticker not found"
            latest = df.iloc[-1]
            return (
                f"{ticker}\n"
                f"Date: {latest['date']}\n"
                f"Close: ${latest['close']:.2f}\n"
                f"RSI: {latest['rsi']:.2f}\n"
                f"Volatility: {latest['volatility']:.2f}"
            )

        if "plot" in q:
            ticker = self._extract_ticker(query, "plot")
            if not ticker:
                return "Please specify a ticker, e.g. 'plot TSLA'."
            plotted = self.plot_stock(ticker)
            return "Chart shown" if plotted else "Ticker not found"

        if "recommend" in q or "investment" in q:
            rec = self.get_recommendations()
            if rec.empty:
                return "No recommendations available."
            return "\n".join(
                f"{row['ticker']}: {row['prediction']} ({row['confidence']:.1%})"
                for _, row in rec.iterrows()
            )

        if "help" in q:
            return (
                "Commands:\n"
                "  price <TICKER>   (e.g., price AAPL)\n"
                "  plot <TICKER>    (e.g., plot TSLA)\n"
                "  recommend        (show ML investment ratings)\n"
                "  exit"
            )

        return "Unknown query. Type 'help' for supported commands."


if __name__ == "__main__":
    bot = AIPredictionChatbot()
    print(bot.answer("help"))
    try:
        while True:
            user_input = input("\nAsk: ").strip()
            if user_input.lower() == "exit":
                break
            print(bot.answer(user_input))
    finally:
        bot.close()
