import os
import sqlite3
import pandas as pd
import joblib


def test_database():

    assert os.path.exists(
        "data/financial_data.db"
    )

    conn = sqlite3.connect(
        "data/financial_data.db"
    )

    df = pd.read_sql(

        "SELECT * FROM stock_data",

        conn

    )

    conn.close()

    assert len(df) > 0


def test_forecaster():

    assert os.path.exists(
        "data/models/spark_gbt_forecaster"
    )


def test_classifier():

    path = (
        "data/models/"
        "investment_classifier.pkl"
    )

    assert os.path.exists(
        path
    )

    model = joblib.load(
        path
    )

    assert model is not None


def test_parquet():

    assert os.path.exists(
        "data/processed_stocks.parquet"
    )


def test_processed_columns():

    df = pd.read_parquet(
        "data/processed_stocks.parquet"
    )

    required = [

        "Ticker",

        "Date",

        "Close",

        "RSI",

        "Volatility",

        "MA_7",

        "MA_30",

        "MA_90"

    ]

    for col in required:

        assert (
            col in df.columns
        )