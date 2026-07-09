import sqlite3
import os
import sys
from pyspark.sql import SparkSession

sys.path.append(
    os.path.dirname(
        os.path.dirname(
            os.path.abspath(__file__)
        )
    )
)

from config.config import (
    DB_PATH,
    PROCESSED_DATA_DIR
)


class DatabaseManager:

    def __init__(self):

        self.conn = sqlite3.connect(
            DB_PATH
        )

        self.cursor = self.conn.cursor()


    def create_tables(self):

        self.cursor.execute("""
        CREATE TABLE IF NOT EXISTS stock_data (

            ticker TEXT NOT NULL,
            date DATETIME NOT NULL,

            open REAL,
            high REAL,
            low REAL,
            close REAL,

            volume INTEGER,

            ma_7 REAL,
            ma_30 REAL,
            ma_90 REAL,

            rsi REAL,
            volatility REAL,

            daily_return REAL,
            sharpe_ratio REAL,

            PRIMARY KEY (
                ticker,
                date
            )
        )
        """)
        # index on ticker
        self.cursor.execute("""
        CREATE INDEX IF NOT EXISTS
        idx_ticker
        ON stock_data(ticker)
        """)

        # index on date
        self.cursor.execute("""
        CREATE INDEX IF NOT EXISTS
        idx_date
        ON stock_data(date)
        """)

        self.conn.commit()

        print("Created table + indexes")


    def load_from_parquet(self):

        spark = (
            SparkSession.builder
            .appName("DBLoader")
            .getOrCreate()
        )

        df = spark.read.parquet(
            PROCESSED_DATA_DIR
        )

        pdf = df.toPandas()

        pdf.columns = [
            c.lower()
            for c in pdf.columns
        ]

        pdf.to_sql(
            "stock_data",
            self.conn,
            if_exists="replace",
            index=False
        )

        print(
            f"Loaded {len(pdf)} rows"
        )


    def get_stock_data(
        self,
        ticker
    ):

        query = """
        SELECT *
        FROM stock_data
        WHERE ticker=?
        ORDER BY date
        """

        return self.conn.execute(
            query,
            (ticker,)
        ).fetchall()


    def get_latest_prices(self):

        query = """
        SELECT
            s1.ticker,
            s1.date,
            s1.close

        FROM stock_data s1

        INNER JOIN (

            SELECT
                ticker,
                MAX(date) AS max_date

            FROM stock_data

            GROUP BY ticker

        ) s2

        ON s1.ticker = s2.ticker
        AND s1.date = s2.max_date
        """

        return self.conn.execute(
            query
        ).fetchall()


def run_database_setup():

    db = DatabaseManager()

    db.create_tables()

    db.load_from_parquet()

    print(
        db.get_latest_prices()
    )


if __name__ == "__main__":

    run_database_setup()