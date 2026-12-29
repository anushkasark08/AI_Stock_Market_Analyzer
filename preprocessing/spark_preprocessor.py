"""PySpark data preprocessing and technical indicator feature engineering."""

import sys
from pathlib import Path

from pyspark.sql import SparkSession
from pyspark.sql import functions as F
from pyspark.sql.types import DoubleType
from pyspark.sql.window import Window

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from config.config import (
    MA_WINDOWS,
    PROCESSED_DATA_DIR,
    RSI_WINDOW,
    SPARK_DRIVER_MEMORY,
    SPARK_SHUFFLE_PARTITIONS,
    STOCK_DATA_DIR,
    VOLATILITY_WINDOW,
)


def create_spark_session(app_name="StockPreprocessing"):
    """Create or reuse a configured SparkSession."""
    return (
        SparkSession.builder.appName(app_name)
        .config("spark.driver.memory", SPARK_DRIVER_MEMORY)
        .config("spark.sql.shuffle.partitions", SPARK_SHUFFLE_PARTITIONS)
        .getOrCreate()
    )


class SparkPreprocessor:
    """PySpark-based data preprocessing and feature engineering."""

    def __init__(self, spark=None):
        self.owns_spark = spark is None
        self.spark = spark if spark is not None else create_spark_session()

    def load_csv_files(self):
        """Load raw stock CSV files into a typed, deduplicated Spark DataFrame."""
        csv_files = list(Path(STOCK_DATA_DIR).glob("*.csv"))
        if not csv_files:
            raise FileNotFoundError(f"No CSV files found in {STOCK_DATA_DIR}")

        path_glob = str(Path(STOCK_DATA_DIR) / "*.csv")
        df = (
            self.spark.read.option("header", True)
            .option("inferSchema", True)
            .csv(path_glob)
        )

        df = df.withColumn("Date", F.to_date("Date"))
        for col_name in ["Open", "High", "Low", "Close", "Volume"]:
            df = df.withColumn(col_name, F.col(col_name).cast(DoubleType()))

        df = df.dropDuplicates(["Ticker", "Date"])
        print(f"Loaded {df.count()} rows from {len(csv_files)} CSV files")
        return df

    def calculate_moving_averages(self, df, windows=None):
        """Calculate rolling simple moving averages per ticker."""
        windows = windows or MA_WINDOWS
        print(f"Calculating moving averages: {windows}")

        for w in windows:
            window = (
                Window.partitionBy("Ticker")
                .orderBy("Date")
                .rowsBetween(-(w - 1), 0)
            )
            df = df.withColumn(f"MA_{w}", F.avg("Close").over(window))

        return df

    def calculate_rsi(self, df, window=RSI_WINDOW):
        """Calculate Relative Strength Index (RSI) over the given window."""
        print(f"Calculating RSI (window={window})...")

        base = Window.partitionBy("Ticker").orderBy("Date")
        rolling = (
            Window.partitionBy("Ticker")
            .orderBy("Date")
            .rowsBetween(-(window - 1), 0)
        )

        df = df.withColumn("Change", F.col("Close") - F.lag("Close", 1).over(base))
        df = df.withColumn("Gain", F.when(F.col("Change") > 0, F.col("Change")).otherwise(0.0))
        df = df.withColumn("Loss", F.when(F.col("Change") < 0, -F.col("Change")).otherwise(0.0))

        df = df.withColumn("Avg_Gain", F.avg("Gain").over(rolling))
        df = df.withColumn("Avg_Loss", F.avg("Loss").over(rolling))

        df = df.withColumn(
            "RS",
            F.when(F.col("Avg_Loss") == 0, None).otherwise(
                F.col("Avg_Gain") / F.col("Avg_Loss")
            ),
        )

        df = df.withColumn(
            "RSI",
            F.when((F.col("Avg_Loss") == 0) & (F.col("Avg_Gain") == 0), 50.0)
            .when(F.col("Avg_Loss") == 0, 100.0)
            .otherwise(100.0 - (100.0 / (1.0 + F.col("RS")))),
        )

        return df.drop("Change", "Gain", "Loss", "Avg_Gain", "Avg_Loss", "RS")

    def calculate_volatility(self, df, window=VOLATILITY_WINDOW):
        """Calculate rolling standard deviation of closing prices."""
        print(f"Calculating volatility (window={window})...")
        w = (
            Window.partitionBy("Ticker")
            .orderBy("Date")
            .rowsBetween(-(window - 1), 0)
        )
        return df.withColumn("Volatility", F.stddev("Close").over(w))

    def calculate_returns(self, df):
        """Calculate daily percentage returns and rolling Sharpe ratio."""
        print("Calculating daily returns and rolling Sharpe ratio...")
        w = Window.partitionBy("Ticker").orderBy("Date")
        prev_close = F.lag("Close", 1).over(w)

        df = df.withColumn(
            "Daily_Return",
            F.when(prev_close > 0, (F.col("Close") - prev_close) / prev_close).otherwise(None),
        )

        rolling = (
            Window.partitionBy("Ticker")
            .orderBy("Date")
            .rowsBetween(-29, 0)
        )
        ret_avg = F.avg("Daily_Return").over(rolling)
        ret_std = F.stddev("Daily_Return").over(rolling)

        df = df.withColumn(
            "Sharpe_Ratio",
            F.when((ret_std.isNotNull()) & (ret_std > 0), ret_avg / ret_std).otherwise(None),
        )
        return df

    def handle_missing_values(self, df):
        """Drop rows with missing OHLCV or engineered indicator values."""
        print("Handling missing values...")
        required = [
            "Ticker",
            "Date",
            "Open",
            "High",
            "Low",
            "Close",
            "Volume",
            "MA_7",
            "MA_30",
            "MA_90",
            "RSI",
            "Volatility",
            "Daily_Return",
            "Sharpe_Ratio",
        ]
        existing = [c for c in required if c in df.columns]
        return df.dropna(subset=existing)

    def save_to_parquet(self, df, output_path):
        """Save processed Spark DataFrame as Parquet."""
        output_str = str(output_path)
        print(f"Saving to Parquet: {output_str}")
        df.orderBy("Ticker", "Date").write.mode("overwrite").parquet(output_str)
        print(f"Saved processed data to {output_str}")


def run_preprocessing(spark=None):
    """Run the full PySpark preprocessing and feature engineering pipeline."""
    print("=" * 60)
    print("PYSPARK DATA PREPROCESSING")
    print("=" * 60)

    preprocessor = SparkPreprocessor(spark)
    try:
        df = preprocessor.load_csv_files()
        df = preprocessor.calculate_moving_averages(df, windows=MA_WINDOWS)
        df = preprocessor.calculate_rsi(df, window=RSI_WINDOW)
        df = preprocessor.calculate_volatility(df, window=VOLATILITY_WINDOW)
        df = preprocessor.calculate_returns(df)
        df = preprocessor.handle_missing_values(df)

        row_count = df.count()
        print(f"Rows after preprocessing: {row_count}")

        preprocessor.save_to_parquet(df, PROCESSED_DATA_DIR)
        print("Preprocessing complete.")
        return df
    finally:
        if preprocessor.owns_spark and spark is None:
            preprocessor.spark.stop()


if __name__ == "__main__":
    session = create_spark_session("StockPreprocessing")
    try:
        run_preprocessing(session)
    finally:
        session.stop()
