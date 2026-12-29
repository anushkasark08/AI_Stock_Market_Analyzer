"""Spark MLlib Gradient Boosted Trees for multi-horizon (7-day) stock price forecasting."""

import sys
from pathlib import Path

import pandas as pd
from pyspark.ml import Pipeline, PipelineModel
from pyspark.ml.evaluation import RegressionEvaluator
from pyspark.ml.feature import StringIndexer, VectorAssembler
from pyspark.ml.regression import GBTRegressor
from pyspark.sql import SparkSession
from pyspark.sql import functions as F
from pyspark.sql.window import Window

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from config.config import (
    FORECAST_DAYS,
    GBT_LEARNING_RATE,
    GBT_MAX_DEPTH,
    GBT_MAX_ITER,
    GBT_MODEL_PATH,
    GBT_SUBSAMPLING_RATE,
    LOOKBACK_DAYS,
    PROCESSED_DATA_DIR,
    SPARK_DRIVER_MEMORY,
    SPARK_SHUFFLE_PARTITIONS,
)
from sql_interface.database_manager import DatabaseManager


def create_spark_session(app_name="SparkGBTForecaster"):
    """Create or reuse a SparkSession configured for local MLlib training."""
    return (
        SparkSession.builder.appName(app_name)
        .config("spark.driver.memory", SPARK_DRIVER_MEMORY)
        .config("spark.sql.shuffle.partitions", SPARK_SHUFFLE_PARTITIONS)
        .config("spark.network.timeout", "600s")
        .config("spark.executor.heartbeatInterval", "60s")
        .getOrCreate()
    )


class SparkGBTForecaster:
    """Multi-horizon stock price forecaster using Spark MLlib GBTRegressor."""

    def __init__(self, spark=None, lookback_days=LOOKBACK_DAYS, forecast_days=FORECAST_DAYS):
        self.owns_spark = spark is None
        self.spark = spark
        self.lookback_days = lookback_days
        self.forecast_days = forecast_days
        self.pipeline_model = None
        self.feature_columns = []

    def _ensure_spark(self):
        if self.spark is None:
            self.spark = create_spark_session()
            self.owns_spark = True
        return self.spark

    def create_lagged_features(self, df, include_targets=True):
        """Build scale-invariant lagged features cleanly without Catalyst plan explosion."""
        print(f"Creating {self.lookback_days}-day relative lagged features...")
        self.feature_columns = []

        df = df.withColumn("Date", F.to_date("Date"))
        window = Window.partitionBy("Ticker").orderBy("Date")
        vol_window = Window.partitionBy("Ticker").orderBy("Date").rowsBetween(-29, 0)

        df = df.withColumn("_vol_ma_30", F.avg("Volume").over(vol_window))
        df = df.withColumn(
            "_vol_ma_30",
            F.when(F.col("_vol_ma_30") > 0, F.col("_vol_ma_30")).otherwise(1.0),
        )

        # Current-day normalized price & technical features in one projection
        base_exprs = [
            ((F.col("Open") / F.col("Close")) - 1.0).alias("open_close_ret"),
            ((F.col("High") / F.col("Close")) - 1.0).alias("high_close_ret"),
            ((F.col("Low") / F.col("Close")) - 1.0).alias("low_close_ret"),
            (F.col("Volume") / F.col("_vol_ma_30")).alias("vol_ratio_0"),
        ]
        self.feature_columns.extend(
            ["open_close_ret", "high_close_ret", "low_close_ret", "vol_ratio_0"]
        )

        for tech_col, feat_name, mode in [
            ("MA_7", "ma7_ratio", "ma"),
            ("MA_30", "ma30_ratio", "ma"),
            ("MA_90", "ma90_ratio", "ma"),
            ("Volatility", "volatility_pct", "vol"),
            ("RSI", "rsi_val", "raw"),
            ("Daily_Return", "daily_return_val", "raw"),
            ("Sharpe_Ratio", "sharpe_val", "raw"),
        ]:
            if tech_col in df.columns:
                if mode == "ma":
                    expr = ((F.col(tech_col) / F.col("Close")) - 1.0).alias(feat_name)
                elif mode == "vol":
                    expr = (F.col(tech_col) / F.col("Close")).alias(feat_name)
                else:
                    expr = F.col(tech_col).alias(feat_name)
                base_exprs.append(expr)
                self.feature_columns.append(feat_name)

        if include_targets:
            base_exprs.append(F.percent_rank().over(window).alias("_pct_rank"))

        df = df.select("*", *base_exprs)

        # Batched lag creation using single-level select() + localCheckpoint to keep Catalyst plan shallow
        batch_size = 10
        for start in range(1, self.lookback_days + 1, batch_size):
            end = min(start + batch_size, self.lookback_days + 1)
            print(f"  Feature batch lags {start}-{end - 1}", flush=True)
            batch_exprs = []

            for lag_days in range(start, end):
                lag_close = F.lag(F.col("Close"), lag_days).over(window)
                lag_open = F.lag(F.col("Open"), lag_days).over(window)
                lag_high = F.lag(F.col("High"), lag_days).over(window)
                lag_low = F.lag(F.col("Low"), lag_days).over(window)
                lag_vol = F.lag(F.col("Volume"), lag_days).over(window)

                c_name = f"Close_ret_lag_{lag_days}"
                o_name = f"Open_ret_lag_{lag_days}"
                h_name = f"High_ret_lag_{lag_days}"
                l_name = f"Low_ret_lag_{lag_days}"
                v_name = f"Volume_ratio_lag_{lag_days}"

                batch_exprs.extend(
                    [
                        ((F.col("Close") / lag_close) - 1.0).alias(c_name),
                        ((lag_open / F.col("Close")) - 1.0).alias(o_name),
                        ((lag_high / F.col("Close")) - 1.0).alias(h_name),
                        ((lag_low / F.col("Close")) - 1.0).alias(l_name),
                        (lag_vol / F.col("_vol_ma_30")).alias(v_name),
                    ]
                )
                self.feature_columns.extend([c_name, o_name, h_name, l_name, v_name])

            df = df.select("*", *batch_exprs).localCheckpoint(eager=True)

        df = df.drop("_vol_ma_30")

        if not include_targets:
            df = df.dropna(subset=self.feature_columns)
            return df

        # Compute horizons 1..forecast_days via single array explode (no 7x unionByName)
        horizon_structs = []
        for h in range(1, self.forecast_days + 1):
            t_close = F.lag(F.col("Close"), -h).over(window)
            t_date = F.lag(F.col("Date"), -h).over(window)
            horizon_structs.append(
                F.struct(
                    F.lit(float(h)).alias("horizon"),
                    t_close.alias("target_close"),
                    t_date.alias("target_date"),
                    ((t_close - F.col("Close")) / F.col("Close")).alias("label"),
                )
            )

        df = df.withColumn("_target_arr", F.array(*horizon_structs))
        df = df.withColumn("_targets", F.explode("_target_arr")).drop("_target_arr")
        df = df.select(
            "*",
            F.col("_targets.horizon").alias("horizon"),
            F.col("_targets.target_close").alias("target_close"),
            F.col("_targets.target_date").alias("target_date"),
            F.col("_targets.label").alias("label"),
        ).drop("_targets")

        self.feature_columns.append("horizon")
        df = df.dropna(subset=[*self.feature_columns, "label", "target_close", "target_date"])
        print(
            f"Created {len(self.feature_columns)} features across horizons 1-{self.forecast_days}",
            flush=True,
        )
        return df

    def _chronological_split(self, df):
        """Perform purged chronological train/val/test split per ticker to prevent leakage."""
        train_df = df.filter(F.col("_pct_rank") <= 0.78).drop("_pct_rank")
        val_df = df.filter((F.col("_pct_rank") > 0.80) & (F.col("_pct_rank") <= 0.89)).drop(
            "_pct_rank"
        )
        test_df = df.filter(F.col("_pct_rank") > 0.90).drop("_pct_rank")
        return train_df, val_df, test_df

    @staticmethod
    def _evaluate_predictions(pred_df):
        """Compute regression metrics in both reconstructed dollar price space and return space."""
        scored = pred_df.withColumn(
            "predicted_close", F.col("Close") * (1.0 + F.col("prediction"))
        )

        price_eval = RegressionEvaluator(
            labelCol="target_close", predictionCol="predicted_close"
        )
        rmse = price_eval.evaluate(scored, {price_eval.metricName: "rmse"})
        r2 = price_eval.evaluate(scored, {price_eval.metricName: "r2"})
        mae = price_eval.evaluate(scored, {price_eval.metricName: "mae"})

        ret_eval = RegressionEvaluator(labelCol="label", predictionCol="prediction")
        return_rmse = ret_eval.evaluate(scored, {ret_eval.metricName: "rmse"})

        agg = (
            scored.withColumn(
                "pct_error",
                F.abs(F.col("predicted_close") - F.col("target_close")) / F.col("target_close"),
            )
            .withColumn(
                "dir_match",
                F.when(
                    (F.col("prediction") >= 0) == (F.col("label") >= 0), 1.0
                ).otherwise(0.0),
            )
            .agg(
                F.avg("pct_error").alias("mape"),
                F.avg("dir_match").alias("dir_acc"),
            )
            .collect()[0]
        )

        return scored, {
            "RMSE": float(rmse),
            "R2": float(r2),
            "MAE": float(mae),
            "MeanPctError": float(agg["mape"] * 100.0),
            "DirectionalAccuracy": float(agg["dir_acc"] * 100.0),
            "ReturnRMSE": float(return_rmse),
        }

    def train(self, spark_df):
        """Train the Spark MLlib GBTRegressor pipeline with chronological validation."""
        self._ensure_spark()
        print("Training Spark MLlib GBTRegressor model...", flush=True)

        df = self.create_lagged_features(spark_df, include_targets=True)
        train_df, val_df, test_df = self._chronological_split(df)
        train_df = train_df.localCheckpoint(eager=True)
        val_df = val_df.localCheckpoint(eager=True)
        test_df = test_df.localCheckpoint(eager=True)

        train_rows = int(train_df.count())
        val_rows = int(val_df.count())
        test_rows = int(test_df.count())
        print(f"Split rows -> train: {train_rows}, val: {val_rows}, test: {test_rows}", flush=True)

        indexer = StringIndexer(
            inputCol="Ticker", outputCol="ticker_idx", handleInvalid="keep"
        )
        assembler_cols = [*self.feature_columns, "ticker_idx"]
        assembler = VectorAssembler(
            inputCols=assembler_cols, outputCol="features", handleInvalid="skip"
        )
        gbt = GBTRegressor(
            featuresCol="features",
            labelCol="label",
            maxIter=GBT_MAX_ITER,
            maxDepth=GBT_MAX_DEPTH,
            stepSize=GBT_LEARNING_RATE,
            subsamplingRate=GBT_SUBSAMPLING_RATE,
            seed=42,
        )

        pipeline = Pipeline(stages=[indexer, assembler, gbt])
        self.pipeline_model = pipeline.fit(train_df)

        _, val_metrics = self._evaluate_predictions(self.pipeline_model.transform(val_df))
        test_scored, test_metrics = self._evaluate_predictions(
            self.pipeline_model.transform(test_df)
        )

        test_metrics["Validation_RMSE"] = val_metrics["RMSE"]
        test_metrics["Validation_R2"] = val_metrics["R2"]
        test_metrics["train_rows"] = train_rows
        test_metrics["val_rows"] = val_rows
        test_metrics["test_rows"] = test_rows

        backtest_pdf = (
            test_scored.select(
                F.col("Ticker").alias("ticker"),
                F.col("Date").alias("date"),
                F.col("horizon").cast("int").alias("horizon"),
                F.col("target_date").alias("target_date"),
                F.col("target_close").alias("actual_close"),
                F.col("predicted_close").alias("predicted_close"),
                F.col("label").alias("actual_return"),
                F.col("prediction").alias("predicted_return"),
            )
            .withColumn("dataset_split", F.lit("test"))
            .toPandas()
        )

        print("Test Metrics:", test_metrics, flush=True)
        return test_metrics, backtest_pdf

    def predict_future(self, df, ticker, num_days=FORECAST_DAYS):
        """Generate multi-day business-day price forecast for a single ticker."""
        if self.pipeline_model is None:
            raise RuntimeError("Model is not trained or loaded.")

        ticker_df = df.filter(F.col("Ticker") == ticker).orderBy("Date")
        lagged = self.create_lagged_features(ticker_df, include_targets=False)

        latest = lagged.orderBy(F.col("Date").desc()).limit(1)
        latest_rows = latest.collect()
        if not latest_rows:
            raise ValueError(f"Insufficient history to forecast {ticker}")

        base_date = pd.to_datetime(latest_rows[0]["Date"])
        base_close = float(latest_rows[0]["Close"])

        inference_df = latest.withColumn(
            "horizon", F.explode(F.sequence(F.lit(1), F.lit(num_days)))
        ).withColumn("horizon", F.col("horizon").cast("double"))

        pred_rows = (
            self.pipeline_model.transform(inference_df)
            .select("horizon", "prediction")
            .orderBy("horizon")
            .collect()
        )

        future_dates = pd.bdate_range(
            start=base_date + pd.Timedelta(days=1), periods=num_days
        )

        records = []
        for idx, row in enumerate(pred_rows):
            day_ahead = int(row["horizon"])
            pred_return = float(row["prediction"])
            pred_close = base_close * (1.0 + pred_return)
            records.append(
                {
                    "ticker": ticker,
                    "forecast_date": future_dates[idx].strftime("%Y-%m-%d"),
                    "day_ahead": day_ahead,
                    "predicted_close": pred_close,
                    "predicted_return": pred_return,
                    "base_close": base_close,
                    "base_date": base_date.strftime("%Y-%m-%d"),
                    "model_name": "Spark MLlib GBTRegressor",
                }
            )

        return pd.DataFrame(records)

    def predict_all_tickers(self, df, tickers, num_days=FORECAST_DAYS):
        """Generate 7-day forecasts for all configured tickers."""
        frames = [self.predict_future(df, t, num_days=num_days) for t in tickers]
        return pd.concat(frames, ignore_index=True)

    def save_model(self, filepath=None):
        """Save trained Spark PipelineModel."""
        target = str(filepath or GBT_MODEL_PATH)
        self.pipeline_model.write().overwrite().save(target)
        print(f"Model saved: {target}")

    def load_model(self, filepath=None):
        """Load trained Spark PipelineModel."""
        self._ensure_spark()
        target = str(filepath or GBT_MODEL_PATH)
        self.pipeline_model = PipelineModel.load(target)
        print(f"Model loaded: {target}")


def run_gbt_training():
    """Train Spark GBTRegressor, save model, and persist forecasts, backtest, and metrics."""
    print("=" * 60)
    print("SPARK GBT FORECASTING PIPELINE")
    print("=" * 60)

    spark = create_spark_session("GBTForecasting")
    try:
        df = spark.read.parquet(str(PROCESSED_DATA_DIR))
        forecaster = SparkGBTForecaster(spark=spark)
        metrics, backtest_pdf = forecaster.train(df)
        forecaster.save_model(GBT_MODEL_PATH)

        tickers = [r["Ticker"] for r in df.select("Ticker").distinct().orderBy("Ticker").collect()]
        forecasts_pdf = forecaster.predict_all_tickers(df, tickers, num_days=FORECAST_DAYS)

        with DatabaseManager() as db:
            db.save_forecasts(forecasts_pdf)
            db.save_backtest(backtest_pdf)
            db.save_model_metrics(
                model_name="spark_gbt_forecaster",
                split="test",
                metrics_dict=metrics,
                details={
                    "lookback_days": LOOKBACK_DAYS,
                    "forecast_days": FORECAST_DAYS,
                    "feature_count": len(forecaster.feature_columns),
                    "split_strategy": "purged_chronological_per_ticker",
                },
            )

        print("\nSample 7-Day Forecasts:")
        print(forecasts_pdf[forecasts_pdf["day_ahead"].isin([1, 7])].to_string(index=False))
        return metrics, forecasts_pdf
    finally:
        spark.stop()


if __name__ == "__main__":
    run_gbt_training()
