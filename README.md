# AI Stock Market Analyzer Platform

> **An end-to-end data engineering and machine learning platform for historical stock analysis, 7-day price forecasting, and investment potential classification. Built with PySpark, Spark MLlib, scikit-learn, SQLite, and Streamlit.**

🚀 **Live Dashboard:** [Explore AI Stock Market Analyzer](https://aistockmarketanalyzer-smbzskubftxpsekhkbx4v.streamlit.app/)

---

## 1. Project Overview

This platform ingests historical OHLCV market data from Yahoo Finance, engineers technical indicators and lagged features using Apache Spark (PySpark), stores curated datasets, forecasts, and evaluation metrics in SQLite, trains both a Spark MLlib Gradient Boosted Trees (GBT) regressor and a scikit-learn Random Forest classifier on purged chronological splits, and serves insights through an interactive dark-themed Streamlit dashboard and a CLI chatbot.

- **Tracked Stocks:** `AAPL`, `MSFT`, `GOOGL`, `AMZN`, `TSLA`
- **Historical Span:** `2020-01-02` to `2026-06-01` (8,045 preprocessed rows in SQLite)
- **Forecast Horizon:** 7 trading days ahead (`Spark MLlib GBTRegressor`)
- **Investment Categories:** `High`, `Medium`, `Low` (`scikit-learn RandomForestClassifier`)

---

## 2. Architecture & Data Flow

```text
Yahoo Finance (yfinance)
        |
        v
data_collection/stock_downloader.py
 -> Validates OHLCV quality & exports per-ticker CSVs
        |
        v
preprocessing/spark_preprocessor.py
 -> PySpark Window ETL: MA(7, 30, 90), RSI(14), 30D Volatility, Daily Return, Sharpe Ratio
 -> Writes partitioned Parquet (data/processed_stocks.parquet)
        |
        +---------------------------------------------+
        |                                             |
        v                                             v
sql_interface/database_manager.py        ml_models/spark_gbt_forecaster.py
 -> Persists stock_data to SQLite         -> Trains GBTRegressor (162 scale-invariant features)
 -> Preserves PK & indexes                -> Saves 7-day forecasts, backtests & metrics to SQLite
                                                     |
                                                     v
                                        ml_models/investment_classifier.py
                                          -> Trains RandomForestClassifier on stationary features
                                          -> Saves investment_classifier.pkl & metrics to SQLite
        |
        +---------------------------------------------+
        |                                             |
        v                                             v
chatbot/ai_prediction_chatbot.py         dashboard/dashboard_app.py
 -> Natural-language CLI queries          -> Cached Streamlit + Plotly UI (no Spark on reruns)
```

---

## 3. Repository Structure

```text
AI_Stock_Market_Analyzer/
|-- .streamlit/
|   |-- config.toml                  # Dark financial UI theme & Streamlit server settings
|-- config/
|   |-- config.py                    # Pathlib paths, Spark/GBT hyperparameters, Windows env setup
|-- data_collection/
|   |-- stock_downloader.py          # Yahoo Finance extraction & strict data quality validation
|-- preprocessing/
|   |-- spark_preprocessor.py        # PySpark Window technical indicator engineering
|-- sql_interface/
|   |-- database_manager.py          # SQLite schema, indexing, Parquet loader, & metric storage
|-- ml_models/
|   |-- spark_gbt_forecaster.py      # Purged chronological Spark MLlib GBTRegressor forecaster
|   |-- investment_classifier.py     # Chronological scikit-learn RandomForestClassifier
|-- dashboard/
|   |-- dashboard_app.py             # 6-tab interactive Streamlit + Plotly analytics dashboard
|-- chatbot/
|   |-- ai_prediction_chatbot.py     # CLI chatbot for stock lookups and ML recommendations
|-- tests/
|   |-- test_pipeline.py             # Pytest suite covering data, SQLite, ML models, & Streamlit
|-- data/
|   |-- financial_data.db            # Tracked SQLite DB for reproducible cloud deployment
|   |-- models/
|       |-- investment_classifier.pkl  # Tracked Random Forest model for dashboard inference
|-- main.py                          # Interactive pipeline orchestrator CLI
|-- chatbot_demo.py                  # Non-interactive chatbot verification script
|-- requirements.txt                 # Production & test dependencies
|-- WINDOWS_SETUP_GUIDE.md           # Windows PySpark/Hadoop setup notes
```

---

## 4. Verified Model Performance (Unseen Chronological Test Sets)

Both models are evaluated strictly on out-of-sample chronological test splits per ticker (zero random-split leakage). Metrics are persisted in SQLite (`model_metrics`) and displayed live in the dashboard.

### Spark MLlib `GBTRegressor` (7-Day Multi-Horizon Forecaster)

- **Test R²:** `0.9701` (Validation R²: `0.9796`)
- **Test RMSE:** `$15.26`
- **Test MAE:** `$10.70`
- **Mean Percentage Error:** `3.14%`
- **Split Sizes:** `42,875` train / `5,075` validation / `5,495` test rows

### Scikit-learn `RandomForestClassifier` (Investment Potential)

- **Test Accuracy:** `92.21%`
- **Weighted F1 Score:** `0.9228`
- **Weighted Precision:** `0.9241`
- **Weighted Recall:** `0.9221`
- **Split Sizes:** `5,695` train / `1,900` test rows

---

## 5. Local Execution (Windows)

### Prerequisites

- Python `3.12+`
- Java JDK `11+` (required only for running the offline PySpark ETL and `GBTRegressor` training)
- Hadoop `winutils.exe` & `hadoop.dll` in `hadoop/bin/` (see [WINDOWS_SETUP_GUIDE.md](WINDOWS_SETUP_GUIDE.md))

### Setup & Run

```powershell
python -m venv venv
.\venv\Scripts\activate
pip install -r requirements.txt

# Run full offline ETL + training pipeline (optional if using prebuilt artifacts)
$env:PYTHONUTF8="1"
.\venv\Scripts\python.exe data_collection\stock_downloader.py
.\venv\Scripts\python.exe preprocessing\spark_preprocessor.py
.\venv\Scripts\python.exe sql_interface\database_manager.py
.\venv\Scripts\python.exe ml_models\spark_gbt_forecaster.py
.\venv\Scripts\python.exe ml_models\investment_classifier.py

# Run test suite
.\venv\Scripts\python.exe -m pytest tests\test_pipeline.py -v

# Launch dashboard
.\venv\Scripts\python.exe -m streamlit run dashboard\dashboard_app.py
```

---

## 6. Streamlit Community Cloud Deployment

**Live Application:** [Open AI Stock Market Analyzer](https://aistockmarketanalyzer-smbzskubftxpsekhkbx4v.streamlit.app/)

The deployed dashboard (`dashboard/dashboard_app.py`) reads exclusively from the tracked SQLite database (`data/financial_data.db`) and serialized classifier (`data/models/investment_classifier.pkl`) with `@st.cache_data` and `@st.cache_resource`, so PySpark never runs on Streamlit Cloud reruns.

- **Main file path:** `dashboard/dashboard_app.py`
- **Python version:** `3.12`
- **Theme & server config:** `.streamlit/config.toml`
- **Dependencies:** `requirements.txt`
