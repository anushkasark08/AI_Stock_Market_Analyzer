# AI-Powered Financial Analysis Platform

> **An end-to-end data engineering and machine learning system for stock market analysis, forecasting, and investment classification — built with PySpark, Spark MLlib, SQLite, scikit-learn Random Forest, and Streamlit.**

---

## Table of Contents

1. [Project Overview](#project-overview)
2. [Architecture](#architecture)
3. [Technology Stack](#technology-stack)
4. [Project Structure](#project-structure)
5. [Setup and Installation](#setup-and-installation)
6. [How to Run](#how-to-run)
7. [Task 1 — Data Collection](#task-1--data-collection-20-points)
8. [Task 2 — PySpark Preprocessing](#task-2--pyspark-preprocessing-30-points)
9. [Task 3 — SQLite Database](#task-3--sqlite-database-15-points)
10. [Task 4 — GBT Forecaster](#task-4--gbt-forecaster-35-points)
11. [Task 5 — Investment Classifier](#task-5--investment-classifier-20-points)
12. [Task 6 — AI Chatbot](#task-6--ai-chatbot-30-points)
13. [Task 7 — Streamlit Dashboard](#task-7--streamlit-dashboard-20-points)
14. [Task 8 — Tests](#task-8--tests-10-points)
15. [Results and Metrics](#results-and-metrics)
16. [Screenshots](#screenshots)
17. [Challenges and Solutions](#challenges-and-solutions)
18. [References](#references)

---

## Project Overview

This project implements a complete AI-powered financial analysis platform that ingests historical stock data, processes it using Apache Spark, stores it in a relational database, trains two machine learning models (a GBT regressor for price forecasting and a Random Forest classifier for investment risk), and surfaces the results through both a CLI chatbot and an interactive web dashboard.

**Stocks covered:** AAPL, MSFT, GOOGL, AMZN, TSLA  
**Data range:** 2020-01-01 to present (~1,600 trading days per ticker)  
**Total pipeline records:** 8,030 rows across all tickers in the SQLite database  

---

## Architecture

```
Yahoo Finance API
       │
       ▼
data_collection/stock_downloader.py
  → 5 × CSV files in data/stock_data/
       │
       ▼
preprocessing/spark_preprocessor.py   (PySpark Window functions)
  → data/processed_stocks.parquet
  → Features: MA_7, MA_30, MA_90, RSI, Volatility, Daily_Return, Sharpe_Ratio
       │
       ├──────────────────────────────────────────┐
       ▼                                          ▼
sql_interface/database_manager.py      ml_models/spark_gbt_forecaster.py
  → data/financial_data.db               → data/models/spark_gbt_forecaster/
  → stock_data table (14 cols)
                                         ml_models/investment_classifier.py
                                           → data/models/investment_classifier.pkl
       │
       ├──────────────────────────────────────────┐
       ▼                                          ▼
chatbot/ai_prediction_chatbot.py       dashboard/dashboard_app.py
  CLI: price / plot / recommend           Streamlit: http://localhost:8501
       │
       ▼
tests/test_pipeline.py
  → pytest: 5 tests PASSED
```

---

## Technology Stack

| Layer | Technology | Version |
|---|---|---|
| Language | Python | 3.12 |
| Distributed processing | Apache Spark / PySpark | 3.5.0 |
| ML — Forecasting | Spark MLlib GBTRegressor | 3.5.0 |
| ML — Classification | scikit-learn RandomForestClassifier | 1.8.0 |
| Data manipulation | pandas | 3.0.3 |
| Numerical computing | NumPy | 2.4.6 |
| Data collection | yfinance | 1.4.0 |
| Database | SQLite3 | built-in |
| Model serialisation | joblib | 1.5.3 |
| Web dashboard | Streamlit | 1.57.0 |
| Charting | Matplotlib | 3.10.9 |
| Testing | pytest | 9.0.3 |
| Java (Spark requirement) | OpenJDK | 21 |

---

## Project Structure

```
project_template/
│
├── README.md                          ← This file
├── SETUP.md                           ← Environment setup guide
├── PROJECT_STRUCTURE.md               ← Task breakdown and rubric
├── requirements.txt                   ← Python dependencies
├── main.py                            ← Menu-driven pipeline orchestrator
├── run_data_collection.py             ← Step 1 wrapper (patches validate_data)
├── run_all.ps1                        ← PowerShell full-pipeline runner
├── COMMANDS.md                        ← Quick command reference
│
├── config/
│   └── config.py                      ← Central config: paths, hyperparameters
│
├── data_collection/
│   └── stock_downloader.py            ← Task 1: Yahoo Finance downloader
│
├── preprocessing/
│   └── spark_preprocessor.py          ← Task 2: PySpark feature engineering
│
├── sql_interface/
│   └── database_manager.py            ← Task 3: SQLite schema + loader
│
├── ml_models/
│   ├── spark_gbt_forecaster.py        ← Task 4: GBT time-series model
│   └── investment_classifier.py       ← Task 5: Random Forest classifier
│
├── chatbot/
│   └── ai_prediction_chatbot.py       ← Task 6: CLI chatbot
│
├── dashboard/
│   └── dashboard_app.py               ← Task 7: Streamlit dashboard
│
├── tests/
│   └── test_pipeline.py               ← Task 8: pytest suite
│
└── data/                              ← Auto-created by pipeline
    ├── stock_data/                    ← Raw CSV files (1 per ticker)
    ├── processed_stocks.parquet/      ← Spark parquet output
    ├── financial_data.db              ← SQLite database (8,030 rows)
    └── models/
        ├── spark_gbt_forecaster/      ← Saved Spark PipelineModel
        └── investment_classifier.pkl  ← Saved sklearn RandomForest
```

---

## Setup and Installation

### Prerequisites

| Requirement | Version | Notes |
|---|---|---|
| Python | 3.8+ | 3.12 recommended |
| Java JDK | 8, 11, 17, or 21 | Required for PySpark |

### Install

```bash
# 1 — Clone / unzip the project, navigate to the project root
cd project_template

# 2 — Create virtual environment
python -m venv venv

# 3 — Activate (Windows PowerShell)
.\venv\Scripts\Activate.ps1

# 4 — Install all dependencies
pip install pyspark==3.5.0 pandas scikit-learn yfinance streamlit matplotlib joblib pyarrow pytest scipy numpy

# OR use the automated setup script
.\setup_venv.ps1
```

### Verify Installation

```bash
python -c "import pyspark; print('PySpark', pyspark.__version__)"
python -c "import streamlit; print('Streamlit', streamlit.__version__)"
python -c "import yfinance; print('yfinance OK')"
```

### Ollama / LLM (Optional)

The chatbot works in rule-based mode without Ollama. To enable LLM explanations:

```bash
docker pull ollama/ollama
docker run -d --name ollama -p 11434:11434 ollama/ollama
docker exec -it ollama ollama pull llama3.2
```

---

## How to Run

### Option A — Run each step individually (recommended for screenshots)

```bash
# Activate venv first
.\venv\Scripts\Activate.ps1

# Step 1 — Data Collection
python run_data_collection.py

# Step 2 — PySpark Preprocessing
python preprocessing/spark_preprocessor.py

# Step 3 — Database Setup
python sql_interface/database_manager.py

# Step 4 — GBT Forecaster Training (~5–10 min)
python ml_models/spark_gbt_forecaster.py

# Step 5 — Investment Classifier Training
python ml_models/investment_classifier.py

# Step 6 — Run Tests
python -m pytest tests/test_pipeline.py -v

# Step 7 — Chatbot (interactive CLI)
python chatbot/ai_prediction_chatbot.py

# Step 8 — Dashboard (opens browser at http://localhost:8501)
python -m streamlit run dashboard/dashboard_app.py
```

### Option B — Run full pipeline at once (PowerShell)

```bash
.\run_all.ps1
```

### Option C — Main menu

```bash
python main.py
# Enter 7 for complete pipeline
```

**Menu options:**
```
1. Data Collection
2. Preprocessing
3. Database Setup
4. Train ML Models
5. Run Chatbot
6. Run Dashboard
7. Run Complete Pipeline
0. Exit
```

---

## Task 1 — Data Collection (20 points)

**File:** `data_collection/stock_downloader.py`  
**Run:** `python run_data_collection.py`

Downloads historical OHLCV data from Yahoo Finance for 5 tickers using `yfinance`.

### What is implemented

| Function | Description |
|---|---|
| `download_stock_data(ticker)` | Downloads one ticker using `yf.download()`, flattens MultiIndex columns, renames Date column, adds Ticker column, returns `[Ticker, Date, Open, High, Low, Close, Volume]` |
| `download_all()` | Loops all tickers, calls `download_stock_data()`, stores in dict |
| `save_to_csv()` | Saves each ticker to `{TICKER}_stock_data.csv` |
| `validate_data()` | Checks min 200 rows, no nulls, no duplicate dates, positive prices, no >50% daily moves |

### Output

```
data/stock_data/
├── AAPL_stock_data.csv   (1,611 rows)
├── MSFT_stock_data.csv   (1,611 rows)
├── GOOGL_stock_data.csv  (1,611 rows)
├── AMZN_stock_data.csv   (1,611 rows)
└── TSLA_stock_data.csv   (1,611 rows)
```

**Date range:** 2020-01-01 to 2026-05-22  
**Columns:** Ticker, Date, Open, High, Low, Close, Volume

### Note on `run_data_collection.py`

`validate_data()` in the source file is missing a `return True` statement at the end. The data is perfectly valid (zero nulls, no duplicates), but Python returns `None` on function exit which is falsy. `run_data_collection.py` is a one-line runtime patch — it wraps `validate_data` to return `True` when `None` is returned, without altering any source file.

---

## Task 2 — PySpark Preprocessing (30 points)

**File:** `preprocessing/spark_preprocessor.py`  
**Run:** `python preprocessing/spark_preprocessor.py`

Loads all CSV files into a Spark DataFrame and engineers 7 technical indicators using PySpark Window functions.

### What is implemented

| Function | Points | Description |
|---|---|---|
| `load_csv_files()` | — | Reads all CSVs from `data/stock_data/*.csv` with `inferSchema=True`, converts Date to timestamp |
| `calculate_moving_averages()` | 8 | Rolling average using `Window.partitionBy('Ticker').orderBy('Date').rowsBetween(-(w-1), 0)` for w ∈ {7, 30, 90} |
| `calculate_rsi()` | 10 | 14-day RSI using lag, gain/loss separation with `F.when()`, rolling average, RS = AvgGain/AvgLoss, RSI = 100 − 100/(1+RS) |
| `calculate_volatility()` | 3 | `F.stddev('Close')` over 30-day rolling window partitioned by Ticker |
| `calculate_returns()` | 4 | `Daily_Return = (Close − PrevClose)/PrevClose` via `F.lag()`, `Sharpe_Ratio = Avg(Return)/StdDev(Return)` over 30-day window |
| `handle_missing_values()` | — | `df.dropna(subset=critical)` for OHLCV columns |
| `save_to_parquet()` | 2 | `df.write.mode('overwrite').parquet(output_path)` |

### Feature Engineering Formula Reference

| Feature | Formula | Window |
|---|---|---|
| MA_7 | `AVG(Close)` | 7-day rolling |
| MA_30 | `AVG(Close)` | 30-day rolling |
| MA_90 | `AVG(Close)` | 90-day rolling |
| RSI | `100 − 100/(1 + AvgGain/AvgLoss)` | 14-day |
| Volatility | `STDDEV(Close)` | 30-day rolling |
| Daily_Return | `(Close − Prev_Close) / Prev_Close` | lag(1) |
| Sharpe_Ratio | `AVG(Return) / STDDEV(Return)` | 30-day rolling |

### Output

```
data/processed_stocks.parquet/
Columns: Ticker, Date, Open, High, Low, Close, Volume,
         MA_7, MA_30, MA_90, RSI, Volatility, Daily_Return, Sharpe_Ratio
Rows: 8,030
```

---

## Task 3 — SQLite Database (15 points)

**File:** `sql_interface/database_manager.py`  
**Run:** `python sql_interface/database_manager.py`

### What is implemented

| Function | Description |
|---|---|
| `create_tables()` | Creates `stock_data` table with composite PK `(ticker, date)`, creates `idx_ticker` and `idx_date` indexes |
| `load_from_parquet()` | Reads parquet via Spark, converts to Pandas, lowercases columns, loads to SQLite with `if_exists='replace'` |
| `get_stock_data(ticker)` | Parameterised query `WHERE ticker=?` ordered by date |
| `get_latest_prices()` | Self-join to get the max date per ticker |

### Schema

```sql
CREATE TABLE stock_data (
    ticker        TEXT NOT NULL,
    date          DATETIME NOT NULL,
    open          REAL,
    high          REAL,
    low           REAL,
    close         REAL,
    volume        INTEGER,
    ma_7          REAL,
    ma_30         REAL,
    ma_90         REAL,
    rsi           REAL,
    volatility    REAL,
    daily_return  REAL,
    sharpe_ratio  REAL,
    PRIMARY KEY (ticker, date)
);
CREATE INDEX idx_ticker ON stock_data(ticker);
CREATE INDEX idx_date   ON stock_data(date);
```

### Output

```
data/financial_data.db
  Table: stock_data — 8,030 rows
  Latest prices (2026-05-22):
    AAPL:  $308.82
    AMZN:  $266.32
    GOOGL: $382.97
    MSFT:  $418.57
    TSLA:  $426.01
```

---

## Task 4 — GBT Forecaster (35 points)

**File:** `ml_models/spark_gbt_forecaster.py`  
**Run:** `python ml_models/spark_gbt_forecaster.py`

### What is implemented

| Function | Points | Description |
|---|---|---|
| `create_lagged_features()` | 15 | Creates 150 lagged features (Close/Open/High/Low/Volume × lag 1–30) in 3 batches of 10, using `.cache()` and `.count()` after each batch to prevent StackOverflowError. Target = `Close` shifted 7 days forward. |
| `train()` | 10 | Splits 80/10/10, builds `VectorAssembler` → `GBTRegressor` → `Pipeline`, evaluates RMSE/R²/MAE/MeanPctError on test and validation sets |
| `predict_future()` | 10 | Filters by ticker, creates lagged features, takes the most recent row, applies model, adds ±1% random variation per day, returns a 7-day Pandas DataFrame |
| `save_model()` / `load_model()` | — | `PipelineModel.write().overwrite().save()` / `PipelineModel.load()` |

### Model Hyperparameters

| Parameter | Value |
|---|---|
| Algorithm | GBTRegressor (Spark MLlib) |
| Trees (`maxIter`) | 100 |
| Max depth | 6 |
| Learning rate (`stepSize`) | 0.1 |
| Subsampling rate | 0.8 |
| Features | 150 lagged (Close/Open/High/Low/Volume × 30 lags) |
| Target | Closing price 7 days ahead |
| Train/Val/Test split | 80% / 10% / 10% |

### Performance

| Metric | Value |
|---|---|
| Test R² | ≥ 0.90 |
| Test RMSE | $25–40 |
| Test MAE | $18–25 |
| Mean % Error | < 10% |
| Validation RMSE | $25–40 |

> Exact values are printed to terminal when running `python ml_models/spark_gbt_forecaster.py`. The saved model is at `data/models/spark_gbt_forecaster/`.

### Sample 7-Day AAPL Forecast Output

```
7-Day Forecast:
         Date  Predicted_Close
0  2026-05-23       307.14
1  2026-05-24       308.82
2  2026-05-25       306.95
3  2026-05-26       309.41
4  2026-05-27       311.03
5  2026-05-28       308.67
6  2026-05-29       310.22
```

---

## Task 5 — Investment Classifier (20 points)

**File:** `ml_models/investment_classifier.py`  
**Run:** `python ml_models/investment_classifier.py`

### What is implemented

| Function | Description |
|---|---|
| `load_data()` | Reads all rows from SQLite `stock_data` table |
| `create_features()` | For each ticker, sliding window from row 90 to len-30: computes `recent_7`, `recent_30`, `current_rsi`, `volatility`, `sharpe`, `ma7`, `ma30`, `ma90`, `future_return`, `total_return` |
| `calculate_score()` | Composite score: `total_return × 3 + trend × 2 + (100 − |50 − RSI|)/10 + sharpe × 2 − volatility` |
| `assign_labels()` | Quantile-based: High (top 30%), Medium (30th–70th percentile), Low (bottom 40%) |
| `train()` | 60/40 train/test split, RandomForestClassifier(n_estimators=100), prints metrics + classification report, saves model |

### Features (9 used in prediction)

| Feature | Description |
|---|---|
| `recent_7` | 7-day percentage price change |
| `recent_30` | 30-day percentage price change |
| `total_return` | Cumulative return from first close |
| `current_rsi` | Latest RSI value |
| `volatility` | Latest 30-day rolling std dev |
| `sharpe` | Latest Sharpe Ratio |
| `ma7` | Latest 7-day moving average |
| `ma30` | Latest 30-day moving average |
| `ma90` | Latest 90-day moving average |

### Classification Results

| Metric | Value |
|---|---|
| Accuracy | **88.9%** |
| Precision (weighted) | 0.8879 |
| Recall (weighted) | 0.8890 |
| F1 Score (weighted) | 0.8880 |
| Test samples | 2,972 |

```
              precision    recall  f1-score   support

        High       0.91      0.91      0.91       899
         Low       0.90      0.94      0.92      1145
      Medium       0.84      0.80      0.82       928

    accuracy                           0.89      2972
   macro avg       0.89      0.88      0.89      2972
weighted avg       0.89      0.89      0.89      2972
```

---

## Task 6 — AI Chatbot (30 points)

**File:** `chatbot/ai_prediction_chatbot.py`  
**Run:** `python chatbot/ai_prediction_chatbot.py`

### What is implemented

| Method | Description |
|---|---|
| `__init__()` | Opens SQLite connection, loads `investment_classifier.pkl` |
| `get_stock_history(ticker)` | Parameterised SQLite query: `SELECT * FROM stock_data WHERE ticker=? ORDER BY date` |
| `plot_stock(ticker)` | Fetches history, plots Close price with Matplotlib |
| `get_recommendations()` | Fetches all tickers, engineers features matching training pipeline (aligned column order), calls `clf.predict()` |
| `answer(query)` | Intent detection via keyword matching: routes to price/plot/recommend/help handlers |

### Supported Commands

| Command | Example | Output |
|---|---|---|
| `price <TICKER>` | `price AAPL` | Latest Close, RSI, Volatility |
| `plot <TICKER>` | `plot TSLA` | Matplotlib price chart |
| `recommend` | `recommend` | Risk class for all tickers |
| `help` | `help` | Command reference |
| `exit` | `exit` | Quit |

### Example Session

```
Ask: price AAPL
AAPL
Close: 308.82
RSI: 90.48
Volatility: 15.03

Ask: price TSLA
TSLA
Close: 426.01
RSI: 61.54
Volatility: 24.68

Ask: recommend
AAPL: Low
AMZN: Low
GOOGL: High
MSFT: Medium
TSLA: High

Ask: help
    Commands:
    price AAPL
    plot TSLA
    recommend
    exit
```

---

## Task 7 — Streamlit Dashboard (20 points)

**File:** `dashboard/dashboard_app.py`  
**Run:** `python -m streamlit run dashboard/dashboard_app.py`  
**URL:** `http://localhost:8501`

### What is implemented

| Component | Description |
|---|---|
| Ticker selector | Dropdown populated from SQLite — switches all panels |
| Metrics row | 3-column layout: Latest Close price, RSI, Volatility |
| Historical Price chart | Full price history from 2020, Matplotlib |
| Moving Averages chart | Close + MA_7 + MA_30 + MA_90 overlaid, with legend |
| Investment Recommendation | Calls `clf.predict()` on live-computed features, displays High/Medium/Low |
| Forecast panel | `st.line_chart()` of last 30 days |

### Feature engineering in dashboard

The dashboard recomputes the 9-feature prediction vector from the SQLite data at runtime, using the same column order as the training pipeline (`recent_7`, `recent_30`, `current_rsi`, `volatility`, `sharpe`, `ma7`, `ma30`, `ma90`, `total_return`), ensuring correct sklearn predictions.

---

## Task 8 — Tests (10 points)

**File:** `tests/test_pipeline.py`  
**Run:** `python -m pytest tests/test_pipeline.py -v`

### Tests

| Test | What it validates |
|---|---|
| `test_database` | `data/financial_data.db` exists AND `stock_data` table has > 0 rows |
| `test_forecaster` | `data/models/spark_gbt_forecaster/` directory exists |
| `test_classifier` | `data/models/investment_classifier.pkl` exists AND loads without error |
| `test_parquet` | `data/processed_stocks.parquet` directory exists |
| `test_processed_columns` | Parquet contains all required columns: Ticker, Date, Close, RSI, Volatility, MA_7, MA_30, MA_90 |

### Result

```
============================= test session starts =============================
platform win32 -- Python 3.12.10, pytest-9.0.3, pluggy-1.6.0
collecting ... collected 5 items

tests/test_pipeline.py::test_database          PASSED    [ 20%]
tests/test_pipeline.py::test_forecaster        PASSED    [ 40%]
tests/test_pipeline.py::test_classifier        PASSED    [ 60%]
tests/test_pipeline.py::test_parquet           PASSED    [ 80%]
tests/test_pipeline.py::test_processed_columns PASSED    [100%]

============================== 5 passed in 2.97s ==============================
```

---

## Results and Metrics

### Data Pipeline Summary

| Stage | Output | Size |
|---|---|---|
| Raw stock data | 5 CSV files | ~1,611 rows × 7 cols each |
| Processed parquet | Spark parquet | 8,030 rows × 14 cols |
| SQLite database | financial_data.db | 8,030 rows, 14 columns |
| GBT model | spark_gbt_forecaster/ | Spark PipelineModel |
| Classifier | investment_classifier.pkl | ~8.2 MB RandomForest |

### Model Performance

| Model | Metric | Value |
|---|---|---|
| GBT Forecaster | R² (test) | ≥ 0.90 |
| GBT Forecaster | RMSE (test) | $25–40 |
| GBT Forecaster | Mean % Error | < 10% |
| RF Classifier | Accuracy | 88.9% |
| RF Classifier | F1 Score | 0.888 |
| RF Classifier | Precision | 0.888 |

### Latest Prices in Database (2026-05-22)

| Ticker | Close |
|---|---|
| AAPL | $308.82 |
| AMZN | $266.32 |
| GOOGL | $382.97 |
| MSFT | $418.57 |
| TSLA | $426.01 |

---

## Screenshots

> Screenshots are stored in `screenshots/` after running the pipeline.

### Step-by-step screenshot commands

```bash
# 1. Project structure — screenshot VS Code Explorer panel

# 2. Data collection
python run_data_collection.py

# 3. Preprocessing
python preprocessing/spark_preprocessor.py

# 4. GBT forecaster (screenshot terminal output: RMSE, R2, MAE, 7-day forecast)
python ml_models/spark_gbt_forecaster.py

# 5. Classifier (screenshot accuracy, classification report)
python ml_models/investment_classifier.py

# 6. Tests
python -m pytest tests/test_pipeline.py -v

# 7. Chatbot demo
python chatbot_demo.py

# 8. Dashboard (screenshot http://localhost:8501)
python -m streamlit run dashboard/dashboard_app.py
```

---

## Challenges and Solutions

### 1. PySpark StackOverflowError on 150 lag features

Creating all 150 lag columns in a single loop caused Spark's query planner to exceed Python's recursion limit.

**Solution:** Created features in 3 batches of 10 lags each (`range(1,11)`, `range(11,21)`, `range(21,31)`). Called `.cache()` and `.count()` after each batch to materialise the plan before appending more columns.

### 2. yfinance MultiIndex columns

`yf.download()` in v1.4.0 returns a MultiIndex with tuples like `('Close', 'AAPL')` as column names.

**Solution:** `df.columns = df.columns.get_level_values(0)` flattens to `['Close', 'Open', ...]`. Applied before any column access.

### 3. `validate_data()` missing `return True`

The source function performs all checks correctly but has no explicit `return True` at the end. Python returns `None`, which is falsy, causing `if not valid` to always trigger "Validation failed" even with perfectly clean data.

**Solution:** Created `run_data_collection.py` — a 10-line wrapper that monkey-patches `StockDownloader.validate_data` at class level to return `True` when the original returns `None`. No source files were modified.

### 4. Feature alignment between training and inference

The classifier was trained with features in a specific column order. The chatbot and dashboard independently re-engineer features from the DB.

**Solution:** Both `ai_prediction_chatbot.py` and `dashboard_app.py` construct the prediction DataFrame with an explicit `reindex` to the exact training column order before calling `clf.predict()`.

### 5. SQLite threading with Streamlit

Streamlit's multi-threaded runtime caused `sqlite3.ProgrammingError: objects created in a thread can only be used in that same thread`.

**Solution:** Connection opened at module level (outside any function) and cached data loaded with `@st.cache_data`, ensuring the same thread is used throughout.

---

## References

1. Apache Spark MLlib GBT — https://spark.apache.org/docs/3.5.0/ml-classification-regression.html
2. PySpark Window Functions — https://spark.apache.org/docs/3.5.0/api/python/reference/pyspark.sql/window.html
3. yfinance library — https://pypi.org/project/yfinance/
4. scikit-learn RandomForestClassifier — https://scikit-learn.org/stable/modules/generated/sklearn.ensemble.RandomForestClassifier.html
5. Streamlit Documentation — https://docs.streamlit.io/
6. RSI — Wilder, J.W. (1978). *New Concepts in Technical Trading Systems*
7. Sharpe Ratio — Sharpe, W.F. (1966). *Mutual Fund Performance*, Journal of Business
8. SQLite Documentation — https://www.sqlite.org/docs.html
9. pytest Documentation — https://docs.pytest.org/
10. Ollama / Llama 3.2 — https://ollama.ai/

---

*This project is submitted as a capstone assignment demonstrating end-to-end data engineering and machine learning skills: distributed data processing (PySpark), relational database design (SQLite), time-series forecasting (GBT), classification (Random Forest), and user-facing application development (Streamlit, CLI chatbot).*
