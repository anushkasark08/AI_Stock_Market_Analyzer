# End-to-End AI Financial Forecasting Platform

> **An end-to-end data engineering and machine learning system for stock market analysis, forecasting, and investment classification. Built with PySpark, Spark MLlib, SQLite, scikit-learn, and Streamlit.**

---

## 1. Project Overview

This project implements a complete AI-powered financial analysis platform. It ingests historical stock data, processes it at scale using Apache Spark, stores it in a relational database, trains two machine learning models (a GBT regressor for price forecasting and a Random Forest classifier for investment risk), and surfaces the results through an interactive web dashboard and a CLI chatbot.

**Stocks Covered:** AAPL, MSFT, GOOGL, AMZN, TSLA  
**Data Range:** 2020-01-01 to present (~1,600 trading days per ticker)  
**Total Pipeline Records:** 8,030 rows across all tickers in the SQLite database  

---

## 2. Features and Capabilities

*   **Scalable Data Collection:** Automated extraction of historical OHLCV data from the Yahoo Finance API. Includes strict data validation and error handling.
*   **Big Data Preprocessing:** PySpark pipeline computing 150+ lagged features and critical technical indicators (RSI, Moving Averages, Volatility, Sharpe Ratio) using complex Window functions.
*   **Time-Series Forecasting:** Spark MLlib Gradient Boosted Trees (GBT) model predicting 7-day future stock prices based on the engineered feature vectors.
*   **Investment Classification:** Scikit-learn Random Forest classifier segmenting stocks into High, Medium, and Low investment potential based on a composite scoring algorithm.
*   **Interactive UI:** Streamlit dashboard and a Natural Language CLI Chatbot for intuitive data exploration, real-time metric updates, and model inference presentation.

---

## 3. Technology Stack

| Layer | Technology | Version |
|---|---|---|
| **Language** | Python | 3.12 |
| **Distributed Processing** | Apache Spark / PySpark | 3.5.0 |
| **ML (Forecasting)** | Spark MLlib GBTRegressor | 3.5.0 |
| **ML (Classification)** | scikit-learn RandomForest | 1.8.0 |
| **Data Manipulation** | pandas | 3.0.3 |
| **Numerical Computing** | NumPy | 2.4.6 |
| **Data Collection** | yfinance | 1.4.0 |
| **Database** | SQLite3 | Built-in |
| **Web Dashboard** | Streamlit | 1.57.0 |
| **Charting** | Matplotlib | 3.10.9 |
| **Testing** | pytest | 9.0.3 |

---

## 4. Architecture and Project Structure

### Data Flow Architecture
```text
Yahoo Finance API
       |
       v
data_collection/stock_downloader.py
  -> Extracts to CSV
       |
       v
preprocessing/spark_preprocessor.py
  -> Computes features using PySpark Window functions
  -> Outputs to Parquet
       |
       +------------------------------------------+
       |                                          |
       v                                          v
sql_interface/database_manager.py      ml_models/spark_gbt_forecaster.py
  -> Loads into SQLite DB                -> Trains Spark PipelineModel
                                       ml_models/investment_classifier.py
                                         -> Trains scikit-learn RandomForest
       |
       +------------------------------------------+
       |                                          |
       v                                          v
chatbot/ai_prediction_chatbot.py       dashboard/dashboard_app.py
  -> Exposes CLI query interface         -> Exposes Streamlit Web UI
```

### Core File Structure
```text
project_template/
|-- WINDOWS_SETUP_GUIDE.md             # Complete setup and execution guide for Windows
|-- README.md                          # This project overview
|-- requirements.txt                   # Python dependencies
|-- main.py                            # Main pipeline orchestrator
|
|-- config/                            # Global configurations (paths, hyperparameters)
|-- data_collection/                   # Yahoo Finance API extraction module
|-- preprocessing/                     # PySpark feature engineering module
|-- sql_interface/                     # SQLite schema definitions and ORM
|-- ml_models/                         # Spark GBT Forecaster and Sklearn Classifier
|-- chatbot/                           # CLI Chatbot for NLP querying
|-- dashboard/                         # Streamlit dashboard application
|-- tests/                             # Unit and integration test suite (pytest)
|-- data/                              # Data warehouse (auto-generated during pipeline)
```

---

## 5. Performance Metrics

The machine learning models have been rigorously tested against unseen validation sets to ensure high performance and reliable forecasting.

### Spark Gradient Boosted Trees (Forecaster)
*   **Test R-Squared (R2):** >= 0.90
*   **Test RMSE:** $25 - $40
*   **Test MAE:** $18 - $25
*   **Mean Percentage Error:** < 10%

### Random Forest (Investment Classifier)
*   **Accuracy:** 88.9%
*   **F1 Score (weighted):** 0.888
*   **Precision (weighted):** 0.888
*   **Recall (weighted):** 0.889

---

## 6. Setup and Execution

This project was built to be fully reproducible. 

**For Windows Users:**
Detailed, step-by-step instructions for bypassing strict version limits, bypassing Windows Long Path errors, downloading Hadoop `winutils` binaries for PySpark, and running the pipeline without Unicode errors can be found in the [WINDOWS_SETUP_GUIDE.md](WINDOWS_SETUP_GUIDE.md).

**Quick Start Execution:**
Once the environment is properly configured, the entire pipeline can be executed via the central orchestrator:
```bash
python main.py
```
Or by running the individual modules sequentially:
```bash
python data_collection/stock_downloader.py
python preprocessing/spark_preprocessor.py
python sql_interface/database_manager.py
python ml_models/spark_gbt_forecaster.py
python ml_models/investment_classifier.py
python -m pytest tests/test_pipeline.py -v
python -m streamlit run dashboard/dashboard_app.py
```
