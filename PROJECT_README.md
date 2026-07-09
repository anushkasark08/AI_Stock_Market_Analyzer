# AI-Powered Financial Analysis Platform

## Features
- Stock data collection (Yahoo Finance)
- PySpark preprocessing pipeline
- Technical indicators:
  - RSI
  - Moving averages
  - Volatility
  - Sharpe ratio
- SQLite storage
- Gradient Boosted Trees forecasting
- 7-day stock prediction

## Results

R²: 0.9915
RMSE: 9.36
MAE: 6.20

## Architecture

Yahoo Finance
→ CSV
→ PySpark Features
→ Parquet
→ SQLite
→ GBT Model
→ Forecast

## Setup

pip install -r requirements.txt

python data_collection/stock_downloader.py
python preprocessing/spark_preprocessor.py
python sql_interface/database_manager.py
python ml_models/spark_gbt_forecaster.py