# Setup Guide: Running on Windows

This guide outlines the exact, verified steps required to run this AI Financial Analysis Platform from scratch on a Windows machine. The original project was developed on macOS and contains strict version pins and POSIX-specific assumptions (like PySpark's underlying Hadoop requirement) that have been addressed here.

## 1. Pre-requisites
Ensure you have the following installed on your Windows machine:
* **Python 3.12+**
* **Java (JDK 11 or newer)** - Required by PySpark. Ensure `JAVA_HOME` is set in your environment variables.

## 2. Setting up the Virtual Environment & Dependencies

First, clone the repository and navigate into the project folder.

1. **Create and activate a virtual environment:**
```powershell
python -m venv venv
.\venv\Scripts\activate
```

2. **Update `requirements.txt` for Windows/Python 3.12 compatibility:**
The original `requirements.txt` contains strict version pins (e.g., `pandas==2.0.3`) which fail to build on Python 3.12 due to deprecated build systems (`pkg_resources`). 
Open `requirements.txt` and unpin the strict versions to allow `pip` to resolve the latest compatible wheels for Windows. Also, comment out the `jupyter` suite to avoid Windows Long Path errors (`[Errno 2] No such file or directory`) during installation.
```text
# Example changes in requirements.txt
pandas>=2.1.1
numpy>=1.26.0
scikit-learn
# jupyter  (commented out)
```

3. **Install the dependencies:**
```powershell
pip install -r requirements.txt
```

## 3. Configuring PySpark for Windows (winutils)

PySpark relies on Hadoop's core libraries to handle file operations. On Windows, this requires a native `winutils.exe` binary, which doesn't ship with PySpark by default.

1. **Download Hadoop Binaries:**
We need to create a `hadoop/bin` folder and download `winutils.exe` and `hadoop.dll` for Hadoop 3.2.2.
```powershell
$hadoop_bin = ".\hadoop\bin"
New-Item -ItemType Directory -Force -Path $hadoop_bin
Invoke-WebRequest -Uri "https://raw.githubusercontent.com/cdarlint/winutils/master/hadoop-3.2.2/bin/winutils.exe" -OutFile "$hadoop_bin\winutils.exe"
Invoke-WebRequest -Uri "https://raw.githubusercontent.com/cdarlint/winutils/master/hadoop-3.2.2/bin/hadoop.dll" -OutFile "$hadoop_bin\hadoop.dll"
```

2. **Configure `HADOOP_HOME` (Handled Automatically):**
The `config/config.py` file has been patched to automatically configure the `HADOOP_HOME` and `PATH` environment variables on runtime if it detects a Windows (`win32`) environment.

## 4. Execution Pipeline

To avoid `UnicodeEncodeError` crashes on standard Windows consoles (which use `cp1252` encoding by default) when printing emojis (like ), execute the pipeline with the `PYTHONUTF8="1"` environment variable.

Run the pipeline in this exact order:

```powershell
# 1. Download stock data
$env:PYTHONUTF8="1"; .\venv\Scripts\python.exe data_collection\stock_downloader.py

# 2. Preprocess the data using PySpark
$env:PYTHONUTF8="1"; .\venv\Scripts\python.exe preprocessing\spark_preprocessor.py

# 3. Populate SQLite database
$env:PYTHONUTF8="1"; .\venv\Scripts\python.exe sql_interface\database_manager.py

# 4. Train ML Models (Spark GBT and Scikit-Learn)
$env:PYTHONUTF8="1"; .\venv\Scripts\python.exe ml_models\spark_gbt_forecaster.py
$env:PYTHONUTF8="1"; .\venv\Scripts\python.exe ml_models\investment_classifier.py

# 5. Verify the Chatbot Logic (CLI Demo)
$env:PYTHONUTF8="1"; .\venv\Scripts\python.exe chatbot_demo.py
```

## 5. Starting the Dashboard
To interact with the final product, launch the Streamlit dashboard:
```powershell
$env:PYTHONUTF8="1"; streamlit run dashboard\dashboard_app.py
```

---

## Pre-Commit Sanity Checks

Before committing and pushing this project to GitHub, ensure the following sanity checks are met:

### 1. `gitignore` Integrity
Verify your `.gitignore` excludes large/local-only artifacts (`venv/`, `hadoop/`, `data/stock_data/`, `data/*.parquet`, `data/models/spark_gbt_forecaster/`) while keeping the lightweight Streamlit Cloud deployment artifacts (`data/financial_data.db` and `data/models/investment_classifier.pkl`) tracked:
```text
venv/
__pycache__/
*.pyc
.pytest_cache/
data/stock_data/
data/*.parquet
data/models/spark_gbt_forecaster/
!data/financial_data.db
!data/models/
!data/models/investment_classifier.pkl
hadoop/
```

### 2. Clean Repository Check
Run `git status`. You should **not** see `data/stock_data/`, `data/*.parquet`, `data/models/spark_gbt_forecaster/`, `venv/`, or `hadoop/` staged for commit. Only source files, `.streamlit/config.toml`, `data/financial_data.db`, and `data/models/investment_classifier.pkl` should be tracked.

### 3. Credential Check
Ensure there are no hardcoded API keys or secrets in `config/config.py` or `data_collection/stock_downloader.py` (e.g. if you switch from `yfinance` to an authenticated API like Alpaca or Polygon).

### 4. Code Quality
Ensure the codebase is formatted uniformly using `black`:
```powershell
.\venv\Scripts\black .
```
And verify there are no critical linting errors using `flake8`:
```powershell
.\venv\Scripts\flake8 .
```
