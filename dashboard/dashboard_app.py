import os
import sys
import sqlite3
import pandas as pd
import streamlit as st
import matplotlib.pyplot as plt
import joblib
sys.path.append(
    os.path.dirname(
        os.path.dirname(
            os.path.abspath(__file__)
        )
    )
)

from config.config import (
    DB_PATH,
    MODEL_DIR
)

st.set_page_config(
    page_title="AI Financial Dashboard",
    layout="wide"
)


conn = sqlite3.connect(
    DB_PATH
)


@st.cache_data
def load_data():

    q = """

    SELECT *

    FROM stock_data

    """

    return pd.read_sql(
        q,
        conn
    )


df = load_data()

clf = joblib.load(

    os.path.join(

        MODEL_DIR,

        "investment_classifier.pkl"

    )

)

st.title(
    "AI-Powered Financial Analysis Dashboard"
)


ticker = st.selectbox(

    "Select stock",

    sorted(
        df["ticker"]
        .unique()
    )
)


stock = (

    df[
        df["ticker"]
        ==
        ticker
    ]

    .sort_values(
        "date"
    )
)

if stock.empty:

    st.error(
        "No data"
    )

    st.stop()

latest = stock.iloc[-1]


c1,c2,c3 = st.columns(
    3
)

with c1:

    st.metric(

        "Latest Close",

        f"${latest['close']:.2f}"

    )

with c2:

    st.metric(

        "RSI",

        f"{latest['rsi']:.2f}"

    )

with c3:

    st.metric(

        "Volatility",

        f"{latest['volatility']:.2f}"

    )


st.subheader(
    "Historical Price"
)

fig, ax = plt.subplots()

ax.plot(

    stock["date"],

    stock["close"]

)

ax.set_title(
    ticker
)

plt.xticks(
    rotation=45
)

st.pyplot(
    fig
)


st.subheader(
    "Moving Averages"
)

fig2, ax2 = plt.subplots()

ax2.plot(
    stock["date"],
    stock["close"],
    label="Close"
)

ax2.plot(
    stock["date"],
    stock["ma_7"],
    label="MA7"
)

ax2.plot(
    stock["date"],
    stock["ma_30"],
    label="MA30"
)

ax2.plot(
    stock["date"],
    stock["ma_90"],
    label="MA90"
)

ax2.legend()

st.pyplot(
    fig2
)


# compute features consistent with training pipeline
stock = stock.sort_values("date").reset_index(drop=True)
close_shift_7 = stock["close"].shift(7).iloc[-1] if len(stock) > 7 else None
close_shift_30 = stock["close"].shift(30).iloc[-1] if len(stock) > 30 else None
first_close = stock["close"].iloc[0] if len(stock) > 0 else None

if close_shift_7 is None or close_shift_30 is None or first_close is None:
    st.warning("Not enough history to compute recommendation (need >=31 days).")
    pred = "Insufficient history"
else:
    recent_7 = stock["close"].iloc[-1] / close_shift_7 - 1
    recent_30 = stock["close"].iloc[-1] / close_shift_30 - 1
    total_return = stock["close"].iloc[-1] / first_close - 1

    latest_feat = pd.DataFrame({
        "recent_7": [recent_7],
        "recent_30": [recent_30],
        "current_rsi": [latest["rsi"]],
        "volatility": [latest["volatility"]],
        "sharpe": [latest["sharpe_ratio"]],
        "ma7": [latest["ma_7"]],
        "ma30": [latest["ma_30"]],
        "ma90": [latest["ma_90"]],
        "total_return": [total_return]
    })

    # ensure column order matches training
    latest_feat = latest_feat[[
        "recent_7",
        "recent_30",
        "current_rsi",
        "volatility",
        "sharpe",
        "ma7",
        "ma30",
        "ma90",
        "total_return",
    ]]

    pred = clf.predict(latest_feat)[0]

st.subheader(
    "Investment Recommendation"
)

st.write(
    pred
)

st.subheader(
    "Forecast"
)

st.line_chart(
    stock["close"]
    .tail(30)
)