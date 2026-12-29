"""AI Stock Market Analyzer Platform - Interactive Streamlit Dashboard."""

import json
import sqlite3
import sys
from pathlib import Path

import joblib
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
from plotly.subplots import make_subplots
import streamlit as st

BASE_DIR = Path(__file__).resolve().parent.parent
if str(BASE_DIR) not in sys.path:
    sys.path.insert(0, str(BASE_DIR))

from config.config import (
    CLASSIFIER_MODEL_PATH,
    DB_PATH,
    REQUIRED_STOCK_COLUMNS,
    TICKER_NAMES,
)
from ml_models.investment_classifier import FEATURE_COLUMNS, build_latest_features

st.set_page_config(
    page_title="AI Stock Market Analyzer",
    page_icon="📈",
    layout="wide",
    initial_sidebar_state="expanded",
)

# ----------------------------------------------------------------------------
# Custom Dark Financial Terminal Styling
# ----------------------------------------------------------------------------
st.markdown(
    """
    <style>
    .block-container {
        padding-top: 1.5rem;
        padding-bottom: 2rem;
    }
    .hero-banner {
        background: linear-gradient(135deg, #111827 0%, #0F172A 60%, #064E3B 100%);
        border: 1px solid rgba(0, 212, 170, 0.25);
        border-radius: 12px;
        padding: 1.35rem 1.6rem;
        margin-bottom: 1.2rem;
    }
    .hero-title {
        font-size: 1.75rem;
        font-weight: 700;
        color: #F9FAFB;
        margin: 0 0 0.25rem 0;
        letter-spacing: -0.02em;
    }
    .hero-subtitle {
        font-size: 0.95rem;
        color: #9CA3AF;
        margin: 0;
    }
    .badge {
        display: inline-block;
        padding: 0.22rem 0.65rem;
        border-radius: 999px;
        font-size: 0.78rem;
        font-weight: 600;
        letter-spacing: 0.02em;
    }
    .badge-high {
        background-color: rgba(16, 185, 129, 0.18);
        color: #34D399;
        border: 1px solid rgba(16, 185, 129, 0.4);
    }
    .badge-medium {
        background-color: rgba(245, 158, 11, 0.18);
        color: #FBBF24;
        border: 1px solid rgba(245, 158, 11, 0.4);
    }
    .badge-low {
        background-color: rgba(239, 68, 68, 0.18);
        color: #F87171;
        border: 1px solid rgba(239, 68, 68, 0.4);
    }
    .section-card {
        background-color: #111827;
        border: 1px solid #1F2937;
        border-radius: 10px;
        padding: 1rem 1.2rem;
        margin-bottom: 0.75rem;
    }
    .arch-step {
        background-color: #111827;
        border: 1px solid #1F2937;
        border-left: 3px solid #00D4AA;
        border-radius: 8px;
        padding: 0.85rem 1rem;
        height: 100%;
    }
    </style>
    """,
    unsafe_allow_html=True,
)

PLOTLY_LAYOUT = dict(
    template="plotly_dark",
    paper_bgcolor="#111827",
    plot_bgcolor="#0B0F19",
    font=dict(color="#E5E7EB", family="sans-serif"),
    margin=dict(l=16, r=16, t=42, b=16),
    xaxis=dict(gridcolor="#1F2937", showgrid=True),
    yaxis=dict(gridcolor="#1F2937", showgrid=True),
)


# ----------------------------------------------------------------------------
# Safe Data & Model Loaders (No PySpark execution on Streamlit reruns)
# ----------------------------------------------------------------------------
def validate_database(db_path: Path):
    """Validate SQLite file, required tables, columns, and row counts."""
    if not db_path.exists():
        return False, f"Database file not found at `{db_path}`."

    try:
        with sqlite3.connect(str(db_path)) as conn:
            tables = {
                row[0]
                for row in conn.execute(
                    "SELECT name FROM sqlite_master WHERE type='table'"
                ).fetchall()
            }
            if "stock_data" not in tables:
                return False, "Required table `stock_data` is missing from SQLite database."

            cols = {
                row[1]
                for row in conn.execute("PRAGMA table_info(stock_data)").fetchall()
            }
            missing_cols = [c for c in REQUIRED_STOCK_COLUMNS if c not in cols]
            if missing_cols:
                return False, f"Table `stock_data` is missing columns: {missing_cols}"

            row_count = conn.execute("SELECT COUNT(*) FROM stock_data").fetchone()[0]
            if row_count == 0:
                return False, "Table `stock_data` contains 0 rows."
    except sqlite3.Error as exc:
        return False, f"SQLite validation error: {exc}"

    return True, "OK"


@st.cache_data(ttl=600)
def load_database_tables(db_path_str: str, db_mtime: float):
    """Load stock_data and optional pipeline tables safely from SQLite."""
    _ = db_mtime  # cache invalidation key
    data = {
        "stock_data": pd.DataFrame(),
        "price_forecasts": pd.DataFrame(),
        "forecast_backtest": pd.DataFrame(),
        "model_metrics": pd.DataFrame(),
    }

    with sqlite3.connect(db_path_str) as conn:
        existing_tables = {
            row[0]
            for row in conn.execute(
                "SELECT name FROM sqlite_master WHERE type='table'"
            ).fetchall()
        }

        if "stock_data" in existing_tables:
            df = pd.read_sql("SELECT * FROM stock_data ORDER BY ticker, date", conn)
            df["date"] = pd.to_datetime(df["date"])
            data["stock_data"] = df

        if "price_forecasts" in existing_tables:
            fdf = pd.read_sql(
                "SELECT * FROM price_forecasts ORDER BY ticker, day_ahead", conn
            )
            if not fdf.empty:
                fdf["forecast_date"] = pd.to_datetime(fdf["forecast_date"])
                fdf["base_date"] = pd.to_datetime(fdf["base_date"])
            data["price_forecasts"] = fdf

        if "forecast_backtest" in existing_tables:
            bdf = pd.read_sql(
                "SELECT * FROM forecast_backtest ORDER BY ticker, date, horizon", conn
            )
            if not bdf.empty:
                bdf["date"] = pd.to_datetime(bdf["date"])
                bdf["target_date"] = pd.to_datetime(bdf["target_date"])
            data["forecast_backtest"] = bdf

        if "model_metrics" in existing_tables:
            data["model_metrics"] = pd.read_sql("SELECT * FROM model_metrics", conn)

    return data


@st.cache_resource
def load_classifier(model_path_str: str, model_mtime: float):
    """Load serialized scikit-learn RandomForestClassifier safely."""
    _ = model_mtime
    path = Path(model_path_str)
    if not path.exists():
        return None, f"Classifier model not found at `{path}`."
    try:
        model = joblib.load(str(path))
        return model, None
    except Exception as exc:
        return None, f"Failed to load classifier model: {exc}"


def compute_classifications(stock_df: pd.DataFrame, clf):
    """Run saved RandomForestClassifier inference on latest features for all tickers."""
    if clf is None or stock_df.empty:
        return pd.DataFrame()

    latest_feat = build_latest_features(stock_df)
    if latest_feat.empty:
        return pd.DataFrame()

    X = latest_feat[FEATURE_COLUMNS]
    preds = clf.predict(X)
    probas = clf.predict_proba(X)
    classes = list(clf.classes_)

    result = latest_feat.copy()
    result["prediction"] = preds
    result["confidence"] = probas.max(axis=1)
    for idx, cls_name in enumerate(classes):
        result[f"prob_{cls_name.lower()}"] = probas[:, idx]

    return result


def filter_timeframe(df: pd.DataFrame, timeframe: str) -> pd.DataFrame:
    """Slice historical DataFrame by selected lookback window."""
    if df.empty or timeframe == "All":
        return df
    max_date = df["date"].max()
    offsets = {
        "3M": pd.DateOffset(months=3),
        "6M": pd.DateOffset(months=6),
        "1Y": pd.DateOffset(years=1),
        "3Y": pd.DateOffset(years=3),
    }
    delta = offsets.get(timeframe)
    if delta is None:
        return df
    return df[df["date"] >= (max_date - delta)]


def badge_html(label: str) -> str:
    cls_map = {"High": "badge-high", "Medium": "badge-medium", "Low": "badge-low"}
    css = cls_map.get(label, "badge-medium")
    return f'<span class="badge {css}">{label} Potential</span>'


# ----------------------------------------------------------------------------
# Validate & Load Artifacts
# ----------------------------------------------------------------------------
db_ok, db_msg = validate_database(DB_PATH)
if not db_ok:
    st.error(f"Database Unavailable: {db_msg}")
    st.info(
        "Run the offline data pipeline to populate SQLite before launching the dashboard:\n\n"
        "```bash\n"
        "python data_collection/stock_downloader.py\n"
        "python preprocessing/spark_preprocessor.py\n"
        "python sql_interface/database_manager.py\n"
        "python ml_models/spark_gbt_forecaster.py\n"
        "python ml_models/investment_classifier.py\n"
        "```"
    )
    st.stop()

tables_data = load_database_tables(str(DB_PATH), DB_PATH.stat().st_mtime)
df_all = tables_data["stock_data"]
forecasts_all = tables_data["price_forecasts"]
backtest_all = tables_data["forecast_backtest"]
metrics_all = tables_data["model_metrics"]

if df_all.empty:
    st.error("No stock market records found in SQLite.")
    st.stop()

clf_mtime = CLASSIFIER_MODEL_PATH.stat().st_mtime if CLASSIFIER_MODEL_PATH.exists() else 0.0
clf_model, clf_err = load_classifier(str(CLASSIFIER_MODEL_PATH), clf_mtime)
classifications_df = compute_classifications(df_all, clf_model)

# ----------------------------------------------------------------------------
# Sidebar Controls
# ----------------------------------------------------------------------------
tickers = sorted(df_all["ticker"].unique().tolist())

with st.sidebar:
    st.markdown("### Market Controls")
    selected_ticker = st.selectbox(
        "Active Stock Ticker",
        tickers,
        format_func=lambda t: f"{t} — {TICKER_NAMES.get(t, t)}",
    )
    timeframe = st.radio(
        "Chart Timeframe",
        ["3M", "6M", "1Y", "3Y", "All"],
        index=2,
        horizontal=True,
    )

    st.divider()
    st.markdown("### Pipeline Artifact Status")
    st.caption(f"Database rows: **{len(df_all):,}**")
    st.caption(
        f"Date span: **{df_all['date'].min().strftime('%Y-%m-%d')}** to "
        f"**{df_all['date'].max().strftime('%Y-%m-%d')}**"
    )
    if clf_model is not None:
        st.success("Random Forest Classifier: Loaded")
    else:
        st.warning(f"Classifier unavailable: {clf_err}")

    if not forecasts_all.empty:
        st.success("Spark GBT Forecasts: Loaded")
    else:
        st.warning("Spark GBT Forecasts: Run `spark_gbt_forecaster.py`")

# Active ticker slice
stock_full = df_all[df_all["ticker"] == selected_ticker].sort_values("date").reset_index(drop=True)
stock_view = filter_timeframe(stock_full, timeframe)

# ----------------------------------------------------------------------------
# Header Banner
# ----------------------------------------------------------------------------
st.markdown(
    """
    <div class="hero-banner">
        <div class="hero-title">AI Stock Market Analyzer Platform</div>
        <p class="hero-subtitle">
            Historical stock analysis, 7-day price forecasting, and investment potential classification
            powered by a PySpark data engineering &amp; machine learning pipeline.
        </p>
    </div>
    """,
    unsafe_allow_html=True,
)

# ----------------------------------------------------------------------------
# 6 Focused Navigation Tabs
# ----------------------------------------------------------------------------
(
    tab_overview,
    tab_analysis,
    tab_forecast,
    tab_classification,
    tab_evaluation,
    tab_architecture,
) = st.tabs(
    [
        "Overview",
        "Stock Analysis",
        "Price Forecasting",
        "Investment Classification",
        "Model Evaluation",
        "Project Architecture",
    ]
)

# ============================================================================
# 1. OVERVIEW
# ============================================================================
with tab_overview:
    st.subheader(f"Portfolio Snapshot & {selected_ticker} Summary")

    if len(stock_full) >= 2:
        latest = stock_full.iloc[-1]
        prev = stock_full.iloc[-2]
        day_change = (latest["close"] - prev["close"]) / prev["close"] * 100.0
        week_base = stock_full.iloc[-8]["close"] if len(stock_full) >= 8 else stock_full.iloc[0]["close"]
        week_change = (latest["close"] - week_base) / week_base * 100.0

        rec_row = (
            classifications_df[classifications_df["ticker"] == selected_ticker]
            if not classifications_df.empty
            else pd.DataFrame()
        )
        rating = rec_row.iloc[0]["prediction"] if not rec_row.empty else "N/A"
        confidence = f"{rec_row.iloc[0]['confidence']:.1%} confidence" if not rec_row.empty else "Model unavailable"

        k1, k2, k3, k4, k5 = st.columns(5)
        k1.metric(f"{selected_ticker} Close", f"${latest['close']:.2f}", f"{day_change:+.2f}% (1D)")
        k2.metric("7-Day Momentum", f"{week_change:+.2f}%", f"vs ${week_base:.2f}")
        k3.metric("RSI (14)", f"{latest['rsi']:.1f}", "Overbought >70 | Oversold <30")
        k4.metric("30D Volatility ($)", f"${latest['volatility']:.2f}", f"Sharpe {latest['sharpe_ratio']:.2f}")
        k5.metric("ML Rating", rating, confidence)

    # Multi-ticker summary table
    latest_rows = []
    for t in tickers:
        g = df_all[df_all["ticker"] == t].sort_values("date")
        if len(g) < 2:
            continue
        cur = g.iloc[-1]
        prv = g.iloc[-2]
        chg_1d = (cur["close"] - prv["close"]) / prv["close"] * 100.0
        f_row = forecasts_all[(forecasts_all["ticker"] == t) & (forecasts_all["day_ahead"] == 7)]
        pred_7d = f_row.iloc[0]["predicted_close"] if not f_row.empty else None
        pred_pct = ((pred_7d - cur["close"]) / cur["close"] * 100.0) if pred_7d is not None else None
        c_row = (
            classifications_df[classifications_df["ticker"] == t]
            if not classifications_df.empty
            else pd.DataFrame()
        )
        cat = c_row.iloc[0]["prediction"] if not c_row.empty else "N/A"

        latest_rows.append(
            {
                "Ticker": t,
                "Company": TICKER_NAMES.get(t, t),
                "As Of": cur["date"].strftime("%Y-%m-%d"),
                "Close ($)": round(float(cur["close"]), 2),
                "1D Change (%)": round(float(chg_1d), 2),
                "RSI (14)": round(float(cur["rsi"]), 2),
                "Sharpe (30D)": round(float(cur["sharpe_ratio"]), 2),
                "7D Forecast ($)": round(float(pred_7d), 2) if pred_7d is not None else None,
                "7D Exp. Return (%)": round(float(pred_pct), 2) if pred_pct is not None else None,
                "Potential": cat,
            }
        )

    st.markdown("#### Tracked Universe Summary")
    summary_df = pd.DataFrame(latest_rows)
    st.dataframe(summary_df, width="stretch", hide_index=True)

    # Normalized comparative performance chart
    st.markdown(f"#### Relative Performance Comparison ({timeframe}, Base = 100)")
    comp_df = filter_timeframe(df_all, timeframe).copy()
    if not comp_df.empty:
        comp_df["norm_close"] = comp_df.groupby("ticker")["close"].transform(
            lambda s: (s / s.iloc[0]) * 100.0
        )
        fig_comp = px.line(
            comp_df,
            x="date",
            y="norm_close",
            color="ticker",
            labels={"date": "Date", "norm_close": "Indexed Price (Base=100)", "ticker": "Ticker"},
        )
        fig_comp.update_layout(**PLOTLY_LAYOUT, height=390, hovermode="x unified")
        st.plotly_chart(fig_comp, width="stretch")

# ============================================================================
# 2. STOCK ANALYSIS
# ============================================================================
with tab_analysis:
    st.subheader(f"{selected_ticker} ({TICKER_NAMES.get(selected_ticker, selected_ticker)}) — Technical Analysis")

    if stock_view.empty:
        st.warning("No historical records available for the selected timeframe.")
    else:
        # Candlestick + Moving Averages + Volume
        fig_price = make_subplots(
            rows=2,
            cols=1,
            shared_xaxes=True,
            vertical_spacing=0.06,
            row_heights=[0.72, 0.28],
        )
        fig_price.add_trace(
            go.Candlestick(
                x=stock_view["date"],
                open=stock_view["open"],
                high=stock_view["high"],
                low=stock_view["low"],
                close=stock_view["close"],
                name="OHLC",
                increasing_line_color="#00D4AA",
                decreasing_line_color="#EF4444",
            ),
            row=1,
            col=1,
        )
        for ma_col, color, label in [
            ("ma_7", "#38BDF8", "MA 7"),
            ("ma_30", "#F59E0B", "MA 30"),
            ("ma_90", "#A78BFA", "MA 90"),
        ]:
            fig_price.add_trace(
                go.Scatter(
                    x=stock_view["date"],
                    y=stock_view[ma_col],
                    name=label,
                    line=dict(width=1.6, color=color),
                ),
                row=1,
                col=1,
            )

        vol_colors = [
            "#00D4AA" if c >= o else "#EF4444"
            for c, o in zip(stock_view["close"], stock_view["open"])
        ]
        fig_price.add_trace(
            go.Bar(
                x=stock_view["date"],
                y=stock_view["volume"],
                name="Volume",
                marker_color=vol_colors,
                opacity=0.65,
            ),
            row=2,
            col=1,
        )
        fig_price.update_layout(
            **PLOTLY_LAYOUT,
            height=540,
            xaxis_rangeslider_visible=False,
            hovermode="x unified",
            title=f"{selected_ticker} Price Action, Moving Averages & Volume",
        )
        fig_price.update_yaxes(title_text="Price ($)", row=1, col=1, gridcolor="#1F2937")
        fig_price.update_yaxes(title_text="Volume", row=2, col=1, gridcolor="#1F2937")
        st.plotly_chart(fig_price, width="stretch")

        col_rsi, col_vol = st.columns(2)
        with col_rsi:
            fig_rsi = go.Figure()
            fig_rsi.add_trace(
                go.Scatter(
                    x=stock_view["date"],
                    y=stock_view["rsi"],
                    name="RSI (14)",
                    line=dict(color="#38BDF8", width=2),
                )
            )
            fig_rsi.add_hline(y=70, line_dash="dash", line_color="#EF4444", annotation_text="Overbought (70)")
            fig_rsi.add_hline(y=30, line_dash="dash", line_color="#10B981", annotation_text="Oversold (30)")
            fig_rsi.update_layout(**PLOTLY_LAYOUT, height=320, title="Relative Strength Index (RSI 14)")
            fig_rsi.update_yaxes(range=[0, 100], title_text="RSI")
            st.plotly_chart(fig_rsi, width="stretch")

        with col_vol:
            fig_vol = make_subplots(specs=[[{"secondary_y": True}]])
            fig_vol.add_trace(
                go.Scatter(
                    x=stock_view["date"],
                    y=stock_view["volatility"],
                    name="30D Volatility ($)",
                    line=dict(color="#F59E0B", width=2),
                ),
                secondary_y=False,
            )
            fig_vol.add_trace(
                go.Scatter(
                    x=stock_view["date"],
                    y=stock_view["sharpe_ratio"],
                    name="30D Sharpe Ratio",
                    line=dict(color="#00D4AA", width=1.8, dash="dot"),
                ),
                secondary_y=True,
            )
            fig_vol.update_layout(**PLOTLY_LAYOUT, height=320, title="Rolling 30D Volatility & Sharpe Ratio")
            fig_vol.update_yaxes(title_text="Volatility ($)", secondary_y=False, gridcolor="#1F2937")
            fig_vol.update_yaxes(title_text="Sharpe Ratio", secondary_y=True, showgrid=False)
            st.plotly_chart(fig_vol, width="stretch")

# ============================================================================
# 3. PRICE FORECASTING
# ============================================================================
with tab_forecast:
    st.subheader(f"{selected_ticker} — 7-Day Spark MLlib GBT Price Forecast")

    ticker_forecast = (
        forecasts_all[forecasts_all["ticker"] == selected_ticker].sort_values("day_ahead")
        if not forecasts_all.empty
        else pd.DataFrame()
    )

    if ticker_forecast.empty:
        st.info(
            "No saved Spark GBT forecast rows found for this ticker. "
            "Run `python ml_models/spark_gbt_forecaster.py` locally to generate predictions."
        )
    else:
        base_close = float(ticker_forecast.iloc[0]["base_close"])
        base_date = ticker_forecast.iloc[0]["base_date"]
        day7 = ticker_forecast.iloc[-1]
        exp_change_pct = (float(day7["predicted_close"]) - base_close) / base_close * 100.0

        fc1, fc2, fc3, fc4 = st.columns(4)
        fc1.metric("Last Observed Close", f"${base_close:.2f}", f"As of {base_date.strftime('%Y-%m-%d')}")
        fc2.metric("Day +1 Target", f"${ticker_forecast.iloc[0]['predicted_close']:.2f}")
        fc3.metric("Day +7 Target", f"${day7['predicted_close']:.2f}", f"{exp_change_pct:+.2f}% vs last close")
        fc4.metric("Forecast Model", "Spark GBTRegressor", "150+ lagged & technical features")

        recent_hist = stock_full.tail(60)
        fig_fc = go.Figure()
        fig_fc.add_trace(
            go.Scatter(
                x=recent_hist["date"],
                y=recent_hist["close"],
                name="Historical Close (60D)",
                line=dict(color="#38BDF8", width=2.2),
            )
        )
        # Connect last observed point smoothly to day +1 forecast
        bridge_dates = pd.concat(
            [pd.Series([base_date]), ticker_forecast["forecast_date"]], ignore_index=True
        )
        bridge_prices = pd.concat(
            [pd.Series([base_close]), ticker_forecast["predicted_close"]], ignore_index=True
        )
        fig_fc.add_trace(
            go.Scatter(
                x=bridge_dates,
                y=bridge_prices,
                name="7-Day GBT Forecast",
                mode="lines+markers",
                line=dict(color="#00D4AA", width=2.5, dash="dash"),
                marker=dict(size=7, color="#00D4AA"),
            )
        )
        fig_fc.update_layout(
            **PLOTLY_LAYOUT,
            height=400,
            hovermode="x unified",
            title=f"{selected_ticker}: Recent Close & 7-Business-Day Forecast Trajectory",
        )
        fig_fc.update_yaxes(title_text="Price ($)")
        st.plotly_chart(fig_fc, width="stretch")

        display_fc = ticker_forecast[
            ["day_ahead", "forecast_date", "predicted_close", "predicted_return"]
        ].copy()
        display_fc["forecast_date"] = display_fc["forecast_date"].dt.strftime("%Y-%m-%d")
        display_fc["predicted_close"] = display_fc["predicted_close"].round(2)
        display_fc["predicted_return"] = (display_fc["predicted_return"] * 100.0).round(2)
        display_fc.columns = ["Trading Day Ahead", "Forecast Date", "Predicted Close ($)", "Predicted Return (%)"]
        st.dataframe(display_fc, width="stretch", hide_index=True)

    st.divider()
    st.markdown(f"#### Out-of-Sample Test Set: Actual vs. Predicted ({selected_ticker})")
    ticker_bt = (
        backtest_all[backtest_all["ticker"] == selected_ticker]
        if not backtest_all.empty
        else pd.DataFrame()
    )
    if ticker_bt.empty:
        st.info("No backtest predictions recorded yet.")
    else:
        avail_horizons = sorted(ticker_bt["horizon"].unique().tolist())
        default_idx = avail_horizons.index(7) if 7 in avail_horizons else 0
        sel_horizon = st.selectbox(
            "Evaluation Horizon (Trading Days Ahead)",
            avail_horizons,
            index=default_idx,
            format_func=lambda h: f"{h}-Day Ahead Forecast",
        )
        bt_slice = ticker_bt[ticker_bt["horizon"] == sel_horizon].sort_values("target_date")

        fig_bt = go.Figure()
        fig_bt.add_trace(
            go.Scatter(
                x=bt_slice["target_date"],
                y=bt_slice["actual_close"],
                name="Actual Close",
                line=dict(color="#38BDF8", width=2),
            )
        )
        fig_bt.add_trace(
            go.Scatter(
                x=bt_slice["target_date"],
                y=bt_slice["predicted_close"],
                name=f"Predicted Close ({sel_horizon}D)",
                line=dict(color="#F59E0B", width=2, dash="dot"),
            )
        )
        fig_bt.update_layout(
            **PLOTLY_LAYOUT,
            height=380,
            hovermode="x unified",
            title=f"{selected_ticker} Chronological Test Set — Actual vs. Predicted ({sel_horizon}-Day Horizon)",
        )
        fig_bt.update_yaxes(title_text="Price ($)")
        st.plotly_chart(fig_bt, width="stretch")

# ============================================================================
# 4. INVESTMENT CLASSIFICATION
# ============================================================================
with tab_classification:
    st.subheader("Random Forest Investment Potential Classification")

    if clf_model is None or classifications_df.empty:
        st.warning(f"Classification unavailable: {clf_err or 'Insufficient stock history.'}")
    else:
        selected_cls = classifications_df[classifications_df["ticker"] == selected_ticker]
        if not selected_cls.empty:
            row = selected_cls.iloc[0]
            st.markdown(
                f"""
                <div class="section-card">
                    <div style="display:flex; justify-content:space-between; align-items:center; flex-wrap:wrap;">
                        <div>
                            <h4 style="margin:0 0 0.25rem 0; color:#F9FAFB;">
                                {selected_ticker} — {TICKER_NAMES.get(selected_ticker, selected_ticker)}
                            </h4>
                            <span style="color:#9CA3AF; font-size:0.9rem;">
                                Latest features as of {pd.to_datetime(row['date']).strftime('%Y-%m-%d')} |
                                Close: ${row['close']:.2f} | RSI: {row['current_rsi']:.1f} | Sharpe: {row['sharpe']:.2f}
                            </span>
                        </div>
                        <div>{badge_html(row['prediction'])}</div>
                    </div>
                </div>
                """,
                unsafe_allow_html=True,
            )

        # Class probability stacked bar across all tickers
        prob_cols = [c for c in ["prob_high", "prob_medium", "prob_low"] if c in classifications_df.columns]
        if prob_cols:
            melted = classifications_df[["ticker", *prob_cols]].melt(
                id_vars="ticker", var_name="Category", value_name="Probability"
            )
            melted["Category"] = (
                melted["Category"].str.replace("prob_", "", regex=False).str.title()
            )
            melted["Probability"] = melted["Probability"] * 100.0
            fig_prob = px.bar(
                melted,
                x="ticker",
                y="Probability",
                color="Category",
                barmode="stack",
                color_discrete_map={"High": "#10B981", "Medium": "#F59E0B", "Low": "#EF4444"},
                title="Class Probability Distribution Across Portfolio (%)",
                labels={"ticker": "Ticker", "Probability": "Probability (%)"},
            )
            fig_prob.update_layout(**PLOTLY_LAYOUT, height=360)
            st.plotly_chart(fig_prob, width="stretch")

        table_df = classifications_df[
            [
                "ticker",
                "prediction",
                "confidence",
                "close",
                "recent_7",
                "recent_30",
                "current_rsi",
                "sharpe",
                "total_return",
            ]
        ].copy()
        table_df["confidence"] = (table_df["confidence"] * 100.0).round(1)
        table_df["recent_7"] = (table_df["recent_7"] * 100.0).round(2)
        table_df["recent_30"] = (table_df["recent_30"] * 100.0).round(2)
        table_df["total_return"] = (table_df["total_return"] * 100.0).round(1)
        table_df["close"] = table_df["close"].round(2)
        table_df["current_rsi"] = table_df["current_rsi"].round(2)
        table_df["sharpe"] = table_df["sharpe"].round(2)
        table_df.columns = [
            "Ticker",
            "Category",
            "Confidence (%)",
            "Close ($)",
            "7D Return (%)",
            "30D Return (%)",
            "RSI",
            "Sharpe",
            "Cumulative Return (%)",
        ]
        st.dataframe(table_df, width="stretch", hide_index=True)

# ============================================================================
# 5. MODEL EVALUATION
# ============================================================================
with tab_evaluation:
    st.subheader("Out-of-Sample Model Evaluation (Chronological Test Splits)")

    if metrics_all.empty:
        st.info(
            "No persisted model evaluation metrics found in SQLite. "
            "Run `spark_gbt_forecaster.py` and `investment_classifier.py` to populate `model_metrics`."
        )
    else:
        col_gbt, col_rf = st.columns(2)

        with col_gbt:
            st.markdown("#### Spark MLlib GBTRegressor (7-Day Price Forecaster)")
            gbt_rows = metrics_all[metrics_all["model_name"] == "spark_gbt_forecaster"]
            if gbt_rows.empty:
                st.warning("No GBTRegressor metrics recorded.")
            else:
                gbt_map = dict(zip(gbt_rows["metric_name"], gbt_rows["metric_value"]))
                m1, m2, m3 = st.columns(3)
                m1.metric("Test R²", f"{gbt_map.get('R2', 0.0):.4f}")
                m2.metric("Test RMSE", f"${gbt_map.get('RMSE', 0.0):.2f}")
                m3.metric("Test MAE", f"${gbt_map.get('MAE', 0.0):.2f}")

                m4, m5, m6 = st.columns(3)
                m4.metric("Mean % Error", f"{gbt_map.get('MeanPctError', 0.0):.2f}%")
                m5.metric("Directional Acc.", f"{gbt_map.get('DirectionalAccuracy', 0.0):.1f}%")
                m6.metric("Val RMSE", f"${gbt_map.get('Validation_RMSE', 0.0):.2f}")

                st.caption(
                    f"Purged chronological split — Train rows: {int(gbt_map.get('train_rows', 0)):,} | "
                    f"Val rows: {int(gbt_map.get('val_rows', 0)):,} | "
                    f"Test rows: {int(gbt_map.get('test_rows', 0)):,}"
                )

        with col_rf:
            st.markdown("#### Scikit-learn RandomForestClassifier (Investment Potential)")
            rf_rows = metrics_all[metrics_all["model_name"] == "investment_classifier"]
            if rf_rows.empty:
                st.warning("No RandomForestClassifier metrics recorded.")
            else:
                rf_map = dict(zip(rf_rows["metric_name"], rf_rows["metric_value"]))
                r1, r2 = st.columns(2)
                r1.metric("Accuracy", f"{rf_map.get('accuracy', 0.0):.1%}")
                r2.metric("Weighted F1", f"{rf_map.get('f1', 0.0):.4f}")

                r3, r4 = st.columns(2)
                r3.metric("Weighted Precision", f"{rf_map.get('precision', 0.0):.4f}")
                r4.metric("Weighted Recall", f"{rf_map.get('recall', 0.0):.4f}")

                st.caption(
                    f"Chronological 75/25 split — Train rows: {int(rf_map.get('train_rows', 0)):,} | "
                    f"Test rows: {int(rf_map.get('test_rows', 0)):,}"
                )

        # Render Confusion Matrix and Feature Importances from classifier details_json
        rf_details_series = metrics_all[
            (metrics_all["model_name"] == "investment_classifier")
            & (metrics_all["details_json"].notna())
        ]["details_json"]

        if not rf_details_series.empty:
            details = json.loads(rf_details_series.iloc[0])
            c_cm, c_fi = st.columns(2)

            with c_cm:
                cm = details.get("confusion_matrix")
                classes = details.get("classes", ["High", "Medium", "Low"])
                if cm is not None:
                    fig_cm = px.imshow(
                        cm,
                        x=classes,
                        y=classes,
                        text_auto=True,
                        color_continuous_scale="Teal",
                        labels=dict(x="Predicted", y="Actual", color="Count"),
                        title="Classifier Confusion Matrix (Test Set)",
                    )
                    fig_cm.update_layout(**PLOTLY_LAYOUT, height=340)
                    st.plotly_chart(fig_cm, width="stretch")

            with c_fi:
                importances = details.get("feature_importances")
                if importances:
                    imp_df = pd.DataFrame(
                        {"Feature": list(importances.keys()), "Importance": list(importances.values())}
                    ).sort_values("Importance", ascending=True)
                    fig_fi = px.bar(
                        imp_df,
                        x="Importance",
                        y="Feature",
                        orientation="h",
                        color_discrete_sequence=["#00D4AA"],
                        title="Random Forest Feature Importances",
                    )
                    fig_fi.update_layout(**PLOTLY_LAYOUT, height=340)
                    st.plotly_chart(fig_fi, width="stretch")

# ============================================================================
# 6. PROJECT ARCHITECTURE
# ============================================================================
with tab_architecture:
    st.subheader("End-to-End Data Engineering & ML Architecture")

    st.markdown(
        """
        <div style="display:grid; grid-template-columns: repeat(auto-fit, minmax(175px, 1fr)); gap: 0.75rem; margin-bottom: 1.25rem;">
            <div class="arch-step">
                <strong>1. Ingestion</strong><br/>
                <span style="color:#9CA3AF; font-size:0.86rem;">Yahoo Finance (yfinance) downloads daily OHLCV for AAPL, MSFT, GOOGL, AMZN, TSLA with strict quality checks.</span>
            </div>
            <div class="arch-step">
                <strong>2. PySpark ETL</strong><br/>
                <span style="color:#9CA3AF; font-size:0.86rem;">Spark Window functions engineer MA(7/30/90), RSI(14), 30D Volatility, Daily Returns, and Sharpe Ratio into Parquet.</span>
            </div>
            <div class="arch-step">
                <strong>3. SQLite Warehouse</strong><br/>
                <span style="color:#9CA3AF; font-size:0.86rem;">Indexed relational storage for historical features, 7-day forecasts, backtests, and model evaluation metrics.</span>
            </div>
            <div class="arch-step">
                <strong>4. ML Training</strong><br/>
                <span style="color:#9CA3AF; font-size:0.86rem;">Spark MLlib GBTRegressor (150+ lagged return features) &amp; scikit-learn RandomForestClassifier trained on purged chronological splits.</span>
            </div>
            <div class="arch-step">
                <strong>5. Streamlit UI</strong><br/>
                <span style="color:#9CA3AF; font-size:0.86rem;">Lightweight cached serving layer reading SQLite + serialized classifier with zero Spark overhead on reruns.</span>
            </div>
        </div>
        """,
        unsafe_allow_html=True,
    )

    tech_rows = [
        {"Layer": "Data Ingestion", "Technology": "yfinance + pandas", "Role": "Historical OHLCV extraction & validation"},
        {"Layer": "Distributed Processing", "Technology": "Apache Spark (PySpark)", "Role": "Window-based technical indicator engineering & Parquet export"},
        {"Layer": "7-Day Price Forecasting", "Technology": "Spark MLlib GBTRegressor", "Role": "Multi-horizon return forecasting across 30-day lookback lags"},
        {"Layer": "Investment Classification", "Technology": "scikit-learn RandomForestClassifier", "Role": "High / Medium / Low potential segmentation & probabilities"},
        {"Layer": "Storage Layer", "Technology": "SQLite3", "Role": "Indexed tables: stock_data, price_forecasts, forecast_backtest, model_metrics"},
        {"Layer": "Visualization", "Technology": "Streamlit + Plotly", "Role": "Interactive dark-themed financial analytics dashboard"},
    ]
    st.dataframe(pd.DataFrame(tech_rows), width="stretch", hide_index=True)
