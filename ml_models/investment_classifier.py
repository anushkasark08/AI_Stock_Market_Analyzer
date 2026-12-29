"""Scikit-learn Random Forest classifier for investment potential segmentation."""

import sqlite3
import sys
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import (
    accuracy_score,
    classification_report,
    confusion_matrix,
    f1_score,
    precision_score,
    recall_score,
)

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from config.config import CLASSIFIER_MODEL_PATH, DB_PATH, MODEL_DIR
from sql_interface.database_manager import DatabaseManager

FEATURE_COLUMNS = [
    "recent_7",
    "recent_30",
    "current_rsi",
    "volatility_pct",
    "sharpe",
    "ma7_ma30_ratio",
    "ma30_ma90_ratio",
    "price_vs_ma30",
]


def _compute_feature_frame(g: pd.DataFrame) -> pd.DataFrame:
    """Compute stationary, scale-invariant features for a single ticker sorted by date."""
    first_close = g["close"].iloc[0]
    ma30_safe = g["ma_30"].replace(0, np.nan)
    ma90_safe = g["ma_90"].replace(0, np.nan)

    return pd.DataFrame(
        {
            "ticker": g["ticker"],
            "date": g["date"],
            "close": g["close"],
            "volatility": g["volatility"],
            "total_return": (g["close"] - first_close) / first_close,
            "recent_7": g["close"].pct_change(7),
            "recent_30": g["close"].pct_change(30),
            "current_rsi": g["rsi"],
            "volatility_pct": g["volatility"] / ma30_safe,
            "sharpe": g["sharpe_ratio"],
            "ma7_ma30_ratio": (g["ma_7"] / ma30_safe) - 1.0,
            "ma30_ma90_ratio": (g["ma_30"] / ma90_safe) - 1.0,
            "price_vs_ma30": (g["close"] / ma30_safe) - 1.0,
        }
    )


def build_classifier_features(df: pd.DataFrame, min_history_rows: int = 90) -> pd.DataFrame:
    """Vectorized feature engineering aligned between training and inference."""
    required = [
        "ticker",
        "date",
        "close",
        "rsi",
        "volatility",
        "sharpe_ratio",
        "ma_7",
        "ma_30",
        "ma_90",
    ]
    missing = [c for c in required if c not in df.columns]
    if missing:
        raise ValueError(f"Missing columns for classifier features: {missing}")

    frames = []
    for _, g in df.groupby("ticker"):
        g = g.sort_values("date").reset_index(drop=True)
        if len(g) <= 30:
            continue

        feat_g = _compute_feature_frame(g)
        if min_history_rows > 0 and len(feat_g) > min_history_rows:
            feat_g = feat_g.iloc[min_history_rows:]
        frames.append(feat_g)

    if not frames:
        return pd.DataFrame(
            columns=["ticker", "date", "close", "volatility", "total_return", *FEATURE_COLUMNS]
        )

    combined = pd.concat(frames, ignore_index=True)
    return combined.dropna(subset=FEATURE_COLUMNS).reset_index(drop=True)


def build_latest_features(df: pd.DataFrame) -> pd.DataFrame:
    """Build single latest feature row per ticker for live inference."""
    frames = []
    for _, g in df.groupby("ticker"):
        g = g.sort_values("date").reset_index(drop=True)
        if len(g) <= 30:
            continue
        feat_g = _compute_feature_frame(g).dropna(subset=FEATURE_COLUMNS)
        if not feat_g.empty:
            frames.append(feat_g.iloc[[-1]])

    if not frames:
        return pd.DataFrame(
            columns=["ticker", "date", "close", "volatility", "total_return", *FEATURE_COLUMNS]
        )

    return pd.concat(frames, ignore_index=True)


class InvestmentClassifier:
    """Random Forest classifier categorizing stocks into High, Medium, or Low potential."""

    def __init__(self):
        self.model = RandomForestClassifier(
            n_estimators=200,
            max_depth=10,
            min_samples_leaf=5,
            random_state=42,
            class_weight="balanced_subsample",
        )

    def load_data(self, db_path=None):
        """Load preprocessed stock data from SQLite."""
        target_db = Path(db_path) if db_path else Path(DB_PATH)
        if not target_db.exists():
            raise FileNotFoundError(f"SQLite database not found at {target_db}")

        with sqlite3.connect(str(target_db)) as conn:
            df = pd.read_sql("SELECT * FROM stock_data ORDER BY ticker, date", conn)
        return df

    def create_features(self, df):
        """Create training feature DataFrame from historical stock data."""
        return build_classifier_features(df, min_history_rows=90)

    def calculate_score(self, df):
        """Compute stationary composite risk-adjusted investment potential score."""
        trend = (df["ma7_ma30_ratio"] > 0).astype(int) + (
            df["ma30_ma90_ratio"] > 0
        ).astype(int)
        rsi_balance = (100.0 - (50.0 - df["current_rsi"]).abs()) / 10.0

        return (
            df["recent_30"] * 12.0
            + df["recent_7"] * 8.0
            + trend * 1.5
            + rsi_balance * 0.5
            + df["sharpe"] * 2.5
            - df["volatility_pct"] * 25.0
        )

    def assign_labels(self, score, high_threshold=None, medium_threshold=None):
        """Assign High/Medium/Low labels using fixed or quantile thresholds."""
        high = score.quantile(0.70) if high_threshold is None else high_threshold
        medium = score.quantile(0.40) if medium_threshold is None else medium_threshold

        labels = np.where(
            score >= high,
            "High",
            np.where(score >= medium, "Medium", "Low"),
        )
        return labels.tolist(), float(high), float(medium)

    def train(self):
        """Train and evaluate RandomForestClassifier using a chronological per-ticker split."""
        raw = self.load_data()
        feat = self.create_features(raw)
        if feat.empty:
            raise ValueError("No feature rows available to train InvestmentClassifier.")

        feat["score"] = self.calculate_score(feat)

        # Chronological split per ticker (first 75% train, last 25% unseen test)
        train_parts = []
        test_parts = []
        for _, g in feat.groupby("ticker"):
            g = g.sort_values("date").reset_index(drop=True)
            split_idx = int(len(g) * 0.75)
            train_parts.append(g.iloc[:split_idx])
            test_parts.append(g.iloc[split_idx:])

        train_df = pd.concat(train_parts, ignore_index=True)
        test_df = pd.concat(test_parts, ignore_index=True)

        # Fit label thresholds strictly on training set to avoid leakage
        train_labels, high_q, med_q = self.assign_labels(train_df["score"])
        test_labels, _, _ = self.assign_labels(
            test_df["score"], high_threshold=high_q, medium_threshold=med_q
        )

        X_train = train_df[FEATURE_COLUMNS]
        y_train = pd.Series(train_labels)
        X_test = test_df[FEATURE_COLUMNS]
        y_test = pd.Series(test_labels)

        self.model.fit(X_train, y_train)
        pred = self.model.predict(X_test)

        labels_order = ["High", "Medium", "Low"]
        cm = confusion_matrix(y_test, pred, labels=labels_order)
        report = classification_report(y_test, pred, output_dict=True, zero_division=0)
        importances = dict(
            zip(FEATURE_COLUMNS, [float(v) for v in self.model.feature_importances_])
        )

        metrics = {
            "accuracy": float(accuracy_score(y_test, pred)),
            "precision": float(
                precision_score(y_test, pred, average="weighted", zero_division=0)
            ),
            "recall": float(
                recall_score(y_test, pred, average="weighted", zero_division=0)
            ),
            "f1": float(f1_score(y_test, pred, average="weighted", zero_division=0)),
            "train_rows": int(len(X_train)),
            "test_rows": int(len(X_test)),
        }

        print("Classifier Test Metrics:", metrics)
        print(classification_report(y_test, pred, zero_division=0))

        Path(MODEL_DIR).mkdir(parents=True, exist_ok=True)
        joblib.dump(self.model, str(CLASSIFIER_MODEL_PATH))
        print(f"Saved classifier model to {CLASSIFIER_MODEL_PATH}")

        with DatabaseManager() as db:
            db.save_model_metrics(
                model_name="investment_classifier",
                split="test",
                metrics_dict=metrics,
                details={
                    "classes": labels_order,
                    "confusion_matrix": cm.tolist(),
                    "classification_report": report,
                    "feature_importances": importances,
                    "high_threshold": high_q,
                    "medium_threshold": med_q,
                    "split_strategy": "chronological_75_25_per_ticker",
                },
            )

        return metrics


if __name__ == "__main__":
    clf = InvestmentClassifier()
    clf.train()
