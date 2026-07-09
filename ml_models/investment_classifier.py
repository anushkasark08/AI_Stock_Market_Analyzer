import os
import sys
import pandas as pd
import sqlite3

from sklearn.ensemble import RandomForestClassifier
from sklearn.model_selection import train_test_split
from sklearn.metrics import (
    accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    classification_report
)
import joblib


sys.path.append(
    os.path.dirname(
        os.path.dirname(
            os.path.abspath(__file__)
        )
    )
)

from config.config import DB_PATH
from config.config import MODEL_DIR


class InvestmentClassifier:

    def __init__(self):

        self.model = RandomForestClassifier(
            n_estimators=100,
            random_state=42
        )


    def load_data(self):

        conn = sqlite3.connect(
            DB_PATH
        )

        query = """
        SELECT *
        FROM stock_data
        """

        df = pd.read_sql(
            query,
            conn
        )

        conn.close()

        return df


    def create_features(
        self,
        df
    ):

        rows = []

        grouped = (
            df.groupby(
                "ticker"
            )
        )

        for ticker, g in grouped:

            g = (
                g
                .sort_values("date")
                .reset_index(
                    drop=True
                )
            )

            for i in range(
                90,
                len(g)-30
            ):

                future_return = (

                    (
                        g["close"]
                        .iloc[i+30]

                        -

                        g["close"]
                        .iloc[i]
                    )

                    /

                    g["close"]
                    .iloc[i]

                )

                row = {

                    "ticker":
                    ticker,

                    "recent_7":

                    g["close"]
                    .pct_change(7)
                    .iloc[i],

                    "recent_30":

                    g["close"]
                    .pct_change(30)
                    .iloc[i],

                    "current_rsi":
                    g["rsi"].iloc[i],

                    "volatility":
                    g["volatility"].iloc[i],

                    "sharpe":
                    g["sharpe_ratio"].iloc[i],

                    "ma7":
                    g["ma_7"].iloc[i],

                    "ma30":
                    g["ma_30"].iloc[i],

                    "ma90":
                    g["ma_90"].iloc[i],

                    "future_return":
                    future_return,
                    
                    "total_return":

                    (

                        g["close"].iloc[i]

                        -

                        g["close"].iloc[0]

                    )

                    /

                    g["close"].iloc[0],

                }

                rows.append(
                    row
                )

        return pd.DataFrame(
            rows
        )


    def calculate_score(
        self,
        df
    ):

        trend = (
            (
                df["ma7"]
                >
                df["ma30"]
            )
            .astype(int)
            +
            (
                df["ma30"]
                >
                df["ma90"]
            )
            .astype(int)
        )

        score = (

            df["total_return"] * 3 +

            trend * 2 +

            (100 - abs(
                50 -
                df["current_rsi"]
            )) / 10 +

            df["sharpe"] * 2 -

            df["volatility"]

        )

        return score


    def assign_labels(
        self,
        score
    ):

        high = score.quantile(
            0.70
        )

        medium = score.quantile(
            0.40
        )

        labels = []

        for s in score:

            if s >= high:

                labels.append(
                    "High"
                )

            elif s >= medium:

                labels.append(
                    "Medium"
                )

            else:

                labels.append(
                    "Low"
                )

        return labels


    def train(self):

        raw = self.load_data()

        feat = (
            self.create_features(
                raw
            )
        )
        
        feat = feat.dropna()

        feat["score"] = (
            self.calculate_score(
                feat
            )
        )

        feat["label"] = (
            self.assign_labels(
                feat["score"]
            )
        )

        X = feat.drop(

            [

                "label",

                "ticker",

                "score",

                "future_return"

            ],

            axis=1

        )

        y = feat["label"]

        X_train, X_test, y_train, y_test = (

            train_test_split(

                X,
                y,

                test_size=0.4,

                random_state=42
            )
        )

        self.model.fit(
            X_train,
            y_train
        )

        pred = self.model.predict(
            X_test
        )

        metrics = {

            "accuracy":

            accuracy_score(
                y_test,
                pred
            ),

            "precision":

            precision_score(
                y_test,
                pred,
                average="weighted",
                zero_division=0
            ),

            "recall":

            recall_score(
                y_test,
                pred,
                average="weighted",
                zero_division=0
            ),

            "f1":

            f1_score(
                y_test,
                pred,
                average="weighted",
                zero_division=0
            )
        }

        print(
            metrics
        )

        feat["prediction"] = (

            self.model.predict(
                X
            )
        )
        
        print(
            classification_report(
                y_test,
                pred,
                zero_division=0
            ))

        print(

            feat[
                [
                    "ticker",
                    "prediction",
                    "score"
                ]
            ]
        )

        os.makedirs(
            "data/models",
            exist_ok=True
        )

        joblib.dump(

            self.model,

            os.path.join(

                MODEL_DIR,

                "investment_classifier.pkl"
            )
        )

        return metrics



if __name__ == "__main__":

    clf = (
        InvestmentClassifier()
    )

    clf.train()