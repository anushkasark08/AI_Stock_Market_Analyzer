import sqlite3
import pandas as pd
import matplotlib.pyplot as plt
import joblib

import os
import sys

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

class AIPredictionChatbot:

    def __init__(self):

        self.conn = sqlite3.connect(
            DB_PATH
        )

        self.classifier = joblib.load(

            os.path.join(

                MODEL_DIR,

                "investment_classifier.pkl"

            )

        )


    def get_stock_history(
        self,
        ticker
    ):

        q = """
        SELECT *
        FROM stock_data
        WHERE ticker=?
        ORDER BY date
        """

        return pd.read_sql(
            q,
            self.conn,
            params=[ticker]
        )


    def plot_stock(
        self,
        ticker
    ):

        df = self.get_stock_history(
            ticker
        )

        plt.figure(
            figsize=(8,4)
        )

        plt.plot(
            df["date"],
            df["close"]
        )

        plt.title(
            f"{ticker} Price"
        )

        plt.xticks(
            rotation=45
        )

        plt.tight_layout()

        plt.show()

    def get_recommendations(self):

        query = """
        SELECT
            ticker,
            date,
            close,
            rsi,
            volatility,
            sharpe_ratio,
            ma_7,
            ma_30,
            ma_90

        FROM stock_data
        """

        df = pd.read_sql(
            query,
            self.conn
        )

        # align with training feature engineering:
        # - recent_7/recent_30: percent change vs close shifted by 7/30 days
        # - total_return: cumulative return vs first close
        df = df.sort_values(["ticker", "date"]).copy()
        df["close_shift_7"] = df.groupby("ticker")["close"].shift(7)
        df["close_shift_30"] = df.groupby("ticker")["close"].shift(30)

        first_close = df.groupby("ticker")["close"].first().to_dict()

        latest = (
            df
            .groupby("ticker")
            .tail(1)
            .copy()
        )

        # attach helper cols
        latest["close_shift_7"] = latest["close_shift_7"]
        latest["close_shift_30"] = latest["close_shift_30"]
        latest["first_close"] = latest["ticker"].map(first_close)

        # drop tickers without enough history to compute recent_7/recent_30
        latest = latest.dropna(subset=["close_shift_7", "close_shift_30", "first_close"])

        X = pd.DataFrame({

            "recent_7": (
                latest["close"] / latest["close_shift_7"] - 1
            ).values,

            "recent_30": (
                latest["close"] / latest["close_shift_30"] - 1
            ).values,

            "total_return": (
                latest["close"] / latest["first_close"] - 1
            ).values,

            "current_rsi": latest["rsi"].values,

            "volatility": latest["volatility"].values,

            "sharpe": latest["sharpe_ratio"].values,

            "ma7": latest["ma_7"].values,

            "ma30": latest["ma_30"].values,

            "ma90": latest["ma_90"].values,

        })


        X = X[

            [

                "recent_7",

                "recent_30",

                "current_rsi",

                "volatility",

                "sharpe",

                "ma7",

                "ma30",

                "ma90",

                "total_return"

            ]

        ]

        # print("\nPrediction features:")
        # print(X)

        # print("\nModel expected:")
        # print(self.classifier.feature_names_in_)
        
        pred = self.classifier.predict(X)

        proba = self.classifier.predict_proba(X)

        # print("\nProbabilities:")
        # print(

        #     pd.DataFrame(

        #         proba,

        #         columns=
        #         self.classifier.classes_

        #     )

        # )

        latest[
            "prediction"
        ] = pred

        return latest[
            [
                "ticker",
                "prediction"
            ]
        ]
    
    def answer(
        self,
        query
    ):

        q = query.lower()

        # latest price
        if "price" in q:

            ticker = (
                query
                .split()[-1]
                .upper()
            )

            df = self.get_stock_history(
                ticker
            )

            if df.empty:

                return (
                    "Ticker not found"
                )
                
            latest = df.iloc[-1]

            return (

                f"{ticker}\n"

                f"Close: "
                f"{latest['close']:.2f}\n"

                f"RSI: "
                f"{latest['rsi']:.2f}\n"

                f"Volatility: "
                f"{latest['volatility']:.2f}"
            )


        # chart
        elif "plot" in q:

            ticker = (
                query
                .split()[-1]
                .upper()
            )

            self.plot_stock(
                ticker
            )

            return "Chart shown"


        # recommendation
        elif (

            "recommend"
            in q

            or

            "investment"
            in q

        ):

            rec = (
                self.get_recommendations()
            )

            out = []

            for _, row in (

                rec.iterrows()

            ):

                out.append(

                    f"{row['ticker']}: "

                    f"{row['prediction']}"

                )

            return "\n".join(
                out
            )


        elif "help" in q:

            return """

            Commands:

            price AAPL
            plot TSLA
            recommend
            exit

            """


        return (
            "Unknown query"
        )



if __name__ == "__main__":

    bot = (
        AIPredictionChatbot()
    )
    print("""

    Commands:

    price AAPL
    plot TSLA
    recommend
    help
    exit

    """)
    while True:

        q = input(
            "\nAsk: "
        )

        if q == "exit":

            break

        print(

            bot.answer(
                q
            )
        )