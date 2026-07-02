from __future__ import annotations

import os
from pathlib import Path

import joblib
import kagglehub
import numpy as np
import pandas as pd
from scipy.stats import norm
from sklearn.ensemble import HistGradientBoostingRegressor, RandomForestRegressor
from sklearn.linear_model import LinearRegression
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
from sklearn.model_selection import RandomizedSearchCV, train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.tree import DecisionTreeRegressor


ROOT_DIR = Path(__file__).resolve().parents[1]
REPORTS_DIR = ROOT_DIR / "reports"
MODELS_DIR = ROOT_DIR / "models"

DATASET_SLUG = "shubhamcodez/s-and-p-500-daily-options-data-2010-2023"
DATASET_FILE = "combined_options_data.csv"
RISK_FREE_RATE = 0.05
RANDOM_STATE = 42

NUMERIC_COLUMNS = [
    "UNDERLYING_LAST",
    "DTE",
    "C_DELTA",
    "C_GAMMA",
    "C_VEGA",
    "C_THETA",
    "C_RHO",
    "C_IV",
    "C_VOLUME",
    "C_LAST",
    "C_BID",
    "C_ASK",
    "STRIKE",
    "P_BID",
    "P_ASK",
    "P_LAST",
    "P_DELTA",
    "P_GAMMA",
    "P_VEGA",
    "P_THETA",
    "P_RHO",
    "P_IV",
    "P_VOLUME",
    "STRIKE_DISTANCE",
]

FEATURE_COLUMNS = [
    "UNDERLYING_LAST",
    "STRIKE",
    "DTE",
    "T",
    "MONEYNESS",
    "LOG_MONEYNESS",
    "STRIKE_DISTANCE",
    "P_IV",
    "P_DELTA",
    "P_GAMMA",
    "P_VEGA",
    "P_THETA",
    "P_RHO",
    "BID_ASK_SPREAD",
    "BID_ASK_SPREAD_PCT",
]

TARGET_COLUMN = "P_MARKET_PRICE"


def download_dataset() -> pd.DataFrame:
    dataset_path = kagglehub.dataset_download(DATASET_SLUG)
    csv_path = os.path.join(dataset_path, DATASET_FILE)
    return pd.read_csv(csv_path, low_memory=False)


def prepare_data(df: pd.DataFrame) -> pd.DataFrame:
    data = df.copy()

    for column in NUMERIC_COLUMNS:
        data[column] = pd.to_numeric(data[column], errors="coerce")

    data["P_MARKET_PRICE"] = (data["P_BID"] + data["P_ASK"]) / 2

    data = data[
        (data["DTE"] > 0)
        & (data["P_IV"] > 0)
        & (data["P_BID"] >= 0)
        & (data["P_ASK"] >= data["P_BID"])
        & (data["P_MARKET_PRICE"] > 0)
    ].copy()

    data = data.drop_duplicates()

    data["T"] = data["DTE"] / 365
    data["MONEYNESS"] = data["UNDERLYING_LAST"] / data["STRIKE"]
    data["LOG_MONEYNESS"] = np.log(data["UNDERLYING_LAST"] / data["STRIKE"])
    data["BID_ASK_SPREAD"] = data["P_ASK"] - data["P_BID"]
    data["BID_ASK_SPREAD_PCT"] = data["BID_ASK_SPREAD"] / data["P_MARKET_PRICE"]

    data = data[
        (data["T"] > 0)
        & (data["P_IV"] > 0)
        & (data["P_IV"] < 2)
        & (data["P_MARKET_PRICE"] > 0)
        & (data["BID_ASK_SPREAD"] >= 0)
        & (data["BID_ASK_SPREAD_PCT"] < 1)
        & (data["UNDERLYING_LAST"] > 0)
        & (data["STRIKE"] > 0)
    ].copy()

    return data[FEATURE_COLUMNS + [TARGET_COLUMN]].dropna()


def black_scholes_put(
    underlying_price: pd.Series,
    strike_price: pd.Series,
    time_to_expiration: pd.Series,
    risk_free_rate: float,
    implied_volatility: pd.Series,
) -> np.ndarray:
    s = np.asarray(underlying_price, dtype=float)
    k = np.asarray(strike_price, dtype=float)
    t = np.maximum(np.asarray(time_to_expiration, dtype=float), 1e-8)
    sigma = np.maximum(np.asarray(implied_volatility, dtype=float), 1e-8)

    d1 = (np.log(s / k) + (risk_free_rate + 0.5 * sigma**2) * t) / (
        sigma * np.sqrt(t)
    )
    d2 = d1 - sigma * np.sqrt(t)

    return k * np.exp(-risk_free_rate * t) * norm.cdf(-d2) - s * norm.cdf(-d1)


def regression_metrics(model_name: str, y_true: pd.Series, y_pred: np.ndarray) -> dict:
    non_zero_mask = y_true != 0
    mape = (
        np.mean(np.abs((y_true[non_zero_mask] - y_pred[non_zero_mask]) / y_true[non_zero_mask]))
        * 100
    )

    return {
        "Model": model_name,
        "MAE": mean_absolute_error(y_true, y_pred),
        "RMSE": np.sqrt(mean_squared_error(y_true, y_pred)),
        "R2": r2_score(y_true, y_pred),
        "MAPE (%)": mape,
    }


def train_models(
    x_train: pd.DataFrame,
    x_test: pd.DataFrame,
    y_train: pd.Series,
    y_test: pd.Series,
) -> tuple[pd.DataFrame, pd.DataFrame, RandomForestRegressor]:
    models = {
        "Linear Regression": LinearRegression(),
        "Decision Tree": DecisionTreeRegressor(random_state=RANDOM_STATE, max_depth=10),
        "Random Forest": RandomForestRegressor(
            n_estimators=50,
            max_depth=12,
            random_state=RANDOM_STATE,
            n_jobs=-1,
        ),
        "Gradient Boosting": HistGradientBoostingRegressor(
            max_iter=100,
            max_depth=10,
            random_state=RANDOM_STATE,
        ),
    }

    metrics = []
    predictions = []

    for name, model in models.items():
        print(f"Training: {name}")
        model.fit(x_train, y_train)
        y_pred = model.predict(x_test)

        metrics.append(regression_metrics(name, y_test, y_pred))
        predictions.append(
            pd.DataFrame(
                {
                    "Model": name,
                    "Real_Value": y_test.values,
                    "Predicted_Value": y_pred,
                    "Absolute_Error": np.abs(y_test.values - y_pred),
                }
            )
        )

    rf_param_dist = {
        "n_estimators": [30, 50],
        "max_depth": [8, 12],
        "min_samples_leaf": [1, 3],
    }
    rf_search = RandomizedSearchCV(
        estimator=RandomForestRegressor(random_state=RANDOM_STATE, n_jobs=-1),
        param_distributions=rf_param_dist,
        n_iter=4,
        scoring="neg_root_mean_squared_error",
        cv=2,
        random_state=RANDOM_STATE,
        n_jobs=-1,
    )

    print("Tuning: Random Forest")
    rf_search.fit(x_train, y_train)
    best_rf = rf_search.best_estimator_
    tuned_pred = best_rf.predict(x_test)
    metrics.append(regression_metrics("Random Forest Optimized", y_test, tuned_pred))

    predictions.append(
        pd.DataFrame(
            {
                "Model": "Random Forest Optimized",
                "Real_Value": y_test.values,
                "Predicted_Value": tuned_pred,
                "Absolute_Error": np.abs(y_test.values - tuned_pred),
            }
        )
    )

    return pd.DataFrame(metrics), pd.concat(predictions, ignore_index=True), best_rf


def main() -> None:
    REPORTS_DIR.mkdir(exist_ok=True)
    MODELS_DIR.mkdir(exist_ok=True)

    raw_data = download_dataset()
    model_data = prepare_data(raw_data)

    x = model_data[FEATURE_COLUMNS]
    y = model_data[TARGET_COLUMN]

    x_train, x_test, y_train, y_test = train_test_split(
        x,
        y,
        test_size=0.2,
        random_state=RANDOM_STATE,
    )

    scaler = StandardScaler()
    x_train_scaled = pd.DataFrame(
        scaler.fit_transform(x_train),
        columns=FEATURE_COLUMNS,
        index=x_train.index,
    )
    x_test_scaled = pd.DataFrame(
        scaler.transform(x_test),
        columns=FEATURE_COLUMNS,
        index=x_test.index,
    )

    metrics_df, predictions_df, best_rf = train_models(
        x_train_scaled,
        x_test_scaled,
        y_train,
        y_test,
    )

    bs_predictions = black_scholes_put(
        underlying_price=x_test["UNDERLYING_LAST"],
        strike_price=x_test["STRIKE"],
        time_to_expiration=x_test["T"],
        risk_free_rate=RISK_FREE_RATE,
        implied_volatility=x_test["P_IV"],
    )
    metrics_df = pd.concat(
        [
            metrics_df,
            pd.DataFrame([regression_metrics("Black-Scholes", y_test, bs_predictions)]),
        ],
        ignore_index=True,
    ).sort_values("RMSE")

    feature_importance_df = pd.DataFrame(
        {
            "Feature": FEATURE_COLUMNS,
            "Importance": best_rf.feature_importances_,
        }
    ).sort_values("Importance", ascending=False)

    metrics_df.to_csv(REPORTS_DIR / "model_metrics.csv", index=False)
    predictions_df.to_csv(REPORTS_DIR / "all_model_predictions.csv", index=False)
    feature_importance_df.to_csv(REPORTS_DIR / "feature_importance.csv", index=False)
    joblib.dump(best_rf, MODELS_DIR / "best_random_forest.joblib")
    joblib.dump(scaler, MODELS_DIR / "scaler.joblib")

    print("\nTraining complete.")
    print(metrics_df.round(4))


if __name__ == "__main__":
    main()
