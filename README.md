# S&P 500 put option pricing with machine learning and comparison against the Black-Scholes model.

This project estimates S&P 500 put option prices using machine learning models and compares their performance against the classical Black-Scholes pricing model.

The project uses daily S&P 500 options data from Kaggle, prepares option-specific features, trains several regression models, evaluates them against market mid-prices, and compares the results with the Black-Scholes formula.

## Project Highlights

- Downloads S&P 500 options data from Kaggle via `kagglehub`
- Cleans raw option quotes and filters invalid market data
- Engineers financial features such as time to expiration, moneyness, log-moneyness, and bid-ask spread
- Trains and compares:
  - Linear Regression
  - Decision Tree
  - Random Forest
  - Histogram Gradient Boosting
  - Black-Scholes benchmark
- Saves model metrics and prediction outputs for analysis
- Includes the original exploratory Jupyter notebook

## Repository Structure

```text
.
├── notebooks/
│   └── full_project.ipynb
├── src/
│   └── train.py
├── LICENSE
├── README.md
└── requirements.txt

## Dataset

Dataset: [S&P 500 Daily Options Data 2010-2023](https://www.kaggle.com/datasets/shubhamcodez/s-and-p-500-daily-options-data-2010-2023)

The data is downloaded automatically with `kagglehub`. Large raw and processed CSV files are intentionally excluded from Git.

## Setup

```bash
python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
```

If Kaggle asks for authentication, configure your Kaggle credentials first.

## Run

```bash
python src/train.py
```

Outputs are saved to:

```text
reports/model_metrics.csv
reports/all_model_predictions.csv
reports/feature_importance.csv
models/best_random_forest.joblib
models/scaler.joblib
```

## Main Features

The model uses these features:

- underlying asset price
- strike price
- days to expiration
- time to expiration in years
- moneyness
- log-moneyness
- strike distance
- implied volatility
- put Greeks
- bid-ask spread

Target variable:

- put option market mid-price, calculated as `(P_BID + P_ASK) / 2`

## Evaluation Metrics

Models are compared using:

- MAE
- RMSE
- R2
- MAPE

## Notes

This project is educational and should not be used as financial advice or as a trading system.
