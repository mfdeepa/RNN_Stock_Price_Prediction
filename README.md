# Stock Price Prediction Using Recurrent Neural Networks (RNN)

## Objective

The objective of this assignment is to predict stock prices using historical data from four technology companies: **IBM (IBM)**, **Google (GOOGL)**, **Amazon (AMZN)**, and **Microsoft (MSFT)**.

We use these four companies because they belong to the same sector — **Technology** — and there is a strong belief that their stock prices are somewhat related and co-influencing each other in the market. Using data from all four companies may improve the performance of the model, as this way we can capture the broader market sentiment.

## Problem Statement

> *Given the stock prices of Amazon, Google, IBM, and Microsoft for a set number of days, predict the stock price of these companies after that window.*

The core challenge is to determine how many days of historical stock price data are required to accurately predict the stock price after that window, and to build an RNN model that achieves this with good accuracy.

---

## Business Value

Stock price modelling and prediction are extremely important in the economy and financial markets. Understanding how stock prices behave gives valuable insights into:

- Which products and companies are performing well or struggling
- How to position investments for maximum returns
- Risk analysis and portfolio management decisions

Building a model that can analyse prices and predict them to a level of accuracy helps investors, analysts, and risk professionals make informed decisions — knowing which stocks are likely to go up or down, whether to buy or sell, and when to act.

Stock market data lends itself very well to **Recurrent Neural Networks (RNNs)** due to its inherently sequential nature: each day's price depends on the history of past prices.

---

## Dataset

| Property | Details |
|----------|---------|
| Source | NYSE (New York Stock Exchange) and NASDAQ |
| Period | January 1, 2006 – January 1, 2018 |
| Companies | IBM, GOOGL (Google), AMZN (Amazon), MSFT (Microsoft) |
| Records | 3,019 trading days per company |
| Files | 4 CSV files — one per company |

**Features (same columns in all four files):**

| Column | Description |
|--------|-------------|
| `Date` | Date on which the values were recorded |
| `Open` | Stock price when the market opens on that date |
| `High` | Highest stock price achieved during the trading day |
| `Low` | Lowest stock price achieved during the trading day |
| `Close` | Stock price when the market closes on that date |
| `Volume` | Total number of shares traded on that date |
| `Name` | Official ticker name of the stock |

**Combined merged dataset:** 20 numeric features (4 companies × 5 columns: Open, High, Low, Close, Volume) + Date index.

---

## Project Structure

```
dl/
├── RNN_Stock_Price_Prediction_DeepaAgg.ipynb   # Main notebook
├── README.md                                    # This file
└── RNN_Stocks_Data/
    ├── AMZN_stocks_data.csv
    ├── GOOGL_stocks_data.csv
    ├── IBM_stocks_data.csv
    └── MSFT_stocks_data.csv
```

---

## Methodology

### 1. Data Loading & Aggregation
- Loaded four CSV files and merged them on `Date` using an inner join
- Renamed columns with ticker prefixes (e.g., `AMZN_Open`, `GOOGL_Close`)
- Dropped the `Name` column (redundant after renaming)
- Handled 1 missing row in IBM data

### 2. Exploratory Data Analysis
- Volume frequency distributions (histogram per company) — right-skewed patterns observed
- Volume variation over time (time-series plots per company)
- Feature correlation heatmap — strong cross-company price correlations (r > 0.95) confirmed

### 3. Data Preprocessing
- **Window Size Selection:** Rolling averages (5-day, 21-day, 63-day) analysed to find meaningful cycle lengths; **30 trading days (≈ 1 month)** chosen
- **Windowing:** Sliding window of 30 days, step size 1 — generates overlapping sequences
- **Target:** Closing price of AMZN on the day immediately after the window
- **Train/Test Split:** 80/20 chronological split — 2,390 training / 598 test samples
- **Scaling:** MinMaxScaler per feature (fit on training data only to prevent data leakage)

Final input shape: `(samples, 30 timesteps, 20 features)`

### 4. Models

#### Section 2 — Simple RNN (Baseline)
- Architecture: `SimpleRNN(64) → Dropout(0.2) → Dense(1)`
- Hyperparameter grid search: units ∈ {32, 64}, layers ∈ {1, 2}, dropout ∈ {0.2, 0.3}, lr ∈ {0.001, 0.0005}
- Best config: 64 units, 1 layer, dropout=0.2, lr=0.001

#### Section 2 — Advanced RNN (LSTM)
- Architecture: `LSTM(64) → Dropout(0.2) → Dense(1)`
- Same hyperparameter search space as SimpleRNN
- EarlyStopping (patience=5) to prevent overfitting
- Best config: 64 units, 1 layer, dropout=0.2, lr=0.001

#### Section 3 — Multi-Target Prediction (Optional)
- Extend the model to predict closing prices for all four companies simultaneously
- Output layer: `Dense(4)` with separate scalers per target

---

## Results (Single Target — AMZN Closing Price)

| Model | MSE | MAE | R² Score |
|-------|-----|-----|----------|
| Simple RNN | 5,072.67 | $56.36 | 0.84 |
| LSTM (Advanced RNN) | 4,115.98 | $46.80 | **0.87** |

**LSTM outperforms SimpleRNN by ~18% on MSE**, achieving an R² of 0.87 — meaning the model explains 87% of the variance in AMZN closing prices.

---

## Key Findings

- Using stock data from all four technology companies captures broader market sentiment and improves predictive accuracy
- A 30-day window (one trading month) captures meaningful temporal patterns driven by monthly earnings cycles and investor rebalancing
- LSTM's gating mechanism better handles long-range dependencies compared to SimpleRNN's vanishing gradient limitation
- Dropout regularization prevents overfitting without sacrificing predictive accuracy

---

## Dependencies

```
numpy
pandas
matplotlib
seaborn
scikit-learn
tensorflow >= 2.x
```

Install with:
```bash
pip install numpy pandas matplotlib seaborn scikit-learn tensorflow
```

---

## How to Run

1. Place the four CSV files in the path specified in `file_list` inside the notebook
2. Open `RNN_Stock_Price_Prediction_DeepaAgg.ipynb` in Jupyter
3. Run all cells sequentially (Kernel → Restart & Run All)

---

## Future Improvements

- Fully implement multi-target prediction (all four companies simultaneously)
- Add macroeconomic indicators (interest rates, inflation, VIX index)
- Incorporate financial news sentiment as additional features
- Try Bidirectional LSTM or Transformer-based attention architectures
- Implement walk-forward validation for more realistic backtesting
