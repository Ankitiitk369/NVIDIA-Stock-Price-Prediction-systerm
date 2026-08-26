# 📈 NVIDIA Stock Price Prediction & Time Series Forecasting System

An end-to-end quantitative financial analytics and machine learning pipeline to forecast historical and future stock price trajectories for **NVIDIA Corporation (NASDAQ: NVDA)**.

---

## 🌟 Key Features

* **Multi-Paradigm Time Series Forecasting**:
  * **Classical Statistical**: Autoregressive (AR), ARIMA(7,1,7), Auto-ARIMA (AIC Stepwise Optimization), SARIMA.
  * **Decomposable Additive Models**: Facebook Prophet (Trend, Weekly/Yearly Seasonality, Uncertainty Bands).
  * **Deep Neural Sequences**: PyTorch Recurrent Neural Networks (RNN) and Long Short-Term Memory (LSTM) with sequence sliding windows.
* **Rigorous Statistical Diagnostics**:
  * Augmented Dickey-Fuller (ADF) stationarity testing.
  * Autocorrelation (ACF) and Partial Autocorrelation (PACF) lag discovery.
  * Missing non-trading day calendar re-indexing & linear interpolation.
* **Interactive Streamlit Web Dashboard**:
  * Interactive Plotly charts, live model comparison, metric leaderboards, and multi-resolution dataset explorer.

---

## 🏆 Model Performance Benchmark (Out-of-Sample Test)

| Rank | Model Architecture | RMSE (USD) | MAE (USD) | MAPE (%) | MASE | Execution Time |
| :---: | :--- | :---: | :---: | :---: | :---: | :---: |
| 🥇 | **Recurrent Neural Network (RNN)** | **8.53** | **6.78** | **3.69%** | **2.95** | 60.86s |
| 🥈 | **LSTM Network (Deep Learning)** | **20.30** | **16.77** | **8.95%** | **7.30** | 70.78s |
| 🥉 | **Facebook Prophet** | 32.78 | 29.56 | 16.61% | 12.87 | 3.24s |
| 4 | **Autoregressive (AR) [Lags: 3,7,8,13,14]** | 36.89 | 32.66 | 18.72% | 14.22 | **0.07s** |
| 5 | **Auto-ARIMA (2, 1, 0)** | 37.02 | 32.76 | 18.76% | 14.26 | 3.46s |
| 6 | **ARIMA (7, 1, 7)** | 45.09 | 39.43 | 22.07% | 17.17 | 5.25s |
| 7 | **SARIMA (1,1,1)x(1,0,1,7)** | 45.59 | 39.82 | 22.23% | 17.34 | 1.01s |

---

## 📂 Project Structure

```text
├── dataset/
│   ├── NVDA_notebook_dataset.csv     # Exact Yahoo Finance split-adjusted daily dataset
│   ├── D1/NVDA.US_D1.csv             # Daily historical bars (1999-2024)
│   ├── H4/, H1/                      # 4-hour and 1-hour intraday datasets
│   └── M30/, M15/, M5/, W1/, MN1/    # Minute-level and macro-level bars
├── outputs/
│   ├── model_benchmark_results.csv   # Computed evaluation metrics table
│   ├── lstm_model.pt                 # Trained PyTorch LSTM weights
│   ├── rnn_model.pt                  # Trained PyTorch RNN weights
│   └── plots/                        # Generated high-resolution forecast charts
├── run_pipeline.py                   # Automated end-to-end Python pipeline
├── app.py                            # Streamlit interactive web dashboard
├── requirements.txt                  # Python dependencies
└── README.md                         # Project documentation
```

---

## 🚀 Quickstart Guide

### 1. Install Dependencies
```bash
pip install -r requirements.txt
```

### 2. Run the Complete Forecasting Pipeline
```bash
python run_pipeline.py
```

### 3. Launch the Interactive Dashboard
```bash
python -m streamlit run app.py
```
Open **`http://localhost:8501`** (or designated port) in your web browser.

---

## 📊 Visualizations

All forecast plots are automatically exported to `outputs/plots/`:
* `06_all_models_comparison.png` — Combined multi-model forecast overlay against ground truth.
* `05_dl_lstm_rnn.png` — Deep learning RNN and LSTM predicted trajectories.
* `07_model_metrics_barchart.png` — Side-by-side error metric comparisons.
