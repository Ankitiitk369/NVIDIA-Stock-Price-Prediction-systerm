"""
NVIDIA Stock Price Prediction & Time Series Forecasting Pipeline
Executed using the exact Notebook Dataset (NVDA_notebook_dataset.csv)
Spanning 2010 to Present (Split-Adjusted Prices)

Models:
1. Autoregressive Model (AR) with selected lags [3, 7, 8, 13, 14]
2. ARIMA (7, 1, 7)
3. Auto-ARIMA (pmdarima AIC stepwise selection)
4. SARIMA (Seasonal ARIMA)
5. Facebook Prophet
6. Recurrent Neural Network (RNN in PyTorch)
7. Long Short-Term Memory Network (LSTM in PyTorch)
8. Comprehensive Metrics (RMSE, MAE, MAPE, MASE) and Benchmark
"""

import os
import sys
if sys.stdout.encoding != 'utf-8':
    try:
        sys.stdout.reconfigure(encoding='utf-8')
    except Exception:
        pass
import time
import warnings
warnings.filterwarnings('ignore')

import numpy as np
import pandas as pd
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import seaborn as sns

from sklearn.preprocessing import MinMaxScaler
from sklearn.metrics import mean_squared_error, mean_absolute_error
from statsmodels.tsa.stattools import adfuller
from statsmodels.tsa.ar_model import AutoReg
from statsmodels.tsa.arima.model import ARIMA
import pmdarima as pm
from prophet import Prophet

import torch
import torch.nn as nn
from torch.utils.data import DataLoader, TensorDataset

# Ensure output directories exist
os.makedirs("outputs", exist_ok=True)
os.makedirs("outputs/plots", exist_ok=True)

print("=" * 80)
print("🚀 RUNNING PIPELINE WITH EXACT NOTEBOOK DATASET (2010 - PRESENT)")
print("=" * 80)

# ---------------------------------------------------------
# STEP 1: DATA LOADING & PREPROCESSING
# ---------------------------------------------------------
print("\n[STEP 1/8] Loading and Preprocessing Notebook Dataset...")

notebook_csv = os.path.join("dataset", "NVDA_notebook_dataset.csv")

if os.path.exists(notebook_csv):
    try:
        df_raw = pd.read_csv(notebook_csv, header=[0, 1], index_col=0)
        df_close = df_raw['Close']['NVDA'] if ('Close', 'NVDA') in df_raw.columns else df_raw.iloc[:, 0]
    except Exception:
        df_raw = pd.read_csv(notebook_csv, skiprows=2, index_col=0)
        df_close = df_raw.iloc[:, 0]
    
    df = pd.DataFrame({'Close': df_close.values}, index=pd.to_datetime(df_close.index))
    df.sort_index(inplace=True)
    print(f"Successfully loaded {len(df)} trading records from {notebook_csv}")
    print(f"Date Range: {df.index.min().date()} to {df.index.max().date()}")
else:
    raise FileNotFoundError(f"Notebook dataset not found at {notebook_csv}")

# Reindexing to full continuous calendar days (handling non-trading days/weekends)
full_date_range = pd.date_range(start=df.index.min(), end=df.index.max(), freq='D')
df_resampled = df.reindex(full_date_range)
missing_before = df_resampled['Close'].isnull().sum()
missing_pct = (missing_before / len(df_resampled)) * 100

# Linear interpolation as performed in notebook
df_resampled['Close'] = df_resampled['Close'].interpolate(method='linear').bfill().ffill()
df_clean = df_resampled.copy()

print(f"Total calendar days: {len(df_clean)} | Interpolated non-trading days: {missing_before} ({missing_pct:.1f}%)")

# Stationarity ADF Test
def test_stationarity(series, name="Series"):
    res = adfuller(series.dropna())
    print(f"--- ADF Test for {name} ---")
    print(f"  ADF Statistic: {res[0]:.4f}")
    print(f"  p-value: {res[1]:.4e}")
    is_stat = res[1] <= 0.05
    print(f"  Status: {'STATIONARY (p <= 0.05)' if is_stat else 'NON-STATIONARY (p > 0.05)'}")
    return res[1]

p_val_raw = test_stationarity(df_clean['Close'], "Raw Close Price")
df_clean['diff'] = df_clean['Close'].diff().fillna(0)
p_val_diff = test_stationarity(df_clean['diff'], "1st Differenced Series")

# Train / Test split (90% Train, 10% Test - exactly as notebook)
split_idx = int(len(df_clean) * 0.90)
train_df = df_clean.iloc[:split_idx].copy()
test_df = df_clean.iloc[split_idx:].copy()

print(f"\nDataset Split (90% / 10%):")
print(f"  Train Set : {len(train_df)} days ({train_df.index.min().date()} to {train_df.index.max().date()})")
print(f"  Test Set  : {len(test_df)} days ({test_df.index.min().date()} to {test_df.index.max().date()})")

# Evaluation metrics helper
def calc_metrics(actual, pred):
    actual = np.array(actual).flatten()
    pred = np.array(pred).flatten()
    mae = mean_absolute_error(actual, pred)
    mse = mean_squared_error(actual, pred)
    rmse = np.sqrt(mse)
    mape = np.mean(np.abs((actual - pred) / (actual + 1e-8))) * 100
    diff_actual = np.abs(np.diff(actual))
    mase = mae / (np.mean(diff_actual) + 1e-8)
    return {"MAE": mae, "RMSE": rmse, "MAPE": mape, "MASE": mase}

results_summary = []

# ---------------------------------------------------------
# STEP 2: AUTOREGRESSIVE MODEL (AR)
# ---------------------------------------------------------
print("\n[STEP 2/8] Training Autoregressive (AR) Model with notebook selected lags [3, 7, 8, 13, 14]...")
t0 = time.time()
selected_lags = [3, 7, 8, 13, 14]
ar_model = AutoReg(train_df['diff'].dropna(), lags=selected_lags)
ar_fit = ar_model.fit()

forecast_diff_ar = ar_fit.predict(start=len(train_df['diff'].dropna()), end=len(train_df['diff'].dropna()) + len(test_df) - 1, dynamic=False)
ar_pred = train_df['Close'].iloc[-1] + forecast_diff_ar.cumsum().values
ar_metrics = calc_metrics(test_df['Close'], ar_pred)
ar_time = time.time() - t0
ar_metrics['Model'] = 'AR (Lags: 3,7,8,13,14)'
ar_metrics['Time (s)'] = round(ar_time, 2)
results_summary.append(ar_metrics)
print(f"AR Model completed in {ar_time:.2f}s | RMSE: {ar_metrics['RMSE']:.2f} | MAE: {ar_metrics['MAE']:.2f}")

plt.figure(figsize=(12, 6))
plt.plot(train_df.index[-150:], train_df['Close'].iloc[-150:], label='Historical Train Price', color='#1f77b4')
plt.plot(test_df.index, test_df['Close'], label='Actual Test Price', color='#2ca02c')
plt.plot(test_df.index, ar_pred, label='AR Prediction', color='#d62728', linestyle='--')
plt.title('NVIDIA Stock Price Prediction - Autoregressive (AR) Model', fontsize=14, fontweight='bold')
plt.xlabel('Date')
plt.ylabel('Price (USD)')
plt.legend()
plt.grid(True, alpha=0.3)
plt.savefig('outputs/plots/01_ar_model.png', dpi=200, bbox_inches='tight')
plt.close()

# ---------------------------------------------------------
# STEP 3: ARIMA MODEL (7,1,7)
# ---------------------------------------------------------
print("\n[STEP 3/8] Training ARIMA (7,1,7) Model...")
t0 = time.time()
arima_model = ARIMA(train_df['Close'], order=(7, 1, 7))
arima_fit = arima_model.fit()

arima_pred = arima_fit.forecast(steps=len(test_df)).values
arima_metrics = calc_metrics(test_df['Close'], arima_pred)
arima_time = time.time() - t0
arima_metrics['Model'] = 'ARIMA (7,1,7)'
arima_metrics['Time (s)'] = round(arima_time, 2)
results_summary.append(arima_metrics)
print(f"ARIMA completed in {arima_time:.2f}s | RMSE: {arima_metrics['RMSE']:.2f} | MAE: {arima_metrics['MAE']:.2f}")

plt.figure(figsize=(12, 6))
plt.plot(train_df.index[-150:], train_df['Close'].iloc[-150:], label='Historical Train Price', color='#1f77b4')
plt.plot(test_df.index, test_df['Close'], label='Actual Test Price', color='#2ca02c')
plt.plot(test_df.index, arima_pred, label='ARIMA (7,1,7) Forecast', color='#ff7f0e', linestyle='--')
plt.title('NVIDIA Stock Price Prediction - ARIMA(7,1,7)', fontsize=14, fontweight='bold')
plt.xlabel('Date')
plt.ylabel('Price (USD)')
plt.legend()
plt.grid(True, alpha=0.3)
plt.savefig('outputs/plots/02_arima_model.png', dpi=200, bbox_inches='tight')
plt.close()

# ---------------------------------------------------------
# STEP 4: AUTO-ARIMA (PMDARIMA)
# ---------------------------------------------------------
print("\n[STEP 4/8] Running Auto-ARIMA Stepwise Model Selection...")
t0 = time.time()
auto_arima_model = pm.auto_arima(
    train_df['Close'],
    start_p=1, start_q=1,
    max_p=5, max_q=5,
    d=1,
    seasonal=False,
    stepwise=True,
    suppress_warnings=True,
    error_action='ignore',
    trace=False
)
best_order = auto_arima_model.order
auto_arima_pred = auto_arima_model.predict(n_periods=len(test_df)).values
auto_arima_metrics = calc_metrics(test_df['Close'], auto_arima_pred)
auto_arima_time = time.time() - t0
auto_arima_metrics['Model'] = f'Auto-ARIMA {best_order}'
auto_arima_metrics['Time (s)'] = round(auto_arima_time, 2)
results_summary.append(auto_arima_metrics)
print(f"Auto-ARIMA best order: {best_order} in {auto_arima_time:.2f}s | RMSE: {auto_arima_metrics['RMSE']:.2f} | MAE: {auto_arima_metrics['MAE']:.2f}")

plt.figure(figsize=(12, 6))
plt.plot(train_df.index[-150:], train_df['Close'].iloc[-150:], label='Historical Train Price', color='#1f77b4')
plt.plot(test_df.index, test_df['Close'], label='Actual Test Price', color='#2ca02c')
plt.plot(test_df.index, auto_arima_pred, label=f'Auto-ARIMA {best_order}', color='#9467bd', linestyle='--')
plt.title(f'NVIDIA Stock Price Prediction - Auto-ARIMA {best_order}', fontsize=14, fontweight='bold')
plt.xlabel('Date')
plt.ylabel('Price (USD)')
plt.legend()
plt.grid(True, alpha=0.3)
plt.savefig('outputs/plots/03_auto_arima_model.png', dpi=200, bbox_inches='tight')
plt.close()

# ---------------------------------------------------------
# STEP 5: SARIMA MODEL
# ---------------------------------------------------------
print("\n[STEP 5/8] Training SARIMA Model...")
t0 = time.time()
sarima_model = ARIMA(train_df['Close'], order=(1, 1, 1), seasonal_order=(1, 0, 1, 7))
sarima_fit = sarima_model.fit()
sarima_pred = sarima_fit.forecast(steps=len(test_df)).values
sarima_metrics = calc_metrics(test_df['Close'], sarima_pred)
sarima_time = time.time() - t0
sarima_metrics['Model'] = 'SARIMA (1,1,1)x(1,0,1,7)'
sarima_metrics['Time (s)'] = round(sarima_time, 2)
results_summary.append(sarima_metrics)
print(f"SARIMA completed in {sarima_time:.2f}s | RMSE: {sarima_metrics['RMSE']:.2f} | MAE: {sarima_metrics['MAE']:.2f}")

# ---------------------------------------------------------
# STEP 6: FACEBOOK PROPHET
# ---------------------------------------------------------
print("\n[STEP 6/8] Training Facebook Prophet Model...")
t0 = time.time()
prophet_df = train_df.reset_index()[['index', 'Close']].rename(columns={'index': 'ds', 'Close': 'y'})
m = Prophet(daily_seasonality=True, yearly_seasonality=True, weekly_seasonality=True)
m.fit(prophet_df)

future = m.make_future_dataframe(periods=len(test_df), freq='D')
forecast_prophet = m.predict(future)
prophet_pred = forecast_prophet['yhat'].iloc[-len(test_df):].values
prophet_metrics = calc_metrics(test_df['Close'], prophet_pred)
prophet_time = time.time() - t0
prophet_metrics['Model'] = 'Facebook Prophet'
prophet_metrics['Time (s)'] = round(prophet_time, 2)
results_summary.append(prophet_metrics)
print(f"Prophet completed in {prophet_time:.2f}s | RMSE: {prophet_metrics['RMSE']:.2f} | MAE: {prophet_metrics['MAE']:.2f}")

plt.figure(figsize=(12, 6))
plt.plot(train_df.index[-150:], train_df['Close'].iloc[-150:], label='Historical Train Price', color='#1f77b4')
plt.plot(test_df.index, test_df['Close'], label='Actual Test Price', color='#2ca02c')
plt.plot(test_df.index, prophet_pred, label='Prophet Forecast', color='#8c564b', linestyle='--')
plt.fill_between(test_df.index, 
                 forecast_prophet['yhat_lower'].iloc[-len(test_df):].values, 
                 forecast_prophet['yhat_upper'].iloc[-len(test_df):].values, 
                 color='#8c564b', alpha=0.2, label='Prophet Uncertainty Interval')
plt.title('NVIDIA Stock Price Prediction - Facebook Prophet', fontsize=14, fontweight='bold')
plt.xlabel('Date')
plt.ylabel('Price (USD)')
plt.legend()
plt.grid(True, alpha=0.3)
plt.savefig('outputs/plots/04_prophet_model.png', dpi=200, bbox_inches='tight')
plt.close()

# ---------------------------------------------------------
# STEP 7: DEEP LEARNING (RNN & LSTM IN PYTORCH)
# ---------------------------------------------------------
print("\n[STEP 7/8] Training Deep Learning Models (RNN & LSTM in PyTorch)...")
seq_len = 60
scaler = MinMaxScaler(feature_range=(0, 1))

train_vals = train_df['Close'].values.reshape(-1, 1)
test_vals = test_df['Close'].values.reshape(-1, 1)

train_scaled = scaler.fit_transform(train_vals)
test_scaled = scaler.transform(test_vals)

def create_sequences(data, seq_length):
    xs, ys = [], []
    for i in range(len(data) - seq_length):
        xs.append(data[i:i+seq_length])
        ys.append(data[i+seq_length])
    return np.array(xs), np.array(ys)

X_train_dl, y_train_dl = create_sequences(train_scaled, seq_len)

# Full sequence for test generation (includes trailing train samples for sliding window)
full_scaled = np.vstack((train_scaled[-seq_len:], test_scaled))
X_test_dl, y_test_dl = create_sequences(full_scaled, seq_len)

train_dataset = TensorDataset(torch.tensor(X_train_dl, dtype=torch.float32), torch.tensor(y_train_dl, dtype=torch.float32))
train_loader = DataLoader(train_dataset, batch_size=64, shuffle=True)

# 7A: Simple RNN Model
class RNNModel(nn.Module):
    def __init__(self, input_size=1, hidden_size=64, num_layers=2):
        super().__init__()
        self.rnn = nn.RNN(input_size, hidden_size, num_layers, batch_first=True)
        self.fc = nn.Linear(hidden_size, 1)
        
    def forward(self, x):
        out, _ = self.rnn(x)
        out = self.fc(out[:, -1, :])
        return out

t0 = time.time()
rnn_model = RNNModel()
criterion = nn.MSELoss()
optimizer = torch.optim.Adam(rnn_model.parameters(), lr=0.005)

rnn_model.train()
for epoch in range(35):
    for batch_x, batch_y in train_loader:
        optimizer.zero_grad()
        loss = criterion(rnn_model(batch_x), batch_y)
        loss.backward()
        optimizer.step()

rnn_model.eval()
with torch.no_grad():
    rnn_test_pred_scaled = rnn_model(torch.tensor(X_test_dl, dtype=torch.float32)).numpy()
rnn_pred = scaler.inverse_transform(rnn_test_pred_scaled).flatten()
rnn_metrics = calc_metrics(test_df['Close'].values, rnn_pred)
rnn_time = time.time() - t0
rnn_metrics['Model'] = 'Recurrent Neural Network (RNN)'
rnn_metrics['Time (s)'] = round(rnn_time, 2)
results_summary.append(rnn_metrics)
print(f"RNN completed in {rnn_time:.2f}s | RMSE: {rnn_metrics['RMSE']:.2f} | MAE: {rnn_metrics['MAE']:.2f}")

# 7B: LSTM Model
class LSTMModel(nn.Module):
    def __init__(self, input_size=1, hidden_size=64, num_layers=2):
        super().__init__()
        self.lstm = nn.LSTM(input_size, hidden_size, num_layers, batch_first=True, dropout=0.2)
        self.fc = nn.Linear(hidden_size, 1)
        
    def forward(self, x):
        out, _ = self.lstm(x)
        out = self.fc(out[:, -1, :])
        return out

t0 = time.time()
lstm_model = LSTMModel()
optimizer = torch.optim.Adam(lstm_model.parameters(), lr=0.003)

lstm_model.train()
for epoch in range(35):
    for batch_x, batch_y in train_loader:
        optimizer.zero_grad()
        loss = criterion(lstm_model(batch_x), batch_y)
        loss.backward()
        optimizer.step()

lstm_model.eval()
with torch.no_grad():
    lstm_test_pred_scaled = lstm_model(torch.tensor(X_test_dl, dtype=torch.float32)).numpy()
lstm_pred = scaler.inverse_transform(lstm_test_pred_scaled).flatten()
lstm_metrics = calc_metrics(test_df['Close'].values, lstm_pred)
lstm_time = time.time() - t0
lstm_metrics['Model'] = 'LSTM Network (Deep Learning)'
lstm_metrics['Time (s)'] = round(lstm_time, 2)
results_summary.append(lstm_metrics)
print(f"LSTM completed in {lstm_time:.2f}s | RMSE: {lstm_metrics['RMSE']:.2f} | MAE: {lstm_metrics['MAE']:.2f}")

# Save Deep Learning plot
plt.figure(figsize=(14, 7))
plt.plot(test_df.index, test_df['Close'], label='Actual NVIDIA Price', color='#2ca02c', linewidth=2)
plt.plot(test_df.index, rnn_pred, label='RNN Prediction', color='#e377c2', linestyle='--')
plt.plot(test_df.index, lstm_pred, label='LSTM Prediction', color='#17becf', linewidth=2)
plt.title('NVIDIA Stock Price Prediction - Deep Learning (RNN vs LSTM)', fontsize=14, fontweight='bold')
plt.xlabel('Date')
plt.ylabel('Price (USD)')
plt.legend()
plt.grid(True, alpha=0.3)
plt.savefig('outputs/plots/05_dl_lstm_rnn.png', dpi=200, bbox_inches='tight')
plt.close()

# ---------------------------------------------------------
# STEP 8: COMPREHENSIVE BENCHMARK & COMPARISON
# ---------------------------------------------------------
print("\n[STEP 8/8] Generating Benchmark Summary & Comparative Visualizations...")

summary_df = pd.DataFrame(results_summary)
summary_df = summary_df[['Model', 'RMSE', 'MAE', 'MAPE', 'MASE', 'Time (s)']].sort_values(by='RMSE')
summary_df.to_csv("outputs/model_benchmark_results.csv", index=False)

print("\n" + "=" * 80)
print("📊 MODEL PERFORMANCE BENCHMARK COMPARISON (EXACT NOTEBOOK DATASET)")
print("=" * 80)
print(summary_df.to_string(index=False))
print("=" * 80)

# Multi-model Comparison Plot
plt.figure(figsize=(16, 8))
plt.plot(test_df.index, test_df['Close'], label='Actual NVDA Stock Price', color='black', linewidth=2.5)
plt.plot(test_df.index, ar_pred, label='AR', linestyle=':', alpha=0.8)
plt.plot(test_df.index, arima_pred, label='ARIMA (7,1,7)', linestyle='-.', alpha=0.8)
plt.plot(test_df.index, auto_arima_pred, label=f'Auto-ARIMA {best_order}', linestyle='--', alpha=0.8)
plt.plot(test_df.index, prophet_pred, label='Prophet', linestyle='--', alpha=0.8)
plt.plot(test_df.index, rnn_pred, label='RNN', linestyle='-', alpha=0.8)
plt.plot(test_df.index, lstm_pred, label='LSTM (Deep Learning)', color='#d62728', linewidth=2)

plt.title('All Models Comparison: NVIDIA Stock Price Prediction (Notebook Dataset)', fontsize=16, fontweight='bold')
plt.xlabel('Date', fontsize=12)
plt.ylabel('Price (USD)', fontsize=12)
plt.legend(loc='upper left', fontsize=10)
plt.grid(True, alpha=0.3)
plt.savefig('outputs/plots/06_all_models_comparison.png', dpi=200, bbox_inches='tight')
plt.close()

# Save Metrics Bar Chart
fig, ax = plt.subplots(1, 2, figsize=(16, 6))
sns.barplot(data=summary_df, x='RMSE', y='Model', palette='viridis', ax=ax[0])
ax[0].set_title('Root Mean Squared Error (RMSE) - Lower is Better', fontweight='bold')
ax[0].set_xlabel('RMSE')

sns.barplot(data=summary_df, x='MAE', y='Model', palette='mako', ax=ax[1])
ax[1].set_title('Mean Absolute Error (MAE) - Lower is Better', fontweight='bold')
ax[1].set_xlabel('MAE')

plt.tight_layout()
plt.savefig('outputs/plots/07_model_metrics_barchart.png', dpi=200, bbox_inches='tight')
plt.close()

# Save models
torch.save(lstm_model.state_dict(), "outputs/lstm_model.pt")
torch.save(rnn_model.state_dict(), "outputs/rnn_model.pt")

print("\n✨ Pipeline execution complete! All plots, models, and benchmark CSV saved to 'outputs/' directory.")
