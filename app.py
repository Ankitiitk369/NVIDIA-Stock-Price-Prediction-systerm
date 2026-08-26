import streamlit as st
import pandas as pd
import numpy as np
import plotly.graph_objects as go
import plotly.express as px
import os

st.set_page_config(
    page_title="NVIDIA Stock Price Prediction & Forecasting",
    page_icon="📈",
    layout="wide",
    initial_sidebar_state="expanded"
)

# Custom Styling
st.markdown("""
<style>
    .main-header {
        font-size: 2.2rem;
        font-weight: 700;
        color: #76B900;
        margin-bottom: 0px;
    }
    .sub-header {
        font-size: 1.1rem;
        color: #888888;
        margin-bottom: 25px;
    }
    .metric-card {
        background-color: #1E1E1E;
        border-radius: 10px;
        padding: 15px;
        border-left: 5px solid #76B900;
    }
</style>
""", unsafe_allow_html=True)

st.markdown('<div class="main-header">📈 NVIDIA (NVDA) Stock Price Time Series Forecasting</div>', unsafe_allow_html=True)
st.markdown('<div class="sub-header">Comprehensive Comparative Analysis: Statistical, Machine Learning & Deep Learning Architectures</div>', unsafe_allow_html=True)

# Sidebar
st.sidebar.image("https://upload.wikimedia.org/wikipedia/commons/2/21/Nvidia_logo.svg", width=180)
st.sidebar.title("Navigation & Settings")

section = st.sidebar.radio(
    "Explore Project Modules:",
    ["📊 Executive Overview & Explanation", "📈 Model Benchmarks & Comparison", "🔍 Individual Model Deep Dives", "📂 Dataset Explorer"]
)

# Load Benchmark Results
benchmark_path = os.path.join("outputs", "model_benchmark_results.csv")
if os.path.exists(benchmark_path):
    df_benchmark = pd.read_csv(benchmark_path)
else:
    df_benchmark = pd.DataFrame()

# Load Notebook Dataset
csv_nb = os.path.join("dataset", "NVDA_notebook_dataset.csv")
csv_d1 = os.path.join("dataset", "D1", "NVDA.US_D1.csv")

if os.path.exists(csv_nb):
    try:
        df_raw = pd.read_csv(csv_nb, header=[0, 1], index_col=0)
        df_close = df_raw['Close']['NVDA'] if ('Close', 'NVDA') in df_raw.columns else df_raw.iloc[:, 0]
        df_d1 = pd.DataFrame({'datetime': pd.to_datetime(df_close.index), 'close': df_close.values})
    except Exception:
        df_d1 = pd.read_csv(csv_d1)
        df_d1['datetime'] = pd.to_datetime(df_d1['datetime'])
elif os.path.exists(csv_d1):
    df_d1 = pd.read_csv(csv_d1)
    df_d1['datetime'] = pd.to_datetime(df_d1['datetime'])
else:
    df_d1 = pd.DataFrame()

if section == "📊 Executive Overview & Explanation":
    st.markdown("### 📌 Project Executive Summary")
    st.markdown("""
    This project is an end-to-end quantitative financial forecasting framework designed to evaluate and compare multiple time series forecasting paradigms on historical **NVIDIA Corporation (NASDAQ: NVDA)** stock data.
    
    The dataset spans over **25 years (1999 to 2024)** with **6,374 trading sessions** and **9,183 continuous calendar days**.
    """)
    
    col1, col2, col3, col4 = st.columns(4)
    with col1:
        st.metric("Total Trading Days", f"{len(df_d1):,}" if not df_d1.empty else "6,374")
    with col2:
        st.metric("Date Span", "1999 - 2024 (25 Yrs)")
    with col3:
        st.metric("Top Model", "RNN (6.85% MAPE)")
    with col4:
        st.metric("Models Evaluated", "7 Architectures")
        
    st.markdown("---")
    st.markdown("### 🔬 Forecasting Pipeline Architecture")
    
    col_a, col_b = st.columns([1, 1])
    with col_a:
        st.markdown("""
        #### 1. Data Pipeline & Stationarity
        - **Data Cleaning**: Handled non-trading days (weekends, market holidays) using full calendar re-indexing & linear interpolation.
        - **ADF Stationarity Test**:
          - Raw Series: ADF Stat = +6.83, p-value = 1.00 *(Non-Stationary)*
          - 1st Difference Series: ADF Stat = -7.96, p-value = 2.91e-12 *(Stationary)*
        - **Train/Test Split**: 90% Training (1999–2021), 10% Out-of-Sample Testing (2021–2024).
        """)
    with col_b:
        st.markdown("""
        #### 2. Evaluated Model Families
        - **Classical Statistical**:
          - *Autoregressive (AR)* with selective lag orders
          - *ARIMA (7,1,7)*
          - *Auto-ARIMA* stepwise AIC optimization
          - *SARIMA* with weekly seasonality
        - **Additive Decomposable**: *Facebook Prophet* (Trend + Multi-Seasonality)
        - **Deep Neural Networks**: *RNN* & *LSTM* sequence models with lookback windows
        """)

    if not df_d1.empty:
        st.markdown("### 📉 Historical NVDA Stock Price Trajectory")
        fig = px.line(df_d1, x='datetime', y='close', title="NVIDIA (NVDA) Daily Closing Price (1999 - 2024)",
                      labels={'datetime': 'Date', 'close': 'Price (USD)'},
                      color_discrete_sequence=['#76B900'])
        fig.update_layout(template="plotly_dark", hovermode="x unified")
        st.plotly_chart(fig, use_container_width=True)

elif section == "📈 Model Benchmarks & Comparison":
    st.markdown("### 🏆 Comprehensive Model Leaderboard")
    if not df_benchmark.empty:
        st.dataframe(df_benchmark.style.highlight_min(subset=['RMSE', 'MAE', 'MAPE', 'MASE'], color='#2d5a27'), use_container_width=True)
        
        col1, col2 = st.columns(2)
        with col1:
            fig_rmse = px.bar(df_benchmark.sort_values(by='RMSE', ascending=False), 
                              x='RMSE', y='Model', orientation='h',
                              title="Root Mean Squared Error (RMSE) - Lower is Better",
                              color='RMSE', color_continuous_scale='Greens_r')
            fig_rmse.update_layout(template="plotly_dark")
            st.plotly_chart(fig_rmse, use_container_width=True)
        with col2:
            fig_mape = px.bar(df_benchmark.sort_values(by='MAPE', ascending=False), 
                              x='MAPE', y='Model', orientation='h',
                              title="Mean Absolute Percentage Error (MAPE %) - Lower is Better",
                              color='MAPE', color_continuous_scale='Teal_r')
            fig_mape.update_layout(template="plotly_dark")
            st.plotly_chart(fig_mape, use_container_width=True)
            
        st.markdown("### 📊 All Forecasts Overlay Comparison")
        if os.path.exists("outputs/plots/06_all_models_comparison.png"):
            st.image("outputs/plots/06_all_models_comparison.png", caption="Model Forecasts vs Actual NVIDIA Stock Price", use_container_width=True)

elif section == "🔍 Individual Model Deep Dives":
    st.markdown("### 🔍 Model-by-Model Analysis & Visuals")
    
    plots = {
        "Deep Learning: LSTM & RNN": "outputs/plots/05_dl_lstm_rnn.png",
        "Auto-ARIMA Optimization": "outputs/plots/03_auto_arima_model.png",
        "Facebook Prophet Forecasting": "outputs/plots/04_prophet_model.png",
        "Autoregressive Model (AR)": "outputs/plots/01_ar_model.png",
        "ARIMA Model (7,1,7)": "outputs/plots/02_arima_model.png",
        "Metrics Bar Chart": "outputs/plots/07_model_metrics_barchart.png"
    }
    
    selected_plot = st.selectbox("Select Model Architecture Visual:", list(plots.keys()))
    plot_path = plots[selected_plot]
    if os.path.exists(plot_path):
        st.image(plot_path, caption=selected_plot, use_container_width=True)

elif section == "📂 Dataset Explorer":
    st.markdown("### 📂 Multi-Granularity Dataset Explorer")
    resolutions = {
        "Daily (D1)": "dataset/D1/NVDA.US_D1.csv",
        "4-Hour (H4)": "dataset/H4/NVDA.US_H4.csv",
        "1-Hour (H1)": "dataset/H1/NVDA.US_H1.csv",
        "30-Minute (M30)": "dataset/M30/NVDA.US_M30.csv",
        "15-Minute (M15)": "dataset/M15/NVDA.US_M15.csv",
        "5-Minute (M5)": "dataset/M5/NVDA.US_M5.csv",
        "Weekly (W1)": "dataset/W1/NVDA.US_W1.csv",
        "Monthly (MN1)": "dataset/MN1/NVDA.US_MN1.csv"
    }
    
    res_choice = st.selectbox("Choose Granularity Level:", list(resolutions.keys()))
    target_csv = resolutions[res_choice]
    
    if os.path.exists(target_csv):
        df_selected = pd.read_csv(target_csv)
        st.write(f"Displaying top records from `{target_csv}` (Total records: {len(df_selected):,}):")
        st.dataframe(df_selected.head(50), use_container_width=True)
    else:
        st.warning(f"File not found: {target_csv}")
