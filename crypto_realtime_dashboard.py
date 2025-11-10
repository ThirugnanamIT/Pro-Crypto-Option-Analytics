import streamlit as st
import requests
import pandas as pd
import numpy as np
import time
from datetime import datetime
from sklearn.preprocessing import MinMaxScaler
from tensorflow.keras.models import Sequential
from tensorflow.keras.layers import LSTM, Dense, Dropout
from tensorflow.keras.callbacks import EarlyStopping
import ta
import plotly.graph_objs as go

BASE_URL = "https://api.india.delta.exchange"
SEQ_LENGTH = 30
SYMBOLS = {"Bitcoin (BTC)": "BTCUSD", "Ethereum (ETH)": "ETHUSD"}
UNDERLYINGS_TO_ASSET = {"BTCUSD": "BTC", "ETHUSD": "ETH"}

st.set_page_config(page_title="Pro Crypto Option Analytics Dashboard", layout="wide", page_icon="📊")

with st.sidebar:
    st.title("Dashboard Settings")
    enable_auto = st.checkbox("Enable Auto Refresh (2min)", value=True, disabled=True)
    training_window = st.slider("Training Window (days)", min_value=10, max_value=60, value=30, step=5)
    volatility_threshold = st.slider("Volatility Alert Threshold (%)", min_value=1, max_value=10, value=4)
    if st.button("Manual Refresh"):
        st.experimental_rerun()

# Professional dashboard title
st.markdown(
    "<h1 style='text-align: center; color: #2E4053; font-size: 2.7rem; margin-top: 0.5em; margin-bottom: 0.4em;'>"
    "Pro Crypto Option Analytics Dashboard"
    "</h1>",
    unsafe_allow_html=True
)

@st.cache_data(ttl=180)
def fetch_historical_candles(symbol, resolution, start_ts, end_ts):
    url = f"{BASE_URL}/v2/history/candles"
    params = {"symbol": symbol, "resolution": resolution, "start": start_ts, "end": end_ts}
    resp = requests.get(url, params=params)
    return resp.json().get("result", [])

def prepare_data(symbol, seq_len, days):
    end_ts = int(time.time())
    start_ts = end_ts - days * 24 * 3600
    candles = fetch_historical_candles(symbol, "1h", start_ts, end_ts)
    if not candles or len(candles) < seq_len + 15:
        return None, None, None, None
    df = pd.DataFrame(candles)
    if df.empty:
        return None, None, None, None
    df["timestamp"] = pd.to_datetime(df["time"], unit="s", utc=True)
    df.set_index("timestamp", inplace=True)
    df = df[["open", "high", "low", "close", "volume"]].sort_index()
    df["rsi"] = ta.momentum.RSIIndicator(df["close"]).rsi()
    df["ema20"] = ta.trend.EMAIndicator(df["close"], window=20).ema_indicator()
    df["sma50"] = ta.trend.SMAIndicator(df["close"], window=50).sma_indicator()
    scaler = MinMaxScaler()
    scaled = scaler.fit_transform(df[["open", "high", "low", "close", "volume"]])
    X, y = [], []
    for i in range(len(scaled) - seq_len):
        X.append(scaled[i:i + seq_len])
        y.append(scaled[i + seq_len, 3])
    return np.array(X), np.array(y), scaler, df

def build_lstm(seq_len=SEQ_LENGTH, feat=5):
    model = Sequential([
        LSTM(64, return_sequences=True, input_shape=(seq_len, feat)),
        Dropout(0.2),
        LSTM(32),
        Dropout(0.2),
        Dense(1)
    ])
    model.compile(optimizer="adam", loss="mse")
    return model

def train_lstm(X, y):
    split = int(0.8 * len(X))
    X_train, X_test = X[:split], X[split:]
    y_train, y_test = y[:split], y[split:]
    model = build_lstm(X_train.shape[1], X_train.shape[2])
    es = EarlyStopping(monitor="val_loss", patience=10, restore_best_weights=True)
    model.fit(X_train, y_train, epochs=30, batch_size=32, validation_split=0.2, callbacks=[es], verbose=0)
    return model, X_test, y_test

def predict_live(symbol, model, scaler, seq_len=SEQ_LENGTH):
    end_ts = int(time.time())
    start_ts = end_ts - seq_len * 3600
    candles = fetch_historical_candles(symbol, "1h", start_ts, end_ts)
    if not candles or len(candles) < seq_len:
        return None
    df = pd.DataFrame(candles)
    if df.empty:
        return None
    df["timestamp"] = pd.to_datetime(df["time"], unit="s", utc=True)
    df.set_index("timestamp", inplace=True)
    df = df[["open", "high", "low", "close", "volume"]].sort_index()
    if 'ema20' not in df.columns:
        df["ema20"] = ta.trend.EMAIndicator(df["close"], window=20).ema_indicator()
    if 'sma50' not in df.columns:
        df["sma50"] = ta.trend.SMAIndicator(df["close"], window=50).sma_indicator()
    scaled = scaler.transform(df[["open", "high", "low", "close", "volume"]])
    X_live = np.array([scaled[-seq_len:]])
    y_scaled = model.predict(X_live, verbose=0)[0]
    dummy = np.zeros((1, 5))
    dummy[0, 3] = y_scaled.item()
    prediction = float(scaler.inverse_transform(dummy)[0][3])
    last_close = df["close"].iloc[-1]
    high_24 = df["high"].iloc[-24:].max()
    low_24 = df["low"].iloc[-24:].min()
    pct_change = 100 * (last_close - df["close"].iloc[-25]) / df["close"].iloc[-25] if len(df) > 25 else 0
    return prediction, last_close, high_24, low_24, pct_change, df

def ai_option_recommendation(pred, close):
    if pred > close * 1.005:
        return "BULLISH", "CALL"
    elif pred < close * 0.995:
        return "BEARISH", "PUT"
    else:
        return "NEUTRAL", "NONE"

def plot_candles_with_indicators(df):
    fig = go.Figure(data=[
        go.Candlestick(x=df.index,
                       open=df["open"], high=df["high"],
                       low=df["low"], close=df["close"], name="Candlesticks"),
        go.Scatter(x=df.index, y=df["ema20"], line=dict(color='blue', width=1), name="EMA 20"),
        go.Scatter(x=df.index, y=df["sma50"], line=dict(color='orange', width=1), name="SMA 50"),
    ])
    fig.update_layout(height=350, margin=dict(l=20, r=20, t=30, b=20))
    return fig

def fetch_crypto_news(symbol_code):
    cg_map = {'BTCUSD': 'bitcoin', 'ETHUSD': 'ethereum'}
    cg_id = cg_map.get(symbol_code, 'bitcoin')
    try:
        url = f"https://api.coingecko.com/api/v3/coins/{cg_id}/status_updates"
        r = requests.get(url).json()
        news = [f"- {item['description']}" for item in r.get('status_updates', [])[:5]]
        return news or ["No news available."]
    except Exception:
        return ["No news available."]

@st.cache_resource
def run_pipeline(symbol_code):
    X, y, scaler, df = prepare_data(symbol_code, SEQ_LENGTH, training_window)
    if X is None or df is None or df.empty:
        return None, None, None, None, None, None, None, None
    model, X_test, y_test = train_lstm(X, y)
    y_pred = model.predict(X_test, verbose=0)
    pred_full = np.zeros((len(y_pred), 5))
    pred_full[:, 3] = y_pred.flatten()
    test_pred = scaler.inverse_transform(pred_full)[:, 3]
    actual_full = np.zeros((len(y_test), 5))
    actual_full[:, 3] = y_test.flatten()
    test_actual = scaler.inverse_transform(actual_full)[:, 3]
    test_mse = np.mean((test_actual - test_pred) ** 2)
    last_update = datetime.now().strftime("%Y-%m-%d %H:%M:%S")
    return scaler, df, model, test_actual, test_pred, test_mse, last_update, X_test

pipe_data = {}
for k, v in SYMBOLS.items():
    scaler, df, model, test_actual, test_pred, test_mse, last_update, X_test = run_pipeline(v)
    pipe_data[v] = {
        'scaler': scaler, 'df': df, 'model': model, 'test_actual': test_actual,
        'test_pred': test_pred, 'test_mse': test_mse, 'last_update': last_update
    }

tabs = st.tabs(["Dashboard Overview", "Option Chains", "Technical Indicators", "Predictions & Signals", "Model Metrics", "News & Alerts"])

with tabs[0]:
    st.header("Dashboard Overview")
    col1, col2 = st.columns(2)
    for idx, (name, symbol) in enumerate(SYMBOLS.items()):
        with [col1, col2][idx]:
            st.subheader(name)
            scaler = pipe_data[symbol]['scaler']
            model = pipe_data[symbol]['model']
            df = pipe_data[symbol]['df']
            pred_res = predict_live(symbol, model, scaler) if scaler and model else None
            if pred_res:
                pred, close, high, low, pct_change, df_live = pred_res
                st.metric("Current Market Close", f"₹{close:,.2f}", delta=f"{pred-close:+.2f}")
                st.metric("Predicted Next Close", f"₹{pred:,.2f}", delta=f"{pred-close:+.2f}")
                if abs(pct_change) > volatility_threshold:
                    st.warning(f"24h price volatility alert: {pct_change:+.2f}%")
                st.markdown(f"24h Range: ₹{low:,.2f} - ₹{high:,.2f}")
                st.plotly_chart(plot_candles_with_indicators(df_live), width='stretch')
            else:
                st.info("Insufficient live data to display market overview.")

with tabs[1]:
    st.header("Option Chains")
    st.info("Incorporate live option chain from API here if available.")

with tabs[2]:
    st.header("Technical Indicators")
    col1, col2 = st.columns(2)
    for idx, (name, symbol) in enumerate(SYMBOLS.items()):
        with [col1, col2][idx]:
            st.subheader(name)
            df = pipe_data[symbol]['df']
            if df is not None and not df.empty:
                st.line_chart(df[['close', 'rsi', 'ema20', 'sma50']].dropna())
            else:
                st.warning("No indicator data for this asset.")

with tabs[3]:
    st.header("Predictions & Signals")
    col1, col2 = st.columns(2)
    for idx, (name, symbol) in enumerate(SYMBOLS.items()):
        with [col1, col2][idx]:
            scaler = pipe_data[symbol]['scaler']
            model = pipe_data[symbol]['model']
            st.subheader(name)
            pred_val = predict_live(symbol, model, scaler) if scaler and model else None
            if pred_val:
                pred, close, _, _, _, _ = pred_val
                signal, option_type = ai_option_recommendation(pred, close)
                st.markdown(f"### Market Signal: {signal}")
                sim_buy = st.number_input(f"Simulate Buy Price - {name}", min_value=0.0, step=0.01, value=close)
                est_return = (pred - sim_buy) / sim_buy * 100 if sim_buy > 0 else 0
                st.info(f"Estimated Return: {est_return:.2f}%")
            else:
                st.info("Insufficient data for prediction.")

with tabs[4]:
    st.header("Model Performance Metrics")
    col1, col2 = st.columns(2)
    for idx, (name, symbol) in enumerate(SYMBOLS.items()):
        with [col1, col2][idx]:
            st.subheader(name)
            df = pipe_data[symbol]['df']
            test_actual = pipe_data[symbol]['test_actual']
            test_pred = pipe_data[symbol]['test_pred']
            if df is not None and test_actual is not None and test_pred is not None:
                import matplotlib.pyplot as plt
                fig, ax = plt.subplots()
                n = len(test_actual)
                time_labels = df.index[-n:]
                ax.plot(time_labels, test_actual, label='Actual')
                ax.plot(time_labels, test_pred, label='Predicted')
                ax.set_title("Actual vs Predicted Close Prices")
                ax.legend()
                ax.tick_params(axis='x', rotation=30)
                st.pyplot(fig)
                st.write(f"MSE: {pipe_data[symbol]['test_mse']:.4f}")
                st.write(f"Last Model Update: {pipe_data[symbol]['last_update']}")
            else:
                st.info("Model performance data not available.")

with tabs[5]:
    st.header("Latest Market News & Alerts")
    col1, col2 = st.columns(2)
    for idx, (name, symbol) in enumerate(SYMBOLS.items()):
        with [col1, col2][idx]:
            st.subheader(name)
            news = fetch_crypto_news(symbol)
            for item in news:
                st.write(item)
