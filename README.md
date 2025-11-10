# Crypto Real-Time Options Dashboard

This project is a real-time option analytics dashboard for cryptocurrencies built using Streamlit and TensorFlow. It fetches live price and options data, predicts next close prices using an LSTM model, and presents comprehensive visualizations and market insights.

## Features

- Live price and prediction metrics for Bitcoin (BTC) and Ethereum (ETH)
- Interactive candlestick charts with Exponential and Simple Moving Averages (EMA & SMA)
- Technical indicators including RSI, EMA20, and SMA50
- Model predictions and signals (Bullish, Bearish, Neutral) to assist trading decisions
- Simulation of estimated return based on buy price input
- Model performance visualization comparing actual vs predicted prices with MSE metric
- Latest market news and alerts fetched from CoinGecko API
- Manual dashboard refresh and configurable settings

## Installation and Setup

### 1. Clone or Download the Repository
Clone this repository or download the code files to your local machine.

### 2. Install Dependencies
Ensure you have Python installed (version 3.7 or higher recommended). Then install required packages:

pip install streamlit tensorflow pandas numpy ta plotly requests scikit-learn matplotlib


### 3. Run the Application
Run the Streamlit dashboard with:


### 4. Access the Dashboard
Open your web browser and navigate to the URL printed by Streamlit (typically `http://localhost:8501`).

## Usage

- Use the left sidebar to adjust settings such as training window and volatility alerts.
- Navigate through the tabs to view market overview, option chains, technical indicators, model predictions, performance metrics, and news.
- Use the manual refresh button to update data on demand.

## Notes

- The LSTM model trains on historical price candle data fetched from the Delta Exchange India API.
- Ensure internet connectivity for live data and news fetching.
- The option chains tab can be integrated with live data endpoints if available.
- The auto-refresh feature requires a compatible Streamlit version.

## Troubleshooting

- If you encounter errors regarding Streamlit functions, please update Streamlit to the latest version.
- Check console logs for detailed error messages.
- Ensure all dependencies are installed correctly.

## Future Improvements

- Implement full live option chain integration.
- Add confidence intervals to model predictions.
- Enhance UI responsiveness and mobile compatibility.
- Introduce alert notifications for key market events.

---

Feel free to customize this README as needed. If you want, I can prepare the markdown file directly for you to download. Just ask!


