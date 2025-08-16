import streamlit as st
import pandas as pd
import numpy as np
import yfinance as yf
import matplotlib.pyplot as plt

# Define the list of allowed stocks (with market suffixes if needed)
STOCK_LIST = ["AAPL", "MSFT", "GOOGL", "RHFL.NS", "TSLA"]

st.title("Momentum Trading Strategy Backtest")

# User selects stock ticker
ticker = st.selectbox("Select a stock ticker:", STOCK_LIST)

# Date inputs
start_date = st.date_input("Start date", value=pd.to_datetime("2020-01-01"))
end_date = st.date_input("End date", value=pd.to_datetime("2024-01-01"))

LOOKBACK = 20
INITIAL_CASH = 100_000

@st.cache_data
def get_data(ticker, start, end):
    data = yf.download(ticker, start=start, end=end)
    # Handle multi-index columns if present
    if isinstance(data.columns, pd.MultiIndex):
        data = data[('Close', ticker)].to_frame(name='Close')
    else:
        data = data['Close'].to_frame(name='Close')
    return data

data = get_data(ticker, start_date, end_date)

# Strategy calculation
data['momentum'] = data['Close'].pct_change(LOOKBACK)
data['signal'] = np.where(data['momentum'] > 0, 1, -1)  # Long or short

data['returns'] = data['Close'].pct_change().shift(-1)
data['strategy_returns'] = data['signal'].shift(1) * data['returns']
data['equity'] = INITIAL_CASH * (1 + data['strategy_returns']).cumprod()

# Performance metrics
sharpe = data['strategy_returns'].mean() / data['strategy_returns'].std() * np.sqrt(252)
max_drawdown = ((data['equity'].cummax() - data['equity']) / data['equity'].cummax()).max()

st.write(f"### Performance Metrics for {ticker}")
st.write(f"Sharpe Ratio: {sharpe:.2f}")
st.write(f"Max Drawdown: {max_drawdown:.2%}")

# Plot results using matplotlib and show in Streamlit
fig, ax = plt.subplots(figsize=(10, 5))
ax.plot(data['equity'], label="Strategy Equity")
ax.plot(INITIAL_CASH * (1 + data['returns']).cumprod(), label="Buy & Hold")
ax.set_title(f"Momentum Strategy Backtest ({ticker})")
ax.legend()
st.pyplot(fig)
