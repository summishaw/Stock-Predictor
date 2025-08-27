import streamlit as st
from datetime import datetime
import pandas as pd
import yfinance as yf
from prophet import Prophet
from prophet.plot import plot_plotly    
import plotly.graph_objects as go   
from plotly import graph_objs as go 

START ="2015-01-01"
TODAY = datetime.today().strftime("%Y-%m-%d")  # <-- Fixed here

st.title("Stock Predication App")

stocks = ("AAPL", "GOOG", "MSFT", "TSLA")
stock = st.selectbox("Select Stock for Prediction", stocks)

n_years = st.slider("Years of prediction:", 1, 4)
period = n_years * 365

@st.cache_data
def load_data(ticker):
    data = yf.download(ticker, start='2015-01-01', end='2025-01-01')
    data.reset_index(inplace=True)
    return data


data_loadd_state = st.text("Loading data...")
data = load_data(stock)
data_loadd_state.text("Loading data...done!")

if data.empty or 'Close' not in data.columns:
    st.error("No data found for this stock. Please try another ticker or date range.")
    st.stop()

st.subheader('Raw data')
st.write(data.tail())

def plot_raw_data():
    fig = go.Figure()   
    fig.add_trace(go.Scatter(x=data['Date'], y=data['Open'], name="stock_open"))
    fig.add_trace(go.Scatter(x=data['Date'], y=data['Close'], name="stock_close"))
    fig.layout.update(title_text="Time Series Data", xaxis_rangeslider_visible=True)  # <-- Fixed here
    st.plotly_chart(fig)

plot_raw_data()




#Forecasting
#st.subheader('Forecast data')


# ...existing code...



# Forecasting
df_train = data[['Date', 'Close']].copy()
df_train = df_train.rename(columns={"Date": "ds", "Close": "y"})
df_train['ds'] = pd.to_datetime(df_train['ds'])  # Ensure datetime type
df_train['y'] = pd.to_numeric(df_train['y'], errors='coerce')  # Ensure numeric
df_train = df_train.dropna(subset=['ds', 'y'])  # Drop missing values

if df_train.empty:
    st.error("No data available for the selected stock and date range.")
else:
    m = Prophet()
    m.fit(df_train)
    future = m.make_future_dataframe(periods=period)
    forecast = m.predict(future)

    st.subheader('Forecast data')
    st.write(forecast.tail())

    st.write('Forecast plot')
    fig1 = plot_plotly(m, forecast)
    st.plotly_chart(fig1)

    st.write("Forecast components")
    fig2 = m.plot_components(forecast)
    st.write(fig2)

# df_train = data[['Date','Close']]
# df_train = df_train.rename(columns={"Date": "ds", "Close": "y"})
# df_train['ds'] = pd.to_datetime(df_train['ds'])  # Ensure datetime type
# df_train = df_train.dropna()  # Drop missing values

# m = Prophet()
# m.fit(df_train)


# m = Prophet()
# m.fit(df_train)
# future = m.make_future_dataframe(periods=period)
# forecast = m.predict(future)

# st.subheader('Forecast data')
# st.write(forecast.tail())

# st.write('Forecast data')
# fig1 = plot_plotly(m, forecast)
# st.plotly_chart(fig1)

# st.write("Forecast components")
# fig2 = m.plot_components(forecast)
# st.write(fig2)





