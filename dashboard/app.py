import streamlit as st
import pandas as pd
import plotly.express as px
import requests
import datetime

st.set_page_config(page_title="Demand Forecaster", layout="wide")
st.title("Smart Demand Forecasting Dashboard")

try:
    df = pd.read_csv("data/processed/features_demand.csv")
    df['date'] = pd.to_datetime(df['date'])
    stores = df['store_id'].unique()
    items = df['item_id'].unique()
    data_loaded = True
except FileNotFoundError:
    st.error("data not found. run train.py first.")
    data_loaded = False

if data_loaded:
    st.sidebar.header("Filters")
    selected_store = st.sidebar.selectbox("Store", stores)
    selected_item = st.sidebar.selectbox("Item", items)
    
    item_store_df = df[(df['store_id'] == selected_store) & (df['item_id'] == selected_item)].sort_values('date')
    
    if not item_store_df.empty:
        st.subheader(f"Historical Sales: {selected_item} at {selected_store}")
        
        hist_df = item_store_df.tail(30)
        fig = px.line(hist_df, x='date', y='sales', markers=True)
        st.plotly_chart(fig, use_container_width=True)
        
        st.subheader("Forecast")
        forecast_days = st.slider("Days to forecast", 1, 14, 7)
        
        if st.button("Run Forecast", type="primary"):
            last_record = item_store_df.iloc[-1]
            last_date = last_record['date']
            
            forecast_results = []
            
            for i in range(1, forecast_days + 1):
                target_date = last_date + pd.Timedelta(days=i)
                
                payload = {
                    "store_id": selected_store,
                    "item_id": selected_item,
                    "date": target_date.strftime("%Y-%m-%d"),
                    "on_promotion": 0,
                    "sales_lag_1": float(last_record['sales']),
                    "sales_lag_7": float(last_record['sales_lag_7'] if pd.notna(last_record['sales_lag_7']) else 0),
                    "sales_lag_14": float(last_record['sales_lag_14'] if pd.notna(last_record['sales_lag_14']) else 0),
                    "rolling_mean_7d": float(last_record['rolling_mean_7d'] if pd.notna(last_record['rolling_mean_7d']) else 0),
                    "rolling_mean_14d": float(last_record['rolling_mean_14d'] if pd.notna(last_record['rolling_mean_14d']) else 0),
                }
                
                try:
                    res = requests.post("http://127.0.0.1:8000/forecast", json=payload)
                    if res.status_code == 200:
                        pred = res.json()["forecasted_sales"]
                        forecast_results.append({"date": target_date, "forecasted_sales": pred})
                    else:
                        st.error(f"error {res.status_code}")
                except Exception:
                    st.error("failed to connect to api. is uvicorn running?")
                    break
            
            if forecast_results:
                forecast_df = pd.DataFrame(forecast_results)
                
                comb_fig = px.line()
                comb_fig.add_scatter(x=hist_df['date'], y=hist_df['sales'], mode='lines+markers', name='history', line=dict(color='blue'))
                comb_fig.add_scatter(x=forecast_df['date'], y=forecast_df['forecasted_sales'], mode='lines+markers', name='forecast', line=dict(color='orange', dash='dash'))
                
                st.plotly_chart(comb_fig, use_container_width=True)
                st.dataframe(forecast_df, use_container_width=True)
