from fastapi import FastAPI, HTTPException
from pydantic import BaseModel
import pickle
import pandas as pd
import datetime

app = FastAPI(title="Demand Forecasting API")

MODEL_PATH = "models/lgbm_pipeline.pkl"
model = None
store_encoder = None
item_encoder = None
features = None

@app.on_event("startup")
def load_artifacts():
    global model, store_encoder, item_encoder, features
    try:
        with open(MODEL_PATH, "rb") as f:
            artifacts = pickle.load(f)
            model = artifacts['model']
            store_encoder = artifacts['store_encoder']
            item_encoder = artifacts['item_encoder']
            features = artifacts['features']
    except FileNotFoundError:
        print("warning: model pipeline not found. run train.py first")

class ForecastRequest(BaseModel):
    store_id: str
    item_id: str
    date: str 
    on_promotion: int = 0
    sales_lag_1: float
    sales_lag_7: float
    sales_lag_14: float
    rolling_mean_7d: float
    rolling_mean_14d: float

@app.post("/forecast")
def get_forecast(request: ForecastRequest):
    if model is None:
        raise HTTPException(status_code=500, detail="model not loaded")
        
    try:
        forecast_date = datetime.datetime.strptime(request.date, "%Y-%m-%d")
        
        s_encoded = store_encoder.transform([request.store_id])[0]
        i_encoded = item_encoder.transform([request.item_id])[0]
        
        input_data = {
            'store_id_encoded': [s_encoded],
            'item_id_encoded': [i_encoded],
            'on_promotion': [request.on_promotion],
            'day_of_week': [forecast_date.weekday()],
            'is_weekend': [1 if forecast_date.weekday() >= 5 else 0],
            'month': [forecast_date.month],
            'day_of_month': [forecast_date.day],
            'sales_lag_1': [request.sales_lag_1],
            'sales_lag_7': [request.sales_lag_7],
            'sales_lag_14': [request.sales_lag_14],
            'rolling_mean_7d': [request.rolling_mean_7d],
            'rolling_mean_14d': [request.rolling_mean_14d]
        }
        
        df_input = pd.DataFrame(input_data)[features] 
        prediction = max(0, float(model.predict(df_input)[0]))
        
        return {
            "store_id": request.store_id,
            "item_id": request.item_id,
            "date": request.date,
            "forecasted_sales": round(prediction, 2)
        }
        
    except Exception as e:
        raise HTTPException(status_code=400, detail=str(e))

@app.get("/health")
def health_check():
    return {"status": "ok"}
