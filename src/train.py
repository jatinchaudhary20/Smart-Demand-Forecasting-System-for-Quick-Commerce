import pandas as pd
import numpy as np
import datetime
import os
import pickle
import lightgbm as lgb
from sklearn.metrics import mean_squared_error, mean_absolute_error
from sklearn.preprocessing import LabelEncoder
from features import engineer_features
from generate_data import generate_synthetic_data

def train_model():
    file_path = "data/raw/synthetic_demand.csv"
    if not os.path.exists(file_path):
        df_raw = generate_synthetic_data()
    else:
        df_raw = pd.read_csv(file_path)
        
    df = engineer_features(df_raw)
    
    os.makedirs("data/processed", exist_ok=True)
    df.to_csv("data/processed/features_demand.csv", index=False)
    
    target = 'sales'
    
    # encode cats
    store_encoder = LabelEncoder()
    item_encoder = LabelEncoder()
    df['store_id_encoded'] = store_encoder.fit_transform(df['store_id'])
    df['item_id_encoded'] = item_encoder.fit_transform(df['item_id'])
    
    features = [
        'store_id_encoded', 'item_id_encoded', 'on_promotion', 'day_of_week', 'is_weekend', 
        'month', 'day_of_month', 'sales_lag_1', 'sales_lag_7', 'sales_lag_14', 
        'rolling_mean_7d', 'rolling_mean_14d'
    ]
    
    # train on everything except last 30 days
    max_date = df['date'].max()
    split_date = max_date - datetime.timedelta(days=30)
    
    train = df[df['date'] <= split_date]
    test = df[df['date'] > split_date]
    
    X_train = train[features]
    y_train = train[target]
    
    X_test = test[features]
    y_test = test[target]
    
    model = lgb.LGBMRegressor(
        n_estimators=200,
        learning_rate=0.05,
        max_depth=8,
        random_state=42
    )
    
    model.fit(X_train, y_train)
    
    preds = model.predict(X_test)
    rmse = np.sqrt(mean_squared_error(y_test, preds))
    mae = mean_absolute_error(y_test, preds)
    print(f"rmse: {rmse:.2f}, mae: {mae:.2f}")
    
    os.makedirs("models", exist_ok=True)
    artifacts = {
        'model': model,
        'store_encoder': store_encoder,
        'item_encoder': item_encoder,
        'features': features
    }
    
    with open("models/lgbm_pipeline.pkl", "wb") as f:
        pickle.dump(artifacts, f)

if __name__ == "__main__":
    train_model()
