import pandas as pd
import numpy as np
import datetime
import os

def generate_synthetic_data(num_stores=3, num_items=5, days=365):
    # generating some dummy data to test the pipeline without downloading 5gb from kaggle
    print(f"generating data... stores: {num_stores}, items: {num_items}, timeframe: {days} days")
    
    start_date = datetime.date.today() - datetime.timedelta(days=days)
    dates = [start_date + datetime.timedelta(days=i) for i in range(days)]
    
    data = []
    np.random.seed(42) 
    
    store_multipliers = {f"Store_{i}": np.random.uniform(0.5, 1.5) for i in range(1, num_stores + 1)}
    item_baselines = {f"Item_{j}": np.random.randint(10, 100) for j in range(1, num_items + 1)}
    item_trend = {f"Item_{j}": np.random.uniform(-0.02, 0.05) for j in range(1, num_items + 1)}
    
    for date in dates:
        # standard weekend and payday bumps
        weekend_boost = 1.3 if date.weekday() >= 5 else 1.0
        payday_boost = 1.2 if date.day <= 5 else 1.0
        
        for store, store_mult in store_multipliers.items():
            for item, item_base in item_baselines.items():
                
                # ~10% chance of promotion
                is_promo = 1 if np.random.rand() < 0.1 else 0
                promo_boost = 1.5 if is_promo else 1.0
                
                days_since_start = (date - start_date).days
                trend_factor = max(0.1, 1 + (item_trend[item] * (days_since_start / 30.0)))
                
                demand = item_base * store_mult * weekend_boost * payday_boost * promo_boost * trend_factor
                
                # add some random noise
                noise = np.random.normal(0, item_base * 0.1)
                demand = max(0, int(demand + noise)) 
                
                data.append({
                    "date": date,
                    "store_id": store,
                    "item_id": item,
                    "on_promotion": is_promo,
                    "sales": demand
                })
                
    df = pd.DataFrame(data)
    os.makedirs("data/raw", exist_ok=True)
    df.to_csv("data/raw/synthetic_demand.csv", index=False)
    return df

if __name__ == "__main__":
    generate_synthetic_data()
