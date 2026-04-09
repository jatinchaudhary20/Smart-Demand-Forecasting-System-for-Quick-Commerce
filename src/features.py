import pandas as pd

def engineer_features(df):
    df = df.copy()
    
    # parse dates
    df['date'] = pd.to_datetime(df['date'])
    
    # extract time features
    df['day_of_week'] = df['date'].dt.dayofweek
    df['is_weekend'] = df['day_of_week'].apply(lambda x: 1 if x >= 5 else 0)
    df['month'] = df['date'].dt.month
    df['day_of_month'] = df['date'].dt.day
    
    # sort before applying windows/lags
    df = df.sort_values(by=['store_id', 'item_id', 'date'])
    
    # calc lags
    df['sales_lag_1'] = df.groupby(['store_id', 'item_id'])['sales'].shift(1)
    df['sales_lag_7'] = df.groupby(['store_id', 'item_id'])['sales'].shift(7)
    df['sales_lag_14'] = df.groupby(['store_id', 'item_id'])['sales'].shift(14)
    
    # 7 and 14 day moving averages
    # shift by 1 to prevent data leakage from current day
    df['rolling_mean_7d'] = df.groupby(['store_id', 'item_id'])['sales'].transform(
        lambda x: x.shift(1).rolling(window=7).mean()
    )
    df['rolling_mean_14d'] = df.groupby(['store_id', 'item_id'])['sales'].transform(
        lambda x: x.shift(1).rolling(window=14).mean()
    )
    
    df = df.dropna().reset_index(drop=True)
    return df
