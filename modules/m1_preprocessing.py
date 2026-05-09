import pandas as pd
import numpy as np

def preprocess_data():
    df = pd.read_parquet('data/yellow_tripdata_2023-01.parquet')
    print("原始数据量：", len(df))
    total = len(df)
    print("缺失率统计：")
    for col in df.columns:
        missing = df[col].isna().sum()
        print(f"  {col}: {missing} 缺失, {missing/total*100:.2f}%")
    # 清洗
    df = df[df['trip_distance'] > 0]
    df = df[df['fare_amount'] > 0]
    df = df[(df['passenger_count'] > 0) & (df['passenger_count'] <= 6)]
    df['trip_duration_min'] = (df['tpep_dropoff_datetime'] - df['tpep_pickup_datetime']).dt.total_seconds() / 60
    df = df[(df['trip_duration_min'] > 1) & (df['trip_duration_min'] < 180)]
    df = df.dropna(subset=['PULocationID', 'DOLocationID'])
    df = df[df['RatecodeID'].isin([1,2,3,4,5,6])]
    df.reset_index(drop=True, inplace=True)
    print("清洗后数据量：", len(df))
    # 特征提取
    df['pickup_hour'] = df['tpep_pickup_datetime'].dt.hour
    df['pickup_weekday'] = df['tpep_pickup_datetime'].dt.weekday
    df['is_weekend'] = df['pickup_weekday'].isin([5,6])
    df['is_peak'] = df['pickup_hour'].isin([7,8,9,16,17,18,19])
    df['avg_speed_mph'] = df['trip_distance'] / (df['trip_duration_min'] / 60)
    df['fare_per_mile'] = df['fare_amount'] / df['trip_distance']
    return df
