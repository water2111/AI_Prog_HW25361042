import pandas as pd
import matplotlib.pyplot as plt

def run_analysis(df):
    # 分析1
    df['day_type'] = df['is_weekend'].map({True: 'Weekend', False: 'Weekday'})
    hourly = df.groupby(['pickup_hour', 'day_type']).size().reset_index(name='count')
    pivot = hourly.pivot(index='pickup_hour', columns='day_type', values='count')
    pivot.plot(marker='o', figsize=(10,5))
    plt.title('Hourly Trip Demand')
    plt.xlabel('Hour of Day'); plt.ylabel('Number of Trips')
    plt.grid(True); plt.legend()
    plt.savefig('outputs/hourly_demand.png'); plt.close()

    # 分析2
    top10 = df['PULocationID'].value_counts().head(10).sort_values()
    top10.plot(kind='barh', figsize=(10,5))
    plt.title('Top 10 Pickup Location IDs')
    plt.xlabel('Number of Trips'); plt.ylabel('PULocationID')
    plt.tight_layout()
    plt.savefig('outputs/top10_pickup_areas.png'); plt.close()

    # 分析3
    sample = df.sample(min(5000, len(df)))
    plt.scatter(sample['trip_distance'], sample['fare_amount'], alpha=0.3)
    plt.xlabel('Trip Distance (miles)'); plt.ylabel('Fare Amount ($)')
    plt.title('Fare vs Distance')
    plt.savefig('outputs/fare_distance.png'); plt.close()

    # 分析4
    hourly_speed = df.groupby('pickup_hour')['avg_speed_mph'].mean()
    hourly_speed.plot(marker='s', color='red', figsize=(10,5))
    plt.title('Average Speed by Hour')
    plt.xlabel('Hour of Day'); plt.ylabel('Average Speed (mph)')
    plt.grid(True)
    plt.savefig('outputs/avg_speed_hour.png'); plt.close()

    print("所有图表已保存至 outputs/ 目录")
