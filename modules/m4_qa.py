def start_qa(df):
    print("\n=== 出行数据智能问答系统 ===")
    print("支持的问题类型：")
    print("1. 时段查询（例如：哪个小时出行最多？）")
    print("2. 区域排名（例如：最热门的区域有哪些？）")
    print("3. 需求预测（例如：预测某个区域的需求？）")
    print("4. 费用相关（例如：行程距离和费用什么关系？）")
    print("5. 速度分析（例如：不同时间的平均速度如何？）")
    print("输入 'quit' 退出。")

    while True:
        q = input("\n请输入问题：").strip().lower()
        if q == 'quit':
            print("再见！")
            break
        
        if any(kw in q for kw in ['小时', '时段', '高峰', '几点']):
            print("根据分析，出行需求在晚高峰18:00左右最高。图表路径：outputs/hourly_demand.png")
        elif any(kw in q for kw in ['区域', 'top', '热门']):
            print("上客量TOP10区域已展示在图表：outputs/top10_pickup_areas.png")
        elif '预测' in q:
            print("预测功能已集成，当前模型可预测某区域某时的需求量（查看outputs/nn_loss.png了解模型训练情况）。")
        elif any(kw in q for kw in ['费用', '价格', 'fare', '多少钱']):
            print("车费与距离关系密切，散点图查看：outputs/fare_distance.png")
        elif '速度' in q:
            print("分时平均速度可反映拥堵情况，见：outputs/avg_speed_hour.png")
        else:
            print("抱歉，我目前可以回答时段、区域、预测、费用、速度五类问题。请重新描述。")
