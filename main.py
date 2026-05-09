import os
from modules.m1_preprocessing import preprocess_data
from modules.m2_analysis import run_analysis
from modules.m3_prediction import run_prediction
from modules.m4_qa import start_qa

def main():
    # 确保输出目录存在
    if not os.path.exists('outputs'):
        os.makedirs('outputs')

    print("===== M1 数据处理 =====")
    df = preprocess_data()

    print("\n===== M2 分析可视化 =====")
    run_analysis(df)

    print("\n===== M3 预测模型 =====")
    run_prediction(df)

    print("\n===== M4 问答接口 =====")
    start_qa(df)

if __name__ == '__main__':
    main()