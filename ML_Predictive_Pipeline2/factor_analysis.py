import os
import pandas as pd
import numpy as np
from sklearn.preprocessing import StandardScaler
from sklearn.decomposition import FactorAnalysis
import warnings

warnings.filterwarnings("ignore")

def main():
    print(" 🚀 开始执行：[高阶特征工厂] 专家驱动的两层架构重构")
    print("=" * 60)
    
    current_dir = os.path.dirname(os.path.abspath(__file__))
    # 追溯寻找根目录下文件包里的源数据
    source_path = os.path.join(current_dir, "..", "文件", "学生交叉分组标签_2.csv")
    output_path = os.path.join(current_dir, "高级双层构建结果.csv")
    
    if not os.path.exists(source_path):
        print(f"❌ 找不到数据源文件：{source_path}")
        return
        
    print("✅ [1/3] 加载原始数据集...")
    df = pd.read_csv(source_path)
    
    wellbeing_cols = ['Stress_Level', 'Sleep_Duration', 'Physical_Activity']
    independent_cols = ['Age', 'CGPA', 'Study_Hours', 'Social_Media_Hours']
    target_col = 'Depression'
    
    df_clean = df.dropna(subset=wellbeing_cols + independent_cols + [target_col]).copy()
    
    print("\n✅ [2/3] 执行底层局部降维：提纯唯一的【身心健康特质】...")
    scaler = StandardScaler()
    wellbeing_scaled = scaler.fit_transform(df_clean[wellbeing_cols])
    
    fa = FactorAnalysis(n_components=1, random_state=42)
    fa.fit(wellbeing_scaled)
    df_clean['Wellbeing_Factor'] = fa.transform(wellbeing_scaled)
    # 因为特征尺度被我们改变，此单因子已包含原本的三项高相关变量的浓缩波动
    
    print("\n✅ [3/3] 植入领域医学先验知识：高压断崖跃变编码...")
    # 基于 RCS 方案前置审计出的断崖风险进行分箱处理（1 为触犯该级别，0 为未触犯）
    df_clean['Stress_High_Flag'] = (df_clean['Stress_Level'] >= 8).astype(int)
    df_clean['Stress_Extreme_Flag'] = (df_clean['Stress_Level'] == 10).astype(int)
    
    export_cols = independent_cols + ['Wellbeing_Factor', 'Stress_High_Flag', 'Stress_Extreme_Flag', target_col]
    final_df = df_clean[export_cols]
    
    try:
        final_df.to_csv(output_path, index=False, encoding='utf-8-sig')
        print(f"\n 分析提纯完成！专供 RCS+GAM 模型使用的重构底表已落库：{output_path}")
    except Exception as e:
        print(f"❌ 导出文件发生错误：{e}")

if __name__ == "__main__":
    main()
