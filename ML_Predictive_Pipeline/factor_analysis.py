import os
import pandas as pd
import numpy as np
from sklearn.preprocessing import StandardScaler
from sklearn.decomposition import FactorAnalysis
import warnings

warnings.filterwarnings("ignore")

def main():
    print(" 开始执行：[ML专属独立通道] 经典 3 因子模型抽取")
    print("=" * 60)
    
    current_dir = os.path.dirname(os.path.abspath(__file__))
    # 追溯寻找根目录下文件包里的源数据
    source_path = os.path.join(current_dir, "..", "文件", "学生交叉分组标签_2.csv")
    output_path = os.path.join(current_dir, "3因子建模数据结果.csv")
    
    if not os.path.exists(source_path):
        print(f"❌ 找不到数据源文件：{source_path}")
        return
        
    print("✅ [1/2] 成功加载原始数据集，开始提取基准特征...")
    df = pd.read_csv(source_path)
    
    numeric_cols = [
        'Age', 'CGPA', 'Sleep_Duration', 'Study_Hours', 
        'Social_Media_Hours', 'Physical_Activity', 'Stress_Level'
    ]
    target_col = 'Depression'
    
    df_clean = df.dropna(subset=numeric_cols + [target_col]).copy()
    X = df_clean[numeric_cols]
    
    print("\n✅ [2/2] 执行经典特征预处理 (还原精度最高 3 因子架构)......")
    # 保留标准化避免量纲灾难
    scaler = StandardScaler()
    X_scaled = scaler.fit_transform(X)
    
    n_factors = 3 
    # 去除破坏关联性的 varimax 旋转，回归最出色的原始设定
    fa = FactorAnalysis(n_components=n_factors, random_state=0, max_iter=1000)
    fa.fit(X_scaled)
    
    factor_scores = fa.transform(X_scaled)
    # 为因子命名，让后续脚本精准吸纳
    feature_names = [f'核心因子{i+1}得分' for i in range(n_factors)] 
    
    explained_variance = np.var(factor_scores, axis=0)
    explained_variance_ratio = explained_variance / len(numeric_cols)
    print("\n 提取的经典【因子变异解释率】:")
    for i in range(n_factors):
        print(f"  - {feature_names[i]}: {explained_variance_ratio[i]:.2%}")
        
    scores_df = pd.DataFrame(factor_scores, columns=feature_names)
    final_df = pd.concat([df_clean.reset_index(drop=True), scores_df], axis=1)
    
    try:
        final_df.to_csv(output_path, index=False, encoding='utf-8-sig')
        print(f"\n 分析完成！结果已顺利拆分并保存至此文件夹：{output_path}")
    except Exception as e:
        print(f"❌ 导出文件发生错误：{e}")

if __name__ == "__main__":
    main()
