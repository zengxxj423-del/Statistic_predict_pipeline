import os
import warnings

import numpy as np
import pandas as pd
from sklearn.decomposition import FactorAnalysis  # 因子分析（核心算法）
from sklearn.preprocessing import StandardScaler  # 数据标准化（统一数值范围）

warnings.filterwarnings("ignore")


def main():
    print(" 🚀 开始执行：[高阶特征工厂] 专家驱动的两层架构重构")
    print("=" * 60)

    current_dir = os.path.dirname(os.path.abspath(__file__))  # 自动定位文件
    # 追溯寻找根目录下文件包里的源数据（脚本位于 scripts/ 子目录，需回退两层）
    source_path = os.path.join(current_dir, "..", "..", "文件", "学生交叉分组标签_2.csv")
    # 产出数据保存到 data/ 目录
    output_path = os.path.join(current_dir, "..", "data", "高级双层构建结果.csv")

    if not os.path.exists(source_path):
        print(f"❌ 找不到数据源文件：{source_path}")
        return

    print("✅ [1/3] 加载原始数据集...")
    df = pd.read_csv(source_path)

    wellbeing_cols = [
        "Stress_Level",  # 幸福感因子1:压力水平
        "Sleep_Duration",  # 幸福感因子2:睡眠时长
        "Physical_Activity",  # 幸福感因子3:运动情况
    ]
    independent_cols = [
        "Age",  # 自变量1:年龄
        "CGPA",  # 自变量2：绩点
        "Study_Hours",  # 自变量3:学习时长
        "Social_Media_Hours",  # 自变量4:社交媒体使用时间
    ]
    target_col = "Depression"  # 目标变量：抑郁（0=无，1=有）

    # 数据清洗：删除缺失值
    df_clean = df.dropna(subset=wellbeing_cols + independent_cols + [target_col]).copy()

    print("\n✅ [2/3] 执行底层局部降维：提纯唯一的【身心健康特质】...")

    # 初始化标准化工具（使不同单位的数据变成统一范围，方便因子分析）
    scaler = StandardScaler()
    # 对幸福感相关数据进行标准化计算
    wellbeing_scaled = scaler.fit_transform(df_clean[wellbeing_cols])

    # 初始化因子分析模型（提取1个综合幸福感因子）
    fa = FactorAnalysis(n_components=1, random_state=42)
    # 因子分析模型学习三个变量的内在规律，为后续生成总和因子分数准备
    fa.fit(wellbeing_scaled)
    # 执行因子分析 -> 生成「Wellbeing_Factor」综合幸福感分数（核心变量）
    df_clean["Wellbeing_Factor"] = fa.transform(wellbeing_scaled)
    # 因为特征尺度被我们改变，此单因子已包含原本的三项高相关变量的浓缩波动

    print("\n✅ [3/3] 植入领域医学先验知识：高压断崖跃变编码...")
    # 基于 RCS 方案前置审计出的断崖风险进行分箱处理（1 为触犯该级别，0 为未触犯）
    # 构造高压风险标记
    df_clean["Stress_High_Flag"] = (df_clean["Stress_Level"] >= 8).astype(int)
    # 构造极端高压标记
    df_clean["Stress_Extreme_Flag"] = (df_clean["Stress_Level"] == 10).astype(int)

    # 定义最终导出的列：
    # 基础自变量（CGPA，学习时长）
    # 综合幸福感因子
    # 高压风险标记
    # 极端高压风险标记
    # 抑郁状态
    export_cols = independent_cols + [
        "Wellbeing_Factor",
        "Stress_High_Flag",
        "Stress_Extreme_Flag",
        target_col,
    ]
    # 整合所有最终变量（因子+风险标记+原始数据）
    final_df = df_clean[export_cols]

    # 输出最终建模数据
    try:
        final_df.to_csv(output_path, index=False, encoding="utf-8-sig")
        print(f"\n 分析提纯完成！专供 RCS+GAM 模型使用的重构底表已落库：{output_path}")
    except Exception as e:
        print(f"❌ 导出文件发生错误：{e}")


if __name__ == "__main__":
    main()
