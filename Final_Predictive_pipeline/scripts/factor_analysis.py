import os
import warnings
from typing import List, Optional

import numpy as np
import pandas as pd
from sklearn.decomposition import FactorAnalysis
from sklearn.preprocessing import StandardScaler

warnings.filterwarnings("ignore")


def load_data(file_path: str) -> Optional[pd.DataFrame]:
    """
    读取原始数据文件。
    这一步的作用是把后续所有建模都建立在同一份可追溯的数据源之上。
    """
    if not os.path.exists(file_path):
        print(f"❌ 找不到数据源文件：{file_path}")
        return None

    print("加载原始数据集...")
    return pd.read_csv(file_path)


def perform_factor_analysis(
    df: pd.DataFrame,
    wellbeing_cols: List[str],
    independent_cols: List[str],
    target_col: str,
) -> pd.DataFrame:
    """
    构建主线建模底表。
    这一步既保留因子分析结果作为备用诊断信息，也保留原始变量，
    以便正式主模型优先使用更容易解释的原始压力/睡眠/运动变量。
    """
    # 只保留后续分析需要的字段，并在这里统一剔除缺失值，避免后面每个模型重复清洗。
    required_columns = wellbeing_cols + independent_cols + [target_col]
    df_clean = df.dropna(subset=required_columns).copy()

    print("\n执行底层结构诊断：提取 wellbeing 相关变量的共性波动...")

    # 因为压力、睡眠和运动的量纲完全不同，先标准化再做因子分析，
    # 可以避免某一个量纲更大的变量在计算时“天然更重要”。
    scaler = StandardScaler()
    wellbeing_scaled = scaler.fit_transform(df_clean[wellbeing_cols])

    # 这里提取 1 个综合因子，用来保存 wellbeing 结构信息。
    # 它现在更像备用结构诊断结果，而不是正式主模型必须使用的核心变量。
    fa = FactorAnalysis(n_components=1, random_state=42, max_iter=5000)
    fa.fit(wellbeing_scaled)
    df_clean["Wellbeing_Factor"] = fa.transform(wellbeing_scaled)

    print("\n构建机制型阈值特征：识别高压跃变风险...")

    # 根据前期非线性探索，高压力在达到一定等级后会出现明显跳变，
    # 所以显式构建二值阈值特征，帮助后续模型识别“断崖式风险提升”。
    threshold_high_stress = 8
    threshold_extreme_stress = 10
    df_clean["Stress_High_Flag"] = (df_clean["Stress_Level"] >= threshold_high_stress).astype(int)
    df_clean["Stress_Extreme_Flag"] = (df_clean["Stress_Level"] == threshold_extreme_stress).astype(int)

    # 这里特意保留原始压力/睡眠/运动变量：
    # 因为现在的主研究目标已经收敛为“机制解释”，正式主模型更需要原始变量的直接可解释性。
    export_cols = independent_cols + wellbeing_cols + [
        "Wellbeing_Factor",
        "Stress_High_Flag",
        "Stress_Extreme_Flag",
        target_col,
    ]

    return df_clean[export_cols]


def main() -> None:
    """
    执行底表构建主流程。
    这份脚本的价值不只在因子分析，更在于为后续主线统一准备干净、可解释、可复现的建模底表。
    """
    print("=" * 70)
    print(" 底表重构：因子诊断与阈值特征工程 ")
    print("=" * 70)

    current_dir = os.path.dirname(os.path.abspath(__file__))
    source_path = os.path.join(current_dir, "..", "..", "文件", "学生交叉分组标签_2.csv")
    output_path = os.path.join(current_dir, "..", "data", "高级双层构建结果.csv")

    raw_df = load_data(source_path)
    if raw_df is None:
        return

    # wellbeing 变量同时参与因子诊断和正式主模型解释。
    wellbeing_features = [
        "Stress_Level",
        "Sleep_Duration",
        "Physical_Activity",
    ]

    # 这些变量会和 wellbeing 变量一起组成最终的底表，
    # 其中 CGPA 和 Study_Hours 会进入正式主模型。
    independent_features = [
        "Age",
        "CGPA",
        "Study_Hours",
        "Social_Media_Hours",
    ]
    target_feature = "Depression"

    final_dataset = perform_factor_analysis(
        df=raw_df,
        wellbeing_cols=wellbeing_features,
        independent_cols=independent_features,
        target_col=target_feature,
    )

    # 把构建好的底表固化到 data/ 目录，供 master_pipeline.py 直接读取。
    try:
        final_dataset.to_csv(output_path, index=False, encoding="utf-8-sig")
        print(f"\n分析提纯完成！解释型主线使用的重构底表已落库：\n -> {output_path}")
    except Exception as exc:
        print(f"❌ 导出文件发生错误：{exc}")


if __name__ == "__main__":
    main()
