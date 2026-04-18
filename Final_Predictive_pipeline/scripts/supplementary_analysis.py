"""
补充分析脚本：生成论文所需的全部缺失图表与统计检验

功能说明：
    本脚本在 master_pipeline.py 的基础上，补充生成论文必需但尚未产出的图表，
    包括因子载荷矩阵图、描述性统计表、似然比检验、特征重要性柱状图、PR 曲线叠加对比图。

    【重要】本脚本的特征集、模型公式、超参数与 master_pipeline.py 完全一致，
    确保补充分析的结论可以与主 pipeline 互相印证。

产出文件清单：
    1. Factor_Loadings.png          - 因子载荷矩阵水平条形图
    2. Factor_Loadings.csv          - 因子载荷数值数据
    3. Descriptive_Statistics.csv   - 按抑郁/非抑郁分组的描述性统计 + 组间 t 检验
    4. LRT_Results.csv              - CGPA 非线性效应的似然比检验
    5. Feature_Importance_Bar.png   - 随机森林特征重要性排名柱状图
    6. PR_Curve_Comparison.png      - 三模型 Precision-Recall 曲线叠加对比图
"""

import os
import warnings

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import statsmodels.api as sm
import statsmodels.formula.api as smf
from scipy import stats
from sklearn.decomposition import FactorAnalysis
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import average_precision_score, precision_recall_curve
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.tree import DecisionTreeClassifier

# 全局配置
warnings.filterwarnings("ignore")
plt.rcParams["font.sans-serif"] = ["Arial Unicode MS"]
plt.rcParams["axes.unicode_minus"] = False

# 统一配色方案，确保与主 pipeline 风格一致
COLOR_RED = "#b1202e"
COLOR_BLUE = "#2980b9"
COLOR_GREEN = "#27ae60"
COLOR_ORANGE = "#e67e22"
COLOR_GRAY = "#7f8c8d"

# 全局随机种子，与主 pipeline 完全一致
RANDOM_STATE = 42

# ====================== 与 master_pipeline.py 完全对齐的核心变量 ======================
CORE_FEATURE_COLS = [
    "CGPA",
    "Study_Hours",
    "Stress_Level",
    "Sleep_Duration",
    "Physical_Activity",
    "Stress_High_Flag",
]

# 与 master_pipeline.py 完全对齐的 RCS 公式
RCS_FORMULA = (
    "Depression ~ cr(CGPA, df=4) + Stress_Level + Sleep_Duration "
    "+ Physical_Activity + Study_Hours + Stress_High_Flag"
)


def generate_factor_loadings(raw_df: pd.DataFrame, output_dir: str) -> pd.DataFrame:
    """
    功能说明：执行因子分析并导出载荷矩阵图与数据表

    参数：
        raw_df (pd.DataFrame): 原始数据集（含 Stress_Level, Sleep_Duration, Physical_Activity）
        output_dir (str): 输出文件保存目录

    返回：
        pd.DataFrame: 因子载荷矩阵
    """
    print("=" * 60)
    print(" 因子分析载荷矩阵 (Factor Loadings)")
    print("=" * 60)

    # 定义参与因子分析的三个身心健康相关变量
    wellbeing_cols = ["Stress_Level", "Sleep_Duration", "Physical_Activity"]

    # Step 1: 标准化 - 消除量纲差异，使各变量可比
    scaler = StandardScaler()
    wellbeing_scaled = scaler.fit_transform(raw_df[wellbeing_cols].dropna())

    # Step 2: 单因子提取 - 将三个变量压缩为一个综合因子
    fa = FactorAnalysis(n_components=1, random_state=RANDOM_STATE)
    fa.fit(wellbeing_scaled)

    # 提取因子载荷矩阵 (components_ 的转置即为载荷)
    loadings_df = pd.DataFrame(
        fa.components_.T,
        index=wellbeing_cols,
        columns=["Wellbeing_Factor"],
    )

    # 计算方差解释率（因子方差占总方差的比例）
    total_var = np.sum(np.var(wellbeing_scaled, axis=0))
    explained_var = np.sum(fa.components_**2)
    explained_ratio = explained_var / total_var

    print(f" 因子载荷矩阵：")
    print(loadings_df.to_string())
    print(f"\n  方差解释率: {explained_ratio:.4f} ({explained_ratio * 100:.2f}%)")

    # ---- 绘制因子载荷水平条形图 ----
    fig, ax = plt.subplots(figsize=(9, 5))

    # 根据载荷正负赋予不同颜色，正载荷=红色(风险)，负载荷=蓝色(保护)
    values = loadings_df["Wellbeing_Factor"].values
    colors = [COLOR_RED if v > 0 else COLOR_BLUE for v in values]

    # 中文标签映射，方便论文直接引用
    label_map = {
        "Stress_Level": "压力水平 (Stress_Level)",
        "Sleep_Duration": "睡眠时长 (Sleep_Duration)",
        "Physical_Activity": "体育活动 (Physical_Activity)",
    }
    labels = [label_map.get(c, c) for c in loadings_df.index]

    bars = ax.barh(
        labels, values, color=colors, edgecolor="white", height=0.5, alpha=0.9
    )

    # 在柱状图末端标注数值
    for bar, val in zip(bars, values):
        offset = 0.02 if val > 0 else -0.08
        ax.text(
            bar.get_width() + offset,
            bar.get_y() + bar.get_height() / 2,
            f"{val:.4f}",
            va="center",
            fontsize=12,
            fontweight="bold",
        )

    ax.set_xlabel("因子载荷 (Factor Loading)", fontsize=13)
    ax.set_title(
        "身心健康综合因子 (Wellbeing_Factor) 载荷矩阵",
        fontsize=15,
        fontweight="bold",
        pad=15,
    )
    ax.axvline(x=0, color=COLOR_GRAY, linestyle="--", linewidth=0.8)
    ax.grid(axis="x", alpha=0.3, linestyle="--")

    # 添加方差解释率注释
    ax.text(
        0.98,
        0.02,
        f"方差解释率: {explained_ratio * 100:.2f}%",
        transform=ax.transAxes,
        ha="right",
        va="bottom",
        fontsize=11,
        color=COLOR_GRAY,
        bbox=dict(boxstyle="round,pad=0.3", facecolor="lightyellow", alpha=0.8),
    )

    plt.tight_layout()
    save_path = os.path.join(output_dir, "figures", "Factor_Loadings.png")
    plt.savefig(save_path, dpi=300, bbox_inches="tight")
    plt.close()
    print(f"{save_path} 已保存")

    # 导出 CSV
    csv_path = os.path.join(output_dir, "tables", "Factor_Loadings.csv")
    loadings_df.to_csv(csv_path, encoding="utf-8-sig")
    print(f"{csv_path} 已保存")

    return loadings_df


def generate_descriptive_statistics(df: pd.DataFrame, output_dir: str) -> pd.DataFrame:
    """
    功能说明：按抑郁/非抑郁分组，计算核心变量的描述性统计并执行独立样本 t 检验

    参数：
        df (pd.DataFrame): 完整的建模数据集（含 Depression 列）
        output_dir (str): 输出文件保存目录

    返回：
        pd.DataFrame: 描述性统计结果表
    """
    print("\n" + "=" * 60)
    print(" 描述性统计表 (Descriptive Statistics)")
    print("=" * 60)

    # 分组：抑郁组 vs 非抑郁组
    dep_group = df[df["Depression"] == 1]
    non_dep_group = df[df["Depression"] == 0]

    # 只对核心建模变量做描述统计，与主 pipeline 保持一致
    target_cols = CORE_FEATURE_COLS

    # 中文变量名映射 - 覆盖所有核心变量
    cn_names = {
        "CGPA": "累计绩点",
        "Study_Hours": "学习时长",
        "Stress_Level": "压力等级",
        "Sleep_Duration": "睡眠时长",
        "Physical_Activity": "体育运动",
        "Stress_High_Flag": "高压跃变标记",
    }

    desc_rows = []
    for col in target_cols:
        # Welch t 检验（不假设方差齐性，更稳健）
        t_stat, p_val = stats.ttest_ind(
            dep_group[col].dropna(),
            non_dep_group[col].dropna(),
            equal_var=False,
        )

        desc_rows.append(
            {
                "变量": cn_names.get(col, col),
                "变量(英文)": col,
                "全样本均值": f"{df[col].mean():.4f}",
                "全样本标准差": f"{df[col].std():.4f}",
                "抑郁组均值": f"{dep_group[col].mean():.4f}",
                "抑郁组标准差": f"{dep_group[col].std():.4f}",
                "非抑郁组均值": f"{non_dep_group[col].mean():.4f}",
                "非抑郁组标准差": f"{non_dep_group[col].std():.4f}",
                "t统计量": f"{t_stat:.4f}",
                "P值": f"{p_val:.6f}",
                "显著性": "***"
                if p_val < 0.001
                else ("**" if p_val < 0.01 else ("*" if p_val < 0.05 else "ns")),
            }
        )

    desc_df = pd.DataFrame(desc_rows)

    # 打印核心信息
    print(f"  样本总量: {len(df)}")
    print(f"  抑郁组人数: {len(dep_group)} ({len(dep_group) / len(df) * 100:.2f}%)")
    print(
        f"  非抑郁组人数: {len(non_dep_group)} ({len(non_dep_group) / len(df) * 100:.2f}%)"
    )
    print(
        f"\n{desc_df[['变量', '抑郁组均值', '非抑郁组均值', 'P值', '显著性']].to_string(index=False)}"
    )

    # 导出 CSV
    csv_path = os.path.join(output_dir, "tables", "Descriptive_Statistics.csv")
    desc_df.to_csv(csv_path, index=False, encoding="utf-8-sig")
    print(f"\n {csv_path} 已保存")

    return desc_df


def generate_lrt_test(train_df: pd.DataFrame, output_dir: str) -> pd.DataFrame:
    """
    功能说明：执行似然比检验 (LRT)，验证 CGPA 非线性效应是否显著

    参数：
        train_df (pd.DataFrame): 训练集数据
        output_dir (str): 输出文件保存目录

    返回：
        pd.DataFrame: LRT 检验结果

    说明：
        当前主模型中仅 CGPA 使用了 RCS 非线性项，因此 LRT 只检验 CGPA。
        其他变量（Stress_Level 等）以线性项进入模型，不需要非线性检验。
    """
    print("\n" + "=" * 60)
    print("似然比检验 (Likelihood Ratio Test)")
    print("=" * 60)

    # 完整模型（含 RCS 非线性项）- 与 master_pipeline.py 公式一致
    full_model = smf.glm(
        formula=RCS_FORMULA,
        data=train_df,
        family=sm.families.Binomial(),
    ).fit()

    # 对照模型：CGPA 仅保留线性项（去掉 RCS）
    reduced_formula = (
        "Depression ~ CGPA + Stress_Level + Sleep_Duration "
        "+ Physical_Activity + Study_Hours + Stress_High_Flag"
    )
    reduced_model = smf.glm(
        formula=reduced_formula,
        data=train_df,
        family=sm.families.Binomial(),
    ).fit()

    # 计算 CGPA 非线性效应的 LRT
    # 原理: LR = -2 * (L_reduced - L_full)，服从卡方分布
    lr_stat = -2 * (reduced_model.llf - full_model.llf)
    df_diff = int(full_model.df_model - reduced_model.df_model)
    p_value = stats.chi2.sf(lr_stat, df_diff)

    print(f"  完整模型 Log-Likelihood: {full_model.llf:.4f}")
    print(f"  简化模型 Log-Likelihood: {reduced_model.llf:.4f}")
    print(f"  ─────────────────────────────────────────────────")
    print(f"  CGPA 非线性检验:")
    print(f"    LR 统计量 = {lr_stat:.4f}")
    print(f"    自由度差 = {df_diff}")
    sig = "***" if p_value < 0.001 else ("**" if p_value < 0.01 else ("*" if p_value < 0.05 else ""))
    print(f"    P 值 = {p_value:.6f} {sig}")

    lrt_df = pd.DataFrame(
        [
            {
                "检验对象": "CGPA (RCS非线性 vs 线性)",
                "完整模型LL": f"{full_model.llf:.4f}",
                "简化模型LL": f"{reduced_model.llf:.4f}",
                "LR统计量": f"{lr_stat:.4f}",
                "自由度差": df_diff,
                "P值": f"{p_value:.6f}",
                "结论": "非线性显著" if p_value < 0.05 else "无显著非线性",
            },
        ]
    )

    csv_path = os.path.join(output_dir, "tables", "LRT_Results.csv")
    lrt_df.to_csv(csv_path, index=False, encoding="utf-8-sig")
    print(f"\n  {csv_path} 已保存")

    return lrt_df


def generate_feature_importance_chart(
    rf_model: RandomForestClassifier,
    feature_names: list,
    output_dir: str,
) -> None:
    """
    功能说明：绘制随机森林特征重要性水平柱状图

    参数：
        rf_model (RandomForestClassifier): 训练好的随机森林模型
        feature_names (list): 特征名称列表
        output_dir (str): 输出文件保存目录

    返回：
        None
    """
    print("\n" + "=" * 60)
    print("特征重要性柱状图 (Feature Importance)")
    print("=" * 60)

    # 提取特征重要性并排序（升序排列，绘图时高重要的在顶部）
    importances = rf_model.feature_importances_
    feat_imp = pd.DataFrame(
        {
            "Feature": feature_names,
            "Importance": importances,
        }
    ).sort_values("Importance", ascending=True)

    # 中文标签 - 与 master_pipeline.py 的 cn_map 一致
    cn_map = {
        "CGPA": "学术成绩",
        "Study_Hours": "学习时长",
        "Stress_Level": "压力等级",
        "Sleep_Duration": "睡眠时长",
        "Physical_Activity": "体育运动",
        "Stress_High_Flag": "高压跃变",
    }
    cn_labels = [f"{cn_map.get(f, f)}\n({f})" for f in feat_imp["Feature"]]

    # 使用渐变配色：重要性越高颜色越深（红色系）
    norm_vals = feat_imp["Importance"].values
    # 归一化到 [0.15, 0.95] 区间以获得可辨识的渐变
    norm_vals = 0.15 + 0.8 * (norm_vals - norm_vals.min()) / (
        norm_vals.max() - norm_vals.min() + 1e-10
    )
    cmap = plt.cm.Reds
    colors = [cmap(v) for v in norm_vals]

    fig, ax = plt.subplots(figsize=(11, 6))
    bars = ax.barh(
        cn_labels,
        feat_imp["Importance"],
        color=colors,
        edgecolor="white",
        height=0.6,
    )

    # 标注数值和百分比
    total_imp = feat_imp["Importance"].sum()
    for bar, val in zip(bars, feat_imp["Importance"]):
        pct = val / total_imp * 100
        ax.text(
            bar.get_width() + 0.008,
            bar.get_y() + bar.get_height() / 2,
            f"{val:.4f} ({pct:.1f}%)",
            va="center",
            fontsize=10,
            fontweight="bold",
        )

    ax.set_xlabel("基尼重要性 (Gini Importance)", fontsize=13)
    ax.set_title(
        "随机森林特征重要性排名 (Feature Importance Ranking)",
        fontsize=15,
        fontweight="bold",
        pad=15,
    )
    ax.grid(axis="x", alpha=0.3, linestyle="--")

    # 标注 Top-3 累计贡献率
    top3_sum = feat_imp["Importance"].nlargest(3).sum()
    ax.text(
        0.98,
        0.05,
        f"Top-3 累计贡献: {top3_sum / total_imp * 100:.1f}%",
        transform=ax.transAxes,
        ha="right",
        va="bottom",
        fontsize=11,
        color=COLOR_GRAY,
        bbox=dict(boxstyle="round,pad=0.3", facecolor="lightyellow", alpha=0.8),
    )

    plt.tight_layout()
    save_path = os.path.join(output_dir, "figures", "Feature_Importance_Bar.png")
    plt.savefig(save_path, dpi=300, bbox_inches="tight")
    plt.close()
    print(f"{save_path} 已保存")


def generate_pr_curve_comparison(
    y_test: pd.Series,
    y_prob_glm: np.ndarray,
    y_prob_dt: np.ndarray,
    y_prob_rf: np.ndarray,
    output_dir: str,
) -> None:
    """
    功能说明：绘制三模型 Precision-Recall 曲线叠加对比图

    参数：
        y_test (pd.Series): 测试集真实标签
        y_prob_glm (np.ndarray): RCS-GLM 模型预测概率
        y_prob_dt (np.ndarray): 决策树模型预测概率
        y_prob_rf (np.ndarray): 随机森林模型预测概率
        output_dir (str): 输出文件保存目录

    返回：
        None
    """
    print("\n" + "=" * 60)
    print("PR 曲线三模型叠加对比图")
    print("=" * 60)

    # 计算各模型的 PR-AUC
    pr_auc_glm = average_precision_score(y_test, y_prob_glm)
    pr_auc_dt = average_precision_score(y_test, y_prob_dt)
    pr_auc_rf = average_precision_score(y_test, y_prob_rf)

    # 计算各模型的 PR 曲线坐标点
    prec_glm, rec_glm, _ = precision_recall_curve(y_test, y_prob_glm)
    prec_dt, rec_dt, _ = precision_recall_curve(y_test, y_prob_dt)
    prec_rf, rec_rf, _ = precision_recall_curve(y_test, y_prob_rf)

    # ---- 绘制叠加 PR 曲线 ----
    fig, ax = plt.subplots(figsize=(10, 7))

    # 三条模型曲线
    ax.plot(
        rec_glm,
        prec_glm,
        color=COLOR_RED,
        linewidth=2.5,
        label=f"RCS-GLM (PR-AUC = {pr_auc_glm:.4f})",
    )
    ax.plot(
        rec_dt,
        prec_dt,
        color=COLOR_BLUE,
        linewidth=2.5,
        label=f"Decision Tree (PR-AUC = {pr_auc_dt:.4f})",
    )
    ax.plot(
        rec_rf,
        prec_rf,
        color=COLOR_GREEN,
        linewidth=2.5,
        label=f"Random Forest (PR-AUC = {pr_auc_rf:.4f})",
    )

    # 随机基线 = 正类比例（无信息分类器的预期表现）
    baseline = y_test.mean()
    ax.axhline(
        y=baseline,
        color=COLOR_GRAY,
        linestyle="--",
        linewidth=1.2,
        label=f"随机基线 (Prevalence = {baseline:.4f})",
    )

    ax.set_xlabel("召回率 (Recall)", fontsize=13)
    ax.set_ylabel("精确率 (Precision)", fontsize=13)
    ax.set_title(
        "三模型 Precision-Recall 曲线对比",
        fontsize=15,
        fontweight="bold",
        pad=15,
    )
    ax.legend(loc="upper right", fontsize=11, framealpha=0.9)
    ax.grid(True, alpha=0.3, linestyle="--")
    ax.set_xlim([0, 1.02])
    ax.set_ylim([0, 1.02])

    plt.tight_layout()
    save_path = os.path.join(output_dir, "figures", "PR_Curve_Comparison.png")
    plt.savefig(save_path, dpi=300, bbox_inches="tight")
    plt.close()
    print(f"{save_path} 已保存")


def main():
    """
    功能说明：补充分析主流程，按顺序执行所有缺失图表的生成

    执行流程：
        1. 加载数据并执行全局统一拆分（与 master_pipeline 一致）
        2. 生成因子载荷矩阵图（结构验证用途）
        3. 生成描述性统计表（仅核心变量）
        4. 执行似然比检验（仅检验 CGPA 非线性）
        5. 训练模型并生成特征重要性柱状图
        6. 生成 PR 曲线三模型叠加对比图
    """

    current_dir = os.path.dirname(os.path.abspath(__file__))
    project_dir = os.path.join(current_dir, "..")
    output_dir = os.path.join(project_dir, "outputs")

    # ====== 数据加载 ======
    model_data_path = os.path.join(project_dir, "data", "高级双层构建结果.csv")
    raw_data_path = os.path.join(
        current_dir, "..", "..", "文件", "学生交叉分组标签_2.csv"
    )

    if not os.path.exists(model_data_path):
        print(f"❌ 建模数据缺失：{model_data_path}")
        return
    if not os.path.exists(raw_data_path):
        print(f"❌ 原始数据缺失：{raw_data_path}")
        return

    df = pd.read_csv(model_data_path)
    raw_df = pd.read_csv(raw_data_path)

    # 确保阈值特征存在
    if "Stress_High_Flag" not in df.columns:
        df["Stress_High_Flag"] = (df["Stress_Level"] >= 8).astype(int)

    # 全局统一拆分（与 master_pipeline.py 完全一致的参数）
    train_df, test_df = train_test_split(
        df, test_size=0.3, random_state=RANDOM_STATE, stratify=df["Depression"]
    )

    # 使用与 master_pipeline.py 完全相同的核心特征集
    x_train = train_df[CORE_FEATURE_COLS].copy()
    y_train = train_df["Depression"]
    x_test = test_df[CORE_FEATURE_COLS].copy()
    y_test = test_df["Depression"]

    print(
        f"\n  数据加载完成：总样本 {len(df)}，训练集 {len(train_df)}，测试集 {len(test_df)}"
    )
    print(f"  核心特征集：{', '.join(CORE_FEATURE_COLS)}")

    # ====== 因子载荷矩阵（结构验证，不影响主模型） ======
    generate_factor_loadings(raw_df, output_dir)

    # ====== 描述性统计表 ======
    generate_descriptive_statistics(df, output_dir)

    # ====== 似然比检验 ======
    generate_lrt_test(train_df, output_dir)

    # ====== 训练三个模型（与 master_pipeline 完全一致的参数） ======
    print("\n" + "=" * 60)
    print(" 重训练三模型（保证数据/参数与主 pipeline 一致）")
    print("=" * 60)

    # 模型 1: RCS-GLM（与 master_pipeline.py 公式完全一致）
    glm_model = smf.glm(
        formula=RCS_FORMULA,
        data=train_df,
        family=sm.families.Binomial(),
    ).fit()
    y_prob_glm = glm_model.predict(test_df).values

    # 模型 2: 决策树（与 master_pipeline.py 参数完全一致）
    dt_model = DecisionTreeClassifier(
        max_depth=3, class_weight="balanced", random_state=RANDOM_STATE
    )
    dt_model.fit(x_train, y_train)
    y_prob_dt = dt_model.predict_proba(x_test)[:, 1]

    # 模型 3: 随机森林（与 master_pipeline.py 参数完全一致）
    rf_model = RandomForestClassifier(
        n_estimators=150,
        max_depth=5,
        class_weight="balanced_subsample",
        random_state=RANDOM_STATE,
    )
    rf_model.fit(x_train, y_train)
    y_prob_rf = rf_model.predict_proba(x_test)[:, 1]

    print("三模型训练完成")

    # ====== 特征重要性柱状图 ======
    generate_feature_importance_chart(rf_model, list(x_train.columns), output_dir)

    # ====== PR 曲线三模型叠加对比图 ======
    generate_pr_curve_comparison(y_test, y_prob_glm, y_prob_dt, y_prob_rf, output_dir)

    # ====== 总结 ======
    print(" 全部补充分析执行完毕！")
    outputs = [
        ("Factor_Loadings.png", "因子载荷矩阵图 (Step 1)"),
        ("Factor_Loadings.csv", "因子载荷数值数据 (Step 1)"),
        ("Descriptive_Statistics.csv", "描述性统计 + 组间 t 检验 (Table 1)"),
        ("LRT_Results.csv", "似然比检验 CGPA 非线性 (Step 2 补充)"),
        ("Feature_Importance_Bar.png", "特征重要性柱状图 (Step 4)"),
        ("PR_Curve_Comparison.png", "PR 曲线三模型叠加图 (Step 5)"),
    ]
    for filename, desc in outputs:
        full_path = os.path.join(
            output_dir, "figures" if filename.endswith(".png") else "tables", filename
        )
        status = "✅" if os.path.exists(full_path) else "❌"
        print(f"  {status} {filename:35s} - {desc}")


if __name__ == "__main__":
    main()
