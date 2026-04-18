import os
import warnings
from typing import Any, Dict, List

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import statsmodels.api as sm
import statsmodels.formula.api as smf
from matplotlib.ticker import PercentFormatter
from patsy import build_design_matrices
from scipy.special import expit
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import average_precision_score, precision_recall_curve
from sklearn.model_selection import train_test_split
from sklearn.tree import DecisionTreeClassifier, plot_tree

try:
    from pygam import LogisticGAM, s, f as f_term

    PYGAM_AVAILABLE = True
except Exception:
    # 这里做降级处理：即使本机没有安装 pygam，也不影响主解释模型继续运行。
    LogisticGAM = None
    s = None
    f_term = None
    PYGAM_AVAILABLE = False

warnings.filterwarnings("ignore")

# 设置中文图形输出字体
plt.rcParams["font.sans-serif"] = ["Arial Unicode MS"]
plt.rcParams["axes.unicode_minus"] = False

# ====================== 核心建模变量 ======================
# 这是最终抑郁风险机制解释模型使用的全部变量
# 全部使用原始变量，保证机制可解释，不使用合成因子
# CGPA：学业成绩（用RCS处理非线性）
# Stress_High_Flag：压力跳变特征（机制解释核心）
CORE_FEATURE_COLS = [
    "CGPA",
    "Study_Hours",
    "Stress_Level",
    "Sleep_Duration",
    "Physical_Activity",
    "Stress_High_Flag",
]


def print_separator(title: str) -> None:
    """
    打印分割线，让输出结果按模块清晰分开。
    """
    print("\n" + "=" * 75)
    print(f" {title} ")
    print("=" * 75)


def evaluate_and_report(model_name: str, y_true: pd.Series, y_prob: np.ndarray) -> Dict[str, Any]:
    """
    统一模型评估函数：适用于不平衡数据集，重点关注PR-AUC而非传统AUC
    计算指标：PR-AUC、最佳F1阈值、召回率、F1分数
    :param model_name: 模型名称
    :param y_true: 真实标签
    :param y_prob: 预测概率
    :return: 评估指标字典
    """
    # NaN check: RCS-GLM may produce NaN on extreme extrapolation
    if np.any(np.isnan(y_prob)):
        nan_count = int(np.isnan(y_prob).sum())
        print(f"  {model_name}: {nan_count} NaN predictions replaced with 0.5")
        y_prob = np.nan_to_num(y_prob, nan=0.5)

    # PR-AUC 适合衡量低患病率场景下模型对阳性个体的识别质量。
    pr_auc = average_precision_score(y_true, y_prob)
    precisions, recalls, thresholds = precision_recall_curve(y_true, y_prob)

    # 极端情况下如果模型没有可用阈值，返回 NaN 并显式标记不可计算，
    if len(thresholds) == 0:
        return {
            "Model": model_name,
            "PR-AUC": float(pr_auc),
            "Best_Threshold": np.nan,
            "Recall": np.nan,
            "F1_Score": np.nan,
            "Has_Valid_Threshold": False,
        }

    # precision_recall_curve 返回的 thresholds 比 precision/recall 少一（因为最后一个precision/recall 对应阈值无穷大的情况）
    # 所以 F1 只能对前 len(thresholds) 个位置计算。
    f1_scores = 2 * (precisions[:-1] * recalls[:-1]) / (precisions[:-1] + recalls[:-1] + 1e-10)
    best_idx = int(np.argmax(f1_scores))

    return {
        "Model": model_name,
        "PR-AUC": float(pr_auc),
        "Best_Threshold": float(thresholds[best_idx]),
        "Recall": float(recalls[best_idx]),
        "F1_Score": float(f1_scores[best_idx]),
        "Has_Valid_Threshold": True,
    }


def make_psd(matrix: np.ndarray) -> np.ndarray:
    """
    将矩阵修正为半正定矩阵，解决参数抽样时的数值稳定性问题
    用于RCS曲线置信区间的稳健计算
    :param matrix: 原始协方差矩阵
    :return: 修正后的半正定矩阵
    """
    eigenvalues, eigenvectors = np.linalg.eigh(matrix)
    clipped_eigenvalues = np.clip(eigenvalues, 1e-10, None)
    return (eigenvectors * clipped_eigenvalues) @ eigenvectors.T


def extract_statistical_metrics(model: Any) -> pd.DataFrame:
    """
    从GLM模型中提取论文标准统计量：优势比(OR)、95%置信区间、P值
    对 RCS 样条基函数不直接输出 exp(beta)，避免把基函数系数误读成 CGPA 的分段 OR。
    :param model: 训练完成的statsmodels GLM模型
    :return: 统计结果数据表
    """
    params = model.params
    conf = model.conf_int()
    pvalues = model.pvalues

    rows = []
    has_cgpa_spline = False
    for var in params.index:
        # 截距项通常不作为论文中的核心解释对象，这里直接跳过。
        if var == "Intercept":
            continue
        if var.startswith("cr(CGPA, df=4)"):
            has_cgpa_spline = True
            continue

        pval = pvalues[var]
        # 显著性标记：*** p<0.001, ** p<0.01, * p<0.05
        stars = ""
        if pval < 0.001:
            stars = "***"
        elif pval < 0.01:
            stars = "**"
        elif pval < 0.05:
            stars = "*"

        rows.append(
            {
                "Variable": var,
                "Effect_Type": "Linear / binary term",
                "Odds Ratio (OR)": round(float(np.exp(params[var])), 4),
                "95% CI Lower": round(float(np.exp(conf.loc[var, 0])), 4),
                "95% CI Upper": round(float(np.exp(conf.loc[var, 1])), 4),
                "P-value": round(float(pval), 6),
                "Significance": stars,
                "Interpretation_Note": "",
            }
        )

    if has_cgpa_spline:
        rows.insert(
            0,
            {
                "Variable": "CGPA",
                "Effect_Type": "Restricted cubic spline",
                "Odds Ratio (OR)": np.nan,
                "95% CI Lower": np.nan,
                "95% CI Upper": np.nan,
                "P-value": np.nan,
                "Significance": "",
                "Interpretation_Note": "Use Figure 2 and LRT_Results.csv for the CGPA non-linear effect.",
            },
        )

    return pd.DataFrame(rows)


def build_standardized_rcs_curve(
    model: Any,
    reference_df: pd.DataFrame,
    cgpa_values: np.ndarray,
    n_draws: int = 120,
    random_state: int = 42,
) -> pd.DataFrame:
    """
    构建【全样本平均边际标准化】RCS曲线（群体水平解释，最适合论文发表）
    方法：固定其他所有变量，仅改变CGPA，计算群体平均风险
    同时计算95%置信区间（参数抽样法）
    :param model: RCS-GLM模型
    :param reference_df: 全量数据集
    :param cgpa_values: CGPA取值序列
    :param n_draws: 参数抽样次数
    :param random_state: 随机种子
    :return: 风险曲线数据框
    """
    design_info = model.model.data.design_info
    params = model.params.to_numpy()
    sampled_params = None

    try:
        # 对参数做多元正态抽样，用于计算更加稳健的曲线置信区间。
        cov = make_psd(model.cov_params().to_numpy())
        rng = np.random.default_rng(random_state)
        sampled_params = rng.multivariate_normal(params, cov, size=n_draws)
    except Exception as exc:
        # 如果抽样失败，退回简单近似区间，但不让主流程中断。
        print(f" RCS 曲线置信区间抽样失败，将使用近似区间：{exc}")

    # 构造基础数据框，仅保留核心特征
    base_df = reference_df[CORE_FEATURE_COLS].copy()
    curve_rows = []

    for cgpa_value in cgpa_values:
        # 为每个 CGPA 取值构造一个“全体样本都拥有相同 CGPA”的场景。
        scenario_df = base_df.copy()
        scenario_df["CGPA"] = cgpa_value
        design_matrix = build_design_matrices([design_info], scenario_df, return_type="dataframe")[0].to_numpy()

        # 先算点估计：所有样本在该 CGPA 下的平均预测风险。
        point_predictions = expit(design_matrix @ params)
        mean_prob = float(point_predictions.mean())

        if sampled_params is not None:
            # 再对参数抽样结果逐次计算平均风险，形成 95% 置信区间。
            sampled_mean_probs = expit(design_matrix @ sampled_params.T).mean(axis=0)
            lower, upper = np.quantile(sampled_mean_probs, [0.025, 0.975])
        else:
            # 兜底方案：用样本均值的标准误近似画出区间，虽然更粗，但能保证产出稳定。
            se = point_predictions.std(ddof=1) / np.sqrt(len(point_predictions))
            lower = max(0.0, mean_prob - 1.96 * se)
            upper = min(1.0, mean_prob + 1.96 * se)

        curve_rows.append(
            {
                "CGPA": float(cgpa_value),
                "Mean_Predicted_Risk": mean_prob,
                "CI_Lower_95": float(lower),
                "CI_Upper_95": float(upper),
            }
        )

    return pd.DataFrame(curve_rows)


def find_threshold_crossings(x_values: np.ndarray, y_values: np.ndarray, threshold: float) -> List[float]:
    """
    寻找风险曲线与最佳阈值的交点
    用于将概率阈值转化为可解释的CGPA临界值
    :param x_values: CGPA轴数值
    :param y_values: 预测风险概率
    :param threshold: 最佳筛查阈值
    :return: 交点对应的CGPA值
    """
    crossings: List[float] = []

    for idx in range(len(x_values) - 1):
        x0, x1 = x_values[idx], x_values[idx + 1]
        y0, y1 = y_values[idx], y_values[idx + 1]

        # 点正好落在阈值上
        if np.isclose(y0, threshold):
            crossings.append(float(x0))
            continue

        # 只有曲线一上一下穿过阈值线时，才说明这个区间存在交点。
        if (y0 - threshold) * (y1 - threshold) < 0:
            slope = (y1 - y0) / (x1 - x0)
            crossing_x = x0 + (threshold - y0) / slope
            crossings.append(float(crossing_x))

    # 检查最后一个点
    if np.isclose(y_values[-1], threshold):
        crossings.append(float(x_values[-1]))

    return crossings


def save_threshold_summary(curve_df: pd.DataFrame, best_threshold: float, save_path: str) -> List[float]:
    """
    保存最佳筛查阈值与对应CGPA临界值到表格
    用于论文结果展示与临床筛查落地
    :param curve_df: 风险曲线数据
    :param best_threshold: 最佳阈值
    :param save_path: 保存路径
    :return: 交点CGPA值
    """
    mean_curve = curve_df["Mean_Predicted_Risk"].to_numpy()
    cgpa_axis = curve_df["CGPA"].to_numpy()
    crossings = find_threshold_crossings(cgpa_axis, mean_curve, best_threshold)

    pd.DataFrame(
        [
            {
                "Threshold_Label": "F1 最优筛查阈值",
                "Threshold_Value": round(float(best_threshold), 6),
                "Crossing_CGPA": ", ".join(f"{value:.3f}" for value in crossings) or "无交点",
            }
        ]
    ).to_csv(save_path, index=False, encoding="utf-8-sig")

    return crossings


def save_invalid_threshold_summary(save_path: str) -> None:
    """
    当模型未产生可用阈值时，导出一份明确标记“不可计算”的摘要表，
    避免后续阅读者把缺失结果误解为真实阈值。
    """
    pd.DataFrame(
        [
            {
                "Threshold_Label": "F1 最优筛查阈值",
                "Threshold_Value": "不可计算",
                "Crossing_CGPA": "不可计算",
            }
        ]
    ).to_csv(save_path, index=False, encoding="utf-8-sig")


def plot_rcs_curve(curve_df: pd.DataFrame, best_threshold: float, save_path: str) -> None:
    """
    绘制标准化 RCS 曲线，并把最佳筛查阈值叠加到图上，
    让读图的人能同时看到“风险形态”和“筛查界线”。
    """
    fig, ax = plt.subplots(figsize=(11, 7))

    x_values = curve_df["CGPA"].to_numpy()
    mean_curve = curve_df["Mean_Predicted_Risk"].to_numpy()
    lower_curve = curve_df["CI_Lower_95"].to_numpy()
    upper_curve = curve_df["CI_Upper_95"].to_numpy()

    # 红线展示总体平均风险曲线，阴影带展示不确定性范围。
    ax.plot(x_values, mean_curve, color="#d9534f", linewidth=3, label="全样本平均预测风险")
    ax.fill_between(x_values, lower_curve, upper_curve, color="#d9534f", alpha=0.15, label="95% 置信区间")

    # 只有当阈值真实可用时才叠加筛查线，避免把缺失结果伪装成正式发现。
    if pd.notna(best_threshold):
        ax.axhline(
            best_threshold,
            color="#1f4e79",
            linestyle="--",
            linewidth=2,
            label=f"F1 最优筛查阈值 ({best_threshold:.1%})",
        )
        ax.text(
            x_values.max() - 0.05,
            min(best_threshold + 0.012, 0.98),
            "高于该线：建议重点关注 / 优先复筛",
            color="#1f4e79",
            fontsize=11,
            ha="right",
            va="bottom",
            bbox={
                "boxstyle": "round,pad=0.25",
                "facecolor": "white",
                "edgecolor": "#1f4e79",
                "alpha": 0.92,
            },
        )

    ax.set_title("RCS 标准化曲线：CGPA 与抑郁风险的群体平均非线性关系", fontsize=16)
    ax.set_xlabel("CGPA 分数 (0~4.0)", fontsize=13)
    ax.set_ylabel("群体平均预测抑郁概率", fontsize=13)
    ax.yaxis.set_major_formatter(PercentFormatter(xmax=1.0, decimals=0))
    ax.grid(True, linestyle="--", alpha=0.5)
    ax.legend(loc="upper right", fontsize=11)

    fig.savefig(save_path, dpi=300, bbox_inches="tight")
    plt.close(fig)


def generate_feature_importance_chart(
    rf_model: RandomForestClassifier,
    feature_names: List[str],
    save_path: str,
) -> None:
    """
    绘制随机森林特征重要性水平条形图
    展示各变量对风险排序的贡献度，用于模型稳健性验证
    """
    feat_imp = (
        pd.DataFrame({"Feature": feature_names, "Importance": rf_model.feature_importances_})
        .sort_values("Importance", ascending=True)
        .reset_index(drop=True)
    )

    # 中文标签帮助论文图和答辩图直接复用，避免只剩英文变量名。
    cn_map = {
        "CGPA": "学术成绩",
        "Study_Hours": "学习时长",
        "Stress_Level": "压力等级",
        "Sleep_Duration": "睡眠时长",
        "Physical_Activity": "体育运动",
        "Stress_High_Flag": "高压跃变",
    }
    labels = [f"{cn_map.get(name, name)}\n({name})" for name in feat_imp["Feature"]]

    fig, ax = plt.subplots(figsize=(11, 6))
    bars = ax.barh(labels, feat_imp["Importance"], color=plt.cm.Reds(np.linspace(0.35, 0.85, len(feat_imp))))

    total_importance = feat_imp["Importance"].sum()
    for bar, value in zip(bars, feat_imp["Importance"]):
        pct = 100 * value / total_importance if total_importance > 0 else 0.0
        ax.text(
            bar.get_width() + 0.008,
            bar.get_y() + bar.get_height() / 2,
            f"{value:.4f} ({pct:.1f}%)",
            va="center",
            fontsize=11,
        )

    ax.set_xlabel("随机森林 GINI 不纯度消减贡献量", fontsize=13)
    ax.set_title("随机森林特征重要性：排序能力与稳健性对照", fontsize=15, pad=15)
    ax.grid(axis="x", alpha=0.3, linestyle="--")

    fig.tight_layout()
    fig.savefig(save_path, dpi=300, bbox_inches="tight")
    plt.close(fig)


def run_gam_probe(x_train: pd.DataFrame, y_train: pd.Series) -> None:
    """
    GAM 只承担“先发现非线性趋势”的探索职责，
    它帮助证明后续使用 RCS 不是拍脑袋，而是有方法学上的先验证据。
    """
    print_separator("[模块 2A] GAM 探路：探索潜在非线性趋势")

    if not PYGAM_AVAILABLE:
        print("⚠️ 当前环境未安装 pygam，跳过 GAM 探路阶段。")
        return

    print("正在使用 GAM 对连续变量进行非参数平滑探路...")
    gam_model = LogisticGAM(s(0) + s(1) + s(2) + s(3) + s(4) + f_term(5))

    try:
        gam_model.fit(x_train.values, y_train.values)
        print("✔ GAM 拟合成功。它只负责探路，不进入最终三模型量化对比。")

        # edof_per_coef 是“逐系数”的自由度，这里需要先按 term 聚合，
        # 才能得到每个特征层面的 EDF，避免把前几个样条系数误当成特征 EDF。
        feature_names = list(x_train.columns)
        edof_per_coef = np.asarray(gam_model.statistics_["edof_per_coef"])
        print("\n  GAM 各特征有效自由度 (EDF)：")
        for term_idx, name in enumerate(feature_names):
            try:
                coef_idx = gam_model.terms.get_coef_indices(term_idx)
                edf = float(edof_per_coef[coef_idx].sum())
                if name == "Stress_High_Flag":
                    print(f"    {name:<20s}  EDF = {edf:.2f} <- factor term (not used for curve-shape inference)")
                else:
                    tag = " <- non-linear" if edf > 1.0 else ""
                    print(f"    {name:<20s}  EDF = {edf:.2f}{tag}")
            except (KeyError, IndexError):
                pass

        try:
            aic_val = gam_model.statistics_["AIC"]
            print(f"\n  GAM AIC: {aic_val:.2f}")
        except (KeyError, AttributeError):
            pass

    except Exception as exc:
        print(f"⚠️ GAM 拟合失败，已跳过该阶段：{exc}")


def print_model_comparison(results: List[Dict[str, Any]]) -> None:
    """
    统一打印三个模型的评估结果：
    RCS-GLM（主解释）、决策树（规则）、随机森林（对照）
    """
    print("\n" + "=" * 88)
    print(f"{'模型名称 (Model)':<24} | {'PR-AUC':<8} | {'最佳阈值':<10} | {'Recall':<8} | {'F1':<8}")
    print("-" * 88)
    for result in results:
        threshold_text = f"{result['Best_Threshold']:.4f}" if pd.notna(result["Best_Threshold"]) else "N/A"
        recall_text = f"{result['Recall']:.4f}" if pd.notna(result["Recall"]) else "N/A"
        f1_text = f"{result['F1_Score']:.4f}" if pd.notna(result["F1_Score"]) else "N/A"
        print(
            f"{result['Model']:<24} | "
            f"{result['PR-AUC']:.4f}   | "
            f"{threshold_text:<10} | "
            f"{recall_text:<8} | "
            f"{f1_text:<8}"
        )
    print("=" * 88)
    print("注：GAM 仅用于探索性探路，不进入最终三模型量化对比。")


def build_model_comparison_table(results: List[Dict[str, Any]]) -> pd.DataFrame:
    """
    将统一评估结果转为正式表格，便于论文 Table 4 直接归档和复核。
    """
    rows = []
    for result in results:
        rows.append(
            {
                "Model": result["Model"],
                "PR-AUC": round(float(result["PR-AUC"]), 4),
                "Best_Threshold": round(float(result["Best_Threshold"]), 4)
                if pd.notna(result["Best_Threshold"])
                else np.nan,
                "Recall": round(float(result["Recall"]), 4) if pd.notna(result["Recall"]) else np.nan,
                "F1_Score": round(float(result["F1_Score"]), 4) if pd.notna(result["F1_Score"]) else np.nan,
                "Has_Valid_Threshold": bool(result["Has_Valid_Threshold"]),
            }
        )
    return pd.DataFrame(rows)


def main() -> None:
    """
    主程序入口：严格按照研究设计流程执行
    1. 数据加载与统一 train/test 划分
    2. GAM 非线性探路
    3. RCS-GLM 主解释模型（核心）
    4. 决策树生成可解释筛查规则
    5. 随机森林作为稳健性对照
    6. 统一模型评估与结果输出
    """
    print_separator("[模块 1] 数据载入与统一实验切分")
    current_dir = os.path.dirname(os.path.abspath(__file__))
    project_dir = os.path.join(current_dir, "..")
    figures_dir = os.path.join(project_dir, "outputs", "figures")
    tables_dir = os.path.join(project_dir, "outputs", "tables")
    source_path = os.path.join(project_dir, "data", "高级双层构建结果.csv")

    # 确保图表和表格目录存在，避免导出结果时因为目录缺失而报错。
    os.makedirs(figures_dir, exist_ok=True)
    os.makedirs(tables_dir, exist_ok=True)

    if not os.path.exists(source_path):
        print(f"❌ 数据文件缺失：{source_path}\n请先运行 factor_analysis.py 构建底表数据。")
        return

    print("成功加载 `高级双层构建结果.csv`。")
    df = pd.read_csv(source_path)

    # 如果底表里还没有阈值特征，就现场补建，避免主流程因为前序缺失而中断。
    if "Stress_High_Flag" not in df.columns:
        print("未检测到 Stress_High_Flag，执行在线构造...")
        df["Stress_High_Flag"] = (df["Stress_Level"] >= 8).astype(int)

    # 明确检查正式主模型必须依赖的字段，防止因为底表版本不对导致后续结果失真。
    required_cols = CORE_FEATURE_COLS + ["Depression"]
    missing_cols = [col for col in required_cols if col not in df.columns]
    if missing_cols:
        print(f"❌ 当前底表缺少正式主线所需字段：{', '.join(missing_cols)}")
        print("请先重新运行 factor_analysis.py 生成最新版底表。")
        return

    # 所有模型共享同一次训练/测试切分，保证后续对比公平而且可复现。
    train_df, test_df = train_test_split(
        df,
        test_size=0.3,
        random_state=42,
        stratify=df["Depression"],
    )
    x_train = train_df[CORE_FEATURE_COLS].copy()
    y_train = train_df["Depression"]
    x_test = test_df[CORE_FEATURE_COLS].copy()
    y_test = test_df["Depression"]

    print(f" -> 全局统一切分完成。训练样本：{len(y_train)} | 测试样本：{len(y_test)}")
    print(f" -> 正式主线特征：{', '.join(CORE_FEATURE_COLS)}")

    # 先探路，再正式量化；GAM 的结果只作为方法学铺垫。
    run_gam_probe(x_train, y_train)

    # ====================== RCS-GLM 主解释模型 ======================
    print_separator("[模块 2B] RCS-GLM 主解释模型：量化核心非线性效应")
    # 模型公式：CGPA使用4自由度样条，其余变量线性纳入，保证可解释性
    rcs_formula = (
        "Depression ~ cr(CGPA, df=4) + Stress_Level + Sleep_Duration "
        "+ Physical_Activity + Study_Hours + Stress_High_Flag"
    )
    print(f"正式主模型方程：{rcs_formula}")

    # 二项分布GLM拟合，便于稳定输出 OR、置信区间 和 P 值。
    rcs_model = smf.glm(formula=rcs_formula, data=train_df, family=sm.families.Binomial()).fit()
    y_prob_rcs = rcs_model.predict(test_df).values
    rcs_eval = evaluate_and_report("RCS-GLM 主解释模型", y_test, y_prob_rcs)

    # 输出统计结果
    print("\n[RCS-GLM 统计解释摘要]")
    stats_df = extract_statistical_metrics(rcs_model)
    print(stats_df.to_string(index=False))

    # 导出正式主结果表，便于论文直接引用变量的 OR、CI 和显著性。
    stats_csv_path = os.path.join(tables_dir, "RCS_Statistical_Summary.csv")
    stats_df.to_csv(stats_csv_path, index=False, encoding="utf-8-sig")
    print(f"\n✔ OR / 95% CI / P-value 摘要已导出：{stats_csv_path}")

    # 构建标准化RCS风险曲线
    print("\n正在计算全样本平均边际标准化的 RCS 曲线...")
    cgpa_range = np.linspace(df["CGPA"].min(), df["CGPA"].max(), 80)
    # 仅使用训练集做边际标准化，避免测试集信息泄露到可视化中。
    rcs_curve_df = build_standardized_rcs_curve(rcs_model, train_df, cgpa_range, n_draws=120, random_state=42)

    # 导出标准化曲线原始数据，方便后续复核或用其他软件重绘。
    curve_csv_path = os.path.join(tables_dir, "RCS_Curve_Data.csv")
    rcs_curve_df.to_csv(curve_csv_path, index=False, encoding="utf-8-sig")

    # 把最佳阈值落到独立摘要表中，方便直接做筛查阈值解读。
    threshold_csv_path = os.path.join(tables_dir, "RCS_Threshold_Summary.csv")
    if rcs_eval["Has_Valid_Threshold"]:
        crossings = save_threshold_summary(rcs_curve_df, rcs_eval["Best_Threshold"], threshold_csv_path)
    else:
        crossings = []
        save_invalid_threshold_summary(threshold_csv_path)

    # 绘制并保存RCS曲线图
    plot_rcs_curve(rcs_curve_df, rcs_eval["Best_Threshold"], os.path.join(figures_dir, "RCS_Curve.png"))

    crossing_text = ", ".join(f"{value:.3f}" for value in crossings) if crossings else "无"
    print(f"✔ RCS 曲线数据已导出：{curve_csv_path}")
    if rcs_eval["Has_Valid_Threshold"]:
        print(f"✔ F1 最优筛查阈值：{rcs_eval['Best_Threshold']:.4f}；与曲线交点 CGPA：{crossing_text}")
    else:
        print("⚠️ 当前模型未产生可用的最佳阈值，阈值摘要已标记为“不可计算”。")
    print(f"✔ 阈值摘要已导出：{threshold_csv_path}")
    print(f"✔ 标准化 RCS 曲线图已导出：{os.path.join(figures_dir, 'RCS_Curve.png')}")

    print_separator("[模块 3] 决策树：将统计发现转译为筛查规则")
    # 决策树不负责主解释，只负责把复杂统计发现翻译成可执行规则。
    dt_model = DecisionTreeClassifier(max_depth=3, class_weight="balanced", random_state=42)
    dt_model.fit(x_train, y_train)
    y_prob_dt = dt_model.predict_proba(x_test)[:, 1]
    dt_eval = evaluate_and_report("Decision Tree 规则模型", y_test, y_prob_dt)

    plt.figure(figsize=(15, 9))
    plot_tree(
        dt_model,
        feature_names=x_train.columns,
        class_names=["未抑郁", "抑郁风险高"],
        filled=True,
        rounded=True,
        fontsize=10,
    )
    plt.title("决策树筛查规则图：生活与学习特征的 IF-THEN 转译", fontsize=15)
    dt_save_path = os.path.join(figures_dir, "Decision_Tree_Rules.png")
    plt.savefig(dt_save_path, dpi=300, bbox_inches="tight")
    plt.close()
    print(f"✔ 决策树规则图已导出：{dt_save_path}")

    # ====================== 随机森林：稳健性对照 ======================
    print_separator("[模块 4] 随机森林：作为排序能力与稳健性对照")
    # 随机森林提供的是整体排序能力和稳健性参照，不取代主解释模型的地位。
    rf_model = RandomForestClassifier(
        n_estimators=150,
        max_depth=5,
        class_weight="balanced_subsample",
        random_state=42,
    )
    rf_model.fit(x_train, y_train)
    y_prob_rf = rf_model.predict_proba(x_test)[:, 1]
    rf_eval = evaluate_and_report("Random Forest 对照模型", y_test, y_prob_rf)

    importances = rf_model.feature_importances_
    rankings = sorted(zip(x_train.columns, importances), key=lambda item: item[1], reverse=True)
    print("随机森林特征重要性排序：")
    for idx, (feature_name, importance) in enumerate(rankings, start=1):
        print(f"   Top {idx}: [{feature_name:<20}] 贡献度占比: {importance * 100:>5.2f}%")

    rf_chart_path = os.path.join(figures_dir, "Feature_Importance_Bar.png")
    generate_feature_importance_chart(rf_model, list(x_train.columns), rf_chart_path)
    print(f"✔ 随机森林特征重要性图已导出：{rf_chart_path}")

    # ====================== 三模型统一评估 ======================
    print_separator("[模块 5] 三模型统一评估")
    comparison_results = [rcs_eval, dt_eval, rf_eval]
    print_model_comparison(comparison_results)
    comparison_csv_path = os.path.join(tables_dir, "Table_4_Model_Comparison.csv")
    build_model_comparison_table(comparison_results).to_csv(
        comparison_csv_path, index=False, encoding="utf-8-sig"
    )
    print(f"✔ 三模型统一评估表已导出：{comparison_csv_path}")


    print_separator("[模块 6] 任务执行终点")
    print("主线已收敛为：GAM 探路 -> RCS-GLM 主解释 -> 决策树规则化 -> 随机森林对照。")
    print("主结果请优先查看 RCS 图、统计摘要表和阈值摘要表。")
    print("补充验证如描述统计、LRT 和 PR 曲线比较，仍建议放在 supplementary_analysis.py 中。")


if __name__ == "__main__":
    main()
