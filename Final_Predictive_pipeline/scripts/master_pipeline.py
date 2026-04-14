import os
import warnings

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import statsmodels.formula.api as smf  # RCS非线性回归
from pygam import LogisticGAM, s, f as f_term  # GAM广义相加模型（f重命名避免与循环变量冲突）
from sklearn.ensemble import RandomForestClassifier  # 随机森林
from sklearn.metrics import (  # 模型评估
    auc,
    average_precision_score,
    precision_recall_curve,
)
from sklearn.model_selection import train_test_split
from sklearn.tree import DecisionTreeClassifier, plot_tree  # 决策树+画图

warnings.filterwarnings("ignore")

# plt.rcParams['font.sans-serif'] = ['SimHei']      # Windows
plt.rcParams["font.sans-serif"] = ["Arial Unicode MS"]  # Mac
plt.rcParams["axes.unicode_minus"] = False


def print_separator(title):
    """
    打印分割线
    """
    print("\n" + "=" * 70)
    print(f" {title} ")
    print("=" * 70)


def evaluate_and_report(model_name, y_true, y_prob):
    """
    统一模型评估函数：所有模型共用一套评估标准，保证公平对比
        参数：
            model_name: 模型名称
            y_true: 真实标签（0=健康，1=抑郁）
            y_prob: 模型预测的概率值
        返回：
            包含PR-AUC、最佳阈值、召回率、F1分数的评估结果
    """
    # 计算PR-AUC（模型预测能力的核心指标）
    pr_auc = average_precision_score(y_true, y_prob)

    # 计算精确率、召回率、对应的阈值
    precisions, recalls, thresholds = precision_recall_curve(y_true, y_prob)
    # 计算F1分数，避免分母为0
    f1_scores = 2 * (precisions * recalls) / (precisions + recalls + 1e-10)

    # 获取最大 F1 对应的索引位置（最优阈值）
    best_idx = np.argmax(f1_scores)
    best_f1 = f1_scores[best_idx]
    best_recall = recalls[best_idx]
    # 防止索引越界
    # thresholds 长度比 precisions/recalls 少 1
    best_thresh = thresholds[best_idx] if best_idx < len(thresholds) else 0.5

    # 返回标准化的评估结果
    return {
        "Model": model_name,
        "PR-AUC": pr_auc,
        "Best_Threshold": best_thresh,
        "Recall": best_recall,
        "F1_Score": best_f1,
    }


def main():
    print_separator("[模块 1] 统一的预处理与公平的数据拆分")
    current_dir = os.path.dirname(os.path.abspath(__file__))
    # 项目根目录（scripts/ 的上一级）
    project_dir = os.path.join(current_dir, "..")
    # 拼接数据文件（位于 data/ 子目录）
    source_path = os.path.join(project_dir, "data", "高级双层构建结果.csv")

    if not os.path.exists(source_path):
        print(
            f"❌ 数据文件缺失：{source_path}\n请先运行 factor_analysis.py 构建底表数据。"
        )
        return

    print("成功加载 `高级双层构建结果.csv`。")
    df = pd.read_csv(source_path)

    # 确认阈值特征是否存在（前序脚本已生产）
    if "Stress_High_Flag" not in df.columns:
        print("未检测到 Stress_High_Flag，进行在线硬编码...")
        df["Stress_High_Flag"] = (df["Stress_Level"] >= 8).astype(int)

    # 定义全局拆分规则（保证后续所有模型对比都在同一个严格的标准线内）
    # random_state=42 保证结果可复现
    train_df, test_df = train_test_split(
        df, test_size=0.3, random_state=42, stratify=df["Depression"]
    )

    # 构建特征矩阵X和标签Y
    X_train = train_df.drop("Depression", axis=1)  # 训练集特征
    y_train = train_df["Depression"]  # 训练集标签
    X_test = test_df.drop("Depression", axis=1)  # 测试集特征
    y_test = test_df["Depression"]  # 测试集标签

    # 打印数据集拆分信息
    print(f" -> 全局统一切分完成。")
    print(
        f" -> 参与训练总人数: {len(y_train)}， 用于模型无偏考核的持出测试集人数: {len(y_test)}"
    )
    print(f" -> 全局随机种子: 42 (严抠一致性参数)")

    # ---------------------------------------------------------
    # ==================== 模块 2A：GAM 广义相加模型探路 ====================
    print_separator("[模块 2A] GAM 广义相加模型：全景非线性探路")

    print(" 正在使用 pyGAM 拟合非参数平滑曲线，探明各特征的非线性效应...")
    # 构建 GAM 模型：对连续特征使用样条平滑项 s()，对二值标志使用因子项 f()
    # 特征顺序依据 X_train 的列序来确定索引
    gam_model = LogisticGAM(
        s(0) + s(1) + s(2) + s(3) + s(4) + f_term(5)
    )

    try:
        gam_model.fit(X_train.values, y_train.values)
        print(
            "✔ GAM 模型拟合成功。已探明各分项连续特征的非线性连续效应曲线！"
        )
        print(
            "（GAM 的拟合为后续通过 RCS 施加显式打分奠定了事实基础）"
        )
    except Exception as e:
        print(f"❌ GAM 拟合失败: {e}")

    # ==================== 模块 2B：RCS 混合截断逻辑回归 ====================
    print_separator("[模块 2B] 混合 RCS 逻辑回归：生成剂量-反应曲线")

    print(" 正在组装受限立方样条 (RCS) 平滑反应预测器...")
    # 将非线性极强的 CGPA 与 Wellbeing_Factor 进行样条处理
    # cr=限制性立方样条，同时代入人工识别的截断点 Stress_High_Flag
    rcs_formula = "Depression ~ cr(CGPA, df=4) + cr(Wellbeing_Factor, df=4) + Study_Hours + Stress_High_Flag"
    print(f"📜 确立非线性核心方程：{rcs_formula}")

    # 拟合 RCS 混合逻辑回归模型，disp=False 关闭训练过程输出
    rcs_model = smf.logit(formula=rcs_formula, data=train_df).fit(disp=False)

    print("\n [RCS 混合回归核心效应摘要]")
    # 获取系数并展示 OR 值（风险比）和 P 值（显著性）
    coefs = rcs_model.params
    pvalues = rcs_model.pvalues
    # 遍历输出变量系数，排除截距项
    for var in coefs.index:
        if var != "Intercept":
            or_val = np.exp(coefs[var])  # 逻辑回归系数转OR值
            print(f"   [{var:30}] OR: {or_val:6.3f} | P-value: {pvalues[var]:.4f}")

    print("\n提炼图像：绘制并导出 RCS_Curve.png ...")
    # 生成CGPA的连续取值序列，用于绘制平滑曲线
    cgpa_range = np.linspace(train_df["CGPA"].min(), train_df["CGPA"].max(), 100)
    # 构造预测数据：固定其他变量为中位数/0，仅变化CGPA
    pred_data = pd.DataFrame(
        {
            "CGPA": cgpa_range,
            "Wellbeing_Factor": [train_df["Wellbeing_Factor"].median()] * 100,
            "Study_Hours": [train_df["Study_Hours"].median()] * 100,
            "Stress_High_Flag": [0] * 100,
        }
    )

    # RCS 模型预测抑郁发生概率
    pred_data["prob"] = rcs_model.predict(pred_data)

    # 绘制 RCS 剂量-反应曲线图
    plt.figure(figsize=(10, 6))
    plt.plot(pred_data["CGPA"], pred_data["prob"], color="#b1202e", linewidth=3)
    plt.title("RCS 样条连续追踪：CGPA与抑郁风险的非线性关系引擎图", fontsize=15)
    plt.xlabel("CGPA 分数", fontsize=12)
    plt.ylabel("拟合病发风险率", fontsize=12)
    plt.grid(True, linestyle="--", alpha=0.5)
    plt.axhline(0.2, color="gray", linestyle=":", label="20% 高危风险警戒线")
    plt.fill_between(
        pred_data["CGPA"], 0.0, pred_data["prob"], alpha=0.1, color="red"
    )
    plt.legend()
    save_fig_path = os.path.join(project_dir, "outputs", "figures", "RCS_Curve.png")
    plt.savefig(save_fig_path, dpi=300, bbox_inches="tight")
    plt.close()

    # 提取 RCS 模型对测试集的验证概率
    y_prob_rcs = rcs_model.predict(test_df).values

    # ---------------------------------------------------------
    print_separator("[模块 3] 黑盒机器学习建模 (DT & RF)")

    print("开始训练【决策树分类器】寻找拦截界限.")
    # 使用上版本的平衡参数
    dt_model = DecisionTreeClassifier(
        max_depth=3, class_weight="balanced", random_state=42
    )
    dt_model.fit(X_train, y_train)
    y_prob_dt = dt_model.predict_proba(X_test)[:, 1]

    # 打印决策规则图
    plt.figure(figsize=(14, 8))
    plot_tree(
        dt_model,
        feature_names=X_train.columns,  # 特征名称
        class_names=["健康", "抑郁"],  # 分类标签
        filled=True,  # 填充颜色
        rounded=True,  # 圆角边框
    )
    plt.savefig(
        os.path.join(project_dir, "outputs", "figures", "Decision_Tree_Rules.png")
    )
    plt.close()
    print(f"✔ 实体医学规则快照已保留：Decision_Tree_Rules.png")

    print("\n 开始训练【重型随机森林集群】")
    # 初始化随机森林：100棵树，最大深度6
    rf_model = RandomForestClassifier(
        n_estimators=100, max_depth=6, class_weight="balanced", random_state=42
    )
    # 训练模型
    rf_model.fit(X_train, y_train)
    # 测试集预测概率
    y_prob_rf = rf_model.predict_proba(X_test)[:, 1]

    print("\n [基于森林架构的隐性特征重要性排列]")
    # 获取特征重要性
    importances = rf_model.feature_importances_
    # 特征值重要性排序（高 -> 低）
    rankings = sorted(
        zip(X_train.columns, importances), key=lambda x: x[1], reverse=True
    )
    # 打印重要性排序
    for idx, (f, i) in enumerate(rankings):
        print(f"   Top {idx + 1}: [{f:25}] 权重贡献: {i:.4f}")

    # ---------------------------------------------------------
    print_separator("[模块 4] 全局评估体检中心对比")

    results = []
    # 依次评估三个模型
    results.append(evaluate_and_report("1. RCS-GAM 高阶回归", y_test, y_prob_rcs))
    results.append(evaluate_and_report("2. Decision Tree 分水岭", y_test, y_prob_dt))
    results.append(evaluate_and_report("3. Random Forest", y_test, y_prob_rf))

    print("\n" + "=" * 80)
    print(
        f"{'模型名称 (Model)':<22} | {'PR-AUC':<8} | {'最佳截点(Thresh)':<16} | {'查捕率 (Recall)':<14} | {'综合F1分 (F1)':<12}"
    )
    print("-" * 80)
    for r in results:
        print(
            f"{r['Model']:<25} | {r['PR-AUC']:.4f}   | {r['Best_Threshold']:<16.4f} | {r['Recall']:<14.4f} | {r['F1_Score']:.4f}"
        )
    print("=" * 80)

    # ---------------------------------------------------------
    print_separator("[模块 5] 任务执行终点")
    print("统计建模与机器学习验证完毕。")
    print(
        "现在拿到了最具医学说服力的非线性图片，同时也获得了机器学习阵营精准刻画病程的重要度排名。"
    )


if __name__ == "__main__":
    main()
