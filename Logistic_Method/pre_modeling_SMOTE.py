import os

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, classification_report, roc_auc_score
from sklearn.model_selection import train_test_split
from sklearn.tree import DecisionTreeClassifier, plot_tree

# 引入过采样库，专门用于解决 1:10 的极端不平衡问题
try:
    from imblearn.over_sampling import SMOTE
except ImportError:
    print(
        "❌ 错误：缺少 imbalanced-learn 库。请运行 'pip install imbalanced-learn' 后再试。"
    )
    exit()

import warnings

warnings.filterwarnings("ignore")

# ===================== 字体设置 =====================
# plt.rcParams['font.sans-serif'] = ['SimHei']      # Windows
plt.rcParams["font.sans-serif"] = ["Arial Unicode MS"]  # Mac
plt.rcParams["axes.unicode_minus"] = False


def main():
    """
    功能说明：通过 SMOTE 平衡技术优化抑郁预测模型。
    训练集：1:1 (人工合成少数类，使特征更易被模型识别)
    测试集：1:9 (保持原始比例，验证真实临床漏诊率)
    """
    print(" 🚀 [进阶优化] 样本平衡化建模流水线启动")
    print("=" * 60)

    current_dir = os.path.dirname(os.path.abspath(__file__))
    source_path = os.path.join(current_dir, "3因子建模数据结果.csv")

    if not os.path.exists(source_path):
        print(
            f"❌ 找不到特征文件：{source_path}\n提示：请先在本文件夹内运行 factor_analysis.py"
        )
        return

    # 1. 载入原始因子数据
    df = pd.read_csv(source_path)
    target_col = "Depression"
    feature_cols = [col for col in df.columns if "核心因子" in col and "得分" in col]

    X = df[feature_cols]
    y = df[target_col]

    # 2. 初始分割 (必须先分割，防止数据泄露：只能在训练集上变魔术，不能动测试集)
    # 使用 stratify=y 确保训练和测试的起始比例一致（1:9）
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.3, random_state=42, stratify=y
    )

    print(f"📊 原始训练集分布: {np.bincount(y_train)} (抑郁占比约 10%)")

    # 3. 执行 SMOTE 平衡变换 (仅限训练集)
    # 功能说明：通过在其近邻间插值，创造虚拟的抑郁患者样本，使比例达到 1:1
    smote = SMOTE(random_state=42)
    X_train_res, y_train_res = smote.fit_resample(X_train, y_train)

    print(f"✅ 执行 SMOTE 后训练集分布: {np.bincount(y_train_res)} (1:1 动态平衡)")
    print(f"🔬 用于实战验证的测试集分布: {np.bincount(y_test)} (严格保持原始 1:9)")

    # ------------------ A. 逻辑回归训练与评估 ------------------
    print("\n" + "=" * 50)
    print("🤖 [阶段1] 逻辑回归: 在 1:1 平衡环境下的稳健学习")
    print("=" * 50)
    lr_model = LogisticRegression(random_state=42)
    lr_model.fit(X_train_res, y_train_res)
    y_pred_lr = lr_model.predict(X_test)

    print(f"✔ 测试集准确率: {accuracy_score(y_test, y_pred_lr):.4f}")
    print("👉 因子的 OR 值效应分析:")
    for feature, coef in zip(feature_cols, lr_model.coef_[0]):
        or_val = np.exp(coef)
        print(
            f"   [{feature}]: OR={or_val:.4f} (模型在平衡数据中更敏感地捕捉到了这些权重)"
        )

    # ------------------ B. 决策树训练与评估 ------------------
    print("\n" + "=" * 50)
    print("🌳 [阶段2] 决策树: 基于平衡样本寻找判别分水岭")
    print("=" * 50)
    dt_model = DecisionTreeClassifier(max_depth=3, random_state=42)
    dt_model.fit(X_train_res, y_train_res)
    y_pred_dt = dt_model.predict(X_test)

    print(f"✔ 决策树测试集准确率: {accuracy_score(y_test, y_pred_dt):.4f}")

    # 保存可视化规则图
    plt.figure(figsize=(14, 8))
    plot_tree(
        dt_model,
        feature_names=feature_cols,
        class_names=["健康", "抑郁"],
        filled=True,
        rounded=True,
    )
    plt.savefig(os.path.join(current_dir, "Balanced_Decision_Tree.png"))
    plt.close()
    print("✔ 已生成 Balanced_Decision_Tree.png (观察平衡后的阈值划分)")

    # ------------------ C. 随机森林训练与评估 ------------------
    print("\n" + "=" * 50)
    print("🚀 [阶段3] 随机森林: 提升对少数群体(抑郁患者)的识别准度")
    print("=" * 50)
    rf_model = RandomForestClassifier(n_estimators=100, max_depth=6, random_state=42)
    rf_model.fit(X_train_res, y_train_res)
    y_pred_rf = rf_model.predict(X_test)

    print(f"✔ 随机森林测试集准确率: {accuracy_score(y_test, y_pred_rf):.4f}")
    print("\n👉 测试集（1:9）详细报告 (重点关注抑郁类的 Recall):")
    print(classification_report(y_test, y_pred_rf, target_names=["非抑郁", "抑郁"]))

    # 输出特征重要性
    importances = rf_model.feature_importances_
    rankings = sorted(zip(feature_cols, importances), key=lambda x: x[1], reverse=True)
    print("💡 导致抑郁的最核心致命因子排名 (平衡后结果):")
    for idx, (f, i) in enumerate(rankings):
        print(f"   Top {idx + 1}: {f} (得分权重: {i:.4f})")

    print(
        "\n✅ 指标解读：由于训练集调成了 1:1，你的准确度可能会微降，但针对“抑郁”的召回率(Recall)会有显著提升。"
    )


if __name__ == "__main__":
    main()
