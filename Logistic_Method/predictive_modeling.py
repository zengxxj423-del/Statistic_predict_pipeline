import os
import warnings

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, classification_report, roc_auc_score
from sklearn.model_selection import train_test_split
from sklearn.tree import DecisionTreeClassifier, plot_tree

warnings.filterwarnings("ignore")

# plt.rcParams['font.sans-serif'] = ['SimHei']      # Windows
plt.rcParams["font.sans-serif"] = ["Arial Unicode MS"]  # Mac
plt.rcParams["axes.unicode_minus"] = False


def print_separator(title: str) -> None:
    print("\n" + "=" * 50)
    print(f"{title}")
    print("=" * 50)


def main() -> None:
    """
    功能说明：接收 factor_analysis.py 生成的中转因子得分，独立进行模型预测评分。
    """
    current_dir = os.path.dirname(os.path.abspath(__file__))
    source_path = os.path.join(current_dir, "3因子建模数据结果.csv")

    if not os.path.exists(source_path):
        print(
            f"❌ 找不到特征文件：{source_path}\n💡 请先在本文件夹下运行 factor_analysis.py"
        )
        return

    print("✅ 加载专属 3 因子基准数据集...")
    df = pd.read_csv(source_path)

    target_col = "Depression"
    feature_cols = [col for col in df.columns if "核心因子" in col and "得分" in col]

    if len(feature_cols) == 0:
        print("❌ 数据里没有检测到带有[核心因子X得分]字眼的字段！可能降维出错了。")
        return

    X = df[feature_cols]
    y = df[target_col]

    # 按照 7:3 随机拆分进行预测评估，保持均衡组队
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.3, random_state=42, stratify=y
    )
    print(f" -> 参与训练总人数: {len(y_train)}，参与测试检验人数: {len(y_test)}")

    # ---------------- 1. 逻辑回归 ----------------
    print_separator("🤖 [模型一] 逻辑回归: 基准模型与 OR 值分析")
    lr_model = LogisticRegression(class_weight="balanced", random_state=42)
    lr_model.fit(X_train, y_train)
    y_pred_lr = lr_model.predict(X_test)
    print(f"✔ 逻辑回归 准确率: {accuracy_score(y_test, y_pred_lr):.4f}")

    coef = lr_model.coef_[0]
    odds_ratios = np.exp(coef)
    for feature, or_value, c in zip(feature_cols, odds_ratios, coef):
        direction = "增加" if c > 0 else "降低"
        impact = or_value if c > 0 else (1 / or_value)
        print(
            f"  - [{feature}]: OR 值为 {or_value:.4f} (原始回归系数: {c:.4f}) => 每增加1个单位，患病倾向{direction} {impact:.2f} 倍"
        )

    # ---------------- 2. 决策树 ----------------
    print_separator("🌳 [模型二] 决策树: 寻找临床规则与阈值")
    # 这也是你在根目录里成功使用的数据架构深度设置，复用之
    dt_model = DecisionTreeClassifier(
        max_depth=3, class_weight="balanced", random_state=42
    )
    dt_model.fit(X_train, y_train)
    y_pred_dt = dt_model.predict(X_test)
    print(f"✔ 决策树 准确率: {accuracy_score(y_test, y_pred_dt):.4f}")

    plt.figure(figsize=(14, 8))
    plot_tree(
        dt_model,
        feature_names=feature_cols,
        class_names=["未抑郁(0)", "抑郁(1)"],
        filled=True,
        rounded=True,
        fontsize=10,
    )
    plt.title("核心 3 因子判别决策树", fontsize=16)
    dt_save_path = os.path.join(current_dir, "Decision_Tree_Rules.png")
    plt.savefig(dt_save_path, dpi=300, bbox_inches="tight")
    plt.close()
    print(f"✔ 临床截断规则图已生成在此文件夹下：{dt_save_path}")

    # ---------------- 3. 随机森林 ----------------
    print_separator("🚀 [模型三] 经典随机森林 (RF) 模型")
    # 按照此前获得 71% Accuracy 的超参重新拟合
    rf_model = RandomForestClassifier(
        n_estimators=100, max_depth=6, class_weight="balanced", random_state=42
    )
    rf_model.fit(X_train, y_train)
    y_pred_rf = rf_model.predict(X_test)

    try:
        y_prob_rf = rf_model.predict_proba(X_test)[:, 1]
        auc_rf = roc_auc_score(y_test, y_prob_rf)
    except:
        auc_rf = np.nan

    print(f"✔ 随机森林 准确率 (Accuracy): {accuracy_score(y_test, y_pred_rf):.4f}")
    if not np.isnan(auc_rf):
        print(f"✔ 随机森林 AUC 值: {auc_rf:.4f}")

    print("\n👉 【重型疾病鉴别指标详报】:")
    print(
        classification_report(y_test, y_pred_rf, target_names=["未抑郁(0)", "抑郁(1)"])
    )

    print("\n👉 【导致抑郁的最核心致命因子排名】:")
    importances = rf_model.feature_importances_
    rankings = sorted(zip(feature_cols, importances), key=lambda x: x[1], reverse=True)
    for idx, (feature, imp) in enumerate(rankings):
        print(f"  Top {idx + 1}: [{feature}] 权重重要性: {imp:.4f}")

    print("\n✅ 分析结束，已为您锁定表现极佳的经典 3 因子预测引擎！")


if __name__ == "__main__":
    main()
