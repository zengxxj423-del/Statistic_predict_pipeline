import os
import warnings

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, classification_report
from sklearn.model_selection import train_test_split
from sklearn.tree import DecisionTreeClassifier, plot_tree

warnings.filterwarnings("ignore")

# ===================== 字体设置 =====================
# plt.rcParams['font.sans-serif'] = ['SimHei']      # Windows
plt.rcParams["font.sans-serif"] = ["Arial Unicode MS"]  # Mac
plt.rcParams["axes.unicode_minus"] = False


def main():
    """
    功能说明：使用“类权重调整 (Class Weight)”方案优化模型。
    通过算法层面的惩罚加码，使模型对少数类（抑郁）的识别权重等同于多数类。
    """
    print(" ⚖️ [权重优化] 基于类权重调整的预测建模流水线")
    print("=" * 60)

    current_dir = os.path.dirname(os.path.abspath(__file__))
    source_path = os.path.join(current_dir, "3因子建模数据结果.csv")

    if not os.path.exists(source_path):
        print(f"❌ 找不到特征文件：{source_path}\n请确保已运行 factor_analysis.py")
        return

    # 1. 载入数据
    df = pd.read_csv(source_path)
    target_col = "Depression"
    feature_cols = [col for col in df.columns if "核心因子" in col and "得分" in col]

    X = df[feature_cols]
    y = df[target_col]

    # 2. 严格分割：保持测试集 1:9 的原始真实性
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.3, random_state=42, stratify=y
    )

    print(f"✅ 数据分割完成！训练集大小: {len(y_train)}，测试集大小: {len(y_test)}")
    print(f"📈 当前抑郁样本真实占比: {np.mean(y_train):.2%}")

    # ------------------ A. 逻辑回归 (类权重版) ------------------
    print("\n" + "=" * 50)
    print("🤖 [阶段1] 逻辑回归: 应用 Class Weight='balanced'")
    print("=" * 50)
    # 此参数会让算法内部给抑郁样本分配约 9-10 倍的更高损失权重
    lr_model = LogisticRegression(class_weight="balanced", random_state=42)
    lr_model.fit(X_train, y_train)
    y_pred_lr = lr_model.predict(X_test)

    print(f"✔ 逻辑回归准确率: {accuracy_score(y_test, y_pred_lr):.4f}")
    print("👉 权重调整后的因子的 OR 值解读:")
    for feature, coef in zip(feature_cols, lr_model.coef_[0]):
        print(f"   [{feature}]: OR={np.exp(coef):.4f}")

    # ------------------ B. 决策树 (类权重版) ------------------
    print("\n" + "=" * 50)
    print("🌳 [阶段2] 决策树: 路径生长时向少数类倾斜")
    print("=" * 50)
    dt_model = DecisionTreeClassifier(
        max_depth=3, class_weight="balanced", random_state=42
    )
    dt_model.fit(X_train, y_train)
    y_pred_dt = dt_model.predict(X_test)

    print(f"✔ 决策树准确率: {accuracy_score(y_test, y_pred_dt):.4f}")

    # 保存可视化大图
    plt.figure(figsize=(14, 8))
    plot_tree(
        dt_model,
        feature_names=feature_cols,
        class_names=["健康", "抑郁"],
        filled=True,
        rounded=True,
    )
    plt.savefig(os.path.join(current_dir, "Weighted_Decision_Tree.png"))
    plt.close()
    print("✔ 权重版决策树图已生成：Weighted_Decision_Tree.png")

    # ------------------ C. 随机森林 (类权重版) ------------------
    print("\n" + "=" * 50)
    print("🚀 [阶段3] 随机森林: 提升少数群体识别的森林模型")
    print("=" * 50)
    rf_model = RandomForestClassifier(
        n_estimators=100, max_depth=6, class_weight="balanced", random_state=42
    )
    rf_model.fit(X_train, y_train)
    y_pred_rf = rf_model.predict(X_test)

    print(f"✔ 随机森林准确率: {accuracy_score(y_test, y_pred_rf):.4f}")
    print("\n👉 测试集 (1:9) 性能详报 (查看识别抑郁病人的效率):")
    print(classification_report(y_test, y_pred_rf, target_names=["非抑郁", "抑郁"]))

    # 4. 特征重要性分析
    importances = rf_model.feature_importances_
    rankings = sorted(zip(feature_cols, importances), key=lambda x: x[1], reverse=True)
    print("💡 权重干预后的核心致病因子重要性排名:")
    for idx, (f, i) in enumerate(rankings):
        print(f"   Top {idx + 1}: {f} (权重贡献: {i:.4f})")

    print(
        "\n✅ 总结：类权重方案相比 SMOTE 更加简洁，通常能获得极其接近的 Recall 提升效果。"
    )


if __name__ == "__main__":
    main()
