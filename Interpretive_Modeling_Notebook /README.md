# 📊 解释导向版统计建模项目 (Interpretive Modeling Notebook)

## 项目名称

**特征与是否抑郁的统计建模 — 解释导向版（Jupyter Notebook 实现）**

## 项目功能简介

基于 `student_lifestyle_100k.csv` 数据集（10 万条学生生活方式记录），以**统计解释**为核心目标，
量化各特征与抑郁发生的关联效应、识别抑郁风险特征、验证关联的稳健性。

采用 **GAM + RCS-GLM + 决策树 + 随机森林** 四模型架构：

| 模型 | 定位 | 核心输出 |
|------|------|----------|
| **GAM (pyGAM)** | 非线性探路 | EDF、偏效应图 |
| **RCS-GLM (statsmodels)** | 主解释模型 | OR 值、95% CI、P 值、RCS 剂量反应曲线 |
| **决策树 (sklearn)** | 规则转译 | IF-THEN 筛查规则图 |
| **随机森林 + SHAP** | 稳健性对照 | 特征重要性、SHAP 全局/局部解释 |

## 环境依赖

### Python 版本
- Python 3.9+

### 核心库
```bash
pip install numpy pandas matplotlib seaborn scipy scikit-learn statsmodels patsy pygam shap
```

### 可选库
```bash
pip install jupyter notebook  # 运行 Notebook
```

### 完整依赖安装
```bash
pip install numpy pandas matplotlib seaborn scipy scikit-learn statsmodels patsy pygam shap jupyter
```

## 运行方法

### 1. 进入项目目录
```bash
cd /Users/xxxjz/Desktop/XxxJz_Project/Statistic_predict_pipeline/Interpretive_Modeling_Notebook
```

### 2. 启动 Jupyter Notebook
```bash
jupyter notebook
```

### 3. 按顺序执行 Notebook
请严格按照编号顺序执行，因为后续 Notebook 依赖前序 Notebook 的数据导出：

```
01_EDA → 02_预处理 → 03_GAM → 04_RCS-GLM → 05_ML补充 → 06_评估
```

> **注意**：Notebook 02 会导出预处理数据到 `data/` 目录，后续 Notebook 直接读取。

## 使用说明

### 核心操作流程
1. **打开 Notebook 01**，执行全部 Cell，完成数据质量审计和探索性分析
2. **打开 Notebook 02**，执行全部 Cell，完成特征工程和数据划分
3. **打开 Notebook 03**，执行全部 Cell，查看 GAM 非线性探路结果
4. **打开 Notebook 04**（核心），执行全部 Cell，获取 OR 值表、森林图、RCS 曲线
5. **打开 Notebook 05**，执行全部 Cell，查看决策树规则和 SHAP 解释
6. **打开 Notebook 06**，执行全部 Cell，获取模型对比和亚组分析结果

### 关键输出位置
- **统计表格**：`outputs/tables/` 下的 CSV 文件
- **图表可视化**：`outputs/figures/` 下的 PNG 文件

## 文件结构说明

```
Interpretive_Modeling_Notebook/
│
├── data/                                         # 数据文件目录
│   ├── student_lifestyle_100k.csv                # 原始数据集 (100k 样本)
│   ├── preprocessed_full.csv                     # [自动生成] 预处理后全量数据
│   ├── train_set.csv                             # [自动生成] 训练集 (70%)
│   ├── test_set.csv                              # [自动生成] 测试集 (30%)
│   └── ml_predictions.csv                        # [自动生成] ML 预测概率
│
├── outputs/
│   ├── figures/                                  # 图表输出
│   │   ├── Depression_Distribution.png           # 抑郁状态分布
│   │   ├── Correlation_Heatmap.png               # 相关矩阵热力图
│   │   ├── Grouped_Boxplots.png                  # 分组箱线图
│   │   ├── GAM_Partial_Dependence.png            # GAM 偏效应图
│   │   ├── Forest_Plot_OR.png                    # 森林图（核心）
│   │   ├── RCS_Curve.png                         # RCS 剂量反应曲线（核心）
│   │   ├── Decision_Tree_Rules.png               # 决策树规则图
│   │   ├── Feature_Importance_Bar.png            # 特征重要性
│   │   ├── SHAP_Summary_Plot.png                 # SHAP 摘要图
│   │   ├── SHAP_Dependence_Plots.png             # SHAP 依赖图
│   │   ├── PR_Curve_Comparison.png               # PR 曲线对比
│   │   ├── ROC_Curve_Comparison.png              # ROC 曲线对比
│   │   ├── Calibration_Curve.png                 # 校准曲线
│   │   └── Subgroup_OR_Comparison.png            # 亚组 OR 对比
│   │
│   └── tables/                                   # 统计表格输出
│       ├── Descriptive_Statistics_Continuous.csv  # 连续变量描述统计
│       ├── Descriptive_Statistics_Categorical.csv # 分类变量描述统计
│       ├── Univariate_Crude_OR.csv               # 粗 OR 值
│       ├── Table_2_Univariate_OR.csv             # 单因素回归 OR
│       ├── Table_3_Multivariate_OR.csv           # 多因素调整后 OR
│       ├── Table_3_RCS_Statistical_Summary.csv   # RCS-GLM 统计摘要
│       ├── LRT_Results.csv                       # 似然比检验
│       ├── GAM_EDF_Summary.csv                   # GAM EDF 摘要
│       ├── Table_4_Model_Comparison.csv          # 多模型对比
│       ├── Subgroup_Analysis_Gender.csv          # 性别亚组分析
│       └── RCS_Curve_Data.csv                    # RCS 曲线原始数据
│
├── 01_EDA_数据质量审计与探索.ipynb                 # EDA + 粗关联
├── 02_数据预处理与特征工程.ipynb                    # 编码 + 特征工程
├── 03_GAM非线性探路.ipynb                          # GAM 非线性探索
├── 04_RCS_GLM主解释模型.ipynb                      # ⭐ 核心模型
├── 05_决策树与随机森林可解释ML.ipynb                 # ML 补充
├── 06_多模型评估与敏感性分析.ipynb                   # 评估 + 亚组
└── README.md                                      # 本文件
```
