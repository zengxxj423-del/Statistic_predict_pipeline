# Final_Predictive_pipeline — 大学生抑郁风险预测建模流水线

## 项目名称

基于受限立方样条 (RCS) 与集成机器学习的大学生抑郁风险预测系统

## 项目功能简介

本项目实现了一套 **五步递进式建模流水线**，用于从 Kaggle 公开数据集中预测大学生是否患有抑郁症。流水线涵盖：

1. **因子分析** — 将压力、睡眠、运动三个高相关变量降维为一个综合因子
2. **RCS-GLM 非线性回归** — 发现 CGPA 与抑郁风险的 J 型非线性关系
3. **决策树** — 生成可直接用于一线筛查的 IF-THEN 临床规则
4. **随机森林** — 追求极限预测精度，揭示特征重要性排名
5. **统一评估** — 在相同数据拆分和指标体系下公平对比三个模型

## 环境依赖

- **Python**: 3.9+
- **依赖库**:
  - `pandas` >= 1.3
  - `numpy` >= 1.21
  - `scikit-learn` >= 1.0
  - `statsmodels` >= 0.13
  - `matplotlib` >= 3.5
  - `scipy` >= 1.7

安装方式：

```bash
pip3 install pandas numpy scikit-learn statsmodels matplotlib scipy
```

## 运行方法

### 1. 首先执行因子分析（生成建模底表）

```bash
python3 scripts/factor_analysis.py
```

产出：`data/高级双层构建结果.csv`

### 2. 执行主建模流水线（训练三个模型 + 评估）

```bash
python3 scripts/master_pipeline.py
```

产出：`outputs/figures/RCS_Curve.png`、`outputs/figures/Decision_Tree_Rules.png`、控制台评估报告

### 3. 执行补充分析（生成论文缺失图表）

```bash
python3 scripts/supplementary_analysis.py
```

产出：`outputs/figures/` 下的图表文件 + `outputs/tables/` 下的数据表文件

## 使用说明

1. 确保 `../文件/学生交叉分组标签_2.csv` 原始数据文件存在
2. 按照上述顺序依次执行三个脚本
3. 所有图表产出保存在 `outputs/figures/`，数据表产出保存在 `outputs/tables/`
4. 全局随机种子为 42，确保结果完全可复现

## 文件结构说明

```
Final_Predictive_pipeline/
│
├── scripts/                          # 📝 代码脚本
│   ├── factor_analysis.py            #   Step 1: 因子分析 + 双层特征工程
│   ├── master_pipeline.py            #   Step 2-5: 主建模流水线
│   └── supplementary_analysis.py     #   补充分析: 论文缺失图表生成
│
├── data/                             # 📦 数据文件
│   └── 高级双层构建结果.csv             #   因子分析产出的建模底表 (100,000 行)
│
├── outputs/                          # 📊 模型产出
│   ├── figures/                      #   图表文件
│   │   ├── RCS_Curve.png             #     [Figure 1] RCS 剂量-反应曲线
│   │   ├── Decision_Tree_Rules.png   #     [Figure 2] 决策树临床规则图
│   │   ├── Factor_Loadings.png       #     [Figure 3] 因子载荷矩阵图
│   │   ├── Feature_Importance_Bar.png#     [Figure 4] 特征重要性柱状图
│   │   └── PR_Curve_Comparison.png   #     [Figure 5] PR曲线三模型叠加图
│   │
│   └── tables/                       #   数据表文件
│       ├── Descriptive_Statistics.csv#     [Table 1] 描述性统计 + t 检验
│       ├── Factor_Loadings.csv       #     [Table 2] 因子载荷数值
│       └── LRT_Results.csv           #     [Table 4] 似然比检验结果
│
├── docs/                             # 📖 说明文档
│   ├── 产出数据解释.md                 #   产出数据的中文解读
│   └── RCS和Tree图解释.md             #   图表的中文解读
│
└── README.md                         # 本文件
```
