# Final_Predictive_pipeline — 抑郁风险机制解释流水线

## 项目名称

基于 GAM 探路、RCS-GLM 主解释与树模型规则化的大学生抑郁风险机制解释流水线

## 项目定位

本项目已经从“偏预测建模”进一步收敛为“偏机制解释建模”。
主线不是单纯追求黑盒精度，而是围绕下面这条证据链组织：

1. **底表重构**：统一清洗数据，并构建 `Stress_High_Flag` 等机制型阈值特征
2. **GAM 探路**：先探索核心变量是否存在非线性趋势
3. **RCS-GLM 主解释**：正式量化 OR、95% CI、P 值和非线性风险曲线
4. **决策树规则化**：把统计发现翻译成 IF-THEN 筛查路径
5. **随机森林对照**：提供整体排序能力与稳健性参照

这意味着项目的核心价值已经不是“自动下结论”，而是帮助研究者回答：

- 风险如何变化
- 风险在哪里开始快速上升
- 哪些因素最关键
- 如何把结果落地成筛查规则

## 核心优化点

相较于旧版 `Final_Predictive_pipeline`，当前版本已经整合了以下优化：

1. **主线收敛更清晰**
   `GAM 探路 -> RCS-GLM 主解释 -> 决策树规则化 -> 随机森林对照`

2. **正式主模型不再依赖 `Wellbeing_Factor` 作为核心解释变量**
   主模型直接保留 `Stress_Level`、`Sleep_Duration`、`Physical_Activity` 原始变量，以增强机制透明度。

3. **RCS 曲线升级为全样本平均边际标准化曲线**
   输出的不再是简单条件曲线，而是更适合论文解释的群体平均风险曲线。

4. **新增正式统计摘要与阈值摘要**
   主流程会导出：
   - `RCS_Statistical_Summary.csv`
   - `RCS_Curve_Data.csv`
   - `RCS_Threshold_Summary.csv`

5. **模型职责被明确拆开**
   - `GAM` 只探路
   - `RCS-GLM` 只做正式解释
   - 决策树只做规则转译
   - 随机森林只做对照

## 环境依赖

- **Python**: 3.9+
- **依赖库**:
  - `pandas` >= 1.3
  - `numpy` >= 1.21
  - `scikit-learn` >= 1.0
  - `statsmodels` >= 0.13
  - `matplotlib` >= 3.5
  - `scipy` >= 1.7
  - `pygam`（可选，若缺失则自动跳过 GAM 探路）

安装方式：

```bash
pip3 install pandas numpy scikit-learn statsmodels matplotlib scipy pygam
```

## 运行方法

### 1. 先执行底表重构

```bash
python3 scripts/factor_analysis.py
```

作用：

- 统一清洗原始数据
- 提取 `Wellbeing_Factor` 作为备用结构诊断信息
- 保留原始 `Stress_Level`、`Sleep_Duration`、`Physical_Activity`
- 构建 `Stress_High_Flag` / `Stress_Extreme_Flag`

产出：

- `data/高级双层构建结果.csv`

### 2. 执行主建模流水线

```bash
python3 scripts/master_pipeline.py
```

作用：

- 统一切分训练/测试集
- 进行 GAM 非线性探路
- 以 RCS-GLM 作为正式主解释模型
- 输出决策树规则图与随机森林对照结果

主流程核心产出：

- `outputs/figures/RCS_Curve.png`
- `outputs/figures/Decision_Tree_Rules.png`
- `outputs/figures/Feature_Importance_Bar.png`
- `outputs/tables/RCS_Statistical_Summary.csv`
- `outputs/tables/RCS_Curve_Data.csv`
- `outputs/tables/RCS_Threshold_Summary.csv`
- `outputs/tables/Table_4_Model_Comparison.csv`

### 3. 执行补充分析

```bash
python3 scripts/supplementary_analysis.py
```

作用：

- 生成描述性统计
- 生成 LRT 等补充验证结果
- 生成附录级图表

## 使用说明

1. 确保 `../文件/学生交叉分组标签_2.csv` 原始数据文件存在
2. 按照 `factor_analysis.py -> master_pipeline.py -> supplementary_analysis.py` 的顺序执行
3. 主文请优先使用 `RCS_Curve.png`、`RCS_Statistical_Summary.csv`、`RCS_Threshold_Summary.csv`
4. 补充分析内容建议统一放入附录或补充材料
5. 全局随机种子为 `42`，保证结果可复现

## 文件结构说明

```text
Final_Predictive_pipeline/
├── scripts/
│   ├── factor_analysis.py            # Step 1: 底表重构 + 阈值特征工程
│   ├── master_pipeline.py            # Step 2-5: 主线建模与统一评估
│   └── supplementary_analysis.py     # 附录级补充分析
├── data/
│   └── 高级双层构建结果.csv             # 经底表重构后的统一建模数据
├── outputs/
│   ├── figures/
│   │   ├── RCS_Curve.png             # 标准化 RCS 非线性风险曲线
│   │   ├── Decision_Tree_Rules.png   # 决策树筛查规则图
│   │   ├── Feature_Importance_Bar.png# 随机森林重要性排序图
│   │   ├── Factor_Loadings.png       # 因子载荷图（补充分析）
│   │   └── PR_Curve_Comparison.png   # PR 曲线比较图（补充分析）
│   └── tables/
│       ├── RCS_Statistical_Summary.csv # OR、95% CI、P 值
│       ├── RCS_Curve_Data.csv          # 标准化 RCS 曲线原始数据
│       ├── RCS_Threshold_Summary.csv   # F1 最优阈值与曲线交点
│       ├── Table_4_Model_Comparison.csv# 三模型统一评估表（主流程）
│       ├── Descriptive_Statistics.csv  # 描述性统计（补充分析）
│       ├── Factor_Loadings.csv         # 因子载荷数值（补充分析）
│       └── LRT_Results.csv             # 似然比检验（补充分析）
├── docs/
│   ├── 产出数据解释.md
│   └── RCS和Tree图解释.md
└── README.md
```
