# 机器学习高精度病理预测隔离沙盒 - 非线性最终完全体 (GAM + RCS Edition)

## 1. 项目名称
高级结构化医学级溯源引擎 (ML Predictive Pipeline - Structured Non-Linear Edition)

## 2. 项目功能简介
这是我们在脱落常规线性假设后，向医学/心理学金标准进军的**终极分析大满贯**。
针对此前的三因子黑盒系统，这套升级版脚本彻底落地了**《核心优化路径》**的专业指南：
*   **【两层模型底层抽离】**：不再对全字段狂取主因子。仅把高相关的体征（睡眠、压力、运动）提因为 `Wellbeing Factor`(身心特质)，而将成绩(`CGPA`)等作为孤立指标防止信息稀释失真。
*   **【跃阶人工知识靶向】**：用代码实现了对压力 >= 8 与压力 == 10 （全员恶人级抑郁预警）的人工极值判定赋权标签。
*   **【GAM & RCS 非线性】**：彻底打破线性束缚。采用平滑广义自适应模型先找非线性关系，再用经典的 Restricted Cubic Splines (受限立方样条) 画出美轮美奂的**剂量-反应阈值曲线**(Dose-Response)。

## 3. 环境依赖
你必须拥有超越寻常机器学习班的统计学扩展套件：
*   原生三剑客: `pandas`, `numpy`, `matplotlib` `scikit-learn`
*   进阶平滑武器: `pygam` (用于广义相加探测)
*   公式学回归包: `statsmodels` 及其公式解析库 `patsy`

补充依赖可键入终端如下指令：
```bash
python -m pip install pygam statsmodels patsy plotnine
```

## 4. 运行方法
请保持本文件夹(`ML_Predictive_Pipeline2`)下的两步纯净打法：

**步骤 一：特征结构重构（抽取身心因子及构建阈值）**
```bash
python factor_analysis.py
```
> 将生产经过重新雕琢的数据包 `高级双层构建结果.csv`。

**步骤 二：释放最终极的非线性图谱**
```bash
python advanced_modeling_GAM_RCS.py
```

## 5. 使用说明
*   这是你在完成日常大作业/基础横向测试后，可以直接拿去**发表 SCI 级别**或争取顶尖奖项评级使用的脚本套件。
*   评估已经用 **PR-AUC 替代了对 1:10 偏态数据具欺骗性的 Accuracy**，你会发现报告中的结论比从前更严苛但也更精准科学。

## 6. 文件结构说明
*   `factor_analysis.py`: 第一步生成脚本。执行顶底分离与硬编码判读。
*   `advanced_modeling_GAM_RCS.py`: 第二步报告库。负责调起极深极具学术素养的 RCS 混合分析。
*   `高级双层构建结果.csv`: 内部流转的承载底包。
*   `RCS_Dose_Response_Curve.png`: 一张能直接插入报告的“CGPA下降是如何引发指数级抑郁风险”曲线插图！
*   `README.md`: 使用说明书。
