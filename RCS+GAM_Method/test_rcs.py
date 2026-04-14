import pandas as pd
import statsmodels.formula.api as smf

df = pd.read_csv("高级双层构建结果.csv")
print("Extreme flag sum:", df['Stress_Extreme_Flag'].sum())
print("High flag sum:", df['Stress_High_Flag'].sum())
print("Nulls:", df.isnull().sum().sum())

formulas = [
    "Depression ~ cr(CGPA, df=4)",
    "Depression ~ cr(CGPA, df=4) + Wellbeing_Factor",
    "Depression ~ cr(CGPA, df=4) + Wellbeing_Factor + Stress_High_Flag",
    "Depression ~ cr(CGPA, df=4) + Wellbeing_Factor + Stress_High_Flag + Stress_Extreme_Flag",
    "Depression ~ cr(CGPA, df=4) + cr(Wellbeing_Factor, df=4)",
]

for f in formulas:
    try:
        model = smf.logit(formula=f, data=df).fit(disp=False)
        print(f"SUCCESS: {f}")
    except Exception as e:
        print(f"FAILED: {f} -> {str(e)}")

