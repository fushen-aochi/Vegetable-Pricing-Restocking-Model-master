# -*- coding: utf-8 -*-
"""R2-问题一：ADF 补充 KPSS 交叉验证
R1 feedback 指出 ADF 单侧检验结论可能不稳；KPSS 原假设为"平稳"，
与 ADF（原假设为"单位根/非平稳"）交叉验证可区分：平稳 / 非平稳 / 趋势或季节冲突。
数据：03_Code/notebooks/results/销售量按分类-{月,日}统计.xlsx
产物：03_Code/output/品类ADF_KPSS交叉验证.xlsx
"""
import os
import numpy as np
import pandas as pd
import warnings
warnings.filterwarnings("ignore")
from arch.unitroot import ADF, KPSS

ROOT = os.path.dirname(os.path.abspath(__file__))
NB = os.path.join(ROOT, "notebooks", "results")
OUT = os.path.join(ROOT, "output")
os.makedirs(OUT, exist_ok=True)

COLS = ["水生根茎类", "花叶类", "花菜类", "茄类", "辣椒类", "食用菌"]

def cross_check(series, name, freq):
    """ADF + KPSS 交叉验证，返回一行结论。"""
    s = pd.to_numeric(series, errors="coerce").fillna(0.0)
    adf_c = ADF(s, trend="c", lags=None, method="aic")
    kpss_c = KPSS(s, trend="c", lags=None)
    adf_flat = adf_c.pvalue >= 0.05      # True=无法拒绝单位根(非平稳)
    kpss_flat = kpss_c.pvalue < 0.05     # True=拒绝平稳(非平稳)
    if adf_flat and kpss_flat:
        concl = "非平稳(一致)"
    elif (not adf_flat) and (not kpss_flat):
        concl = "平稳(一致)"
    elif adf_flat and (not kpss_flat):
        concl = "弱平稳/样本量不足(ADF非平稳,KPSS平稳)"
    else:
        concl = "冲突:趋势/季节成分(ADF平稳,KPSS非平稳)"
    return {
        "品类": name, "频率": freq,
        "ADF统计量": round(adf_c.stat, 4), "ADF_p": round(adf_c.pvalue, 4),
        "KPSS统计量": round(kpss_c.stat, 4), "KPSS_p": round(kpss_c.pvalue, 4),
        "结论": concl,
    }

rows = []
for freq, fn in [("月", "销售量按分类-月统计.xlsx"), ("日", "销售量按分类-日统计.xlsx")]:
    df = pd.read_excel(os.path.join(NB, fn))
    num = df.select_dtypes(include=[np.number])
    for col in COLS:
        if col in num.columns:
            rows.append(cross_check(num[col], col, freq))

res = pd.DataFrame(rows)
outp = os.path.join(OUT, "品类ADF_KPSS交叉验证.xlsx")
res.to_excel(outp, index=False)
print(res.to_string(index=False))
print("\n结论分布:")
print(res["结论"].value_counts().to_string())
print("\n已保存:", outp)
