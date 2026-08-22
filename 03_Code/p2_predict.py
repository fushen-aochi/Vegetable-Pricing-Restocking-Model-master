# -*- coding: utf-8 -*-
"""R2: 问题二预测算法（重建版）
对每个单品用 ARIMA(5,1,0) 预测 7.1 的：销售量 / 成本加成定价 / 批发价格
- 销量数据源：问题一 03_Code/notebooks/results/销售量按单品-日统计.xlsx（缺失填 0，与原口径一致）
- 定价数据源：build_p2_data.py 输出的各单品按日加权成本加成定价.xlsx
- 批发价数据源：附件3 透视
产物：03_Code/output/单品7.1销售量预测.xlsx / 单品7.1成本加成定价预测.xlsx / 单品7.1批发价格预测.xlsx
"""
import os
import time
import numpy as np
import pandas as pd
import warnings
warnings.filterwarnings("ignore")
from statsmodels.tsa.arima.model import ARIMA

ROOT = os.path.dirname(os.path.abspath(__file__))
NB = os.path.join(ROOT, "notebooks")
OUT = os.path.join(ROOT, "output")
os.makedirs(OUT, exist_ok=True)

np.random.seed(42)
ARIMA_ORDER = (5, 1, 0)

def forecast_one(col: pd.Series, steps=1):
    """对一列日序列做 ARIMA(5,1,0) 一步预测，返回预测值（失败返回 NaN）"""
    s = pd.to_numeric(col, errors="coerce").fillna(0.0).astype(float)
    if (s > 0).sum() < 10:           # 有效数据过少，跳过
        return np.nan
    try:
        fit = ARIMA(s, order=ARIMA_ORDER).fit()
        f = fit.forecast(steps=steps)
        return float(f.values[0])
    except Exception:
        return np.nan

def run(target, src_path, col_out, out_name):
    print("=" * 70)
    print("预测目标:", target)
    t0 = time.time()
    df = src_path if isinstance(src_path, pd.DataFrame) else pd.read_excel(src_path)
    if df.columns[0] in ("销售日期", "日期"):
        df = df.set_index(df.columns[0])
    df = df.apply(pd.to_numeric, errors="coerce")
    rows = []
    for i, colname in enumerate(df.columns):
        if (i + 1) % 50 == 0:
            print(f"  {i+1}/{len(df.columns)} ({time.time()-t0:.0f}s)")
        rows.append({"单品名称": colname, col_out: forecast_one(df[colname])})
    out_df = pd.DataFrame(rows).dropna(subset=[col_out])
    outp = os.path.join(OUT, out_name)
    out_df.to_excel(outp, index=False)
    print(f"完成 {target}: {len(out_df)} 个单品, 耗时 {time.time()-t0:.0f}s -> {outp}")
    return out_df

# 1) 7.1 销售量预测
sales = run("7.1 销售量", os.path.join(NB, "results", "销售量按单品-日统计.xlsx"),
            "7.1日销售量预测量", "单品7.1销售量预测.xlsx")
# 2) 7.1 成本加成定价预测
price = run("7.1 成本加成定价", os.path.join(OUT, "各单品按日加权成本加成定价.xlsx"),
            "7.1日成本加成定价预测量", "单品7.1成本加成定价预测.xlsx")
# 3) 7.1 批发价格预测
print("构造批发价透视表...")
a3 = pd.read_excel(os.path.join(NB, "附件3.xlsx"))
a3["日期"] = pd.to_datetime(a3["日期"])
pv = a3.pivot_table(index="日期", columns="单品编码", values="批发价格(元/千克)")
wholesale = run("7.1 批发价格", pv, "7.1日批发价格预测量", "单品7.1批发价格预测.xlsx")

print("=" * 70)
print("全部预测完成。各结果行数:", len(sales), len(price), len(wholesale))

