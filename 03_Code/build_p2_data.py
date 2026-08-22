# -*- coding: utf-8 -*-
"""R2: 重建第二问共享输入 第二问预处理.xlsx（原文件缺失，按论文公式重建）
公式：成本加成定价 = 进价 x 损耗率/(1-损耗率) + 前一天售价
产物：03_Code/output/第二问预处理.xlsx + 各品类/单品每日加权成本加成定价
"""
import os
import pandas as pd
import numpy as np

ROOT = os.path.dirname(os.path.abspath(__file__))
NB = os.path.join(ROOT, "notebooks")
OUT = os.path.join(ROOT, "output")
os.makedirs(OUT, exist_ok=True)

def load(name):
    return pd.read_excel(os.path.join(NB, name))

print("读取附件...")
a1 = load("附件1.xlsx")   # 单品编码/单品名称/分类编码/分类名称
a2 = load("附件2.xlsx")   # 销售流水 878k
a3 = load("附件3.xlsx")   # 批发价格
a4 = pd.read_excel(os.path.join(NB, "附件4.xlsx"), sheet_name="Sheet1")   # 损耗率(%)（第1个sheet是品类级均值，需显式选Sheet1）

df = a2.merge(a1, on="单品编码", how="left")
df = df.merge(a4[["单品编码", "损耗率(%)"]], on="单品编码", how="left")
df["销售日期"] = pd.to_datetime(df["销售日期"])
a3["日期"] = pd.to_datetime(a3["日期"])
a3 = a3.rename(columns={"日期": "销售日期"})
df = df.merge(a3[["销售日期", "单品编码", "批发价格(元/千克)"]], on=["销售日期", "单品编码"], how="left")

# 前一天售价：单品级每日平均销售单价，取前一个销售日
daily_price = df.groupby(["单品编码", "销售日期"])["销售单价(元/千克)"].mean().reset_index()
daily_price = daily_price.sort_values(["单品编码", "销售日期"])
daily_price["前一天售价"] = daily_price.groupby("单品编码")["销售单价(元/千克)"].shift(1)
df = df.merge(daily_price[["单品编码", "销售日期", "前一天售价"]], on=["单品编码", "销售日期"], how="left")

e = df["损耗率(%)"] / 100.0
df["成本加成定价(元/千克)"] = df["批发价格(元/千克)"] * e / (1 - e) + df["前一天售价"]

out = os.path.join(OUT, "第二问预处理.xlsx")
df.to_excel(out, index=False)
print("已保存", out, "shape:", df.shape)

# 单品/品类 每日加权成本加成定价（供 ARIMA 预测 7.1 定价）
df["成本加成*销量"] = df["成本加成定价(元/千克)"] * df["销量(千克)"]
for level, name in [("单品", "单品名称"), ("分类", "分类名称")]:
    g = df.groupby([name, "销售日期"]).agg({"销量(千克)": "sum", "成本加成*销量": "sum"})
    g["成本加成定价(元/千克)"] = g["成本加成*销量"] / g["销量(千克)"]
    g = g.drop(columns=["成本加成*销量"]).reset_index()
    p = g.pivot_table(index="销售日期", columns=name, values="成本加成定价(元/千克)")
    fn = os.path.join(OUT, f"各{level}按日加权成本加成定价.xlsx")
    p.to_excel(fn)
    print("已保存", fn, "shape:", p.shape)
print("完成")

