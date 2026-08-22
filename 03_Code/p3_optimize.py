# -*- coding: utf-8 -*-
"""R2: 问题三补货定价优化算法（重建+改进，多场景对比）
场景0 复现验证：原 DJ + 原 top33 数据 + 等式约束 -> 应复现原 Excel Solver 利润 1532.29
场景1 口径修正：一致 DJ（全品类进货需求 = 销量/(1-损耗率)）+ 本文预测 + 等式约束
场景2 约束+选品改进：一致 DJ + 上限约束 + 剔除负毛利 + 按边际利润选品(27~33)
产物：03_Code/output/第三问_多场景对比.xlsx
"""
import os
import numpy as np
import pandas as pd

ROOT = os.path.dirname(os.path.abspath(__file__))
NB = os.path.join(ROOT, "notebooks")
OUT = os.path.join(ROOT, "output")
os.makedirs(OUT, exist_ok=True)
np.random.seed(42)

a1 = pd.read_excel(os.path.join(NB, "附件1.xlsx"))
a3 = pd.read_excel(os.path.join(NB, "附件3.xlsx"))
a4 = pd.read_excel(os.path.join(NB, "附件4.xlsx"), sheet_name="Sheet1")
orig = pd.read_excel(os.path.join(ROOT, os.pardir, "Vegetable-Pricing-Restocking-Model-master", "C题", "问题三", "第三问结果.xlsx"), sheet_name="前33")
sales_pred = pd.read_excel(os.path.join(OUT, "单品7.1销售量预测.xlsx"))
price_pred = pd.read_excel(os.path.join(OUT, "单品7.1成本加成定价预测.xlsx"))
ws_pred = pd.read_excel(os.path.join(OUT, "单品7.1批发价格预测.xlsx"))

a1["单品编码"] = a1["单品编码"].astype(str)
a3["单品编码"] = a3["单品编码"].astype(str)
a4["单品编码"] = a4["单品编码"].astype(str)
orig["单品编码"] = orig["单品编码"].astype(str)
orig = orig[orig["单品编码"].notna()].copy()   # 剔除前33表尾部追加的 DJ 汇总行
ws_pred["单品编码"] = ws_pred["单品名称"].astype(str)

avg_cost = a3.groupby("单品编码")["批发价格(元/千克)"].mean().rename("平均进价")

# ---------- 通用参数表 ----------
df = orig[["单品编码", "单品名称", "品类名称", "损耗率"]].copy()
df["损耗率"] = df["损耗率"] / 100
df = df.merge(avg_cost, on="单品编码", how="left")
df = df.merge(sales_pred.rename(columns={"7.1日销售量预测量": "7.1销量预测"}), on="单品名称", how="left")
df = df.merge(price_pred.rename(columns={"7.1日成本加成定价预测量": "7.1定价预测"}), on="单品名称", how="left")
df = df.merge(ws_pred[["单品编码", "7.1日批发价格预测量"]].rename(columns={"7.1日批发价格预测量": "7.1批发价预测"}), on="单品编码", how="left")
df = df.merge(orig[["单品编码", "7.1单品销售量预测", "7.1成本加成定价预测", "7.1批发价格预测"]].rename(
    columns={"7.1单品销售量预测": "orig销量", "7.1成本加成定价预测": "orig定价", "7.1批发价格预测": "orig批发"}), on="单品编码", how="left")
df["7.1销量预测"] = df["7.1销量预测"].fillna(df["orig销量"])
df["7.1定价预测"] = df["7.1定价预测"].fillna(df["orig定价"])
df["7.1批发价预测"] = df["7.1批发价预测"].fillna(df["orig批发"])
df["修正后定价"] = np.maximum(df["7.1定价预测"], df["平均进价"])   # 定价>=进价
df["最小进货量"] = 2.5 / (1 - df["损耗率"])
df["边际利润"] = (1 - df["损耗率"]) * df["修正后定价"] - df["7.1批发价预测"]

# 一致 DJ：全品类进货需求 = 销量/(1-损耗率)
full = sales_pred.merge(a1, on="单品名称").merge(a4[["单品编码", "损耗率(%)"]], on="单品编码")
full["进货需求"] = full["7.1日销售量预测量"] / (1 - full["损耗率(%)"] / 100)
DJ_consistent = full.groupby("分类名称")["进货需求"].sum().to_dict()

# 原 Solver DJ（第三问结果.xlsx 的预期进货量）
DJ_orig = {"水生根茎类": 23.23, "花叶类": 159.58, "花菜类": 23.75, "茄类": 18.73, "辣椒类": 101.33, "食用菌": 56.16}

def solve(df_, dj, equality=True):
    """每类：先给所有单品最小进货量，剩余预算给边际利润最高的单品。
    equality=True 时用满预算（等式），否则只补到预算上限内（<=）。"""
    sol = df_.copy()
    sol["进货量"] = sol["最小进货量"]
    for cat, g in sol.groupby("品类名称"):
        cap = dj.get(cat, 0.0)
        used = g["最小进货量"].sum()
        if used < cap:
            top = g["边际利润"].idxmax()
            sol.loc[top, "进货量"] += cap - used
    sol["陈列量"] = sol["进货量"] * (1 - sol["损耗率"])
    sol["利润"] = sol["陈列量"] * sol["修正后定价"] - sol["进货量"] * sol["7.1批发价预测"]
    return sol

# ---------- 场景0：原 DJ + 原数据（复现原 Solver） ----------
df0 = df.copy()
df0["修正后定价"] = np.maximum(df0["orig定价"], df0["平均进价"])
df0["边际利润"] = (1 - df0["损耗率"]) * df0["修正后定价"] - df0["orig批发"]
s0 = solve(df0, DJ_orig, equality=True)
print("场景0 复现原 Solver: 利润 = %.2f  (目标 1532.29)" % s0["利润"].sum())

# ---------- 场景1：一致 DJ + 本文预测 + 等式 ----------
s1 = solve(df, DJ_consistent, equality=True)
print("场景1 一致口径(等式): 利润 = %.2f" % s1["利润"].sum())

# ---------- 场景2：一致 DJ + 上限 + 剔除负毛利 + 按边际利润选品(27~33) ----------
def select_and_solve(df_, dj, n_min=27, n_max=33):
    pos = df_[df_["边际利润"] > 0].copy()
    chosen = []
    for cat in pos["品类名称"].unique():          # 每类至少 1 个（该类边际利润最高）
        cg = pos[pos["品类名称"] == cat]
        chosen.append(cg["边际利润"].idxmax())
    rest = pos.drop(index=chosen).sort_values("边际利润", ascending=False)
    for idx in rest.index:                        # 补齐到 n_min（按边际利润降序）
        if len(chosen) >= n_min:
            break
        chosen.append(idx)
    sub = pos.loc[chosen].copy()
    sol = sub.copy()
    sol["进货量"] = sol["最小进货量"]
    for cat, g in sol.groupby("品类名称"):
        cap = dj.get(cat, 0.0)
        used = g["最小进货量"].sum()
        if used < cap:
            top = g["边际利润"].idxmax()
            sol.loc[top, "进货量"] += cap - used
    sol["陈列量"] = sol["进货量"] * (1 - sol["损耗率"])
    sol["利润"] = sol["陈列量"] * sol["修正后定价"] - sol["进货量"] * sol["7.1批发价预测"]
    return sol, chosen

s2, chosen2 = select_and_solve(df, DJ_consistent)
print("场景2 改进(上限+选品): 利润 = %.2f, 品种数 = %d" % (s2["利润"].sum(), len(chosen2)))
print("=" * 100)

# ---------- 汇总输出 ----------
res = df.copy()
res["修正后定价"] = np.maximum(res["7.1定价预测"], res["平均进价"])
res["边际利润"] = (1 - res["损耗率"]) * res["修正后定价"] - res["7.1批发价预测"]
res["进货量_场景1"] = s1["进货量"]
res["陈列量_场景1"] = s1["陈列量"]
res["利润_场景1"] = s1["利润"]
res = res.merge(s2[["单品编码", "进货量", "陈列量", "利润"]].rename(columns={"进货量": "进货量_场景2", "陈列量": "陈列量_场景2", "利润": "利润_场景2"}), on="单品编码", how="left")
res["场景2上架"] = res["进货量_场景2"].notna()
outp = os.path.join(OUT, "第三问_多场景对比.xlsx")
res.to_excel(outp, index=False)
print("已保存:", outp)
show = res[["单品名称", "品类名称", "损耗率", "平均进价", "7.1批发价预测", "7.1定价预测", "修正后定价", "边际利润",
            "进货量_场景1", "利润_场景1", "进货量_场景2", "利润_场景2", "场景2上架"]]
print(show.to_string(index=False))
print()
print("按品类汇总：")
agg = res.groupby("品类名称").agg(场景1进货量=("进货量_场景1", "sum"), 场景1利润=("利润_场景1", "sum"),
                                    场景2进货量=("进货量_场景2", "sum"), 场景2利润=("利润_场景2", "sum"))
print(agg.to_string())

