# -*- coding: utf-8 -*-
"""
优化版 问题三：2023-07-01 单品补货量与定价策略（27~33 个单品，收益最大）
=====================================================================
相对原实现的改进：
  1. 原实现：固定取预测销量 TOP33，再用 Excel 规划求解（品类进货量之和=品类预测销量，
     陈列量>=2.5）。问题：单品补货量无需求上限，导致把品类额度全部塞给单个高毛利单品，
     既不符合"尽量满足市场对各品类需求"，也不可复现。
  2. 本版：候选集仍是 6/24-6/30 可售的 49 个单品，但用【混合整数线性规划 MILP】同时优化
     "选哪些单品(z_i∈{0,1})" 和 "各补多少(q_i)"：
       - 目标：max Σ [定价_i×(1-损耗_i)×q_i − 进价_i×q_i]
       - 约束：单品补货量 ≤ 预测需求（避免过量滞销）
              陈列量 = q_i×(1-损耗_i) ≥ 2.5
              单品总数 ∈ [27, 33]
              各品类补货量 ≤ 品类预测销量（销售空间有限）
              每个品类至少保留 1 个单品（满足市场需求覆盖）
  3. 单品 7/1 预测（销量/批发价）用轻量集成：季节性朴素 + 近7日均值 + 小网格 ARIMA，
     按滚动验证误差选优，替代原固定 ARIMA(5,1,0)。
  4. 定价：成本加成定价 = 预测批发价×(1+加成率)，加成率取历史加成率并截断到 [20%,35%]。
  5. 与原方案（TOP33 + 品类等式 LP）同数据对比收益，量化改进。
"""
import os
import sys
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from scipy.optimize import milp, LinearConstraint, Bounds
from utils import _rmse

ROOT = os.path.dirname(os.path.abspath(__file__))
DATA = os.path.join(ROOT, "data")
P2 = os.path.join(ROOT, "results_p2")
OUT = os.path.join(ROOT, "results_p3")
os.makedirs(OUT, exist_ok=True)
plt.rcParams["font.sans-serif"] = ["SimHei"]
plt.rcParams["axes.unicode_minus"] = False


def save_table(df, name, index=True):
    df.to_excel(os.path.join(OUT, name), index=index)
    print(f"  -> {name}")


def fast_item_forecast(series, h=1, val_days=7):
    """单品级轻量预测：季节朴素 + 近7日均值 + 小网格 ARIMA，滚动验证选优。"""
    s = pd.to_numeric(series, errors="coerce").dropna()
    if len(s) < 15:
        return float(np.nan), "数据不足"
    s = s.iloc[-84:]
    if val_days >= len(s) - 5:
        val_days = max(1, len(s) // 4)
    train, valid = s.iloc[:-val_days], s.iloc[-val_days:]

    cands = {}
    # 季节朴素：同星期近 4 周均值
    def seasonal_naive(ss, steps):
        out = []
        for t in range(1, steps + 1):
            target = ss.index[-1] + pd.Timedelta(days=t)
            vals = [float(ss.loc[target - pd.Timedelta(weeks=w)]) for w in range(1, 5)
                    if (target - pd.Timedelta(weeks=w)) in ss.index]
            out.append(float(np.mean(vals)) if vals else np.nan)
        return np.asarray(out)

    def recent_mean(ss, steps, k=7):
        m = float(ss.iloc[-k:].mean())
        return np.full(steps, m)

    try:
        from statsmodels.tsa.arima.model import ARIMA
        for order in [(1, 0, 1), (1, 1, 1), (2, 0, 1), (2, 1, 1), (0, 1, 1), (2, 1, 0)]:
            try:
                fit = ARIMA(train, order=order).fit()
                cands[f"ARIMA{order}"] = np.asarray(fit.forecast(h), dtype=float)
            except Exception:
                continue
    except Exception:
        pass
    cands["季节朴素"] = seasonal_naive(s, h)
    cands["近7日均值"] = recent_mean(s, h)

    best_name, best_score, best_fc = None, np.inf, None
    for name, fc in cands.items():
        # 用同模型在训练段预测验证期
        try:
            if name.startswith("ARIMA"):
                from statsmodels.tsa.arima.model import ARIMA
                order = eval(name.replace("ARIMA", ""))
                fitv = ARIMA(train, order=order).fit()
                fc_v = np.asarray(fitv.forecast(len(valid)), dtype=float)
            elif name == "季节朴素":
                fc_v = seasonal_naive(train, len(valid))
            else:
                fc_v = recent_mean(train, len(valid))
            score = _rmse(valid, fc_v)
            if np.isfinite(score) and score < best_score:
                best_score, best_name, best_fc = score, name, fc
        except Exception:
            continue
    if best_fc is None:
        best_fc = cands.get("近7日均值", np.full(h, np.nan))
        best_name = "近7日均值"
    return float(np.maximum(best_fc[0], 0)) if np.isfinite(best_fc[0]) else float(np.nan), best_name


def solve_milp(items, cat_capacity, n_min=27, n_max=33):
    """求解 MILP。items: DataFrame 含 q 相关字段；返回选择与补货量。"""
    codes = items["单品编码"].tolist()
    n = len(codes)
    price = items["定价"].to_numpy()
    cost = items["预测批发价"].to_numpy()
    loss = items["损耗率"].to_numpy()
    demand = items["预测销量"].to_numpy()
    min_q = 2.5 / (1 - loss)          # 陈列量>=2.5 的下界
    margin = price * (1 - loss) - cost  # 单位毛利

    # 目标：max Σ margin_i q_i  ->  min Σ -margin_i q_i
    c = np.concatenate([-margin, np.zeros(n)])
    # 变量：q_0..q_{n-1}, z_0..z_{n-1}

    # 约束（A @ x <= b 形式，等式用 lb=ub）
    A_rows, lb_rows, ub_rows = [], [], []
    M = demand * 1.001 + 1e-6

    # 1) q_i <= D_i（需求上限）
    A1 = np.zeros((n, 2 * n)); A1[np.arange(n), np.arange(n)] = 1
    A_rows.append(A1); lb_rows.append(np.zeros(n)); ub_rows.append(demand)

    # 2) q_i >= min_q_i * z_i   ->  q_i - min_q_i*z_i >= 0
    A2 = np.zeros((n, 2 * n)); A2[np.arange(n), np.arange(n)] = 1
    A2[np.arange(n), n + np.arange(n)] = -min_q
    A_rows.append(A2); lb_rows.append(np.zeros(n)); ub_rows.append(np.full(n, np.inf))

    # 3) q_i <= M_i * z_i
    A3 = np.zeros((n, 2 * n)); A3[np.arange(n), np.arange(n)] = 1
    A3[np.arange(n), n + np.arange(n)] = -M
    A_rows.append(A3); lb_rows.append(np.full(n, -np.inf)); ub_rows.append(np.zeros(n))

    # 4) 单品总数 27~33
    A4 = np.zeros((1, 2 * n)); A4[0, n:] = 1
    A_rows.append(A4); lb_rows.append([n_min]); ub_rows.append([n_max])

    # 5) 品类容量：Σ_{i∈cat} q_i <= 品类预测销量
    for cat in sorted(items["品类"].unique()):
        idx = np.where(items["品类"].values == cat)[0]
        A5 = np.zeros((1, 2 * n)); A5[0, idx] = 1
        A_rows.append(A5); lb_rows.append([0]); ub_rows.append([cat_capacity.get(cat, np.inf)])

    # 6) 每个品类至少 1 个单品
    for cat in sorted(items["品类"].unique()):
        idx = np.where(items["品类"].values == cat)[0]
        A6 = np.zeros((1, 2 * n)); A6[0, n + idx] = 1
        A_rows.append(A6); lb_rows.append([1]); ub_rows.append([np.inf])

    A = np.vstack(A_rows)
    lb = np.concatenate(lb_rows)
    ub = np.concatenate(ub_rows)
    constraints = LinearConstraint(A, lb, ub)
    bounds = Bounds(np.concatenate([np.zeros(n), np.zeros(n)]),
                    np.concatenate([np.full(n, np.inf), np.ones(n)]),
                    keep_feasible=True)
    integrality = np.concatenate([np.zeros(n), np.ones(n)])
    res = milp(c=c, constraints=constraints, bounds=bounds, integrality=integrality,
               options={"time_limit": 120})
    if not res.success:
        print("  MILP 求解失败:", res.message)
        return None
    x = res.x
    q = np.round(x[:n], 4)
    z = np.round(x[n:]).astype(int)
    return pd.DataFrame({
        "单品编码": codes, "补货量": q, "选中": z, "毛利": q * margin,
    })


def original_lp(items, cat_capacity):
    """复现原方案：预测销量 TOP33 + 各品类进货量之和=品类预测销量 + 陈列量>=2.5（LP）。
    若等式不可行（如某品类最低陈列量之和超过容量），自动放宽为 <= 容量并返回 mode 标记。"""
    top = items.nlargest(33, "预测销量").copy()
    codes = top["单品编码"].tolist()
    n = len(codes)
    price = top["定价"].to_numpy(); cost = top["预测批发价"].to_numpy()
    loss = top["损耗率"].to_numpy(); demand = top["预测销量"].to_numpy()
    min_q = 2.5 / (1 - loss)
    margin = price * (1 - loss) - cost
    c = -margin
    mode = "等式LP"

    def build(mode):
        rows, lb, ub = [], [], []
        A = np.eye(n); rows.append(A); lb.append(min_q); ub.append(np.full(n, np.inf))
        for cat in sorted(top["品类"].unique()):
            idx = np.where(top["品类"].values == cat)[0]
            A3 = np.zeros((1, n)); A3[0, idx] = 1
            cap = cat_capacity.get(cat, 0)
            if mode == "等式LP":
                rows.append(A3); lb.append([cap]); ub.append([cap])
            else:
                rows.append(A3); lb.append([0]); ub.append([cap])
        A = np.vstack(rows); lb = np.concatenate(lb); ub = np.concatenate(ub)
        return LinearConstraint(A, lb, ub)

    res = milp(c=c, constraints=build("等式LP"),
               bounds=Bounds(np.zeros(n), np.full(n, np.inf)), integrality=np.zeros(n))
    if not res.success:
        mode = "容量LP(等式不可行放宽)"
        res = milp(c=c, constraints=build("容量LP"),
                   bounds=Bounds(np.zeros(n), np.full(n, np.inf)), integrality=np.zeros(n))
    if not res.success:
        return None
    q = np.round(res.x, 4)
    return pd.DataFrame({"单品编码": codes, "补货量": q, "选中": np.ones(n, dtype=int),
                         "毛利": q * margin}), mode


def main():
    # ---------- 1. 候选单品基础数据 ----------
    cand = pd.read_csv(os.path.join(DATA, "candidates_0630.csv"))
    daily_item = pd.read_csv(os.path.join(DATA, "sales_daily_item.csv"), index_col=0, parse_dates=True)
    w_item = pd.read_csv(os.path.join(DATA, "wholesale_daily_item.csv"), index_col=0, parse_dates=True)
    markup = pd.read_csv(os.path.join(DATA, "markup_item.csv"), index_col=0)
    item_info = pd.read_csv(os.path.join(DATA, "item_loss.csv"))
    loss_map = item_info.set_index(item_info["单品编码"].astype(str))["损耗率(%)"]
    markup.index = markup.index.astype(str)

    print("== 1. 单品 7/1 预测（销量 / 批发价） ==")
    rows = []
    for _, r in cand.iterrows():
        code = str(r["单品编码"])
        if code not in daily_item.columns:
            continue
        s = daily_item[code]
        pred_sales, model_s = fast_item_forecast(s, h=1)
        # 批发价：近14天均值（价格序列较平稳），无数据则用候选期均值
        ws = w_item[code].dropna()
        if len(ws) > 0:
            pred_w = float(ws.iloc[-14:].mean())
        else:
            pred_w = np.nan
        m = markup["加成率"].get(code, np.nan)
        m = float(np.clip(m, 0.20, 0.35)) if np.isfinite(m) else 0.35
        lr = loss_map.get(code, np.nan) / 100.0 if np.isfinite(loss_map.get(code, np.nan)) else 0.10
        price = pred_w * (1 + m) if np.isfinite(pred_w) else np.nan
        rows.append({
            "单品编码": code, "单品名称": r["单品名称"], "品类": r["分类名称"],
            "预测销量": pred_sales, "销量模型": model_s,
            "预测批发价": pred_w, "加成率": m, "损耗率": lr, "定价": price,
        })
    items = pd.DataFrame(rows)
    items = items[(items["预测销量"].notna()) & (items["预测批发价"].notna()) &
                  (items["定价"].notna()) & (items["预测销量"] > 0)]
    items = items.reset_index(drop=True)
    print(f"  有效候选单品: {len(items)}")
    save_table(items.set_index("单品编码"), "单品7月1日预测表.xlsx")

    # ---------- 2. 品类容量（取品类预测销量，来自问题二） ----------
    fc = pd.read_excel(os.path.join(P2, "品类7日销量预测.xlsx"), index_col=0)
    cat_capacity = {c: float(fc.loc["2023-07-01", c]) for c in fc.columns}
    print("  品类容量(7/1):", {k: round(v, 1) for k, v in cat_capacity.items()})

    # ---------- 3. 优化求解 ----------
    print("== 2. MILP 优化求解 ==")
    sol = solve_milp(items, cat_capacity)
    if sol is None:
        return
    merged = items.merge(sol[sol["选中"] == 1][["单品编码", "补货量", "毛利"]], on="单品编码")
    merged["陈列量"] = merged["补货量"] * (1 - merged["损耗率"])
    merged["单位毛利"] = merged["定价"] * (1 - merged["损耗率"]) - merged["预测批发价"]
    merged = merged.sort_values(["品类", "毛利"], ascending=[True, False])
    merged = merged.round(4)
    save_table(merged.set_index("单品编码"), "优化补货计划.xlsx")

    # ---------- 4. 与原方案对比 ----------
    print("== 3. 与原方案（TOP33 + 品类等式 LP）对比 ==")
    orig_res = original_lp(items, cat_capacity)
    orig, orig_mode = orig_res if orig_res is not None else (None, "求解失败")
    if orig is not None:
        o_merged = items.merge(orig[orig["选中"] == 1][["单品编码", "补货量", "毛利"]], on="单品编码")
        o_merged["陈列量"] = o_merged["补货量"] * (1 - o_merged["损耗率"])
        o_merged = o_merged.round(4)
        save_table(o_merged.set_index("单品编码"), "原方案补货计划.xlsx")
        opt_profit = float(merged["毛利"].sum())
        orig_profit = float(o_merged["毛利"].sum())
        # 可实现收益：售价按"实际卖出量=min(陈列量,预测销量)"计，超出需求部分按滞销计（无收入但已付进价）
        o_merged["实际卖出"] = np.minimum(o_merged["陈列量"], o_merged["预测销量"])
        o_merged["可实现收益"] = o_merged["定价"] * o_merged["实际卖出"] - \
            o_merged["预测批发价"] * o_merged["补货量"]
        orig_real_profit = float(o_merged["可实现收益"].sum())
        merged["实际卖出"] = np.minimum(merged["陈列量"], merged["预测销量"])
        merged["可实现收益"] = merged["定价"] * merged["实际卖出"] - \
            merged["预测批发价"] * merged["补货量"]
        opt_real_profit = float(merged["可实现收益"].sum())
        cmp = pd.DataFrame({
            "指标": ["单品数", "总补货量(kg)", "总陈列量(kg)", "模型目标收益(元)",
                    "可实现收益(按需求上限)(元)", "平均单位毛利(元/kg)"],
            "原方案(TOP33+等式LP)": [len(o_merged), round(o_merged["补货量"].sum(), 2),
                                  round(o_merged["陈列量"].sum(), 2), round(orig_profit, 2),
                                  round(orig_real_profit, 2),
                                  round(o_merged["毛利"].sum() / o_merged["补货量"].sum(), 3)],
            "优化方案(MILP)": [len(merged), round(merged["补货量"].sum(), 2),
                            round(merged["陈列量"].sum(), 2), round(opt_profit, 2),
                            round(opt_real_profit, 2),
                            round(merged["毛利"].sum() / merged["补货量"].sum(), 3)],
        })
        cmp["改进"] = np.where(cmp["指标"] == "可实现收益(按需求上限)(元)",
                               f"{opt_real_profit / orig_real_profit - 1:+.1%}", "")
        cmp["说明"] = np.where(cmp["指标"] == "可实现收益(按需求上限)(元)",
                               f"原方案模式: {orig_mode}", "")
        save_table(cmp.set_index("指标"), "方案对比.xlsx")
        print(cmp.to_string(index=False))
        print(f"(原方案采用模式: {orig_mode})")

        # 对比图
        fig, axes = plt.subplots(1, 2, figsize=(12, 4.5))
        axes[0].bar(["原方案", "优化方案"], [orig_real_profit, opt_real_profit], color=["#8fa3bf", "#c0504d"])
        axes[0].set_title("7/1 可实现收益对比（元，按需求上限）")
        for i, v in enumerate([orig_real_profit, opt_real_profit]):
            axes[0].text(i, v, f"{v:,.0f}", ha="center", va="bottom")
        axes[1].bar(["原方案", "优化方案"], [len(o_merged), len(merged)], color=["#8fa3bf", "#c0504d"])
        axes[1].set_title("上架单品数（27~33）")
        for i, v in enumerate([len(o_merged), len(merged)]):
            axes[1].text(i, v, str(v), ha="center", va="bottom")
        plt.tight_layout()
        plt.savefig(os.path.join(OUT, "方案对比图.png"), dpi=150)
        plt.close()

        # 品类分布对比
        cat_compare = pd.DataFrame({
            "原方案": o_merged.groupby("品类")["补货量"].sum(),
            "优化方案": merged.groupby("品类")["补货量"].sum(),
        }).fillna(0).round(2)
        save_table(cat_compare, "品类补货量对比.xlsx")

    print("\n问题三完成，结果输出至 results_p3/")


if __name__ == "__main__":
    sys.stdout.reconfigure(encoding="utf-8")
    main()
