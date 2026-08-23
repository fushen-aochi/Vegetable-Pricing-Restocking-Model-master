# -*- coding: utf-8 -*-
"""
优化版 问题二：品类销售总量与成本加成定价关系 + 未来一周(7/1-7/7)日补货总量与定价策略
=====================================================================================
相对原实现的改进：
  1. 原实现只对单品做 1 天固定阶 ARIMA(5,1,0) 预测，且没有品类级未来一周方案；
  2. 本版：品类日销量用【auto-ARIMA + ETS + 季节朴素】集成预测，滚动验证选择/加权，
     输出 7 天预测及验证误差（RMSE/MAPE）；
  3. 销量-成本加成定价关系：相关分析 + 对数-对数需求价格弹性回归（控制星期效应与趋势）；
  4. 定价策略：基于弹性的最优加成率 m* = 1/(ε-1)，并按题目区间 [20%, 35%] 截断；
  5. 日补货总量 = 预测销量/(1-损耗率)，输出未来一周补货与定价表。
"""
import os
import sys
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from scipy import stats
import statsmodels.api as sm
from utils import ensemble_forecast, _rmse, _mape

ROOT = os.path.dirname(os.path.abspath(__file__))
DATA = os.path.join(ROOT, "data")
OUT = os.path.join(ROOT, "results_p2")
os.makedirs(OUT, exist_ok=True)
plt.rcParams["font.sans-serif"] = ["SimHei"]
plt.rcParams["axes.unicode_minus"] = False

WEEKDAY_CN = ["周一", "周二", "周三", "周四", "周五", "周六", "周日"]


def save_table(df, name, index=True):
    df.to_excel(os.path.join(OUT, name), index=index)
    print(f"  -> {name}")


def elasticity_regression(sales, price):
    """对数-对数需求弹性：ln(Q) = b0 + b1*ln(P) + 星期哑变量 + 趋势。
    返回 (弹性 b1, p值, R2, 有效样本量)。"""
    df = pd.DataFrame({"Q": sales, "P": price}).dropna()
    df = df[(df["Q"] > 0) & (df["P"] > 0)]
    if len(df) < 60:
        return np.nan, np.nan, np.nan, len(df)
    df["lnQ"] = np.log(df["Q"])
    df["lnP"] = np.log(df["P"])
    df["t"] = np.arange(len(df))
    dow = pd.get_dummies(pd.Series(df.index.dayofweek, index=df.index), prefix="w").astype(float)
    X = pd.concat([df[["lnP", "t"]], dow], axis=1)
    X = sm.add_constant(X)
    try:
        res = sm.OLS(df["lnQ"], X).fit(cov_type="HC1")
    except Exception:
        return np.nan, np.nan, np.nan, len(df)
    return float(res.params["lnP"]), float(res.pvalues["lnP"]), float(res.rsquared), len(df)


def optimal_markup(elasticity, pval):
    """由弹性求最优加成率：m* = 1/(ε-1)（ε 为负），截断到 [20%,35%]。
    弹性不显著或 |ε|<=1 时按题目上限 35% 定价（需求对价格不敏感）。"""
    if np.isfinite(elasticity) and pval < 0.05 and elasticity < -1:
        m = 1.0 / (-elasticity - 1.0)
    else:
        m = 0.35
    return float(np.clip(m, 0.20, 0.35))


def main():
    sales_cat = pd.read_csv(os.path.join(DATA, "sales_daily_category.csv"),
                            index_col=0, parse_dates=True)
    cp_cat = pd.read_csv(os.path.join(DATA, "costplus_daily_category.csv"),
                         index_col=0, parse_dates=True)
    w_item = pd.read_csv(os.path.join(DATA, "wholesale_daily_item.csv"), index_col=0, parse_dates=True)
    daily_item = pd.read_csv(os.path.join(DATA, "sales_daily_item.csv"), index_col=0, parse_dates=True)
    markup_item = pd.read_csv(os.path.join(DATA, "markup_item.csv"), index_col=0)
    item_info = pd.read_csv(os.path.join(DATA, "item_loss.csv"))
    loss = item_info.drop_duplicates("分类名称")[["分类名称", "损耗率(%)"]].set_index("分类名称")

    cats = sorted(sales_cat.columns)
    H = 7
    fc_dates = pd.date_range("2023-07-01", periods=H, freq="D")

    # ============ 1. 品类日销量预测（集成模型 + 滚动验证） ============
    print("== 1. 品类日销量 7 日预测 ==")
    val_days = 14
    fc_sales = {}
    metrics = []
    for c in cats:
        s = sales_cat[c].iloc[-180:]
        pred, weights = ensemble_forecast(s, h=H, val_days=val_days)
        # 滚动验证误差
        hist = sales_cat[c]
        train, valid = hist.iloc[:-val_days], hist.iloc[-val_days:]
        _, w2 = ensemble_forecast(train, h=val_days, val_days=max(3, val_days // 2))
        fc_val = np.zeros(val_days)
        for name, (f, info) in {
            "auto_arima": __import__("utils").auto_arima_forecast(train, h=val_days, val_days=max(3, val_days // 2)),
            "ets": __import__("utils").ets_forecast(train, h=val_days, val_days=max(3, val_days // 2)),
            "seasonal_naive": __import__("utils").seasonal_naive_forecast(train, h=val_days),
        }.items():
            fc_val += w2.get(name, 0) * np.nan_to_num(f, nan=0)
        metrics.append({
            "品类": c, "验证期RMSE": round(_rmse(valid, fc_val), 2),
            "验证期MAPE(%)": round(_mape(valid, fc_val), 2),
            "模型权重": "; ".join(f"{k}:{v:.2f}" for k, v in weights.items()),
        })
        fc_sales[c] = np.maximum(pred, 0)
        print(f"  {c}: {np.round(pred, 1).tolist()}")
    save_table(pd.DataFrame(metrics).set_index("品类"), "品类预测验证指标.xlsx")

    fc_sales_df = pd.DataFrame(fc_sales, index=fc_dates)
    fc_sales_df.insert(0, "日期", fc_sales_df.index.strftime("%Y-%m-%d"))
    save_table(fc_sales_df.set_index("日期"), "品类7日销量预测.xlsx")

    # 预测图
    fig, axes = plt.subplots(2, 3, figsize=(16, 9))
    axes = axes.ravel()
    for ax, c in zip(axes, cats):
        s = sales_cat[c].iloc[-90:]
        ax.plot(s.index, s.values, color="steelblue", label="历史日销量")
        ax.plot(fc_dates, fc_sales[c], "o-", color="crimson", label="7日预测")
        ax.set_title(c)
        ax.legend(fontsize=8)
        ax.tick_params(axis="x", rotation=30, labelsize=7)
    plt.suptitle("各蔬菜品类未来一周（2023-07-01 ~ 07-07）日销量预测")
    plt.tight_layout()
    plt.savefig(os.path.join(OUT, "品类7日销量预测图.png"), dpi=150)
    plt.close()

    # ============ 2. 销量与成本加成定价关系（相关 + 弹性） ============
    print("== 2. 品类销量-成本加成定价关系 ==")
    rel_rows = []
    for c in cats:
        common = sales_cat.index.intersection(cp_cat.index)
        q, p = sales_cat.loc[common, c], cp_cat.loc[common, c]
        df = pd.DataFrame({"Q": q, "P": p}).dropna()
        if len(df) > 2:
            r_p, p_p = stats.pearsonr(df["Q"], df["P"])
            r_s, p_s = stats.spearmanr(df["Q"], df["P"])
            n = len(df)
        else:
            r_p, p_p, r_s, p_s, n = np.nan, np.nan, np.nan, np.nan, 0
        e, pe, r2, nn = elasticity_regression(q, p)
        m_opt = optimal_markup(e, pe)
        rel_rows.append({
            "品类": c, "Pearson相关": round(r_p, 3), "Pearson_p": round(p_p, 4),
            "Spearman相关": round(r_s, 3), "Spearman_p": round(p_s, 4),
            "需求价格弹性": round(e, 3) if np.isfinite(e) else np.nan,
            "弹性_p": round(pe, 4) if np.isfinite(pe) else np.nan,
            "弹性回归R2": round(r2, 3) if np.isfinite(r2) else np.nan,
            "最优加成率": round(m_opt, 4),
        })
    rel_df = pd.DataFrame(rel_rows)
    save_table(rel_df.set_index("品类"), "品类销量-定价关系与最优加成率.xlsx")

    # 关系散点图（对数坐标）
    fig, axes = plt.subplots(2, 3, figsize=(16, 9))
    axes = axes.ravel()
    for ax, c in zip(axes, cats):
        common = sales_cat.index.intersection(cp_cat.index)
        q, p = sales_cat.loc[common, c], cp_cat.loc[common, c]
        df = pd.DataFrame({"Q": q, "P": p}).dropna()
        df = df[(df["Q"] > 0) & (df["P"] > 0)]
        ax.scatter(np.log(df["P"]), np.log(df["Q"]), s=6, alpha=0.4)
        ax.set_title(c)
        ax.set_xlabel("ln(成本加成定价)")
        ax.set_ylabel("ln(日销量)")
    plt.suptitle("品类日销量与成本加成定价（对数-对数）")
    plt.tight_layout()
    plt.savefig(os.path.join(OUT, "品类销量定价关系.png"), dpi=150)
    plt.close()

    # ============ 3. 未来一周批发价预测（品类销量加权） ============
    print("== 3. 未来一周批发价预测 ==")
    fc_w = {}
    for c in cats:
        item_codes = item_info.loc[item_info["分类名称"] == c, "单品编码"].astype(str)
        matched = [x for x in w_item.columns if x in set(item_codes) and x in daily_item.columns]
        wsub = w_item[matched]
        qsub = daily_item[matched]
        # 品类日销量加权批发价（近 90 天窗口）
        w_series = (wsub * qsub).sum(axis=1) / qsub.sum(axis=1).replace(0, np.nan)
        w_series = w_series.iloc[-90:].replace([np.inf, -np.inf], np.nan).ffill().bfill()
        pred, weights = ensemble_forecast(w_series, h=H, val_days=min(7, len(w_series) // 3))
        fc_w[c] = np.maximum(pred, 0.01)
    fc_w_df = pd.DataFrame(fc_w, index=fc_dates)
    fc_w_df.insert(0, "日期", fc_w_df.index.strftime("%Y-%m-%d"))
    save_table(fc_w_df.set_index("日期"), "品类7日批发价预测.xlsx")

    # ============ 4. 定价策略与日补货计划 ============
    print("== 4. 定价策略与日补货计划 ==")
    loss_rate = loss["损耗率(%)"] / 100.0
    rows = []
    for c in cats:
        m_opt = rel_df.set_index("品类").loc[c, "最优加成率"]
        for t, d in enumerate(fc_dates):
            q_pred = fc_sales[c][t]
            w_pred = fc_w[c][t]
            price = w_pred * (1 + m_opt)
            lr = loss_rate.get(c, 0.1)
            restock = q_pred / (1 - lr)  # 补货量需覆盖损耗，保证陈列量=预测销量
            display = restock * (1 - lr)
            gross = price * display - w_pred * restock  # 毛利 = 售价*陈列量 - 进价*补货量
            rows.append({
                "品类": c, "日期": d.strftime("%Y-%m-%d"), "星期": WEEKDAY_CN[d.dayofweek],
                "预测日销量(kg)": round(q_pred, 2), "损耗率": round(lr, 4),
                "预测批发价(元/kg)": round(w_pred, 3), "加成率": round(m_opt, 4),
                "建议定价(元/kg)": round(price, 3), "日补货总量(kg)": round(restock, 2),
                "陈列量(kg)": round(display, 2), "预计毛利(元)": round(gross, 2),
            })
    plan = pd.DataFrame(rows)
    save_table(plan.set_index(["品类", "日期"]), "品类未来一周补货与定价策略.xlsx")

    weekly = plan.groupby("品类").agg(
        周补货总量=("日补货总量(kg)", "sum"), 周预计销量=("预测日销量(kg)", "sum"),
        周预计毛利=("预计毛利(元)", "sum"), 平均定价=("建议定价(元/kg)", "mean"),
        平均加成率=("加成率", "mean"))
    weekly = weekly.round(2).sort_values("周预计毛利", ascending=False)
    save_table(weekly, "品类周度汇总.xlsx")
    print(weekly.to_string())

    print("\n问题二完成，结果输出至 results_p2/")


if __name__ == "__main__":
    sys.stdout.reconfigure(encoding="utf-8")
    main()
