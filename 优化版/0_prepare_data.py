# -*- coding: utf-8 -*-
"""
优化版 0. 数据准备
===================
从附件1-4 构建一套干净、可复现的中间数据：
  - 单品日销量（退货自动抵扣，负销量天然计入）
  - 品类日销量
  - 单品日批发价（缺失值用单品自身前向填充，而非粗暴填 0）
  - 单品历史加成率（基于未打折销售单价/批发价）
  - 单品日成本加成定价（批发价 x (1+加成率)）及品类销量加权成本加成定价
输出到 优化版/data/ 下。
"""
import os
import sys
import numpy as np
import pandas as pd

ROOT = os.path.dirname(os.path.abspath(__file__))
DATA = os.path.join(ROOT, "data")
SRC = os.path.join(os.path.dirname(ROOT), "题目", "origin_data")
os.makedirs(DATA, exist_ok=True)


def main():
    print("读取附件...")
    item_info = pd.read_excel(os.path.join(SRC, "附件1.xlsx"))
    sales = pd.read_excel(os.path.join(SRC, "附件2.xlsx"))
    wholesale = pd.read_excel(os.path.join(SRC, "附件3.xlsx"))
    loss = pd.read_excel(os.path.join(SRC, "附件4.xlsx"))

    # ---------- 1. 单品日销量（净销量 = 销售 - 退货，退货销量为负） ----------
    sales["销售日期"] = pd.to_datetime(sales["销售日期"])
    sales = sales.merge(item_info[["单品编码", "单品名称", "分类编码", "分类名称"]], on="单品编码", how="left")
    daily_item = (
        sales.groupby(["销售日期", "单品编码"])["销量(千克)"].sum().unstack(fill_value=0).sort_index()
    )
    daily_item = daily_item.reindex(columns=sorted(daily_item.columns))
    daily_item.to_csv(os.path.join(DATA, "sales_daily_item.csv"), encoding="utf-8-sig")

    # ---------- 2. 品类日销量 ----------
    sales_cat = sales.groupby(["销售日期", "分类名称"])["销量(千克)"].sum().unstack(fill_value=0)
    sales_cat = sales_cat.reindex(columns=sorted(sales_cat.columns)).sort_index()
    sales_cat.to_csv(os.path.join(DATA, "sales_daily_category.csv"), encoding="utf-8-sig")

    # ---------- 3. 单品日批发价（前向填充缺失日） ----------
    wholesale["日期"] = pd.to_datetime(wholesale["日期"])
    w_pivot = wholesale.pivot_table(index="日期", columns="单品编码", values="批发价格(元/千克)")
    w_pivot = w_pivot.reindex(pd.date_range(w_pivot.index.min(), w_pivot.index.max(), freq="D")).sort_index()
    w_pivot = w_pivot.ffill()  # 前一天批发价视为当日可用进价
    w_pivot.to_csv(os.path.join(DATA, "wholesale_daily_item.csv"), encoding="utf-8-sig")

    # ---------- 4. 单品历史加成率（未打折销售单价/批发价 - 1） ----------
    ws = wholesale.rename(columns={"日期": "销售日期"})[["销售日期", "单品编码", "批发价格(元/千克)"]]
    norm = sales[(sales["销售类型"] == "销售") & (sales["是否打折销售"] == "否")].copy()
    norm = norm.merge(ws, on=["销售日期", "单品编码"], how="inner")
    norm["加成率"] = norm["销售单价(元/千克)"] / norm["批发价格(元/千克)"] - 1
    norm = norm[norm["加成率"] > 0]  # 剔除异常（进价高于售价）记录

    recent90 = norm[norm["销售日期"] >= norm["销售日期"].max() - pd.Timedelta(days=90)]
    markup_all = norm.groupby("单品编码")["加成率"].mean()
    markup_r90 = recent90.groupby("单品编码")["加成率"].mean()
    markup = pd.DataFrame({"加成率_全期": markup_all, "加成率_近90天": markup_r90})
    markup["加成率"] = markup["加成率_近90天"].fillna(markup["加成率_全期"])
    # 近90天样本数，用于可靠性提示
    cnt90 = recent90.groupby("单品编码").size()
    markup["近90天样本数"] = cnt90.reindex(markup.index).fillna(0).astype(int)
    markup.to_csv(os.path.join(DATA, "markup_item.csv"), encoding="utf-8-sig")

    # ---------- 5. 单品日成本加成定价 = 批发价 x (1+加成率) ----------
    cp_item = w_pivot.copy()
    for code in cp_item.columns:
        m = markup["加成率"].get(code, np.nan)
        if not np.isfinite(m):
            m = 0.25  # 兜底：题目给定加成率常见区间中值
        cp_item[code] = cp_item[code] * (1 + m)
    cp_item.to_csv(os.path.join(DATA, "costplus_daily_item.csv"), encoding="utf-8-sig")

    # ---------- 6. 品类销量加权成本加成定价 ----------
    cats = sorted(sales_cat.columns)
    common = [c for c in cp_item.columns if c in daily_item.columns]
    cat_cp = {}
    for cat in cats:
        items_in_cat = item_info.loc[item_info["分类名称"] == cat, "单品编码"]
        cols = [c for c in common if c in set(items_in_cat)]
        num = (cp_item[cols] * daily_item[cols]).sum(axis=1)
        den = daily_item[cols].sum(axis=1)
        cat_cp[cat] = num / den.replace(0, np.nan)
    cat_cp_df = pd.DataFrame(cat_cp).sort_index()
    cat_cp_df.to_csv(os.path.join(DATA, "costplus_daily_category.csv"), encoding="utf-8-sig")

    # ---------- 7. 损耗率（附件4：小分类编码 = 分类编码） ----------
    loss = loss.rename(columns={"小分类编码": "分类编码", "小分类名称": "分类名称",
                                "平均损耗率(%)_小分类编码_不同值": "损耗率(%)"})
    item_loss = item_info[["单品编码", "单品名称", "分类编码", "分类名称"]].merge(
        loss[["分类编码", "损耗率(%)"]], on="分类编码", how="left"
    )
    item_loss.to_csv(os.path.join(DATA, "item_loss.csv"), encoding="utf-8-sig")

    # ---------- 8. 问题三候选：2023-06-24 ~ 06-30 有销售的单品 ----------
    win = sales[(sales["销售日期"] >= "2023-06-24") & (sales["销售日期"] <= "2023-06-30")]
    cand = win.groupby(["单品编码", "单品名称", "分类名称"])["销量(千克)"].sum().reset_index()
    cand = cand.sort_values("销量(千克)", ascending=False)
    cand.to_csv(os.path.join(DATA, "candidates_0630.csv"), encoding="utf-8-sig", index=False)

    print(f"单品日销量: {daily_item.shape[0]} 天 x {daily_item.shape[1]} 单品")
    print(f"品类日销量: {sales_cat.shape}")
    print(f"批发价矩阵: {w_pivot.shape}，缺失填充前缺失率: "
          f"{(wholesale.pivot_table(index='日期', columns='单品编码', values='批发价格(元/千克)').isna().mean().mean()):.1%}")
    print(f"加成率估计单品数: {markup['加成率'].notna().sum()} / {len(item_info)}")
    print(f"候选单品数(6/24-6/30有售): {len(cand)}")


if __name__ == "__main__":
    sys.stdout.reconfigure(encoding="utf-8")
    main()
