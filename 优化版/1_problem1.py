# -*- coding: utf-8 -*-
"""
优化版 问题一：蔬菜品类/单品的销售量分布规律及相互关系
====================================================
相对原实现的改进：
  1. 用日度数据而非月度数据做相关分析（月度仅 ~36 个样本，统计功效差）；
  2. 相关系数附带显著性 p 值，区分"相关强度"与"统计显著"；
  3. 品类层：Pearson + Spearman + 时滞互相关 + 层次聚类；
  4. 单品层：斯皮尔曼相关 + 显著对提取 + 关联网络连通分量（自动识别抱团单品群）；
  5. 分布规律：集中度(Pareto)、变异系数、零值占比、周内季节模式等量化指标。
"""
import os
import sys
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from scipy import stats
from scipy.cluster.hierarchy import linkage, dendrogram, fcluster
import networkx as nx
from utils import series_stats

ROOT = os.path.dirname(os.path.abspath(__file__))
DATA = os.path.join(ROOT, "data")
OUT = os.path.join(ROOT, "results_p1")
os.makedirs(OUT, exist_ok=True)
plt.rcParams["font.sans-serif"] = ["SimHei"]
plt.rcParams["axes.unicode_minus"] = False


def save_table(df, name):
    df.to_excel(os.path.join(OUT, name), index=True)
    print(f"  -> {name} ({df.shape[0]} 行)")


def p_from_r(r, n):
    """由相关系数 r 与样本量 n 求双尾 p 值（t 近似）。"""
    r = np.asarray(r, dtype=float)
    with np.errstate(divide="ignore", invalid="ignore"):
        t = r * np.sqrt((n - 2) / np.maximum(1 - r ** 2, 1e-12))
    p = 2 * stats.t.sf(np.abs(t), n - 2)
    return p


def main():
    daily_item = pd.read_csv(os.path.join(DATA, "sales_daily_item.csv"), index_col=0,
                             parse_dates=True)
    daily_cat = pd.read_csv(os.path.join(DATA, "sales_daily_category.csv"), index_col=0,
                            parse_dates=True)
    cats = list(daily_cat.columns)
    item_info = pd.read_csv(os.path.join(DATA, "item_loss.csv"))
    name_map = dict(zip(item_info["单品编码"].astype(str), item_info["单品名称"]))

    # ============ 1. 品类分布规律 ============
    print("== 1. 品类销量分布规律 ==")
    cat_stats = pd.DataFrame({c: series_stats(daily_cat[c]) for c in cats}).T
    cat_stats["近7日均值"] = daily_cat.tail(7).mean()
    cat_stats["近7日/全期均值"] = cat_stats["近7日均值"] / cat_stats["均值"]
    save_table(cat_stats, "品类销量分布统计.xlsx")

    # 品类日均销量时序 + 箱线图
    fig, axes = plt.subplots(1, 2, figsize=(15, 5))
    daily_cat.plot(ax=axes[0], alpha=0.85)
    axes[0].set_title("蔬菜品类日销量时序（2020-07 ~ 2023-06）")
    axes[0].set_ylabel("销量(千克)")
    daily_cat.boxplot(ax=axes[1], rot=30)
    axes[1].set_title("蔬菜品类日销量箱线图")
    plt.tight_layout()
    plt.savefig(os.path.join(OUT, "品类销量时序与箱线图.png"), dpi=150)
    plt.close()

    # 周内季节模式
    weekday_mean = daily_cat.groupby(daily_cat.index.dayofweek).mean()
    weekday_mean.index = ["周一", "周二", "周三", "周四", "周五", "周六", "周日"]
    save_table(weekday_mean, "品类周内日均销量.xlsx")
    weekday_mean.plot(kind="bar", figsize=(10, 5), rot=0)
    plt.title("品类销量周内季节模式")
    plt.ylabel("平均日销量(千克)")
    plt.tight_layout()
    plt.savefig(os.path.join(OUT, "品类周内季节模式.png"), dpi=150)
    plt.close()

    # ============ 2. 品类相互关系 ============
    print("== 2. 品类相互关系 ==")
    pear = daily_cat.corr(method="pearson")
    spear = daily_cat.corr(method="spearman")
    n = len(daily_cat)
    p_pear = pd.DataFrame(p_from_r(pear.values, n), index=cats, columns=cats)
    p_spear = pd.DataFrame(p_from_r(spear.values, n), index=cats, columns=cats)
    save_table(pear, "品类Pearson相关矩阵.xlsx")
    save_table(p_pear, "品类Pearson相关p值.xlsx")
    save_table(spear, "品类Spearman相关矩阵.xlsx")
    save_table(p_spear, "品类Spearman相关p值.xlsx")

    fig, axes = plt.subplots(1, 2, figsize=(14, 5.5))
    im0 = axes[0].imshow(pear.values, cmap="coolwarm", vmin=-1, vmax=1)
    axes[0].set_xticks(range(len(cats))); axes[0].set_xticklabels(cats, rotation=45)
    axes[0].set_yticks(range(len(cats))); axes[0].set_yticklabels(cats)
    for i in range(len(cats)):
        for j in range(len(cats)):
            axes[0].text(j, i, f"{pear.values[i, j]:.2f}", ha="center", va="center", fontsize=9)
    axes[0].set_title("品类日销量 Pearson 相关（日度数据）")
    fig.colorbar(im0, ax=axes[0], shrink=0.8)

    im1 = axes[1].imshow(spear.values, cmap="coolwarm", vmin=-1, vmax=1)
    axes[1].set_xticks(range(len(cats))); axes[1].set_xticklabels(cats, rotation=45)
    axes[1].set_yticks(range(len(cats))); axes[1].set_yticklabels(cats)
    for i in range(len(cats)):
        for j in range(len(cats)):
            axes[1].text(j, i, f"{spear.values[i, j]:.2f}", ha="center", va="center", fontsize=9)
    axes[1].set_title("品类日销量 Spearman 相关（日度数据）")
    fig.colorbar(im1, ax=axes[1], shrink=0.8)
    plt.tight_layout()
    plt.savefig(os.path.join(OUT, "品类相关矩阵.png"), dpi=150)
    plt.close()

    # 层次聚类（品类）
    Z = linkage(spear.values, method="average", metric="correlation")
    plt.figure(figsize=(8, 4))
    dendrogram(Z, labels=cats, leaf_rotation=45)
    plt.title("品类销量层次聚类（1-|Spearman相关|）")
    plt.tight_layout()
    plt.savefig(os.path.join(OUT, "品类层次聚类.png"), dpi=150)
    plt.close()

    # 时滞互相关（0~7 天）：观察领先/滞后关系
    lag_rows = []
    for a in range(len(cats)):
        for b in range(len(cats)):
            if a == b:
                continue
            s1, s2 = daily_cat[cats[a]], daily_cat[cats[b]]
            best, best_lag = -np.inf, 0
            for lag in range(0, 8):
                r = s1.corr(s2.shift(lag))
                if np.isfinite(r) and r > best:
                    best, best_lag = r, lag
            lag_rows.append({"品类A": cats[a], "品类B(滞后)": cats[b],
                             "最佳时滞(天)": best_lag, "最佳相关": round(best, 3)})
    lag_df = pd.DataFrame(lag_rows).sort_values("最佳相关", ascending=False)
    save_table(lag_df.set_index(["品类A", "品类B(滞后)"]), "品类时滞互相关.xlsx")

    # ============ 3. 单品分布规律 ============
    print("== 3. 单品分布规律 ==")
    item_stats = pd.DataFrame({c: series_stats(daily_item[c]) for c in daily_item.columns}).T
    item_stats = item_stats.sort_values("均值", ascending=False)
    item_stats["销量占比(%)"] = daily_item.sum() / daily_item.sum().sum() * 100
    save_table(item_stats, "单品销量分布统计.xlsx")

    # 集中度：前 10 / 前 33 单品销量占比
    total = daily_item.sum().sum()
    top10 = daily_item.sum().nlargest(10).sum() / total
    top33 = daily_item.sum().nlargest(33).sum() / total
    print(f"  前10单品销量占比: {top10:.1%}，前33单品占比: {top33:.1%}，单品总数: {daily_item.shape[1]}")

    fig, axes = plt.subplots(1, 3, figsize=(16, 4.5))
    daily_item.sum().nlargest(20).plot(kind="bar", ax=axes[0], color="steelblue")
    axes[0].set_title("单品累计销量 TOP20")
    axes[0].tick_params(axis="x", rotation=70, labelsize=8)
    axes[0].set_ylabel("累计销量(千克)")

    axes[1].hist(item_stats["变异系数CV"].dropna(), bins=30, color="coral")
    axes[1].set_title("单品日销量变异系数分布")
    axes[1].set_xlabel("CV")

    axes[2].hist(item_stats["零值占比"], bins=30, color="seagreen")
    axes[2].set_title("单品日销量零值占比分布")
    axes[2].set_xlabel("零值占比")
    plt.tight_layout()
    plt.savefig(os.path.join(OUT, "单品分布特征.png"), dpi=150)
    plt.close()

    # ============ 4. 单品相互关系（Spearman + 显著性 + 网络） ============
    print("== 4. 单品相互关系 ==")
    # 只保留有足够销售记录的单品（零值占比 < 85%，均值 > 0.1kg），避免零膨胀虚假相关
    enough = item_stats[(item_stats["零值占比"] < 0.85) & (item_stats["均值"] > 0.1)]
    cols = enough.index.tolist()
    mat = daily_item[cols]
    corr = mat.corr(method="spearman")
    n_obs = len(mat)
    pval = pd.DataFrame(p_from_r(corr.values, n_obs), index=cols, columns=cols)

    # 上三角去重排序
    idx = np.triu_indices_from(corr.values, k=1)
    pairs = pd.DataFrame({
        "单品A": corr.index[idx[0]],
        "单品B": corr.columns[idx[1]],
        "Spearman相关": corr.values[idx],
        "p值": pval.values[idx],
        "显著": pval.values[idx] < 0.05,
    })
    pairs = pairs.dropna().sort_values("Spearman相关", ascending=False)
    pairs.insert(1, "单品A名称", pairs["单品A"].map(name_map))
    pairs.insert(3, "单品B名称", pairs["单品B"].map(name_map))
    save_table(pairs.set_index(["单品A", "单品B"]), "单品Spearman相关对.xlsx")

    # 显著关联网络（|r|>=0.6, p<0.01）
    sig = pairs[(pairs["p值"] < 0.01) & (pairs["Spearman相关"].abs() >= 0.6)]
    G = nx.Graph()
    G.add_nodes_from(cols)
    for _, row in sig.iterrows():
        G.add_edge(row["单品A"], row["单品B"], weight=row["Spearman相关"])
    comps = [c for c in nx.connected_components(G) if len(c) >= 3]
    comp_rows = []
    for i, c in enumerate(comps, 1):
        sub = G.subgraph(c)
        names = "、".join(name_map.get(x, x) for x in sorted(c))
        comp_rows.append({"群组": f"G{i}", "单品数": len(c), "成员": names,
                          "组内平均相关": round(np.mean([d["weight"] for _, _, d in sub.edges(data=True)]), 3)})
    comp_df = pd.DataFrame(comp_rows)
    save_table(comp_df.set_index("群组"), "单品显著关联群组.xlsx")
    print(f"  显著强相关单品对: {len(sig)} 对；形成 >=3 个单品的关联群: {len(comps)} 个")

    # 聚类热力图（按层次聚类重排）
    Z2 = linkage(corr.values, method="average", metric="correlation")
    order = list(dendrogram(Z2, no_plot=True)["leaves"])
    reordered = corr.iloc[order, order]
    fig, ax = plt.subplots(figsize=(12, 10))
    im = ax.imshow(reordered.values, cmap="coolwarm", vmin=-1, vmax=1)
    ax.set_xticks([]); ax.set_yticks([])
    ax.set_title(f"单品日销量 Spearman 相关聚类热力图（{len(cols)} 个单品，层次聚类排序）")
    fig.colorbar(im, ax=ax, shrink=0.7)
    plt.tight_layout()
    plt.savefig(os.path.join(OUT, "单品相关聚类热力图.png"), dpi=150)
    plt.close()

    print("\n问题一完成，结果输出至 results_p1/")


if __name__ == "__main__":
    sys.stdout.reconfigure(encoding="utf-8")
    main()
