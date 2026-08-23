# -*- coding: utf-8 -*-
"""公共工具：自动时序预测（auto-ARIMA + ETS + 季节性朴素 + 集成）、显著性相关等。"""
import numpy as np
import pandas as pd
import warnings
from scipy import stats
import statsmodels.api as sm
from statsmodels.tsa.holtwinters import ExponentialSmoothing
from statsmodels.tsa.arima.model import ARIMA

warnings.filterwarnings("ignore")


def series_stats(s):
    """基本统计量。s: 一维 Series（含 NaN 视为缺失）。"""
    v = pd.to_numeric(s, errors="coerce")
    n = int(v.notna().sum())
    if n == 0:
        return {}
    return {
        "样本数": n,
        "均值": float(v.mean()),
        "标准差": float(v.std(ddof=1)),
        "变异系数CV": float(v.std(ddof=1) / v.mean()) if v.mean() != 0 else np.nan,
        "最小值": float(v.min()),
        "P25": float(v.quantile(0.25)),
        "中位数": float(v.median()),
        "P75": float(v.quantile(0.75)),
        "最大值": float(v.max()),
        "偏度": float(v.skew()),
        "峰度": float(v.kurt()),
        "零值占比": float((v == 0).mean()),
    }


def _rmse(y_true, y_pred):
    y_true = np.asarray(y_true, dtype=float)
    y_pred = np.asarray(y_pred, dtype=float)
    return float(np.sqrt(np.mean((y_true - y_pred) ** 2)))


def _mape(y_true, y_pred, eps=1e-9):
    y_true = np.asarray(y_true, dtype=float)
    y_pred = np.asarray(y_pred, dtype=float)
    m = (np.abs(y_true) > eps) & np.isfinite(y_true) & np.isfinite(y_pred)
    if m.sum() == 0:
        return np.nan
    return float(np.mean(np.abs((y_true[m] - y_pred[m]) / y_true[m])) * 100)


def auto_arima_forecast(series, h=1, val_days=14, max_p=3, max_q=3, trend=None):
    """在最近数据上网格搜索 ARIMA(p,d,q)（AIC + 滚动验证 RMSE），返回 (预测值数组, 模型信息)。
    series: 完整时间序列（index 为日期），仅用最近 ~90 天拟合，最后 val_days 天验证。"""
    s = pd.to_numeric(series, errors="coerce").dropna()
    if len(s) < 20:
        return np.full(h, np.nan), {"model": "insufficient_data"}
    s = s.iloc[-90:]
    if val_days >= len(s) - 5:
        val_days = max(1, len(s) // 4)
    train, valid = s.iloc[:-val_days], s.iloc[-val_days:]

    best = None
    best_score = np.inf
    for d in (0, 1):
        for p in range(0, max_p + 1):
            for q in range(0, max_q + 1):
                if p == 0 and q == 0 and d == 0:
                    continue
                try:
                    mod = ARIMA(train, order=(p, d, q), trend=trend)
                    fit = mod.fit()
                    fc = fit.forecast(steps=len(valid))
                    score = _rmse(valid, fc) + fit.aic / 1e6  # AIC 作极小惩罚
                    if score < best_score:
                        best_score = score
                        best = (p, d, q, fit)
                except Exception:
                    continue
    if best is None:
        return np.full(h, np.nan), {"model": "arima_failed"}
    p, d, q, fit = best
    # 用全量数据重拟合后预测
    try:
        mod2 = ARIMA(s, order=(p, d, q), trend=trend)
        fit2 = mod2.fit()
        fc = fit2.forecast(steps=h)
        return np.asarray(fc, dtype=float), {
            "model": f"ARIMA({p},{d},{q})",
            "aic": float(fit2.aic),
            "val_rmse": float(best_score - fit.aic / 1e6),
        }
    except Exception:
        return np.full(h, np.nan), {"model": "arima_refit_failed"}


def ets_forecast(series, h=1, val_days=14):
    """Holt-Winters / ETS 指数平滑预测。自动尝试趋势项与季节项组合。"""
    s = pd.to_numeric(series, errors="coerce").dropna()
    if len(s) < 10:
        return np.full(h, np.nan), {"model": "ets_insufficient"}
    s = s.iloc[-90:]
    if val_days >= len(s) - 5:
        val_days = max(1, len(s) // 4)
    train, valid = s.iloc[:-val_days], s.iloc[-val_days:]
    best, best_score = None, np.inf
    for trend in (None, "add", "mul"):
        for seasonal in (None, "add"):
            if seasonal is not None and len(s) < 2 * 7:
                continue
            try:
                m = ExponentialSmoothing(
                    train, trend=trend, seasonal=seasonal, seasonal_periods=7, damped_trend=True
                ).fit()
                fc = m.forecast(len(valid))
                score = _rmse(valid, fc)
                if score < best_score:
                    best_score = score
                    best = (trend, seasonal, m)
            except Exception:
                continue
    if best is None:
        return np.full(h, np.nan), {"model": "ets_failed"}
    trend, seasonal, m = best
    try:
        fc = m.forecast(h)
        return np.asarray(fc, dtype=float), {
            "model": f"ETS(trend={trend},seasonal={seasonal})",
            "val_rmse": best_score,
        }
    except Exception:
        return np.full(h, np.nan), {"model": "ets_refit_failed"}


def seasonal_naive_forecast(series, h=1, k=4):
    """季节性朴素：未来第 t 天 = 过去 k 周同星期均值（处理间断销售/零值）。"""
    s = pd.to_numeric(series, errors="coerce")
    s.index = pd.to_datetime(s.index)
    out = []
    for t in range(1, h + 1):
        last = s.index[-1]
        target = last + pd.Timedelta(days=t)
        vals = []
        for w in range(1, k + 1):
            d = target - pd.Timedelta(weeks=w)
            if d in s.index:
                vals.append(float(s.loc[d]))
        out.append(float(np.mean(vals)) if vals else np.nan)
    return np.asarray(out), {"model": f"季节朴素(k={k})", "val_rmse": np.nan}


def ensemble_forecast(series, h=1, val_days=14, min_weight=0.1):
    """集成预测：多个模型按验证期 RMSE 反比加权平均。
    返回 (预测, 权重表)。"""
    models = {
        "auto_arima": auto_arima_forecast(series, h=h, val_days=val_days),
        "ets": ets_forecast(series, h=h, val_days=val_days),
        "seasonal_naive": seasonal_naive_forecast(series, h=h),
    }
    weights = {}
    total = 0.0
    for name, (fc, info) in models.items():
        r = info.get("val_rmse", np.nan)
        w = 1.0 / r if (r is not None and np.isfinite(r) and r > 0) else min_weight
        weights[name] = w
        total += w
    for name in weights:
        weights[name] /= total
    pred = np.zeros(h)
    ok = np.zeros(h)
    for name, (fc, info) in models.items():
        f = np.asarray(fc, dtype=float)
        f = np.where(np.isfinite(f), f, 0.0)
        pred += weights[name] * f
        ok += np.isfinite(np.asarray(fc, dtype=float)).astype(float)
    # 权重已归一化到和为 1，不需要再除以模型个数
    pred = np.where(ok > 0, pred, np.nan)
    return pred, weights


def corr_with_pvalue(x, y, method="spearman"):
    """带 p 值的相关系数（自动去除 NaN）。"""
    x = pd.to_numeric(x, errors="coerce").to_numpy()
    y = pd.to_numeric(y, errors="coerce").to_numpy()
    m = np.isfinite(x) & np.isfinite(y)
    if m.sum() < 3:
        return np.nan, np.nan, int(m.sum())
    r, p = stats.spearmanr(x[m], y[m]) if method == "spearman" else stats.pearsonr(x[m], y[m])
    return float(r), float(p), int(m.sum())


def weighted_mean_price(df_price, df_sales, categories=None):
    """按销量加权求品类每日成本加成定价。df_price/df_sales: 宽表（日期 x 单品）。"""
    out = {}
    for cat in categories:
        cols = [c for c in df_price.columns if c in df_sales.columns]
        num = (df_price[cols] * df_sales[cols]).sum(axis=1)
        den = df_sales[cols].sum(axis=1)
        out[cat] = num / den.replace(0, np.nan)
    return pd.DataFrame(out)
