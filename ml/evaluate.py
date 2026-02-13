"""
评估指标
========

提供三类评估指标，用于衡量 Transformer 预测质量：

1. MSE      — 均方误差
2. Spearman IC — 预测值与实际收益的秩相关系数
3. 分位数组收益 — 按预测分 5 组，观察实际收益是否单调递增
"""

from __future__ import annotations

import numpy as np
import pandas as pd
from scipy.stats import spearmanr


def compute_mse(y_true: np.ndarray, y_pred: np.ndarray) -> float:
    """计算均方误差。"""
    return float(np.mean((y_true - y_pred) ** 2))


def compute_spearman_ic(
    y_true: np.ndarray, y_pred: np.ndarray
) -> tuple[float, float]:
    """
    计算 Spearman 秩相关系数（IC）。

    返回
    ----
    (correlation, p_value)
    """
    if len(y_true) < 3:
        return 0.0, 1.0
    corr, pval = spearmanr(y_true, y_pred)
    return float(corr), float(pval)


def compute_quintile_returns(
    y_true: np.ndarray,
    y_pred: np.ndarray,
    n_quantiles: int = 5,
) -> pd.DataFrame:
    """
    按预测值分位数分组，计算每组的平均实际收益。

    若分组后预测值有大量重复导致分箱不足，则使用 rank 方法替代。

    返回
    ----
    pd.DataFrame  列：quantile, mean_return, count
    """
    df = pd.DataFrame({"y_true": y_true, "y_pred": y_pred})
    try:
        df["quantile"] = pd.qcut(
            df["y_pred"], n_quantiles, labels=False, duplicates="drop"
        )
    except ValueError:
        # 如果数据太少或太多重复值，使用 rank 后分箱
        df["quantile"] = pd.qcut(
            df["y_pred"].rank(method="first"),
            n_quantiles,
            labels=False,
            duplicates="drop",
        )

    result = (
        df.groupby("quantile")["y_true"]
        .agg(["mean", "count"])
        .rename(columns={"mean": "mean_return"})
        .reset_index()
    )
    return result


def print_evaluation(y_true: np.ndarray, y_pred: np.ndarray) -> None:
    """打印完整评估报告。"""
    mse = compute_mse(y_true, y_pred)
    ic, pval = compute_spearman_ic(y_true, y_pred)
    quintiles = compute_quintile_returns(y_true, y_pred)

    print(f"  MSE         : {mse:.6f}")
    print(f"  Spearman IC : {ic:.4f}  (p={pval:.4e})")
    print(f"  分位数组收益（预测分 5 组，观察单调性）：")
    for _, row in quintiles.iterrows():
        q = int(row["quantile"])
        ret = row["mean_return"]
        cnt = int(row["count"])
        print(f"    Q{q}: mean_return={ret:+.6f}  (n={cnt})")


__all__ = [
    "compute_mse",
    "compute_spearman_ic",
    "compute_quintile_returns",
    "print_evaluation",
]
