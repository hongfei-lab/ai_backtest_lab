"""
特征工程
========

从 OHLCV 日线数据计算技术特征。

**严格保证**：所有特征只使用 <=t 日的数据，不含任何未来信息。
每个 rolling 函数默认 `min_periods=window`，保证窗口不足时为 NaN 而非用部分数据填充。
"""

from __future__ import annotations

import numpy as np
import pandas as pd

from .config import FEATURE_COLS


def compute_features(df: pd.DataFrame) -> pd.DataFrame:
    """
    从 OHLCV DataFrame 计算所有特征。

    参数
    ----
    df : pd.DataFrame
        必须包含列：date, open, high, low, close, volume（同 prices 表结构）。

    返回
    ----
    pd.DataFrame
        包含原始列 + 所有特征列。行数不变，前若干行特征值为 NaN（窗口不足）。
    """
    required = {"date", "close", "volume"}
    if not required.issubset(df.columns):
        raise ValueError(f"DataFrame 缺少必要列：{required - set(df.columns)}")

    work = df.copy().sort_values("date").reset_index(drop=True)
    close = work["close"]
    volume = work["volume"]

    # ── 对数收益率（只用历史：今日 vs N日前） ──
    work["log_return_1"] = np.log(close / close.shift(1))
    work["log_return_5"] = np.log(close / close.shift(5))
    work["log_return_20"] = np.log(close / close.shift(20))

    # ── 滚动均值（基于 close） ──
    work["rolling_mean_20"] = close.rolling(window=20, min_periods=20).mean()
    work["rolling_mean_60"] = close.rolling(window=60, min_periods=60).mean()

    # ── 滚动标准差（基于 log_return_1） ──
    work["rolling_std_20"] = work["log_return_1"].rolling(
        window=20, min_periods=20
    ).std()

    # ── 成交量变化 ──
    # 用 clip(1e-12) 防止 volume 为 0 时 log 出错
    safe_vol = volume.clip(lower=1e-12)
    work["volume_change_5"] = np.log(safe_vol / safe_vol.shift(5))

    # ── 均线比率 ──
    work["ma20_over_ma60"] = work["rolling_mean_20"] / work["rolling_mean_60"] - 1

    return work


__all__ = ["compute_features", "FEATURE_COLS"]
