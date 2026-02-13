"""
标签工程
========

生成监督学习标签：未来 h 个交易日的对数收益率。

    y_t = log(close_{t+h} / close_t)

标签仅用于训练/评估，**不可** 反向泄漏到特征。
最后 h 行标签为 NaN（无未来数据）。
"""

from __future__ import annotations

import numpy as np
import pandas as pd


def compute_labels(df: pd.DataFrame, horizon: int = 5) -> pd.DataFrame:
    """
    计算前瞻 h 日对数收益率标签。

    参数
    ----
    df : pd.DataFrame
        必须包含列：date, close。
    horizon : int
        预测前瞻天数，默认 5。

    返回
    ----
    pd.DataFrame
        列：date, y。最后 horizon 行的 y 为 NaN。
    """
    required = {"date", "close"}
    if not required.issubset(df.columns):
        raise ValueError(f"DataFrame 缺少必要列：{required - set(df.columns)}")

    work = df[["date", "close"]].copy().sort_values("date").reset_index(drop=True)

    # y_t = log(close_{t+h} / close_t)
    # shift(-horizon) 把未来的 close 拉到当前行
    work["y"] = np.log(work["close"].shift(-horizon) / work["close"])

    return work[["date", "y"]]


__all__ = ["compute_labels"]
