"""
测试：特征工程不使用未来数据
============================

核心断言：对完整数据计算的特征，其前 N 行的值
应与截断后（去掉尾部 20 行）计算的结果完全一致。

如果任何特征偷看了未来数据，截断后的计算结果就会不同。
"""

import numpy as np
import pandas as pd
import pytest

from ml.feature_eng import compute_features
from ml.config import FEATURE_COLS


def _make_sample_ohlcv(n: int = 200, seed: int = 42) -> pd.DataFrame:
    """生成一段虚拟 OHLCV 数据用于测试。"""
    rng = np.random.RandomState(seed)
    close = 100.0 + np.cumsum(rng.randn(n) * 0.5)
    return pd.DataFrame(
        {
            "date": pd.bdate_range("2020-01-01", periods=n),
            "open": close + rng.randn(n) * 0.2,
            "high": close + abs(rng.randn(n) * 0.5),
            "low": close - abs(rng.randn(n) * 0.5),
            "close": close,
            "volume": rng.randint(1000, 50000, n).astype(float),
        }
    )


def test_features_no_future_leakage():
    """
    验证：截断尾部后重新计算特征，重叠部分完全一致。

    如果某个特征使用了 shift(-k)（未来数据），截断后结果就会不同。
    """
    df = _make_sample_ohlcv(200)
    tail_cut = 20

    feats_full = compute_features(df)
    feats_trunc = compute_features(df.iloc[:-tail_cut].copy())

    overlap_len = len(feats_trunc)

    for col in FEATURE_COLS:
        full_vals = feats_full[col].iloc[:overlap_len].values
        trunc_vals = feats_trunc[col].values
        # 只比较两边都非 NaN 的位置
        mask = ~(np.isnan(full_vals) | np.isnan(trunc_vals))
        assert mask.sum() > 0, f"特征 {col} 全为 NaN，无法验证"
        np.testing.assert_array_almost_equal(
            full_vals[mask],
            trunc_vals[mask],
            err_msg=f"特征 '{col}' 使用了未来数据！截断前后结果不一致。",
        )


def test_features_rolling_shift_correctness():
    """
    验证 rolling 特征只使用 <=t 的数据。

    以 rolling_mean_20 为例：第 t 行的值应等于 close[t-19:t+1] 的均值。
    """
    df = _make_sample_ohlcv(100)
    feats = compute_features(df)

    close = df["close"].values
    # 第 30 行（0-based），rolling_mean_20 应等于 close[11:31] 的均值
    idx = 30
    expected = np.mean(close[idx - 19 : idx + 1])
    actual = feats["rolling_mean_20"].iloc[idx]
    np.testing.assert_almost_equal(actual, expected, decimal=10)


def test_features_early_rows_are_nan():
    """验证窗口不足时特征为 NaN（不用部分数据填充）。"""
    df = _make_sample_ohlcv(100)
    feats = compute_features(df)

    # rolling_mean_60 的前 59 行应全为 NaN
    assert feats["rolling_mean_60"].iloc[:59].isna().all(), (
        "rolling_mean_60 的前 59 行应为 NaN"
    )
