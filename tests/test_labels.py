"""
测试：标签对齐正确性
====================

验证 y_t = log(close_{t+h} / close_t) 的计算与对齐。
"""

import numpy as np
import pandas as pd
import pytest

from ml.label_eng import compute_labels


def test_labels_alignment_h5():
    """验证 horizon=5 时，y_t = log(close_{t+5} / close_t)。"""
    n = 20
    dates = pd.bdate_range("2020-01-01", periods=n)
    # 使用简单递增序列便于手动验证
    close = list(range(100, 100 + n))
    df = pd.DataFrame({"date": dates, "close": close})

    labels = compute_labels(df, horizon=5)

    # t=0: close_0=100, close_5=105 => y = log(105/100)
    expected_0 = np.log(105 / 100)
    actual_0 = labels.loc[labels["date"] == dates[0], "y"].values[0]
    np.testing.assert_almost_equal(actual_0, expected_0, decimal=10)

    # t=10: close_10=110, close_15=115 => y = log(115/110)
    expected_10 = np.log(115 / 110)
    actual_10 = labels.loc[labels["date"] == dates[10], "y"].values[0]
    np.testing.assert_almost_equal(actual_10, expected_10, decimal=10)

    # t=14: close_14=114, close_19=119 => y = log(119/114)
    expected_14 = np.log(119 / 114)
    actual_14 = labels.loc[labels["date"] == dates[14], "y"].values[0]
    np.testing.assert_almost_equal(actual_14, expected_14, decimal=10)


def test_labels_last_h_rows_are_nan():
    """验证最后 h 行标签为 NaN（无未来数据可用）。"""
    n = 30
    dates = pd.bdate_range("2020-01-01", periods=n)
    close = list(range(100, 100 + n))
    df = pd.DataFrame({"date": dates, "close": close})

    for horizon in [1, 5, 10]:
        labels = compute_labels(df, horizon=horizon)
        nan_tail = labels["y"].iloc[-horizon:]
        assert nan_tail.isna().all(), (
            f"horizon={horizon} 时，最后 {horizon} 行的 y 应为 NaN"
        )


def test_labels_non_nan_count():
    """验证非 NaN 标签数 = 总行数 - horizon。"""
    n = 50
    horizon = 5
    dates = pd.bdate_range("2020-01-01", periods=n)
    close = np.random.RandomState(42).rand(n) * 100 + 50
    df = pd.DataFrame({"date": dates, "close": close})

    labels = compute_labels(df, horizon=horizon)
    non_nan = labels["y"].notna().sum()
    assert non_nan == n - horizon, (
        f"非 NaN 标签数应为 {n - horizon}，实际为 {non_nan}"
    )
