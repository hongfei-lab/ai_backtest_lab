"""
测试：回测信号执行时点对齐
==========================

核心断言：t 日产生的信号必须在 t+1 日才生效（执行），
确保不会用当日信号在当日成交（同日泄漏）。
"""

import numpy as np
import pandas as pd
import pytest

from src.backtest import compute_ma_signal, run_backtest_with_signal


def _make_simple_prices(n: int = 10) -> pd.DataFrame:
    """生成简单的线性递增价格序列。"""
    dates = pd.bdate_range("2020-01-01", periods=n)
    close = [100 + i for i in range(n)]
    return pd.DataFrame({"date": dates, "close": close})


def test_signal_executed_next_day():
    """
    验证：signal[t=3]=1 时，position 在 t=4 才变为 1。
    """
    df = _make_simple_prices(10)
    dates = pd.to_datetime(df["date"])

    # 构造信号：只在第 3 天（index=3）为 1，其余为 0
    signal = pd.Series(0.0, index=dates)
    signal.iloc[3] = 1.0

    result = run_backtest_with_signal(df, signal, fee_bps=0)
    positions = result["df_result"]["position"]

    # 第 3 天：信号刚产生，仓位应仍为 0（尚未执行）
    assert positions.iloc[3] == 0.0, (
        f"Day 3 position 应为 0（信号尚未执行），实际为 {positions.iloc[3]}"
    )
    # 第 4 天：信号在此日执行，仓位应为 1
    assert positions.iloc[4] == 1.0, (
        f"Day 4 position 应为 1（执行 Day 3 信号），实际为 {positions.iloc[4]}"
    )
    # 第 5 天：信号回到 0，仓位应为 0
    assert positions.iloc[5] == 0.0, (
        f"Day 5 position 应为 0（信号已回到 0），实际为 {positions.iloc[5]}"
    )


def test_continuous_position():
    """验证连续仓位（0~1 之间）也能正确 shift。"""
    df = _make_simple_prices(10)
    dates = pd.to_datetime(df["date"])

    signal = pd.Series(0.0, index=dates)
    signal.iloc[2] = 0.5
    signal.iloc[3] = 0.8

    result = run_backtest_with_signal(df, signal, fee_bps=0)
    positions = result["df_result"]["position"]

    assert positions.iloc[2] == 0.0, "Day 2 position 应为 0"
    assert abs(positions.iloc[3] - 0.5) < 1e-9, "Day 3 position 应为 0.5（来自 Day 2 信号）"
    assert abs(positions.iloc[4] - 0.8) < 1e-9, "Day 4 position 应为 0.8（来自 Day 3 信号）"


def test_zero_signal_no_trades():
    """验证全零信号时无交易且净值不变（忽略手续费）。"""
    df = _make_simple_prices(10)
    dates = pd.to_datetime(df["date"])
    signal = pd.Series(0.0, index=dates)

    result = run_backtest_with_signal(df, signal, fee_bps=0)
    assert result["trades"] == 0, "全零信号应无交易"
    # 净值应保持接近 1（除首日 NaN）
    equity = result["equity_curve"].dropna()
    assert abs(equity.iloc[-1] - 1.0) < 1e-9, "全零信号净值应为 1.0"


def test_ma_signal_output_type():
    """验证 compute_ma_signal 返回 Series，索引为 datetime。"""
    df = _make_simple_prices(100)
    signal = compute_ma_signal(df, fast=5, slow=10)
    assert isinstance(signal, pd.Series)
    assert signal.dtype in (int, np.int64, np.int32)
    assert hasattr(signal.index, "year"), "索引应为 datetime 类型"
