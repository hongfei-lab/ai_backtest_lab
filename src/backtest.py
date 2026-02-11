"""
极简均线交叉回测引擎
===================

本模块不依赖 backtrader 等框架，手写逻辑便于学习。

核心逻辑：
- 计算 fast / slow 两条均线（收盘价 close 的简单移动平均）
- 信号：fast 上穿 slow => position=1（持多），下穿 => position=0（空仓）
- 用**昨日**的信号在**今日**的收盘价上成交，避免未来函数
- 考虑单边手续费 fee_bps（万分之几），在仓位变化时扣除
- 输出：每日收益序列、累计净值、以及 total_return, max_drawdown, win_rate, trades 等指标
"""

from __future__ import annotations

from typing import Any

import pandas as pd


def run_backtest(
    df: pd.DataFrame,
    fast: int = 20,
    slow: int = 60,
    fee_bps: float = 5.0,
) -> dict[str, Any]:
    """
    在给定日线 DataFrame 上运行均线交叉回测。

    参数
    ----
    df : pd.DataFrame
        必须包含列 date, close。建议按 date 升序。
    fast : int
        快线周期（日）。
    slow : int
        慢线周期（日），需大于 fast。
    fee_bps : float
        单边手续费，单位万分之几，例如 5 表示 0.05%（万分之 5）。

    返回
    ----
    dict
        包含：
        - equity_curve: pd.Series，索引为 date，值为累计净值（从 1 开始）
        - daily_returns: pd.Series，每日收益率（小数形式，如 0.01 表示 1%）
        - buy_hold_curve: pd.Series，买入持有净值
        - total_return: float，策略总收益率（小数）
        - max_drawdown: float，最大回撤（小数，如 0.1 表示 10%）
        - win_rate: float，盈利交易占比 [0,1]
        - trades: int，交易次数（开仓+平仓算一次完整交易）
        - df_result: pd.DataFrame，含 date, close, fast_ma, slow_ma, position, daily_ret, equity 等，便于绘图或排查
    """
    if "date" not in df.columns or "close" not in df.columns:
        raise ValueError("DataFrame 必须包含 date 和 close 列。")

    work = df[["date", "close"]].copy()
    work = work.sort_values("date").reset_index(drop=True)

    # 计算均线
    work["fast_ma"] = work["close"].rolling(window=fast, min_periods=fast).mean()
    work["slow_ma"] = work["close"].rolling(window=slow, min_periods=slow).mean()

    # 信号：fast > slow 为 1，否则为 0
    work["raw_signal"] = (work["fast_ma"] > work["slow_ma"]).astype(int)

    # 用昨日信号作为今日仓位，避免未来函数：position[t] = raw_signal[t-1]
    work["position"] = work["raw_signal"].shift(1).fillna(0).astype(int)

    # 从 slow 均线有效那天开始才有仓位（之前 position 为 0）
    # 每日收益率：昨日仓位 * (今日收盘/昨日收盘 - 1)，仓位变化时扣手续费
    fee = fee_bps / 10_000.0  # 转为小数

    prev_position = work["position"].shift(1).fillna(0)
    ret_raw = work["close"].pct_change()
    work["daily_ret"] = prev_position * ret_raw

    # 仓位变化时扣单边手续费（每次开仓或平仓扣 fee）
    position_changed = (work["position"].diff().fillna(0).abs() > 0).astype(int)
    work["daily_ret"] = work["daily_ret"] - position_changed * fee

    # 累计净值（从 1 开始）
    work["equity"] = (1 + work["daily_ret"]).fillna(1).cumprod()

    # 买入持有净值
    work["buy_hold"] = (1 + ret_raw).fillna(1).cumprod()

    # 去掉 NaN（均线未满的初期行可选保留，这里保留便于对齐日期）
    series_daily_ret = work.set_index("date")["daily_ret"]
    series_equity = work.set_index("date")["equity"]
    series_buy_hold = work.set_index("date")["buy_hold"]

    total_return = float(series_equity.iloc[-1] - 1.0) if len(series_equity) > 0 else 0.0
    cummax = series_equity.cummax()
    drawdown = (series_equity - cummax) / cummax
    max_drawdown = float(drawdown.min()) if len(drawdown) > 0 else 0.0

    # 交易次数：position 从 0->1 或 1->0 算一次
    trades = int(position_changed.sum())

    # 胜率：在有仓位的交易日中，日收益为正的天数占比
    active = work["position"].shift(1).fillna(0) == 1
    active_returns = work.loc[active, "daily_ret"]
    win_rate = float((active_returns > 0).sum() / len(active_returns)) if len(active_returns) > 0 else 0.0

    return {
        "equity_curve": series_equity,
        "daily_returns": series_daily_ret,
        "buy_hold_curve": series_buy_hold,
        "total_return": total_return,
        "max_drawdown": max_drawdown,
        "win_rate": win_rate,
        "trades": trades,
        "df_result": work,
    }


__all__ = ["run_backtest"]
