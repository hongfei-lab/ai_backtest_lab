"""
回测报告输出
============

负责将回测结果输出为图表（PNG）和文本摘要（summary.txt）。
Milestone4 会在此基础上增加可选的 quantstats HTML 报告。
"""

from __future__ import annotations

from pathlib import Path
from typing import Any

import pandas as pd

# 图表依赖：若用户未装 matplotlib 可在此处做 try/except，这里先直接导入
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402


REPORTS_DIR: Path = Path("reports")


def ensure_reports_dir() -> Path:
    """确保 reports 目录存在。"""
    REPORTS_DIR.mkdir(parents=True, exist_ok=True)
    return REPORTS_DIR


def plot_equity_curve(
    result: dict[str, Any],
    symbol: str,
    fast: int,
    slow: int,
    save_path: Path | None = None,
) -> Path:
    """
    绘制策略净值 vs 买入持有净值曲线，并保存为 PNG。

    参数
    ----
    result : dict
        run_backtest() 返回的字典，需含 equity_curve, buy_hold_curve。
    symbol : str
        标的代码，用于标题和默认文件名。
    fast, slow : int
        均线参数，用于默认文件名。
    save_path : Path | None
        保存路径；若为 None 则使用 reports/{symbol}_fast{fast}_slow{slow}.png。

    返回
    ----
    Path
        实际保存的文件路径。
    """
    ensure_reports_dir()
    if save_path is None:
        save_path = REPORTS_DIR / f"{symbol}_fast{fast}_slow{slow}.png"

    equity = result["equity_curve"]
    buy_hold = result["buy_hold_curve"]

    fig, ax = plt.subplots(figsize=(10, 5))
    ax.plot(equity.index, equity.values, label="Strategy NAV", color="C0")
    ax.plot(buy_hold.index, buy_hold.values, label="Buy & Hold", color="C1", alpha=0.8)
    ax.set_title(f"Equity Curve: {symbol} (fast={fast}, slow={slow})")
    ax.set_xlabel("Date")
    ax.set_ylabel("Cumulative NAV")
    ax.legend()
    ax.grid(True, alpha=0.3)
    fig.tight_layout()
    fig.savefig(save_path, dpi=150)
    plt.close(fig)
    return save_path


def write_summary_txt(
    result: dict[str, Any],
    symbol: str,
    fast: int,
    slow: int,
    save_path: Path | None = None,
) -> Path:
    """
    将 total_return, max_drawdown, win_rate, trades 写入文本文件。

    参数
    ----
    result : dict
        run_backtest() 返回的字典。
    symbol : str
        标的代码。
    fast, slow : int
        均线参数。
    save_path : Path | None
        若为 None 则使用 reports/{symbol}_fast{fast}_slow{slow}_summary.txt。

    返回
    ----
    Path
        实际保存的文件路径。
    """
    ensure_reports_dir()
    if save_path is None:
        save_path = REPORTS_DIR / f"{symbol}_fast{fast}_slow{slow}_summary.txt"

    total_return = result["total_return"]
    max_dd = result["max_drawdown"]
    win_rate = result["win_rate"]
    trades = result["trades"]

    lines = [
        f"Symbol: {symbol}",
        f"MA: fast={fast}, slow={slow}",
        "",
        f"Total return: {total_return:.4f} ({total_return*100:.2f}%)",
        f"Max drawdown: {max_dd:.4f} ({max_dd*100:.2f}%)",
        f"Win rate: {win_rate:.4f} ({win_rate*100:.2f}%)",
        f"Trades: {trades}",
    ]
    save_path.write_text("\n".join(lines), encoding="utf-8")
    return save_path


def save_quantstats_html(
    daily_returns: pd.Series,
    symbol: str,
    fast: int,
    slow: int,
    save_path: Path | None = None,
) -> Path | None:
    """
    使用 quantstats 根据策略每日收益序列生成 HTML 报告。

    参数
    ----
    daily_returns : pd.Series
        索引为日期（datetime），值为每日收益率（小数，如 0.01 表示 1%）。
    symbol : str
        标的代码。
    fast, slow : int
        均线参数，用于默认文件名。
    save_path : Path | None
        若为 None 则使用 reports/{symbol}_fast{fast}_slow{slow}.html。

    返回
    ----
    Path | None
        成功时返回保存路径，失败（缺少依赖或 quantstats 报错）时返回 None，调用方可 fallback 到 PNG + txt。
    """
    try:
        import quantstats as qs
    except ImportError:
        return None

    ensure_reports_dir()
    if save_path is None:
        save_path = REPORTS_DIR / f"{symbol}_fast{fast}_slow{slow}.html"

    try:
        # 先删旧文件，确保本次生成的是新内容（避免浏览器缓存导致“没更新”）
        if save_path.exists():
            save_path.unlink()

        # quantstats 要求收益序列，索引为日期
        # Monkey-patch: 修复 EOY Returns chart 年份标签重叠问题
        # 根因：quantstats 内部 plot_returns_bars 调用
        #   _plt.subplots_adjust(bottom=0, top=1)
        # 把坐标轴推到图片最底部，不给 X 轴标签留空间，导致年份标签全部挤在一起。
        # 修复方法：拦截 savefig 参数，让原函数不保存图片，
        # 在拿到 figure 后修复 X 轴标签旋转和间距，再手动保存。
        try:
            from quantstats import plots as qs_plots
            original_yearly = qs_plots.yearly_returns

            def patched_yearly_returns(*args, **kwargs):
                # 1. 拦截 savefig，阻止原函数内部过早保存（保存的是坏布局）
                captured_savefig = kwargs.pop("savefig", None)
                original_show = kwargs.get("show", True)
                kwargs["savefig"] = None
                kwargs["show"] = False
                kwargs["figsize"] = (12, 5)

                fig = original_yearly(*args, **kwargs)

                if fig is not None:
                    # 2. 修复 X 轴标签：旋转 45°、右对齐、合适字号
                    for ax in fig.get_axes():
                        ax.tick_params(axis="x", rotation=45, labelsize=9)
                        for label in ax.get_xticklabels():
                            label.set_ha("right")
                    # 3. 给底部留出足够空间，再用 tight_layout 微调
                    fig.subplots_adjust(bottom=0.18)
                    fig.tight_layout()

                    # 4. 用修复后的 figure 重新保存到原始目标（BytesIO 或文件路径）
                    if captured_savefig:
                        if isinstance(captured_savefig, dict):
                            fig.savefig(**captured_savefig)
                        else:
                            fig.savefig(captured_savefig)

                    if original_show:
                        plt.show(block=False)

                    plt.close(fig)

                if not original_show:
                    return fig

            qs_plots.yearly_returns = patched_yearly_returns

            qs.reports.html(
                daily_returns,
                benchmark=None,  # 禁用自动下载 SPY benchmark，防止卡死
                output=str(save_path),
                title=f"{symbol} MA crossover (fast={fast}, slow={slow})"
            )
        finally:
            # 恢复原始函数，以免影响其他代码（虽这是 CLI 一次性运行，但保持整洁）
            if 'qs_plots' in locals() and 'original_yearly' in locals():
                qs_plots.yearly_returns = original_yearly
        
        return save_path
    except Exception:
        return None


__all__ = [
    "REPORTS_DIR",
    "ensure_reports_dir",
    "plot_equity_curve",
    "write_summary_txt",
    "save_quantstats_html",
]
