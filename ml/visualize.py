"""
Transformer 预测可视化
=====================

生成预测结果的多面板图表，保存到 reports/ 目录。

用法::

    python -m ml.visualize --symbol SPY.US
"""

from __future__ import annotations

import argparse
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np
import pandas as pd

from .db import load_labels, load_predictions

REPORTS_DIR = Path("reports")


def plot_transformer_predictions(
    symbol: str,
    db_path: Path = Path("data/market.db"),
    model_version: str | None = None,
    horizon: int = 5,
    save_path: Path | None = None,
) -> Path:
    """
    生成 Transformer 预测结果的 4 面板图表。

    面板 1：价格走势 + 预测信号热力条
    面板 2：预测值 vs 实际收益率 时序对比
    面板 3：滚动 Spearman IC（60 日窗口）
    面板 4：分位数组累计收益
    """
    from src.db import load_prices
    from scipy.stats import spearmanr

    REPORTS_DIR.mkdir(parents=True, exist_ok=True)

    # ── 加载数据 ──
    preds_df = load_predictions(symbol, horizon=horizon, model_version=model_version, db_path=db_path)
    if preds_df.empty:
        raise ValueError(f"未找到 {symbol} 的预测数据，请先运行 ml.train")

    labels_df = load_labels(symbol, horizon=horizon, db_path=db_path)
    prices_df = load_prices(symbol, db_path=db_path)

    # 统一日期格式，合并
    preds_df["date"] = pd.to_datetime(preds_df["date"])
    labels_df["date"] = pd.to_datetime(labels_df["date"])
    prices_df["date"] = pd.to_datetime(prices_df["date"])

    merged = preds_df.merge(labels_df, on="date", how="inner")
    merged = merged.merge(prices_df[["date", "close"]], on="date", how="inner")
    merged = merged.sort_values("date").reset_index(drop=True)

    if merged.empty:
        raise ValueError("预测与标签合并后为空")

    dates = merged["date"]
    y_hat = merged["y_hat"]
    y_true = merged["y"]
    close = merged["close"]

    # ── 整体 IC ──
    ic_overall, _ = spearmanr(y_true, y_hat)
    pct_pred_pos = 100 * (y_hat > 0).mean()

    # ── 质量警告 ──
    warnings = []
    if ic_overall < 0:
        warnings.append(f"IC={ic_overall:+.3f} (negative — model ranking is inverted)")
    if pct_pred_pos > 95:
        warnings.append(f"{pct_pred_pos:.0f}% predictions > 0 (heavy positive bias)")
    elif pct_pred_pos < 5:
        warnings.append(f"{100 - pct_pred_pos:.0f}% predictions < 0 (heavy negative bias)")

    # ── 创建图表 ──
    fig, axes = plt.subplots(4, 1, figsize=(14, 16), gridspec_kw={"height_ratios": [2, 1.5, 1, 1.5]})

    title_color = "#D32F2F" if ic_overall < 0 else "#333333"
    fig.suptitle(
        f"{symbol}  Transformer Prediction  (horizon={horizon}d, IC={ic_overall:+.3f})",
        fontsize=14, fontweight="bold", y=0.98, color=title_color,
    )
    if warnings:
        fig.text(
            0.5, 0.955,
            "  |  ".join(warnings),
            ha="center", fontsize=9, color="#D32F2F", style="italic",
        )

    # ──────── 面板 1：价格 + 预测信号热力 ────────
    ax1 = axes[0]
    ax1.plot(dates, close, color="#333333", linewidth=0.8, label="Close Price")
    ax1.set_ylabel("Price", fontsize=10)
    ax1.set_title("Close Price with Prediction Signal Heatmap", fontsize=11)
    ax1.grid(True, alpha=0.2)

    # 用颜色条表示预测强度（绿=看涨，红=看跌）
    norm = plt.Normalize(vmin=y_hat.quantile(0.05), vmax=y_hat.quantile(0.95))
    colors = plt.cm.RdYlGn(norm(y_hat))
    for i in range(len(dates) - 1):
        ax1.axvspan(dates.iloc[i], dates.iloc[i + 1], alpha=0.3, color=colors[i], linewidth=0)
    ax1.legend(loc="upper left")

    # 添加 colorbar
    sm = plt.cm.ScalarMappable(cmap="RdYlGn", norm=norm)
    sm.set_array([])
    cbar = fig.colorbar(sm, ax=ax1, orientation="vertical", fraction=0.02, pad=0.02)
    cbar.set_label("y_hat (bearish → bullish)", fontsize=8)

    # ──────── 面板 2：预测 vs 实际 时序 ────────
    ax2 = axes[1]
    ax2.plot(dates, y_true, color="#2196F3", linewidth=0.7, alpha=0.7, label="Actual Return")
    ax2.plot(dates, y_hat, color="#FF5722", linewidth=0.7, alpha=0.7, label="Predicted")
    ax2.axhline(0, color="gray", linewidth=0.5, linestyle="--")
    ax2.set_ylabel("Log Return (5d)", fontsize=10)
    ax2.set_title("Predicted vs Actual 5-Day Log Return", fontsize=11)
    ax2.legend(loc="upper right", fontsize=9)
    ax2.grid(True, alpha=0.2)

    # ──────── 面板 3：滚动 IC ────────
    ax3 = axes[2]
    rolling_window = 60
    rolling_ic = []
    for i in range(rolling_window, len(merged)):
        window_true = y_true.iloc[i - rolling_window : i].values
        window_pred = y_hat.iloc[i - rolling_window : i].values
        ic_val, _ = spearmanr(window_true, window_pred)
        rolling_ic.append(ic_val)
    rolling_dates = dates.iloc[rolling_window:]

    ax3.fill_between(rolling_dates, rolling_ic, 0, where=[x >= 0 for x in rolling_ic],
                     color="#4CAF50", alpha=0.4, label="IC > 0")
    ax3.fill_between(rolling_dates, rolling_ic, 0, where=[x < 0 for x in rolling_ic],
                     color="#F44336", alpha=0.4, label="IC < 0")
    ax3.plot(rolling_dates, rolling_ic, color="#333333", linewidth=0.6)
    ax3.axhline(0, color="gray", linewidth=0.5, linestyle="--")
    ax3.set_ylabel("Spearman IC", fontsize=10)
    ax3.set_title(f"Rolling {rolling_window}-Day Spearman IC  (mean={np.nanmean(rolling_ic):.3f})", fontsize=11)
    ax3.legend(loc="upper right", fontsize=8)
    ax3.grid(True, alpha=0.2)

    # ──────── 面板 4：分位数组平均收益柱状图 ────────
    # 旧方法 (1 + log_return).cumprod() 有两个问题：
    #   1) log return 不能直接当 simple return 做乘法
    #   2) 5 日前瞻收益存在重叠，连续 cumprod 会重复计数
    # 修正：使用每个分位组的 mean(y_true) 柱状图 + 非重叠抽样累计收益
    ax4 = axes[3]
    n_quantiles = 5
    merged_q = merged.copy()
    try:
        merged_q["quantile"] = pd.qcut(y_hat, n_quantiles, labels=False, duplicates="drop")
    except ValueError:
        merged_q["quantile"] = pd.qcut(y_hat.rank(method="first"), n_quantiles, labels=False, duplicates="drop")

    # 左侧：柱状图显示每组的平均实际收益
    q_stats = merged_q.groupby("quantile")["y"].agg(["mean", "count"]).reset_index()
    bar_colors = [plt.cm.RdYlGn(q / max(1, n_quantiles - 1)) for q in q_stats["quantile"]]

    bars = ax4.bar(
        [f"Q{int(q)}" for q in q_stats["quantile"]],
        q_stats["mean"] * 100,  # 转为百分比
        color=bar_colors,
        edgecolor="#333333",
        linewidth=0.5,
    )
    # 在柱上标注均值和样本数
    for bar_obj, (_, row) in zip(bars, q_stats.iterrows()):
        height = bar_obj.get_height()
        ax4.text(
            bar_obj.get_x() + bar_obj.get_width() / 2,
            height + (0.02 if height >= 0 else -0.06),
            f"{row['mean'] * 100:+.2f}%\n(n={int(row['count'])})",
            ha="center", va="bottom" if height >= 0 else "top",
            fontsize=8,
        )

    ax4.axhline(0, color="gray", linewidth=0.5, linestyle="--")
    ax4.set_ylabel("Mean Actual 5d Log Return (%)", fontsize=10)
    ax4.set_xlabel("Prediction Quintile (Q0=lowest pred → Q4=highest pred)", fontsize=10)

    # 判断单调性
    means = q_stats["mean"].values
    is_increasing = all(means[i] <= means[i + 1] for i in range(len(means) - 1))
    is_decreasing = all(means[i] >= means[i + 1] for i in range(len(means) - 1))
    if is_increasing:
        mono_tag = "Monotonic ↑ (ideal)"
    elif is_decreasing:
        mono_tag = "Monotonic ↓ (INVERTED — model ranking is wrong)"
    else:
        mono_tag = "Non-monotonic"

    ax4.set_title(
        f"Quintile Mean Actual Return — {mono_tag}",
        fontsize=11,
        color="#D32F2F" if is_decreasing else "#333333",
    )
    ax4.grid(True, alpha=0.2, axis="y")

    # ── 保存 ──
    fig.tight_layout(rect=[0, 0, 1, 0.96])

    if save_path is None:
        ver = model_version or "latest"
        save_path = REPORTS_DIR / f"{symbol}_transformer_predictions.png"

    fig.savefig(save_path, dpi=150, bbox_inches="tight")
    plt.close(fig)
    print(f"[图表] 已保存: {save_path}")
    return save_path


def main() -> None:
    parser = argparse.ArgumentParser(
        prog="python -m ml.visualize",
        description="可视化 Transformer 预测结果",
    )
    parser.add_argument("--symbol", type=str, required=True, help="标的代码")
    parser.add_argument("--db", type=str, default="data/market.db")
    parser.add_argument("--model_version", type=str, default=None)
    parser.add_argument("--horizon", type=int, default=5)
    args = parser.parse_args()

    plot_transformer_predictions(
        symbol=args.symbol,
        db_path=Path(args.db),
        model_version=args.model_version,
        horizon=args.horizon,
    )


if __name__ == "__main__":
    main()
