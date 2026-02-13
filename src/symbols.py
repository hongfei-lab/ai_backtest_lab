"""
股票池 / 指数成分股获取
======================

从 Wikipedia 等来源抓取 S&P 500 成分股列表，保存为 CSV，供批量回测使用。

对新手说明：
- 使用 requests 带 User-Agent 请求页面，避免 403；再用 pandas.read_html 解析 HTML
- 请求后建议 sleep(1) 或做缓存，避免频繁访问
"""

from __future__ import annotations

import time
from pathlib import Path
from typing import Optional

import pandas as pd
import requests


# Wikipedia 上 S&P 500 成分股列表页面（第一个表即为当前成分股）
WIKI_SP500_URL: str = "https://en.wikipedia.org/wiki/List_of_S%26P_500_companies"

# 模拟浏览器，避免 Wikipedia 返回 403 Forbidden
WIKI_HEADERS: dict = {
    "User-Agent": "Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36 (KHTML, like Gecko) Chrome/120.0.0.0 Safari/537.36",
    "Accept": "text/html,application/xhtml+xml,application/xml;q=0.9,*/*;q=0.8",
    "Accept-Language": "en-US,en;q=0.5",
}


def fetch_sp500_symbols() -> pd.DataFrame:
    """
    从 Wikipedia 抓取 S&P 500 成分股列表。

    返回
    ----
    pd.DataFrame
        至少包含列 symbol（Stooq 格式，如 AAPL.US）。可能保留 Security 等列便于查看。
    """
    resp = requests.get(WIKI_SP500_URL, headers=WIKI_HEADERS, timeout=15)
    resp.raise_for_status()
    # 用 HTML 字符串解析表格，避免 read_html(url) 时无 User-Agent 被 403
    tables = pd.read_html(resp.text)
    time.sleep(1)
    # 第一个表为当前成分股
    df = tables[0]
    # Wikipedia 表中 Symbol 列为美股代码，如 AAPL；Stooq 需要 AAPL.US
    if "Symbol" not in df.columns:
        raise ValueError(
            f"Wikipedia 表格未包含 Symbol 列，当前列：{list(df.columns)}。"
            "请检查页面结构是否变更。"
        )
    df = df.rename(columns={"Symbol": "ticker"})
    df["symbol"] = df["ticker"].astype(str).str.strip() + ".US"
    return df


def save_universe(df: pd.DataFrame, save_path: Path, symbol_col: str = "symbol") -> Path:
    """
    将成分股 DataFrame 保存为 CSV，便于 batch-backtest 读取。

    参数
    ----
    df : pd.DataFrame
        至少包含 symbol_col 列。
    save_path : Path
        保存路径，如 data/universe/sp500.csv。
    symbol_col : str
        保存的列名，默认 "symbol"。

    返回
    ----
    Path
        save_path。
    """
    save_path = Path(save_path)
    save_path.parent.mkdir(parents=True, exist_ok=True)
    if symbol_col not in df.columns:
        raise ValueError(f"DataFrame 缺少列 {symbol_col}，当前列：{list(df.columns)}")
    out = df[[symbol_col]].drop_duplicates()
    out.to_csv(save_path, index=False, encoding="utf-8")
    return save_path


def load_universe(csv_path: Path, symbol_col: str = "symbol") -> list[str]:
    """
    从 CSV 加载成分股列表（一列 symbol）。

    参数
    ----
    csv_path : Path
        如 data/universe/sp500.csv。
    symbol_col : str
        列名，默认 "symbol"。

    返回
    ----
    list[str]
        symbol 字符串列表。
    """
    df = pd.read_csv(csv_path)
    if symbol_col not in df.columns:
        # 兼容：可能只有一列无表头，或列名为 Symbol
        if "Symbol" in df.columns:
            symbol_col = "Symbol"
        else:
            symbol_col = df.columns[0]
    return df[symbol_col].astype(str).str.strip().drop_duplicates().tolist()


__all__ = ["fetch_sp500_symbols", "save_universe", "load_universe", "WIKI_SP500_URL"]
