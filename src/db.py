"""
SQLite 存储层
=============

本模块负责将日线价格数据持久化到本地 SQLite 数据库（data/market.db）。

对新手说明：
- SQLite 是 Python 标准库自带的，无需额外安装
- 表结构：prices(symbol, date, open, high, low, close, volume)，主键 (symbol, date)
- upsert：有则更新、无则插入，避免重复插入报错
"""

from __future__ import annotations

import sqlite3
from pathlib import Path
from typing import Optional

import pandas as pd


# 数据库文件路径（相对于项目根目录）
DATA_DIR: Path = Path("data")
DB_PATH: Path = DATA_DIR / "market.db"

# 表名
PRICES_TABLE: str = "prices"


def ensure_data_dir() -> Path:
    """确保 data 目录存在，便于创建 market.db。"""
    DATA_DIR.mkdir(parents=True, exist_ok=True)
    return DATA_DIR


def get_connection(db_path: Optional[Path] = None) -> sqlite3.Connection:
    """
    获取数据库连接。若数据库文件不存在会自动创建。

    参数
    ----
    db_path : Path | None
        数据库文件路径，默认使用 data/market.db。

    返回
    ----
    sqlite3.Connection
    """
    path = db_path if db_path is not None else DB_PATH
    ensure_data_dir()
    return sqlite3.connect(str(path))


def init_schema(conn: Optional[sqlite3.Connection] = None) -> None:
    """
    创建 prices 表（若不存在）。

    表结构：
    - symbol TEXT
    - date TEXT   （格式 YYYY-MM-DD，便于排序与查询）
    - open, high, low, close, volume REAL
    - PRIMARY KEY (symbol, date)
    """
    own_conn = False
    if conn is None:
        conn = get_connection()
        own_conn = True
    try:
        conn.execute(
            """
            CREATE TABLE IF NOT EXISTS prices (
                symbol TEXT NOT NULL,
                date TEXT NOT NULL,
                open REAL,
                high REAL,
                low REAL,
                close REAL,
                volume REAL,
                PRIMARY KEY (symbol, date)
            )
            """
        )
        conn.commit()
    finally:
        if own_conn:
            conn.close()


def upsert_prices(symbol: str, df: pd.DataFrame, conn: Optional[sqlite3.Connection] = None) -> int:
    """
    将某个 symbol 的日线数据写入/更新到 prices 表。

    参数
    ----
    symbol : str
        标的代码，如 SPY.US。
    df : pd.DataFrame
        必须包含列：date, open, high, low, close, volume。
        date 可以是 datetime 或可解析的字符串，会统一转为 YYYY-MM-DD 字符串写入。
    conn : sqlite3.Connection | None
        可选，不传则使用默认 data/market.db 并自动关闭连接。

    返回
    ----
    int
        写入/更新的行数。

    注意
    ----
    - 使用 INSERT OR REPLACE 实现 upsert，同一 (symbol, date) 会覆盖旧值。
    - 若 df 缺少必要列会抛出 ValueError，并给出清晰错误提示。
    """
    required = {"date", "open", "high", "low", "close", "volume"}
    missing = required.difference(df.columns)
    if missing:
        raise ValueError(
            f"DataFrame 缺少必要列：{missing}。"
            f"当前列：{list(df.columns)}。请确保数据来自 download_stooq_csv 或同等结构。"
        )

    own_conn = False
    if conn is None:
        conn = get_connection()
        own_conn = True

    init_schema(conn)

    # 去重列名（yfinance 等可能产生重复列），避免 "Incorrect number of bindings"
    work = df[list(required)].copy()
    work = work.loc[:, ~work.columns.duplicated()]
    if work.shape[1] != 6:
        raise ValueError(
            f"DataFrame 去重后应有 6 列 (date,open,high,low,close,volume)，当前：{work.shape[1]} 列"
        )
    work["date"] = pd.to_datetime(work["date"]).dt.strftime("%Y-%m-%d")
    work["symbol"] = symbol
    # 按顺序取 7 列，显式构建每行 7 个元素，避免重复列导致多绑定
    cols = ["symbol", "date", "open", "high", "low", "close", "volume"]
    rows = list(zip(work["symbol"], work["date"], work["open"], work["high"], work["low"], work["close"], work["volume"]))

    try:
        conn.executemany(
            """
            INSERT OR REPLACE INTO prices (symbol, date, open, high, low, close, volume)
            VALUES (?, ?, ?, ?, ?, ?, ?)
            """,
            rows,
        )
        conn.commit()
        return len(rows)
    finally:
        if own_conn:
            conn.close()


def load_prices(
    symbol: str,
    start: Optional[str] = None,
    end: Optional[str] = None,
    db_path: Optional[Path] = None,
) -> pd.DataFrame:
    """
    从 prices 表中读取某个 symbol 的日线数据，支持按日期区间过滤。

    参数
    ----
    symbol : str
        标的代码。
    start : str | None
        开始日期，格式 YYYY-MM-DD，闭区间。None 表示不限制。
    end : str | None
        结束日期，格式 YYYY-MM-DD，闭区间。None 表示不限制。
    db_path : Path | None
        数据库路径，默认 data/market.db。

    返回
    ----
    pd.DataFrame
        列：date (datetime), open, high, low, close, volume，按 date 升序。
        若无数据则返回空 DataFrame（列结构一致）。
    """
    conn = get_connection(db_path)
    try:
        init_schema(conn)
        sql = "SELECT date, open, high, low, close, volume FROM prices WHERE symbol = ?"
        params: list = [symbol]
        if start is not None:
            sql += " AND date >= ?"
            params.append(start)
        if end is not None:
            sql += " AND date <= ?"
            params.append(end)
        sql += " ORDER BY date ASC"
        df = pd.read_sql_query(sql, conn, params=params)
        df["date"] = pd.to_datetime(df["date"])
        return df
    finally:
        conn.close()


__all__ = [
    "DB_PATH",
    "get_connection",
    "init_schema",
    "upsert_prices",
    "load_prices",
    "ensure_data_dir",
]
