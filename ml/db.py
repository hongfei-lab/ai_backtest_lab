"""
ML 数据库层
===========

在 market.db 中新增三张表，用于存储特征、标签与预测：

- features(symbol, date, feature1, ..., featureN)
- labels(symbol, date, horizon, y)
- predictions(symbol, date, horizon, y_hat, model_version, created_at)

所有建表操作使用 CREATE TABLE IF NOT EXISTS，保证幂等。
"""

from __future__ import annotations

from pathlib import Path
from typing import Optional

import pandas as pd

# 复用现有数据库连接工具
from src.db import get_connection, DB_PATH

from .config import FEATURE_COLS


# ───────────────────── 建表（幂等） ─────────────────────


def ensure_features_table(conn) -> None:
    """创建 features 表（若不存在）。"""
    feat_cols = ", ".join(f"{col} REAL" for col in FEATURE_COLS)
    conn.execute(
        f"""
        CREATE TABLE IF NOT EXISTS features (
            symbol TEXT NOT NULL,
            date   TEXT NOT NULL,
            {feat_cols},
            PRIMARY KEY (symbol, date)
        )
        """
    )
    conn.commit()


def ensure_labels_table(conn) -> None:
    """创建 labels 表（若不存在）。"""
    conn.execute(
        """
        CREATE TABLE IF NOT EXISTS labels (
            symbol  TEXT    NOT NULL,
            date    TEXT    NOT NULL,
            horizon INTEGER NOT NULL,
            y       REAL,
            PRIMARY KEY (symbol, date, horizon)
        )
        """
    )
    conn.commit()


def ensure_predictions_table(conn) -> None:
    """创建 predictions 表（若不存在）。"""
    conn.execute(
        """
        CREATE TABLE IF NOT EXISTS predictions (
            symbol        TEXT    NOT NULL,
            date          TEXT    NOT NULL,
            horizon       INTEGER NOT NULL,
            y_hat         REAL    NOT NULL,
            model_version TEXT    NOT NULL,
            created_at    TEXT    DEFAULT (datetime('now')),
            PRIMARY KEY (symbol, date, horizon, model_version)
        )
        """
    )
    conn.commit()


# ───────────────────── 写入 ─────────────────────


def upsert_features(
    symbol: str,
    df: pd.DataFrame,
    db_path: Optional[Path] = None,
) -> int:
    """
    将特征写入 features 表（INSERT OR REPLACE）。

    参数
    ----
    symbol : str
    df : pd.DataFrame
        必须包含 date 列 + FEATURE_COLS 中的特征列。
    db_path : Path | None

    返回
    ----
    int  写入行数
    """
    conn = get_connection(db_path)
    ensure_features_table(conn)

    cols = ["symbol", "date"] + FEATURE_COLS
    placeholders = ", ".join("?" for _ in cols)
    col_names = ", ".join(cols)

    work = df.copy()
    work["date"] = pd.to_datetime(work["date"]).dt.strftime("%Y-%m-%d")
    work["symbol"] = symbol
    # 只保留有效行（至少一个特征不为 NaN）
    work = work.dropna(subset=FEATURE_COLS, how="all")

    rows = [
        tuple(row[c] if pd.notna(row[c]) else None for c in cols)
        for _, row in work.iterrows()
    ]

    conn.executemany(
        f"INSERT OR REPLACE INTO features ({col_names}) VALUES ({placeholders})",
        rows,
    )
    conn.commit()
    conn.close()
    return len(rows)


def upsert_labels(
    symbol: str,
    df: pd.DataFrame,
    horizon: int = 5,
    db_path: Optional[Path] = None,
) -> int:
    """将标签写入 labels 表。"""
    conn = get_connection(db_path)
    ensure_labels_table(conn)

    work = df[["date", "y"]].copy()
    work["date"] = pd.to_datetime(work["date"]).dt.strftime("%Y-%m-%d")
    work = work.dropna(subset=["y"])

    rows = [
        (symbol, row["date"], horizon, float(row["y"]))
        for _, row in work.iterrows()
    ]

    conn.executemany(
        "INSERT OR REPLACE INTO labels (symbol, date, horizon, y) VALUES (?, ?, ?, ?)",
        rows,
    )
    conn.commit()
    conn.close()
    return len(rows)


def upsert_predictions(
    symbol: str,
    dates: list,
    y_hats: list,
    horizon: int,
    model_version: str,
    db_path: Optional[Path] = None,
) -> int:
    """将预测值写入 predictions 表。"""
    conn = get_connection(db_path)
    ensure_predictions_table(conn)

    rows = [
        (symbol, str(d), horizon, float(y), model_version)
        for d, y in zip(dates, y_hats)
    ]
    conn.executemany(
        """INSERT OR REPLACE INTO predictions
           (symbol, date, horizon, y_hat, model_version)
           VALUES (?, ?, ?, ?, ?)""",
        rows,
    )
    conn.commit()
    conn.close()
    return len(rows)


# ───────────────────── 读取 ─────────────────────


def load_features(
    symbol: str,
    start: Optional[str] = None,
    end: Optional[str] = None,
    db_path: Optional[Path] = None,
) -> pd.DataFrame:
    """
    从 features 表读取指定 symbol 的特征。

    返回
    ----
    pd.DataFrame  列：date (str), feature1, ..., featureN
    """
    conn = get_connection(db_path)
    ensure_features_table(conn)

    cols = "date, " + ", ".join(FEATURE_COLS)
    sql = f"SELECT {cols} FROM features WHERE symbol = ?"
    params: list = [symbol]
    if start:
        sql += " AND date >= ?"
        params.append(start)
    if end:
        sql += " AND date <= ?"
        params.append(end)
    sql += " ORDER BY date ASC"

    df = pd.read_sql_query(sql, conn, params=params)
    conn.close()
    return df


def load_labels(
    symbol: str,
    horizon: int = 5,
    start: Optional[str] = None,
    end: Optional[str] = None,
    db_path: Optional[Path] = None,
) -> pd.DataFrame:
    """从 labels 表读取指定 symbol 的标签。返回列：date (str), y。"""
    conn = get_connection(db_path)
    ensure_labels_table(conn)

    sql = "SELECT date, y FROM labels WHERE symbol = ? AND horizon = ?"
    params: list = [symbol, horizon]
    if start:
        sql += " AND date >= ?"
        params.append(start)
    if end:
        sql += " AND date <= ?"
        params.append(end)
    sql += " ORDER BY date ASC"

    df = pd.read_sql_query(sql, conn, params=params)
    conn.close()
    return df


def load_predictions(
    symbol: str,
    start: Optional[str] = None,
    end: Optional[str] = None,
    horizon: int = 5,
    model_version: Optional[str] = None,
    db_path: Optional[Path] = None,
) -> pd.DataFrame:
    """
    从 predictions 表读取预测。

    若 model_version 为 None，自动选择最新版本。

    返回
    ----
    pd.DataFrame  列：date (str), y_hat
    """
    conn = get_connection(db_path)
    ensure_predictions_table(conn)

    if model_version is None:
        row = conn.execute(
            "SELECT model_version FROM predictions "
            "WHERE symbol = ? ORDER BY created_at DESC LIMIT 1",
            (symbol,),
        ).fetchone()
        if row is None:
            conn.close()
            return pd.DataFrame(columns=["date", "y_hat"])
        model_version = row[0]

    sql = (
        "SELECT date, y_hat FROM predictions "
        "WHERE symbol = ? AND horizon = ? AND model_version = ?"
    )
    params: list = [symbol, horizon, model_version]
    if start:
        sql += " AND date >= ?"
        params.append(start)
    if end:
        sql += " AND date <= ?"
        params.append(end)
    sql += " ORDER BY date ASC"

    df = pd.read_sql_query(sql, conn, params=params)
    conn.close()
    return df


__all__ = [
    "ensure_features_table",
    "ensure_labels_table",
    "ensure_predictions_table",
    "upsert_features",
    "upsert_labels",
    "upsert_predictions",
    "load_features",
    "load_labels",
    "load_predictions",
]
