"""
Data Download Module
====================

This module downloads daily price data (CSV) from Stooq and saves it to `data/raw/{symbol}.csv`.

- Uses the `requests` library to fetch CSV text from the HTTP API
- Uses `os.makedirs(..., exist_ok=True)` to automatically create directories
- Uses `pandas.read_csv` to parse the CSV, with basic column renaming and type conversion
"""

from __future__ import annotations

import time
from pathlib import Path
from typing import Final

import pandas as pd
import requests


# Base URL template for Stooq daily price data
STOOQ_DAILY_URL_TEMPLATE: Final[str] = "https://stooq.com/q/d/l/?s={symbol_lower}&i=d"

# Conventional data directories (relative to project root)
DATA_DIR: Final[Path] = Path("data")
RAW_DATA_DIR: Final[Path] = DATA_DIR / "raw"


class StooqDownloadError(Exception):
    """Wraps Stooq download-related errors for user-friendly CLI messages."""


def ensure_raw_data_dir() -> Path:
    """
    Ensure the `data/raw` directory exists.

    Returns
    -------
    Path
        Path object pointing to `data/raw`.
    """
    RAW_DATA_DIR.mkdir(parents=True, exist_ok=True)
    return RAW_DATA_DIR


def _build_stooq_url(symbol: str) -> str:
    """
    Build the Stooq CSV download URL for a given symbol.

    Example:
    - Input:  symbol = "SPY.US"
    - Output: URL = "https://stooq.com/q/d/l/?s=spy.us&i=d"
    """
    symbol_lower = symbol.lower()
    return STOOQ_DAILY_URL_TEMPLATE.format(symbol_lower=symbol_lower)


def download_stooq_csv(symbol: str, retries: int = 2) -> pd.DataFrame:
    """
    Download daily price data for a symbol from Stooq and save to `data/raw/{symbol}.csv`.
    Retries up to *retries* times on SSL/connection errors, with ~1.5s delay between attempts.

    Parameters
    ----------
    symbol : str
        e.g. "SPY.US", "AAPL.US". Case-insensitive (Stooq API uses lowercase).
    retries : int
        Number of retry attempts on failure (excluding the first attempt), default 2.

    Returns
    -------
    pandas.DataFrame
        DataFrame sorted by date in ascending order, with unified column names:
        - date, open, high, low, close, volume

    Notes
    -----
    - The `data/raw` directory is created automatically if it does not exist.
    - Raises `StooqDownloadError` if the download or parsing fails.
    """
    ensure_raw_data_dir()
    url = _build_stooq_url(symbol)
    last_exc: Exception | None = None

    for attempt in range(retries + 1):
        if attempt > 0:
            time.sleep(1.5)
        try:
            response = requests.get(url, timeout=15)
        except requests.RequestException as exc:
            last_exc = exc
            continue

        if response.status_code != 200:
            raise StooqDownloadError(
                f"Failed to download {symbol} from Stooq, HTTP status: {response.status_code}"
            )

        # If the response is HTML (e.g. a rate-limit page), report clearly
        content = response.content
        if content[:200].strip().lower().startswith(b"<!") or b"<html" in content[:500].lower():
            last_exc = StooqDownloadError(
                "Stooq returned HTML instead of CSV (likely rate-limited). "
                "Try reducing --workers or retry later."
            )
            continue

        # Check for plain-text rate-limit message (e.g. "Exceeded the daily hits limit")
        if content[:50].lower().startswith(b"exceeded"):
             last_exc = StooqDownloadError(f"Stooq rate-limit message: {content.decode('utf-8', errors='ignore').strip()}")
             continue

        csv_path = RAW_DATA_DIR / f"{symbol}.csv"
        try:
            csv_path.write_bytes(content)
        except OSError as exc:
            raise StooqDownloadError(f"Failed to save CSV to {csv_path}: {exc}") from exc

        try:
            df = pd.read_csv(csv_path)
        except Exception as exc:
            raise StooqDownloadError(f"Failed to parse {csv_path}: {exc}") from exc

        expected_columns = {"Date", "Open", "High", "Low", "Close", "Volume"}
        missing = expected_columns.difference(df.columns)
        if missing:
            last_exc = StooqDownloadError(
                "CSV is missing expected columns (possibly a rate-limit error page). "
                "Try reducing --workers or retry later."
            )
            continue
        break
    else:
        if last_exc is not None:
            raise StooqDownloadError(f"Failed to download {symbol} from Stooq: {last_exc}") from last_exc
        raise StooqDownloadError(f"Failed to download {symbol} from Stooq (try reducing --workers)")

    # Normalize column names to lowercase for downstream processing (df is defined after break above)
    df = df.rename(
        columns={
            "Date": "date",
            "Open": "open",
            "High": "high",
            "Low": "low",
            "Close": "close",
            "Volume": "volume",
        }
    )

    # 将 date 列转换为 datetime 类型
    df["date"] = pd.to_datetime(df["date"])

    # 按日期升序排序（由早到晚）
    df = df.sort_values("date").reset_index(drop=True)

    return df


def filter_by_start_date(df: pd.DataFrame, start: str | None) -> pd.DataFrame:
    """
    根据开始日期字符串过滤 DataFrame。

    参数
    ----
    df : pd.DataFrame
        包含 `date` 列（类型为 datetime64）的数据。
    start : str | None
        形如 "2015-01-01" 的字符串。如果为 None，则不做过滤。

    返回
    ----
    pd.DataFrame
        过滤后的数据副本。
    """
    if start is None:
        return df

    # 使用 pandas.to_datetime 将字符串转换为时间戳
    start_ts = pd.to_datetime(start)
    return df[df["date"] >= start_ts].reset_index(drop=True)


def _symbol_to_yf_ticker(symbol: str) -> str:
    """将 Stooq 风格 symbol（如 AAPL.US、BRK.B.US）转为 yfinance 可用的 ticker（AAPL、BRK-B）。"""
    s = symbol.strip().upper()
    if s.endswith(".US"):
        s = s[:-3]
    return s.replace(".", "-")


def download_yfinance(symbol: str, start: str | None) -> pd.DataFrame:
    """
    使用 yfinance（雅虎财经）下载日线数据，输出格式与 download_stooq_csv 一致。
    适合批量拉取，避免 Stooq 的 SSL/限流问题。

    参数
    ----
    symbol : str
        如 "AAPL.US"、"BRK.B.US"，会自动转为 yfinance 的 AAPL、BRK-B。
    start : str | None
        开始日期 YYYY-MM-DD，None 表示尽量拉取全部。

    返回
    ----
    pd.DataFrame
        列：date, open, high, low, close, volume，按 date 升序。
    """
    try:
        import yfinance as yf
    except ImportError:
        raise StooqDownloadError("请先安装 yfinance：pip install yfinance") from None

    ticker = _symbol_to_yf_ticker(symbol)
    if not ticker:
        raise StooqDownloadError(f"无效 symbol：{symbol}")

    end_d = pd.Timestamp.utcnow().normalize()
    start_d = pd.to_datetime(start) if start else end_d - pd.Timedelta(days=365 * 10)

    try:
        df = yf.download(
            tickers=ticker,
            start=start_d,
            end=end_d,
            progress=False,
            auto_adjust=False,
            threads=False,
        )
    except Exception as exc:
        raise StooqDownloadError(f"yfinance 下载 {symbol} 失败：{exc}") from exc

    if df is None or df.empty:
        raise StooqDownloadError(f"yfinance 未返回数据：{symbol}")

    # 单标的可能返回 MultiIndex 列，压平为单层并去重列名
    if isinstance(df.columns, pd.MultiIndex):
        df.columns = df.columns.get_level_values(0)
    df = df.rename_axis("date").reset_index()
    df = df.loc[:, ~df.columns.duplicated()]  # 避免重复列导致后续 SQL 绑定数错误
    needed = {"Open", "High", "Low", "Close", "Volume"}
    if not needed.issubset(df.columns):
        raise StooqDownloadError(f"yfinance 返回列异常：{list(df.columns)}")
    df = df.drop(columns=["Adj Close"], errors="ignore")
    df = df[["date", "Open", "High", "Low", "Close", "Volume"]].copy()
    df = df.rename(columns={
        "Open": "open", "High": "high", "Low": "low", "Close": "close", "Volume": "volume",
    })
    df["date"] = pd.to_datetime(df["date"]).dt.tz_localize(None)
    df = df.sort_values("date").reset_index(drop=True)
    return df


__all__ = [
    "download_stooq_csv",
    "download_yfinance",
    "filter_by_start_date",
    "StooqDownloadError",
    "ensure_raw_data_dir",
]

