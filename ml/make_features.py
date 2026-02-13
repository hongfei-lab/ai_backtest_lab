"""
CLI：生成特征
=============

从 prices 表读取 OHLCV，计算技术特征并写入 features 表。

用法::

    python -m ml.make_features --symbols SPY.US AAPL.US --start 2014-01-01
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path


def main() -> None:
    parser = argparse.ArgumentParser(
        prog="python -m ml.make_features",
        description="从 OHLCV 数据生成特征并写入 SQLite features 表",
    )
    parser.add_argument(
        "--db",
        type=str,
        default="data/market.db",
        help="SQLite 数据库路径，默认 data/market.db",
    )
    parser.add_argument(
        "--symbols",
        nargs="+",
        required=True,
        help="一个或多个标的代码，如 SPY.US AAPL.US",
    )
    parser.add_argument("--start", type=str, default=None, help="开始日期 YYYY-MM-DD")
    parser.add_argument("--end", type=str, default=None, help="结束日期 YYYY-MM-DD")
    args = parser.parse_args()

    from src.db import load_prices

    from .db import upsert_features
    from .feature_eng import compute_features

    db_path = Path(args.db)
    total_rows = 0

    for sym in args.symbols:
        print(f"[特征] {sym} ...", end=" ", flush=True)
        df = load_prices(sym, start=args.start, end=args.end, db_path=db_path)
        if df.empty:
            print("无数据，跳过")
            continue
        feats = compute_features(df)
        n = upsert_features(sym, feats, db_path=db_path)
        total_rows += n
        print(f"OK ({n} 行)")

    print(f"[完成] 共写入 {total_rows} 行特征")


if __name__ == "__main__":
    main()
