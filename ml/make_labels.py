"""
CLI：生成标签
=============

从 prices 表读取收盘价，计算未来 h 日对数收益率并写入 labels 表。

用法::

    python -m ml.make_labels --symbols SPY.US AAPL.US --horizon 5
"""

from __future__ import annotations

import argparse
from pathlib import Path


def main() -> None:
    parser = argparse.ArgumentParser(
        prog="python -m ml.make_labels",
        description="生成前瞻收益标签并写入 SQLite labels 表",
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
        help="一个或多个标的代码",
    )
    parser.add_argument(
        "--horizon",
        type=int,
        default=5,
        help="预测前瞻天数，默认 5",
    )
    parser.add_argument("--start", type=str, default=None, help="开始日期 YYYY-MM-DD")
    parser.add_argument("--end", type=str, default=None, help="结束日期 YYYY-MM-DD")
    args = parser.parse_args()

    from src.db import load_prices

    from .db import upsert_labels
    from .label_eng import compute_labels

    db_path = Path(args.db)
    total_rows = 0

    for sym in args.symbols:
        print(f"[标签] {sym} (horizon={args.horizon}) ...", end=" ", flush=True)
        df = load_prices(sym, start=args.start, end=args.end, db_path=db_path)
        if df.empty:
            print("无数据，跳过")
            continue
        labels = compute_labels(df, horizon=args.horizon)
        n = upsert_labels(sym, labels, horizon=args.horizon, db_path=db_path)
        total_rows += n
        print(f"OK ({n} 行)")

    print(f"[完成] 共写入 {total_rows} 行标签")


if __name__ == "__main__":
    main()
