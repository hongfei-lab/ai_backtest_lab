"""
CLI：Walk-Forward 训练
=====================

训练 Transformer 模型，支持 fixed / rolling 两种 walk-forward 模式。

用法（固定模式）::

    python -m ml.train --symbols SPY.US --walk_forward fixed \\
        --train_start 2014-01-01 --train_end 2020-12-31 \\
        --valid_start 2021-01-01 --valid_end 2021-12-31 \\
        --test_start 2022-01-01 --test_end 2025-12-31

用法（滚动模式）::

    python -m ml.train --symbols SPY.US --walk_forward rolling \\
        --test_start 2022-01-01 --test_end 2025-12-31 \\
        --train_years 6 --valid_months 12 --retrain_months 3
"""

from __future__ import annotations

import argparse
from pathlib import Path


def main() -> None:
    parser = argparse.ArgumentParser(
        prog="python -m ml.train",
        description="Walk-Forward 训练 Transformer 模型",
    )

    # ── 数据参数 ──
    parser.add_argument("--db", type=str, default="data/market.db", help="SQLite 路径")
    parser.add_argument("--symbols", nargs="+", required=True, help="标的列表")
    parser.add_argument("--window", type=int, default=120, help="输入窗口长度（天），默认 120")
    parser.add_argument("--horizon", type=int, default=5, help="预测前瞻天数，默认 5")

    # ── Walk-Forward 模式 ──
    parser.add_argument(
        "--walk_forward",
        choices=["fixed", "rolling"],
        default="fixed",
        help="fixed=单次训练，rolling=每 N 月重训",
    )

    # ── Fixed 模式日期 ──
    parser.add_argument("--train_start", type=str, default="2014-01-01")
    parser.add_argument("--train_end", type=str, default="2020-12-31")
    parser.add_argument("--valid_start", type=str, default="2021-01-01")
    parser.add_argument("--valid_end", type=str, default="2021-12-31")
    parser.add_argument("--test_start", type=str, default="2022-01-01")
    parser.add_argument("--test_end", type=str, default="2025-12-31")

    # ── Rolling 模式参数 ──
    parser.add_argument("--train_years", type=int, default=6, help="训练窗口（年）")
    parser.add_argument("--valid_months", type=int, default=12, help="验证窗口（月）")
    parser.add_argument("--retrain_months", type=int, default=3, help="重训间隔（月）")

    # ── 模型超参数 ──
    parser.add_argument("--d_model", type=int, default=64)
    parser.add_argument("--nhead", type=int, default=4)
    parser.add_argument("--num_layers", type=int, default=2)
    parser.add_argument("--dim_ff", type=int, default=128)
    parser.add_argument("--dropout", type=float, default=0.1)

    # ── 训练超参数 ──
    parser.add_argument("--lr", type=float, default=1e-4, help="学习率")
    parser.add_argument("--epochs", type=int, default=50, help="最大训练轮数")
    parser.add_argument("--batch_size", type=int, default=64, help="批大小")
    parser.add_argument("--patience", type=int, default=5, help="早停耐心值")
    parser.add_argument("--seed", type=int, default=42, help="随机种子")

    args = parser.parse_args()

    from .config import TrainConfig
    from .trainer import build_folds_fixed, build_folds_rolling, run_walk_forward

    # 构建配置
    config = TrainConfig(
        window=args.window,
        horizon=args.horizon,
        d_model=args.d_model,
        nhead=args.nhead,
        num_layers=args.num_layers,
        dim_ff=args.dim_ff,
        dropout=args.dropout,
        lr=args.lr,
        epochs=args.epochs,
        batch_size=args.batch_size,
        patience=args.patience,
        seed=args.seed,
    )

    # 构建 folds
    if args.walk_forward == "fixed":
        folds = build_folds_fixed(
            args.train_start,
            args.train_end,
            args.valid_start,
            args.valid_end,
            args.test_start,
            args.test_end,
        )
    else:
        folds = build_folds_rolling(
            first_test_start=args.test_start,
            last_test_end=args.test_end,
            train_years=args.train_years,
            valid_months=args.valid_months,
            retrain_months=args.retrain_months,
        )

    # 执行训练
    result = run_walk_forward(
        db_path=Path(args.db),
        symbols=args.symbols,
        folds=folds,
        config=config,
    )

    print(f"\n[完成] 模型版本 : {result['model_version']}")
    print(f"[完成] 保存路径 : {result['save_dir']}")
    if not result["predictions"].empty:
        print(f"[完成] 测试预测数 : {len(result['predictions'])}")


if __name__ == "__main__":
    main()
