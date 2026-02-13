"""
CLI：批量预测
=============

使用训练好的模型，对指定 symbol 和日期范围生成预测并写入 predictions 表。

用法::

    python -m ml.predict --symbols SPY.US --start 2022-01-01 --end 2025-12-31

    # 指定模型目录
    python -m ml.predict --symbols SPY.US --start 2022-01-01 --end 2025-12-31 \\
        --model_dir models/v_20260211_120000
"""

from __future__ import annotations

import argparse
import json
import pickle
from pathlib import Path

import numpy as np
import torch

from .config import FEATURE_COLS, MODELS_DIR
from .db import load_features, upsert_predictions
from .model import TransformerPredictor


def _find_latest_model_dir(base: Path) -> Path:
    """在 models/ 下找到最新版本的目录（按名称排序）。"""
    versions = sorted(
        [d for d in base.iterdir() if d.is_dir() and d.name.startswith("v_")],
        key=lambda d: d.name,
        reverse=True,
    )
    if not versions:
        raise FileNotFoundError(f"在 {base} 下未找到任何模型版本目录（v_*）")
    return versions[0]


def _find_last_fold(version_dir: Path) -> Path:
    """在版本目录中找到最后一个 fold（编号最大）。"""
    folds = sorted(
        [d for d in version_dir.iterdir() if d.is_dir() and d.name.startswith("fold_")],
        key=lambda d: int(d.name.split("_")[1]),
        reverse=True,
    )
    if not folds:
        raise FileNotFoundError(f"在 {version_dir} 下未找到任何 fold 目录")
    return folds[0]


def main() -> None:
    parser = argparse.ArgumentParser(
        prog="python -m ml.predict",
        description="使用已训练模型生成预测并写入 SQLite predictions 表",
    )
    parser.add_argument("--db", type=str, default="data/market.db")
    parser.add_argument("--symbols", nargs="+", required=True, help="标的列表")
    parser.add_argument("--start", type=str, required=True, help="预测开始日期")
    parser.add_argument("--end", type=str, required=True, help="预测结束日期")
    parser.add_argument(
        "--model_dir",
        type=str,
        default=None,
        help="模型版本目录（如 models/v_20260211_120000）；不指定则自动选择最新",
    )
    parser.add_argument("--horizon", type=int, default=5)
    parser.add_argument("--window", type=int, default=None, help="输入窗口长度（不指定则从 config.json 读取）")
    args = parser.parse_args()

    db_path = Path(args.db)

    # ── 定位模型目录 ──
    if args.model_dir:
        version_dir = Path(args.model_dir)
    else:
        version_dir = _find_latest_model_dir(MODELS_DIR)
    fold_dir = _find_last_fold(version_dir)
    model_version = version_dir.name
    print(f"[模型] 使用 {version_dir.name} / {fold_dir.name}")

    # ── 读取训练配置 ──
    config_path = version_dir / "config.json"
    if config_path.exists():
        with open(config_path, "r", encoding="utf-8") as f:
            train_cfg = json.load(f)
    else:
        train_cfg = {}

    window = args.window or train_cfg.get("window", 120)
    n_features = train_cfg.get("n_features", len(FEATURE_COLS))

    # ── 加载模型 ──
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model = TransformerPredictor(
        n_features=n_features,
        d_model=train_cfg.get("d_model", 64),
        nhead=train_cfg.get("nhead", 4),
        num_layers=train_cfg.get("num_layers", 2),
        dim_ff=train_cfg.get("dim_ff", 128),
        dropout=0.0,  # 推理时关闭 dropout
    ).to(device)
    model.load_state_dict(torch.load(fold_dir / "model.pt", map_location=device, weights_only=True))
    model.eval()
    print(f"[模型] 已加载权重 ({device})")

    # ── 加载 scaler ──
    with open(fold_dir / "scaler.pkl", "rb") as f:
        scaler = pickle.load(f)

    # ── 逐 symbol 预测 ──
    total = 0
    for sym in args.symbols:
        print(f"[预测] {sym} ...", end=" ", flush=True)
        feats = load_features(sym, db_path=db_path)
        if feats.empty:
            print("无特征数据，跳过")
            continue

        feature_vals = scaler.transform(feats[FEATURE_COLS].values)
        dates = feats["date"].values

        # 构造窗口
        pred_items = []  # (X, date)
        for i in range(window - 1, len(feats)):
            d = dates[i]
            if d < args.start or d > args.end:
                continue
            X = feature_vals[i - window + 1 : i + 1]
            if np.any(np.isnan(X)):
                continue
            pred_items.append((X.astype(np.float32), d))

        if not pred_items:
            print("无有效窗口，跳过")
            continue

        X_all = np.stack([p[0] for p in pred_items])
        dates_all = [p[1] for p in pred_items]

        # 批量推理
        y_hat_list = []
        batch_size = 256
        with torch.no_grad():
            for i in range(0, len(X_all), batch_size):
                batch = torch.from_numpy(X_all[i : i + batch_size]).to(device)
                preds = model(batch).cpu().numpy().flatten()
                y_hat_list.append(preds)
        y_hat = np.concatenate(y_hat_list)

        # 写入 DB
        n = upsert_predictions(
            sym, dates_all, y_hat.tolist(), args.horizon, model_version, db_path
        )
        total += n
        print(f"OK ({n} 条)")

    print(f"[完成] 共写入 {total} 条预测 (model_version={model_version})")


if __name__ == "__main__":
    main()
