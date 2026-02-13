"""
Walk-Forward 训练器
===================

核心训练循环：

1. 加载特征 + 标签（从 SQLite features / labels 表）
2. 按 fold 拆分 train / valid / test
3. 拟合 StandardScaler（仅 train 集）
4. 构造滑动窗口 Dataset
5. 训练 Transformer（含 early stopping）
6. 测试集预测 → 落库
7. 汇总评估指标
"""

from __future__ import annotations

import json
import pickle
import random
import time
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import numpy as np
import pandas as pd
import torch
import torch.nn as nn
from sklearn.preprocessing import StandardScaler
from torch.utils.data import DataLoader

from .config import FEATURE_COLS, MODELS_DIR, TrainConfig
from .dataset import TimeSeriesDataset
from .db import load_features, load_labels, upsert_predictions
from .evaluate import print_evaluation
from .model import TransformerPredictor


# ───────────────────── 数据结构 ─────────────────────


@dataclass
class WalkForwardFold:
    """一个 walk-forward 的时间窗口定义。"""

    fold_id: int
    train_start: str  # YYYY-MM-DD
    train_end: str
    valid_start: str
    valid_end: str
    test_start: str
    test_end: str


# ───────────────────── 工具函数 ─────────────────────


def set_seed(seed: int) -> None:
    """固定所有随机种子，确保实验可复现。"""
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)
    # 确定性算法（可能稍微降低性能）
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False


# ───────────────────── Fold 构建 ─────────────────────


def build_folds_fixed(
    train_start: str,
    train_end: str,
    valid_start: str,
    valid_end: str,
    test_start: str,
    test_end: str,
) -> List[WalkForwardFold]:
    """
    固定模式：单个 fold，使用用户指定的日期区间。

    示例
    ----
    train=2014-01-01~2020-12-31
    valid=2021-01-01~2021-12-31
    test =2022-01-01~2025-12-31
    """
    return [
        WalkForwardFold(
            fold_id=0,
            train_start=train_start,
            train_end=train_end,
            valid_start=valid_start,
            valid_end=valid_end,
            test_start=test_start,
            test_end=test_end,
        )
    ]


def build_folds_rolling(
    first_test_start: str,
    last_test_end: str,
    train_years: int = 6,
    valid_months: int = 12,
    retrain_months: int = 3,
) -> List[WalkForwardFold]:
    """
    滚动模式：每 retrain_months 个月重新训练一次。

    时间线示例（train_years=6, valid_months=12, retrain_months=3）：
        Fold 0: train[2015-01~2020-12] valid[2021-01~2021-12] test[2022-01~2022-03]
        Fold 1: train[2015-04~2021-03] valid[2021-04~2022-03] test[2022-04~2022-06]
        ...
    """
    from dateutil.relativedelta import relativedelta

    folds: List[WalkForwardFold] = []
    test_start = pd.Timestamp(first_test_start)
    last_end = pd.Timestamp(last_test_end)
    fold_id = 0

    while test_start < last_end:
        test_end = min(
            test_start + relativedelta(months=retrain_months) - pd.Timedelta(days=1),
            last_end,
        )
        valid_end = test_start - pd.Timedelta(days=1)
        valid_start = test_start - relativedelta(months=valid_months)
        train_end = valid_start - pd.Timedelta(days=1)
        train_start = valid_start - relativedelta(years=train_years)

        folds.append(
            WalkForwardFold(
                fold_id=fold_id,
                train_start=train_start.strftime("%Y-%m-%d"),
                train_end=train_end.strftime("%Y-%m-%d"),
                valid_start=valid_start.strftime("%Y-%m-%d"),
                valid_end=valid_end.strftime("%Y-%m-%d"),
                test_start=test_start.strftime("%Y-%m-%d"),
                test_end=test_end.strftime("%Y-%m-%d"),
            )
        )

        test_start = test_start + relativedelta(months=retrain_months)
        fold_id += 1

    return folds


# ───────────────────── 数据准备 ─────────────────────


def _load_all_data(
    db_path: Path,
    symbols: List[str],
    horizon: int,
) -> Dict[str, pd.DataFrame]:
    """
    加载所有 symbol 的特征和标签，内连接后返回。

    返回
    ----
    dict[str, DataFrame]  每个 DataFrame 列：date(str), feat1..featN, y
    """
    all_data: Dict[str, pd.DataFrame] = {}
    for sym in symbols:
        feats = load_features(sym, db_path=db_path)
        labs = load_labels(sym, horizon=horizon, db_path=db_path)
        if feats.empty or labs.empty:
            print(f"  [跳过] {sym}: 特征或标签为空")
            continue
        merged = feats.merge(labs, on="date", how="inner")
        merged = merged.dropna(subset=FEATURE_COLS + ["y"])
        merged = merged.sort_values("date").reset_index(drop=True)
        if len(merged) > 0:
            all_data[sym] = merged
    return all_data


def _prepare_fold_data(
    all_data: Dict[str, pd.DataFrame],
    fold: WalkForwardFold,
    config: TrainConfig,
) -> Tuple[Optional[StandardScaler], list, list, list]:
    """
    为一个 fold 准备训练/验证/测试样本。

    对 scaler 的处理严格避免泄漏：
    - 仅在 train 日期范围内的数据上拟合 scaler
    - valid / test 仅 transform

    返回
    ----
    (scaler, train_samples, valid_samples, test_samples)
    - train/valid sample: (X, y)
    - test sample:        (X, y, symbol, date)
    """
    feature_cols = FEATURE_COLS

    # 1) 收集训练集特征用于拟合 scaler
    train_feats_list: List[np.ndarray] = []
    for _sym, df in all_data.items():
        mask = (df["date"] >= fold.train_start) & (df["date"] <= fold.train_end)
        sub = df.loc[mask, feature_cols].values
        if len(sub) > 0:
            train_feats_list.append(sub)

    if not train_feats_list:
        return None, [], [], []

    scaler = StandardScaler()
    scaler.fit(np.concatenate(train_feats_list, axis=0))

    # 2) 对每个 symbol 构造窗口并按日期拆分
    train_samples: list = []
    valid_samples: list = []
    test_samples: list = []
    w = config.window

    for sym, df in all_data.items():
        features = scaler.transform(df[feature_cols].values)
        labels = df["y"].values
        dates = df["date"].values  # YYYY-MM-DD 字符串

        n = len(df)
        for i in range(w - 1, n):
            X = features[i - w + 1 : i + 1]  # shape (window, n_feat)
            y_val = labels[i]
            d = dates[i]

            if np.isnan(y_val) or np.any(np.isnan(X)):
                continue

            X32 = X.astype(np.float32)
            y32 = np.float32(y_val)

            if fold.train_start <= d <= fold.train_end:
                train_samples.append((X32, y32))
            elif fold.valid_start <= d <= fold.valid_end:
                valid_samples.append((X32, y32))
            elif fold.test_start <= d <= fold.test_end:
                test_samples.append((X32, y32, sym, d))

    return scaler, train_samples, valid_samples, test_samples


# ───────────────────── 训练 ─────────────────────


def _train_one_fold(
    model: nn.Module,
    train_samples: list,
    valid_samples: list,
    config: TrainConfig,
    device: torch.device,
) -> Tuple[nn.Module, float]:
    """
    训练一个 fold，含 early stopping。

    返回
    ----
    (best_model, best_val_loss)
    """
    train_ds = TimeSeriesDataset(train_samples)
    valid_ds = TimeSeriesDataset(valid_samples)

    bs = min(config.batch_size, len(train_ds)) or 1
    train_loader = DataLoader(train_ds, batch_size=bs, shuffle=True)
    valid_loader = DataLoader(
        valid_ds, batch_size=min(config.batch_size, len(valid_ds)) or 1, shuffle=False
    )

    optimizer = torch.optim.Adam(model.parameters(), lr=config.lr)
    criterion = nn.MSELoss()

    best_val_loss = float("inf")
    best_state: dict = {}
    patience_counter = 0

    for epoch in range(config.epochs):
        # ── 训练阶段 ──
        model.train()
        train_loss = 0.0
        for X_batch, y_batch in train_loader:
            X_batch = X_batch.to(device)
            y_batch = y_batch.to(device)

            optimizer.zero_grad()
            y_pred = model(X_batch)
            loss = criterion(y_pred, y_batch)
            loss.backward()
            optimizer.step()
            train_loss += loss.item() * len(y_batch)

        train_loss /= len(train_ds)

        # ── 验证阶段 ──
        model.eval()
        val_loss = 0.0
        with torch.no_grad():
            for X_batch, y_batch in valid_loader:
                X_batch = X_batch.to(device)
                y_batch = y_batch.to(device)
                y_pred = model(X_batch)
                loss = criterion(y_pred, y_batch)
                val_loss += loss.item() * len(y_batch)

        val_loss /= len(valid_ds)

        print(
            f"  Epoch {epoch + 1:3d}/{config.epochs}"
            f"  train_loss={train_loss:.6f}"
            f"  val_loss={val_loss:.6f}"
        )

        if val_loss < best_val_loss:
            best_val_loss = val_loss
            best_state = {k: v.cpu().clone() for k, v in model.state_dict().items()}
            patience_counter = 0
        else:
            patience_counter += 1
            if patience_counter >= config.patience:
                print(f"  [早停] 验证损失连续 {config.patience} 轮未改善，停止于 epoch {epoch + 1}")
                break

    if best_state:
        model.load_state_dict(best_state)
    return model, best_val_loss


# ───────────────────── 主函数 ─────────────────────


def run_walk_forward(
    db_path: Path,
    symbols: List[str],
    folds: List[WalkForwardFold],
    config: TrainConfig,
    save_dir: Optional[Path] = None,
) -> Dict[str, Any]:
    """
    Walk-Forward 训练主函数。

    对每个 fold：加载数据 → 训练 → 预测 → 评估 → 保存模型。

    参数
    ----
    db_path   : 数据库路径
    symbols   : 标的列表
    folds     : walk-forward 折叠列表
    config    : 训练超参数
    save_dir  : 模型保存根目录

    返回
    ----
    dict  包含 model_version, predictions(DataFrame), save_dir(Path)
    """
    if save_dir is None:
        save_dir = MODELS_DIR
    save_dir.mkdir(parents=True, exist_ok=True)

    set_seed(config.seed)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"[设备] {device}")

    # ── 加载数据 ──
    print("[加载] 读取特征与标签 ...")
    all_data = _load_all_data(db_path, symbols, config.horizon)
    if not all_data:
        raise ValueError(
            "没有可用的特征/标签数据。请先运行:\n"
            "  python -m ml.make_features ...\n"
            "  python -m ml.make_labels ..."
        )

    n_features = len(FEATURE_COLS)
    all_test_records: List[dict] = []

    # 生成模型版本号（时间戳）
    model_version = f"v_{time.strftime('%Y%m%d_%H%M%S')}"

    for fold in folds:
        print(f"\n{'=' * 60}")
        print(f"Fold {fold.fold_id}")
        print(f"  train : {fold.train_start} ~ {fold.train_end}")
        print(f"  valid : {fold.valid_start} ~ {fold.valid_end}")
        print(f"  test  : {fold.test_start} ~ {fold.test_end}")
        print("=" * 60)

        scaler, train_samples, valid_samples, test_samples = _prepare_fold_data(
            all_data, fold, config
        )

        if (
            scaler is None
            or len(train_samples) < config.batch_size
            or len(valid_samples) == 0
        ):
            print(
                f"  [跳过] 数据不足："
                f"train={len(train_samples) if scaler else 0}, "
                f"valid={len(valid_samples)}"
            )
            continue

        print(
            f"  [数据] train={len(train_samples)}  "
            f"valid={len(valid_samples)}  test={len(test_samples)}"
        )

        # ── 构建模型 ──
        model = TransformerPredictor(
            n_features=n_features,
            d_model=config.d_model,
            nhead=config.nhead,
            num_layers=config.num_layers,
            dim_ff=config.dim_ff,
            dropout=config.dropout,
        ).to(device)

        # ── 训练 ──
        model, best_val_loss = _train_one_fold(
            model, train_samples, valid_samples, config, device
        )
        print(f"  [最佳] val_loss = {best_val_loss:.6f}")

        # ── 测试集预测 ──
        if test_samples:
            model.eval()
            test_X = np.stack([s[0] for s in test_samples]).astype(np.float32)
            test_y = np.array([s[1] for s in test_samples], dtype=np.float32)
            test_sym = [s[2] for s in test_samples]
            test_dates = [s[3] for s in test_samples]

            y_hat_list: List[np.ndarray] = []
            with torch.no_grad():
                for i in range(0, len(test_X), config.batch_size):
                    batch = torch.from_numpy(test_X[i : i + config.batch_size]).to(
                        device
                    )
                    preds = model(batch).cpu().numpy().flatten()
                    y_hat_list.append(preds)
            y_hat = np.concatenate(y_hat_list)

            for sym, d, yt, yh in zip(test_sym, test_dates, test_y, y_hat):
                all_test_records.append(
                    {"symbol": sym, "date": d, "y_true": float(yt), "y_hat": float(yh)}
                )

        # ── 保存模型与 scaler ──
        fold_dir = save_dir / model_version / f"fold_{fold.fold_id}"
        fold_dir.mkdir(parents=True, exist_ok=True)
        torch.save(model.state_dict(), fold_dir / "model.pt")
        with open(fold_dir / "scaler.pkl", "wb") as f:
            pickle.dump(scaler, f)
        print(f"  [保存] {fold_dir}")

    # ── 汇总评估 ──
    if all_test_records:
        df_pred = pd.DataFrame(all_test_records)
        y_true = df_pred["y_true"].values
        y_hat_arr = df_pred["y_hat"].values

        print(f"\n{'=' * 60}")
        print(f"汇总测试集评估 ({len(df_pred)} 条预测)")
        print("=" * 60)
        print_evaluation(y_true, y_hat_arr)

        # 预测落库（按 symbol 分组）
        for sym, grp in df_pred.groupby("symbol"):
            upsert_predictions(
                symbol=sym,
                dates=grp["date"].tolist(),
                y_hats=grp["y_hat"].tolist(),
                horizon=config.horizon,
                model_version=model_version,
                db_path=db_path,
            )
        print(f"\n[存储] 预测已写入 SQLite (model_version={model_version})")

    # ── 保存训练配置 ──
    config_dict = asdict(config)
    config_dict["model_version"] = model_version
    config_dict["symbols"] = symbols
    config_dict["folds"] = [asdict(f) for f in folds]
    config_dict["n_features"] = n_features
    config_path = save_dir / model_version / "config.json"
    config_path.parent.mkdir(parents=True, exist_ok=True)
    config_path.write_text(
        json.dumps(config_dict, indent=2, ensure_ascii=False), encoding="utf-8"
    )
    print(f"[保存] 训练配置 → {config_path}")

    return {
        "model_version": model_version,
        "predictions": pd.DataFrame(all_test_records) if all_test_records else pd.DataFrame(),
        "save_dir": save_dir / model_version,
    }


__all__ = [
    "WalkForwardFold",
    "set_seed",
    "build_folds_fixed",
    "build_folds_rolling",
    "run_walk_forward",
]
