"""
ML 模块配置
===========

集中管理所有默认超参数与路径常量，便于统一修改和实验复现。
"""

from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path
from typing import List


# ── 特征列名（全部基于 OHLCV，只使用 <=t 的数据计算） ──
FEATURE_COLS: List[str] = [
    "log_return_1",
    "log_return_5",
    "log_return_20",
    "rolling_mean_20",
    "rolling_mean_60",
    "rolling_std_20",
    "volume_change_5",
    "ma20_over_ma60",
]


@dataclass
class TrainConfig:
    """训练超参数，可序列化为 JSON 便于复现。"""

    # 数据
    window: int = 120           # 输入序列长度（交易日）
    horizon: int = 5            # 预测目标的前瞻天数

    # Transformer 架构
    d_model: int = 64           # 嵌入维度
    nhead: int = 4              # 多头注意力头数
    num_layers: int = 2         # Encoder 层数
    dim_ff: int = 128           # 前馈网络隐藏层大小
    dropout: float = 0.1        # Dropout 比率

    # 训练
    lr: float = 1e-4            # 学习率
    epochs: int = 50            # 最大训练轮数
    batch_size: int = 64        # 批大小
    patience: int = 5           # 早停耐心值（验证损失不下降的轮数）
    seed: int = 42              # 随机种子


# ── 路径 ──
MODELS_DIR: Path = Path("models")
