"""
时间序列 Dataset
================

为 Transformer 模型提供滑动窗口数据集。

每个样本 = (X, y)：
- X : shape (window, n_features) — 过去 L 天的标准化特征矩阵
- y : float — 当天对应的标签（未来 h 日对数收益率）
"""

from __future__ import annotations

from typing import List, Tuple

import numpy as np
import torch
from torch.utils.data import Dataset


class TimeSeriesDataset(Dataset):
    """
    滑动窗口数据集。

    参数
    ----
    samples : list[tuple]
        每个元素为 (X_array, y_value, ...) 的元组。
        至少前两个元素是 X (np.ndarray) 和 y (float)，后续元素（如 symbol, date）可选。
    """

    def __init__(self, samples: List[Tuple]) -> None:
        if not samples:
            self.X = np.empty((0,), dtype=np.float32)
            self.y = np.empty((0,), dtype=np.float32)
            return
        self.X = np.stack([s[0] for s in samples]).astype(np.float32)
        self.y = np.array([s[1] for s in samples], dtype=np.float32)

    def __len__(self) -> int:
        return len(self.y)

    def __getitem__(self, idx: int) -> Tuple[torch.Tensor, torch.Tensor]:
        return (
            torch.from_numpy(self.X[idx]),
            torch.tensor(self.y[idx], dtype=torch.float32),
        )


__all__ = ["TimeSeriesDataset"]
