"""
Transformer 预测模型
====================

Encoder-only Transformer，用于时间序列回归：

    Input  : (batch, seq_len=120, n_features=8)
    Output : (batch,)  — 标量预测值 y_hat

架构：
1. 线性投影层：n_features → d_model
2. 可学习位置编码
3. N 层 TransformerEncoderLayer
4. 取最后一个时间步的隐状态
5. LayerNorm + 线性输出头 → 1
"""

from __future__ import annotations

import torch
import torch.nn as nn


class TransformerPredictor(nn.Module):
    """
    Encoder-only Transformer 回归模型。

    参数
    ----
    n_features : int     输入特征数（如 8）
    d_model    : int     嵌入维度
    nhead      : int     多头注意力头数
    num_layers : int     Encoder 层数
    dim_ff     : int     前馈网络隐藏层维度
    dropout    : float   Dropout 比率
    max_len    : int     最大序列长度（用于位置编码）
    """

    def __init__(
        self,
        n_features: int,
        d_model: int = 64,
        nhead: int = 4,
        num_layers: int = 2,
        dim_ff: int = 128,
        dropout: float = 0.1,
        max_len: int = 512,
    ) -> None:
        super().__init__()

        # 输入投影：将原始特征映射到 d_model 维
        self.input_proj = nn.Linear(n_features, d_model)

        # 可学习位置编码（固定长度序列更简洁）
        self.pos_embed = nn.Parameter(
            torch.randn(1, max_len, d_model) * 0.02
        )

        # Transformer Encoder
        encoder_layer = nn.TransformerEncoderLayer(
            d_model=d_model,
            nhead=nhead,
            dim_feedforward=dim_ff,
            dropout=dropout,
            batch_first=True,        # 输入形状 (batch, seq, feat)
            activation="gelu",
        )
        self.transformer = nn.TransformerEncoder(
            encoder_layer, num_layers=num_layers
        )

        # 输出头：取最后时间步 → 标量预测
        self.head = nn.Sequential(
            nn.LayerNorm(d_model),
            nn.Linear(d_model, 1),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """
        前向传播。

        参数
        ----
        x : Tensor, shape (batch, seq_len, n_features)

        返回
        ----
        Tensor, shape (batch,)  — 预测值
        """
        batch_size, seq_len, _ = x.shape

        h = self.input_proj(x)                        # (B, L, d_model)
        h = h + self.pos_embed[:, :seq_len, :]        # 加位置编码
        h = self.transformer(h)                        # (B, L, d_model)
        h = h[:, -1, :]                                # 取最后一步
        return self.head(h).squeeze(-1)                # (B,)


__all__ = ["TransformerPredictor"]
