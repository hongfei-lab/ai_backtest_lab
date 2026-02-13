"""
ml 包（Transformer 预测信号）
============================

本包实现基于 Transformer 的价格预测信号，包含：

- feature_eng ：特征工程（从 OHLCV 生成历史特征）
- label_eng   ：标签工程（未来 h 日对数收益率）
- db          ：ML 相关 SQLite 表操作
- dataset     ：PyTorch 时间序列滑动窗口 Dataset
- model       ：Encoder-Only Transformer 回归模型
- trainer     ：Walk-Forward 训练器
- evaluate    ：评估指标（MSE、Spearman IC、分位数组收益）
- config      ：超参数与路径常量

CLI 入口：
  python -m ml.make_features  生成特征
  python -m ml.make_labels    生成标签
  python -m ml.train          Walk-Forward 训练
  python -m ml.predict        批量预测并落库
"""
