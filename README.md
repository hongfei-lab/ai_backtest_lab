ai_backtest_lab
================

这是一个面向**新手**的 Python 回测小项目，目标是：

- **抓取** 股票 / ETF 日线数据（使用 Stooq 提供的 CSV 接口）
- **存储** 到本地 SQLite 数据库
- **实现** 简单均线交叉回测引擎
- **输出** 回测指标、图表，以及可选的 `quantstats` HTML 报告

整个项目会逐步实现一系列 Milestone，每一步都尽量写清楚注释和使用方法，适合自学。

---

项目目录结构（初始版本）
------------------------

```text
ai_backtest_lab/
├─ README.md                # 项目说明（你正在看的文件）
├─ requirements.txt         # Python 依赖列表
├─ data/
│  ├─ raw/                  # 原始 CSV 数据（从 Stooq 下载）
│  ├─ market.db             # SQLite 数据库（后续创建）
│  └─ universe/             # 股票池（例如 S&P500 成分股列表）
├─ reports/                 # 回测图表、文本报告、HTML 报告
├─ src/
│  ├─ __init__.py
│  ├─ cli.py                # 命令行入口：python -m src.cli ...
│  ├─ data_downloader.py    # 数据下载与 CSV 处理（Milestone1）
│  ├─ db.py                 # SQLite 存储层（Milestone2）
│  ├─ backtest.py           # 简单回测引擎（Milestone3）
│  ├─ reporting.py          # 图表 & quantstats 报告（Milestone3/4）
│  └─ symbols.py            # 股票池（如 S&P500）获取与缓存（Milestone5）
└─ tests/
   ├─ __init__.py
   └─ test_placeholder.py   # 测试占位文件，后续可补充单元测试
```

安装依赖
--------

1. 建议使用 Python 3.10+。
2. 在项目根目录（`ai_backtest_lab`）下运行：

```bash
pip install -r requirements.txt
```

如果你使用的是 Windows PowerShell，可以这样：

```powershell
pip install -r requirements.txt
```

---

Milestone 1：从 Stooq 下载 CSV 并保存
------------------------------------

本 Milestone 的目标：

- 提供一个函数：`download_stooq_csv(symbol: str) -> pandas.DataFrame`
- 自动在 `data/raw/` 下创建 `{symbol}.csv` 文件
- 返回的 DataFrame 按日期**升序**（由早到晚）
- 提供一个 CLI 命令：

```bash
python -m src.cli fetch --symbols SPY.US --start 2015-01-01
```

其中：

- `--symbols`：一个或多个 Stooq 代码，例如 `SPY.US`、`AAPL.US`
- `--start`：开始日期，用于过滤数据，只保留该日期及之后的记录

### Stooq 链接格式说明

Stooq 的日线数据 CSV 链接类似：

- `https://stooq.com/q/d/l/?s=spy.us&i=d`

其中：

- `s=` 后面是 symbol，例如 `spy.us`（不区分大小写）
- `i=d` 表示日线（daily）

在代码里，我们会：

- 自动将 symbol 转为小写用于构造 URL
- 下载 CSV 到 `data/raw/{symbol}.csv`
- 使用 `pandas` 读取 CSV 并做一些基本清洗（日期列转为 `datetime`，按日期排序）

### 如何运行（Milestone1）

1. 确保已经安装依赖：

```bash
pip install -r requirements.txt
```

2. 在项目根目录运行（示例）：

```bash
python -m src.cli fetch --symbols SPY.US --start 2015-01-01
```

如果下载成功，你会在：

- `data/raw/SPY.US.csv` 中看到原始 CSV
- 终端会打印出简单的行数信息和日期范围

---

Milestone 2：SQLite 存储层
--------------------------

- 数据库文件：`data/market.db`（首次写入时自动创建）
- 表结构：`prices(symbol TEXT, date TEXT, open REAL, high REAL, low REAL, close REAL, volume REAL, PRIMARY KEY(symbol,date))`
- 函数：`upsert_prices(symbol, df)`、`load_prices(symbol, start=None, end=None)`

### 如何运行（Milestone2）

```bash
# 下载并存入 SQLite
python -m src.cli fetch --symbols SPY.US AAPL.US --store sqlite

# 预览库内数据
python -m src.cli show --symbol SPY.US --head 5
```

可选：`--start`、`--end` 用于 show 的日期范围。

---

Milestone 3：极简回测引擎（均线交叉）
------------------------------------

- 输入：DataFrame 需含 `date`、`close`
- 参数：`fast=20`，`slow=60`，`fee_bps=5`（单边手续费万分之 5）
- 逻辑：计算 fast/slow 均线 → fast 上穿 slow 为持多(1)、下穿为空仓(0) → **用昨日信号在今日收盘价成交**，避免未来函数；仓位变化时扣手续费
- 输出指标：`total_return`、`max_drawdown`、`win_rate`、`trades`
- 报告：`--report` 时在 `reports/` 下生成 PNG 净值图与 `*_summary.txt`

### 如何运行（Milestone3）

```bash
# 先确保有数据（若未执行过 fetch --store sqlite，请先执行）
python -m src.cli fetch --symbols SPY.US --store sqlite --start 2015-01-01

# 回测并输出报告到 reports/
python -m src.cli backtest --symbol SPY.US --start 2015-01-01 --fast 20 --slow 60 --report
```

成交方式说明：**昨日收盘得到信号，今日在收盘价执行**，不使用当日未来数据。

---

Milestone 4：quantstats HTML 报告（可选）
----------------------------------------

- 使用策略的**每日收益率序列**（pct change）调用 quantstats 生成 HTML 报告。
- 输出文件：`reports/{symbol}_fast{fast}_slow{slow}.html`
- 若 quantstats 缺失或报错，则**仅输出 PNG + summary.txt**，不中断流程。

### 如何打开 HTML 报告

在文件管理器中双击 `reports/SPY.US_fast20_slow60.html`，或用浏览器打开该路径即可。

---

Milestone 5：S&P500 股票池 & 批量回测
------------------------------------

- 从 Wikipedia 抓取 S&P 500 成分股（`pandas.read_html`），保存为 CSV；请求后做礼貌性延迟，避免频繁访问。
- 批量回测从 SQLite 读数据，需**先**把股票池里的标的批量拉取到库中。

### 如何运行（Milestone5）

```bash
# 1) 抓取 S&P500 成分股并保存
python -m src.cli universe --name sp500 --save data/universe/sp500.csv

# 2) 按股票池批量下载日线并写入 SQLite（使用 yfinance，默认 5 并发，稳定可用）
python -m src.cli fetch --universe data/universe/sp500.csv --store sqlite --start 2018-01-01
# 单标的仍用 Stooq；批量已改为雅虎财经，无需担心 Stooq 限流/SSL

# 3) 再跑批量回测
python -m src.cli batch-backtest --universe data/universe/sp500.csv --start 2018-01-01 --fast 20 --slow 60 --top 10
```

- 步骤 2 默认 10 线程并发，约 1 分钟内完成；失败标的会写入 `results/fetch_errors.log`。若 Stooq 限流可加 `--workers 1` 改为串行。

- 输出：`results/top10.csv`（按 total_return 降序的前 N 名）、`results/batch_backtest_errors.log`（失败 ticker 及错误信息，不中断整体流程）。

---

Milestone ML：Transformer 预测信号
-----------------------------------

在均线交叉策略的基础上，新增基于 **Encoder-Only Transformer** 的预测信号模块，支持 Walk-Forward 评估。

### 核心思路

1. 从 OHLCV 生成 **8 个技术特征**（仅使用历史数据，无未来泄漏）
2. 标签为未来 5 个交易日的对数收益率：`y_t = log(close_{t+5} / close_t)`
3. Transformer 模型输入过去 120 天的特征序列，输出预测值 `y_hat`
4. **过滤器策略**：仅当 MA 做多 **且** `y_hat > 阈值` 时才持仓

### 新增文件结构

```text
ml/
├── __init__.py          # 包说明
├── config.py            # 超参数与路径常量
├── feature_eng.py       # 特征工程
├── label_eng.py         # 标签工程
├── db.py                # features / labels / predictions 表操作
├── dataset.py           # PyTorch 时间序列 Dataset
├── model.py             # Transformer 模型定义
├── trainer.py           # Walk-Forward 训练器
├── evaluate.py          # 评估指标（MSE、IC、分位数）
├── make_features.py     # CLI: 生成特征
├── make_labels.py       # CLI: 生成标签
├── train.py             # CLI: 训练
└── predict.py           # CLI: 预测
```

### 完整命令示例（从数据到回测）

```bash
# 0) 安装新依赖
pip install -r requirements.txt

# 1) 确保数据已在 SQLite（假设已有 SPY.US 数据，否则先 fetch）
python -m src.cli fetch --symbols SPY.US --store sqlite --start 2014-01-01

# 2) 生成特征
python -m ml.make_features --symbols SPY.US --start 2014-01-01

# 3) 生成标签（前瞻 5 日收益率）
python -m ml.make_labels --symbols SPY.US --horizon 5

# 4) Walk-Forward 训练（固定模式）
python -m ml.train --symbols SPY.US --walk_forward fixed \
    --train_start 2014-01-01 --train_end 2020-12-31 \
    --valid_start 2021-01-01 --valid_end 2021-12-31 \
    --test_start 2022-01-01 --test_end 2025-12-31 \
    --seed 42

# 4b) 或者使用滚动模式（每 3 个月重训）
python -m ml.train --symbols SPY.US --walk_forward rolling \
    --test_start 2022-01-01 --test_end 2025-12-31 \
    --train_years 6 --valid_months 12 --retrain_months 3

# 5) （可选）使用训练好的模型对新日期范围做预测
python -m ml.predict --symbols SPY.US --start 2022-01-01 --end 2025-12-31

# 6) 运行「均线 + Transformer 过滤」回测
python -m src.cli backtest --symbol SPY.US --start 2022-01-01 \
    --strategy ma_xformer_filter --fast 20 --slow 60 --report

# 6b) 连续仓位模式
python -m src.cli backtest --symbol SPY.US --start 2022-01-01 \
    --strategy ma_xformer_filter --sizing continuous --sizing_k 0.01 --report
```

### 训练输出

- 模型权重：`models/{version}/fold_{id}/model.pt`
- Scaler：`models/{version}/fold_{id}/scaler.pkl`
- 训练配置：`models/{version}/config.json`
- 测试集评估：MSE、Spearman IC、分位数组收益（终端输出）
- 预测落库：`predictions(symbol, date, horizon, y_hat, model_version)` 表

### 运行单元测试

```bash
pip install pytest
pytest tests/ -v
```

测试覆盖：
- 特征无未来泄漏
- 标签对齐正确
- 回测信号 t 日产生、t+1 日执行

