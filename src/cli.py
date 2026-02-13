"""
命令行入口
==========

本模块提供统一的命令行接口，支持以下子命令（会随着 Milestone 增加）：

- `fetch`：从 Stooq 下载数据，并可按开始日期过滤
- `show`：从 SQLite 中读取数据并预览（后续 Milestone2）
- `backtest`：运行简单均线交叉回测（后续 Milestone3）
- `universe` / `batch-backtest`：股票池与批量回测（后续 Milestone5）

使用方式（在项目根目录）：

```bash
python -m src.cli fetch --symbols SPY.US --start 2015-01-01
```

对新手说明：

- 我们使用标准库中的 `argparse` 来解析命令行参数；
- `python -m src.cli` 表示“以模块的形式运行 `src/cli.py`”；
- CLI 的入口函数是 `main()`，在文件末尾的 `if __name__ == "__main__":` 中被调用。
"""

from __future__ import annotations

import argparse
import sys
import time
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path
from typing import Iterable, List, Optional, Tuple

import pandas as pd

from .data_downloader import (
    StooqDownloadError,
    download_stooq_csv,
    download_yfinance,
    filter_by_start_date,
)
from .backtest import compute_ma_signal, run_backtest, run_backtest_with_signal
from .db import load_prices, upsert_prices
from .reporting import plot_equity_curve, save_quantstats_html, write_summary_txt
from .symbols import fetch_sp500_symbols, load_universe, save_universe


def _add_fetch_subparser(subparsers: argparse._SubParsersAction) -> None:
    """
    为主解析器添加 `fetch` 子命令。

    示例：
    - python -m src.cli fetch --symbols SPY.US --start 2015-01-01
    """
    parser_fetch = subparsers.add_parser(
        "fetch",
        help="从 Stooq 下载一个或多个 symbol 的日线数据，并保存为 CSV",
    )
    parser_fetch.add_argument(
        "--symbols",
        nargs="*",
        default=None,
        help="一个或多个 Stooq 代码，例如：SPY.US AAPL.US；与 --universe 二选一",
    )
    parser_fetch.add_argument(
        "--universe",
        type=str,
        default=None,
        help="股票池 CSV 路径，从该文件读取 symbol 列表批量下载；与 --symbols 二选一",
    )
    parser_fetch.add_argument(
        "--start",
        type=str,
        default=None,
        help="开始日期，格式 YYYY-MM-DD；仅保留该日期及之后的数据",
    )
    parser_fetch.add_argument(
        "--store",
        choices=["csv", "sqlite"],
        default="csv",
        help="数据保存方式；批量拉取时建议使用 sqlite",
    )
    parser_fetch.add_argument(
        "--workers",
        type=int,
        default=5,
        metavar="N",
        help="仅 --universe 时有效：并发下载线程数，默认 5；若遇 SSL/限流请用 --workers 1",
    )
    parser_fetch.set_defaults(func=handle_fetch_command)


def _add_show_subparser(subparsers: argparse._SubParsersAction) -> None:
    """添加 show 子命令：从 SQLite 读取并预览数据。"""
    parser_show = subparsers.add_parser(
        "show",
        help="从 SQLite 中读取指定 symbol 的日线数据并预览前若干行",
    )
    parser_show.add_argument(
        "--symbol",
        type=str,
        required=True,
        help="标的代码，例如 SPY.US",
    )
    parser_show.add_argument(
        "--head",
        type=int,
        default=5,
        help="显示前 N 行，默认 5",
    )
    parser_show.add_argument(
        "--start",
        type=str,
        default=None,
        help="开始日期 YYYY-MM-DD，可选",
    )
    parser_show.add_argument(
        "--end",
        type=str,
        default=None,
        help="结束日期 YYYY-MM-DD，可选",
    )
    parser_show.set_defaults(func=handle_show_command)


def _add_backtest_subparser(subparsers: argparse._SubParsersAction) -> None:
    """添加 backtest 子命令：从 SQLite 读数据并运行均线交叉回测，可选输出报告。"""
    parser_bt = subparsers.add_parser(
        "backtest",
        help="对指定 symbol 运行均线交叉回测，可选生成 PNG 与 summary.txt",
    )
    parser_bt.add_argument("--symbol", type=str, required=True, help="标的代码，例如 SPY.US")
    parser_bt.add_argument(
        "--start",
        type=str,
        default=None,
        help="回测开始日期 YYYY-MM-DD，不填则用库内最早数据",
    )
    parser_bt.add_argument("--fast", type=int, default=20, help="快线周期，默认 20")
    parser_bt.add_argument("--slow", type=int, default=60, help="慢线周期，默认 60")
    parser_bt.add_argument(
        "--report",
        action="store_true",
        help="若指定，则在 reports/ 下输出 PNG 和 summary.txt",
    )
    # ── Transformer 过滤策略参数（Milestone ML） ──
    parser_bt.add_argument(
        "--strategy",
        choices=["ma", "ma_xformer_filter"],
        default="ma",
        help="策略类型：ma=纯均线交叉（默认），ma_xformer_filter=均线+Transformer 过滤",
    )
    parser_bt.add_argument(
        "--threshold",
        type=float,
        default=0.0,
        help="Transformer 预测阈值（仅 ma_xformer_filter 使用），y_hat>thr 才持仓",
    )
    parser_bt.add_argument(
        "--model_version",
        type=str,
        default=None,
        help="模型版本，不指定则自动选择最新",
    )
    parser_bt.add_argument(
        "--sizing",
        choices=["binary", "continuous"],
        default="binary",
        help="仓位模式：binary=0/1（默认），continuous=连续仓位",
    )
    parser_bt.add_argument(
        "--sizing_k",
        type=float,
        default=0.01,
        help="连续仓位缩放因子：position=clip(y_hat/k, 0, 1)，默认 0.01",
    )
    parser_bt.set_defaults(func=handle_backtest_command)


def _add_universe_subparser(subparsers: argparse._SubParsersAction) -> None:
    """添加 universe 子命令：抓取 S&P500 等成分股列表并保存为 CSV。"""
    parser_uv = subparsers.add_parser(
        "universe",
        help="从 Wikipedia 抓取 S&P500 成分股列表并保存为 CSV",
    )
    parser_uv.add_argument(
        "--name",
        type=str,
        default="sp500",
        help="股票池名称，用于提示，默认 sp500",
    )
    parser_uv.add_argument(
        "--save",
        type=str,
        required=True,
        help="保存路径，例如 data/universe/sp500.csv",
    )
    parser_uv.set_defaults(func=handle_universe_command)


def _add_batch_backtest_subparser(subparsers: argparse._SubParsersAction) -> None:
    """添加 batch-backtest 子命令：对股票池中每个 symbol 回测，输出 top N 结果与错误日志。"""
    parser_bb = subparsers.add_parser(
        "batch-backtest",
        help="对股票池 CSV 中的每个 symbol 运行回测，输出按 total_return 排序的 top N 到 results/top10.csv",
    )
    parser_bb.add_argument(
        "--universe",
        type=str,
        required=True,
        help="股票池 CSV 路径，如 data/universe/sp500.csv",
    )
    parser_bb.add_argument(
        "--start",
        type=str,
        default=None,
        help="回测开始日期 YYYY-MM-DD",
    )
    parser_bb.add_argument("--fast", type=int, default=20, help="快线周期")
    parser_bb.add_argument("--slow", type=int, default=60, help="慢线周期")
    parser_bb.add_argument(
        "--top",
        type=int,
        default=10,
        help="输出前 N 名到 results/top10.csv，默认 10",
    )
    parser_bb.set_defaults(func=handle_batch_backtest_command)


def build_arg_parser() -> argparse.ArgumentParser:
    """
    构建顶层命令行解析器。

    这里集中定义所有命令和参数，便于后期维护和扩展。
    """
    parser = argparse.ArgumentParser(
        prog="python -m src.cli",
        description="一个面向学习用途的极简量化回测小工具。",
    )

    subparsers = parser.add_subparsers(
        title="子命令",
        dest="command",
        required=True,
    )

    _add_fetch_subparser(subparsers)
    _add_show_subparser(subparsers)
    _add_backtest_subparser(subparsers)
    _add_universe_subparser(subparsers)
    _add_batch_backtest_subparser(subparsers)

    return parser


def _fetch_one_symbol(
    symbol: str,
    start: Optional[str],
    source: str,
) -> Tuple[str, Optional[str], Optional[pd.DataFrame]]:
    """
    单个 symbol 的下载+过滤，不写库。返回 (symbol, None, df) 成功，(symbol, error_msg, None) 失败。
    source: "yfinance" 使用雅虎财经（批量推荐），"stooq" 使用 Stooq。
    """
    try:
        if source == "yfinance":
            df = download_yfinance(symbol, start)
        else:
            df = download_stooq_csv(symbol)
            df = filter_by_start_date(df, start)
    except StooqDownloadError as exc:
        return (symbol, str(exc), None)
    if df.empty:
        return (symbol, "指定开始日期之后无数据", None)
    return (symbol, None, df)


def handle_fetch_command(args: argparse.Namespace) -> None:
    """
    处理 `fetch` 子命令的逻辑。
    支持 --symbols 或 --universe。--universe 时可加 --workers N 并发下载（默认 10）；workers=1 时串行且每次 sleep(1)。
    """
    start: Optional[str] = args.start
    store: str = args.store
    use_universe: bool = bool(getattr(args, "universe", None))
    workers: int = max(1, getattr(args, "workers", 1))

    if use_universe:
        path = Path(args.universe)
        if not path.exists():
            print(f"[错误] 股票池文件不存在：{path}", file=sys.stderr)
            return
        try:
            symbols = load_universe(path)
        except Exception as exc:
            print(f"[错误] 读取股票池失败：{exc}", file=sys.stderr)
            return
        if not symbols:
            print("[错误] 股票池为空。", file=sys.stderr)
            return
    else:
        symbols = args.symbols or []
        if not symbols:
            print("[错误] 请指定 --symbols 或 --universe。", file=sys.stderr)
            return

    Path("results").mkdir(parents=True, exist_ok=True)
    errors: List[str] = []
    total = len(symbols)
    ok_count = 0

    # 批量（--universe）默认用 yfinance，避免 Stooq 限流/SSL；单标的仍用 Stooq
    source = "yfinance" if use_universe else "stooq"

    if use_universe and workers > 1:
        # 多线程只做下载；入库在主线程串行，避免 SQLite "readonly database" / 锁
        print(f"[批量] 共 {total} 个标的，{workers} 个并发（yfinance），主线程写入 SQLite ...")
        done = 0
        with ThreadPoolExecutor(max_workers=workers) as executor:
            futures = {executor.submit(_fetch_one_symbol, sym, start, source): sym for sym in symbols}
            results: List[Tuple[str, Optional[str], Optional[pd.DataFrame]]] = []
            for future in as_completed(futures):
                results.append(future.result())
                done += 1
                print(f"\r  下载进度 {done}/{total}", end="", flush=True)
        print()
        # 主线程串行写入 SQLite（仅 store=sqlite 时）；csv 已在 download 时写入 data/raw
        for sym, err, df in results:
            if err is not None:
                errors.append(f"{sym}: {err}")
                continue
            if store == "sqlite":
                try:
                    upsert_prices(sym, df)
                    ok_count += 1
                except Exception as exc:
                    errors.append(f"{sym}: {exc}")
            else:
                ok_count += 1
        print(f"[完成] 成功 {ok_count}/{total}，失败 {len(errors)} 个。")
        if errors:
            err_path = Path("results") / "fetch_errors.log"
            err_path.write_text("\n".join(errors), encoding="utf-8")
            print(f"[提示] 失败列表已写入 {err_path}", file=sys.stderr)
        return

    # 串行（单标的列表 或 universe 且 workers=1）
    for i, symbol in enumerate(symbols, 1):
        if use_universe:
            print(f"[{i}/{total}] {symbol} ...", end=" ", flush=True)
        else:
            print(f"=== 处理 symbol: {symbol} ===")
        try:
            if source == "yfinance":
                df = download_yfinance(symbol, start)
            else:
                df = download_stooq_csv(symbol)
                df = filter_by_start_date(df, start)
        except StooqDownloadError as exc:
            # 如果是 Stooq 失败且当前不是 yfinance，尝试自动 fallback
            if source != "yfinance":
                if use_universe:
                    print("RETRY(yf)", end=" ", flush=True)
                else:
                    print(f"[提示] Stooq 失败 ({exc})，尝试自动切换到 yfinance...")
                
                try:
                    df = download_yfinance(symbol, start)
                    # 成功后跳过后续的错误处理，继续处理数据
                    # 注意：这里需要复制下面成功的逻辑，或者重构。
                    # 为简便起见，直接在这里处理并 continue
                    df_filtered = filter_by_start_date(df, start)
                    if df_filtered.empty:
                        # ... empty handling ...
                        errors.append(f"{symbol}: 指定开始日期之后无数据 (from yfinance)")
                        if use_universe: print("SKIP(empty)", flush=True)
                        else: print(f"[提示] {symbol} (yfinance) 在指定开始日期之后没有数据。")
                        continue
                        
                    if store == "sqlite":
                        try:
                            upsert_prices(symbol, df_filtered)
                        except ValueError as exc_db:
                            errors.append(f"{symbol}: {exc_db}")
                            if use_universe: print("FAIL(db)", flush=True)
                            else: print(f"[错误] 写入 SQLite 失败：{exc_db}", file=sys.stderr)
                            continue
                            
                    ok_count += 1
                    if use_universe: print("OK", flush=True)
                    else:
                        print(f"[完成] {symbol} (via yfinance) 有效数据行数：{len(df_filtered)}")
                        if store == "sqlite": print(f"[存储] 已写入 SQLite：{len(df_filtered)} 行。")
                    continue
                    
                except Exception as exc_yf:
                    # fallback 也失败，记录原始错误和 fallback 错误
                    msg = f"{symbol}: Stooq failed ({exc}), yfinance failed ({exc_yf})"
            else:
                msg = f"{symbol}: {exc}"
            
            errors.append(msg)
            if use_universe:
                print("FAIL", flush=True)
            else:
                print(f"[错误] 下载失败：{msg}", file=sys.stderr)
            if use_universe:
                time.sleep(1)
            continue

        df_filtered = filter_by_start_date(df, start)
        if df_filtered.empty:
            errors.append(f"{symbol}: 指定开始日期之后无数据")
            if use_universe:
                print("SKIP(empty)", flush=True)
            else:
                print(f"[提示] {symbol} 在指定开始日期之后没有数据。")
            if use_universe:
                time.sleep(1)
            continue

        if store == "sqlite":
            try:
                upsert_prices(symbol, df_filtered)
            except ValueError as exc:
                errors.append(f"{symbol}: {exc}")
                if use_universe:
                    print("FAIL(db)", flush=True)
                else:
                    print(f"[错误] 写入 SQLite 失败：{exc}", file=sys.stderr)
                if use_universe:
                    time.sleep(1)
                continue

        ok_count += 1
        if use_universe:
            print("OK", flush=True)
        else:
            first_date = df_filtered["date"].iloc[0].date()
            last_date = df_filtered["date"].iloc[-1].date()
            print(
                f"[完成] {symbol} 有效数据行数：{len(df_filtered)}，"
                f"日期范围：{first_date} ~ {last_date}"
            )
            if store == "sqlite":
                print(f"[存储] 已写入 SQLite：{len(df_filtered)} 行。")

        if use_universe:
            time.sleep(1)

    if use_universe:
        print(f"[完成] 成功 {ok_count}/{total}，失败 {len(errors)} 个。")
        if errors:
            err_path = Path("results") / "fetch_errors.log"
            err_path.write_text("\n".join(errors), encoding="utf-8")
            print(f"[提示] 失败列表已写入 {err_path}", file=sys.stderr)


def handle_show_command(args: argparse.Namespace) -> None:
    """从 SQLite 读取 symbol 数据并打印前 head 行。"""
    symbol: str = args.symbol
    head: int = args.head
    start: Optional[str] = args.start
    end: Optional[str] = args.end

    try:
        df = load_prices(symbol, start=start, end=end)
    except Exception as exc:
        print(f"[错误] 读取 {symbol} 失败：{exc}", file=sys.stderr)
        return

    if df.empty:
        print(f"[提示] 未找到 {symbol} 在指定日期范围内的数据。请先执行 fetch --store sqlite。")
        return

    print(f"=== {symbol} 共 {len(df)} 行，显示前 {head} 行 ===")
    print(df.head(head).to_string())


def handle_backtest_command(args: argparse.Namespace) -> None:
    """从 SQLite 加载数据，运行回测，打印指标；若 --report 则写 reports/。"""
    symbol: str = args.symbol
    start: Optional[str] = args.start
    fast: int = args.fast
    slow: int = args.slow
    do_report: bool = args.report
    strategy: str = getattr(args, "strategy", "ma")

    try:
        df = load_prices(symbol, start=start)
    except Exception as exc:
        print(f"[错误] 读取 {symbol} 失败：{exc}", file=sys.stderr)
        return

    if df.empty or len(df) < args.slow:
        print(
            f"[错误] {symbol} 数据不足或为空（需要至少 {args.slow} 根 K 线）。请先 fetch --store sqlite。",
            file=sys.stderr,
        )
        return

    # ── 策略分支 ──
    if strategy == "ma":
        result = run_backtest(df, fast=fast, slow=slow, fee_bps=5.0)
    elif strategy == "ma_xformer_filter":
        # 加载 Transformer 预测
        try:
            from ml.db import load_predictions as load_ml_predictions
        except ImportError:
            print("[错误] 无法导入 ml 包，请确认 ml/ 目录存在。", file=sys.stderr)
            return

        model_version = getattr(args, "model_version", None)
        preds_df = load_ml_predictions(symbol, start=start, model_version=model_version)
        if preds_df.empty:
            print(
                f"[错误] 未找到 {symbol} 的 Transformer 预测数据。"
                " 请先运行 python -m ml.train 或 python -m ml.predict。",
                file=sys.stderr,
            )
            return

        # 计算 MA 信号
        ma_signal = compute_ma_signal(df, fast=fast, slow=slow)

        # 对齐 Transformer 预测
        preds_series = preds_df.set_index("date")["y_hat"]
        preds_series.index = pd.to_datetime(preds_series.index)
        preds_aligned = preds_series.reindex(ma_signal.index)

        # 组合信号
        threshold = getattr(args, "threshold", 0.0)
        sizing = getattr(args, "sizing", "binary")
        sizing_k = getattr(args, "sizing_k", 0.01)

        import numpy as _np

        if sizing == "binary":
            combined = ((ma_signal == 1) & (preds_aligned > threshold)).astype(float)
        else:
            combined = ma_signal.astype(float) * (preds_aligned / sizing_k).clip(0, 1)
        combined = combined.fillna(0)

        result = run_backtest_with_signal(df, combined, fee_bps=5.0)
    else:
        print(f"[错误] 未知策略: {strategy}", file=sys.stderr)
        return

    strategy_label = "MA Cross" if strategy == "ma" else "MA + Transformer Filter"
    print(f"=== 回测结果 {symbol} [{strategy_label}] (fast={fast}, slow={slow}) ===")
    print(f"总收益率 (total_return): {result['total_return']:.4f} ({result['total_return']*100:.2f}%)")
    print(f"最大回撤 (max_drawdown): {result['max_drawdown']:.4f} ({result['max_drawdown']*100:.2f}%)")
    print(f"胜率 (win_rate): {result['win_rate']:.4f} ({result['win_rate']*100:.2f}%)")
    print(f"交易次数 (trades): {result['trades']}")

    if do_report:
        png_path = plot_equity_curve(result, symbol, fast, slow)
        txt_path = write_summary_txt(result, symbol, fast, slow)
        print(f"[报告] 已保存图表: {png_path}")
        print(f"[报告] 已保存摘要: {txt_path}")
        html_path = save_quantstats_html(
            result["daily_returns"], symbol, fast, slow
        )
        if html_path is not None:
            print(f"[报告] 已保存 quantstats HTML: {html_path}（用浏览器打开即可）")
        else:
            print(
                "[提示] quantstats HTML 未生成（依赖缺失或报错），仅保留 PNG 与 summary.txt。"
                " reports/ 下若有同名 .html 为旧版，可删除或忽略。",
                file=sys.stderr,
            )


def handle_universe_command(args: argparse.Namespace) -> None:
    """从 Wikipedia 抓取 S&P500 成分股并保存到指定 CSV。"""
    name: str = args.name
    save_path: Path = Path(args.save)

    print(f"=== 抓取 {name} 成分股列表 ===")
    try:
        df = fetch_sp500_symbols()
    except Exception as exc:
        print(f"[错误] 抓取失败：{exc}", file=sys.stderr)
        return

    try:
        path = save_universe(df, save_path)
        print(f"[完成] 已保存 {len(df)} 个成分股到 {path}")
    except ValueError as exc:
        print(f"[错误] 保存失败：{exc}", file=sys.stderr)


def handle_batch_backtest_command(args: argparse.Namespace) -> None:
    """对股票池中每个 symbol 回测，按 total_return 排序输出 top N，失败项写入错误日志。"""
    universe_path: Path = Path(args.universe)
    start: Optional[str] = args.start
    fast: int = args.fast
    slow: int = args.slow
    top: int = args.top

    if not universe_path.exists():
        print(f"[错误] 股票池文件不存在：{universe_path}", file=sys.stderr)
        return

    try:
        symbols = load_universe(universe_path)
    except Exception as exc:
        print(f"[错误] 读取股票池失败：{exc}", file=sys.stderr)
        return

    if not symbols:
        print("[错误] 股票池为空。", file=sys.stderr)
        return

    results_dir = Path("results")
    results_dir.mkdir(parents=True, exist_ok=True)
    error_log_path = results_dir / "batch_backtest_errors.log"
    # 每次运行前清除旧错误日志，避免混淆
    if error_log_path.exists():
        error_log_path.unlink()
    out_csv_path = results_dir / "top10.csv"

    rows: List[dict] = []
    errors: List[str] = []

    for symbol in symbols:
        try:
            df = load_prices(symbol, start=start)
            if df.empty or len(df) < slow:
                errors.append(f"{symbol}: 数据不足或为空（需要至少 {slow} 根 K 线）")
                continue
            result = run_backtest(df, fast=fast, slow=slow, fee_bps=5.0)
            rows.append({
                "symbol": symbol,
                "total_return": result["total_return"],
                "max_drawdown": result["max_drawdown"],
                "win_rate": result["win_rate"],
                "trades": result["trades"],
            })
        except Exception as exc:
            errors.append(f"{symbol}: {exc}")

    if errors:
        error_log_path.write_text("\n".join(errors), encoding="utf-8")
        print(f"[提示] {len(errors)} 个标的失败，错误已写入 {error_log_path}", file=sys.stderr)

    if not rows:
        print("[错误] 没有成功回测的标的。请先 fetch --store sqlite 拉取数据。", file=sys.stderr)
        return

    result_df = pd.DataFrame(rows)
    result_df = result_df.sort_values("total_return", ascending=False).reset_index(drop=True)
    top_df = result_df.head(top)
    top_df.to_csv(out_csv_path, index=False, encoding="utf-8")
    print(f"[完成] 已按 total_return 排序，前 {top} 名已保存到 {out_csv_path}")


def main(argv: Optional[Iterable[str]] = None) -> int:
    """
    CLI 入口函数。

    参数
    ----
    argv : Iterable[str] | None
        传入的参数列表。默认值为 None 时，使用 `sys.argv[1:]`。

    返回
    ----
    int
        进程退出码。0 表示成功，非 0 表示出现错误。
    """
    parser = build_arg_parser()
    args = parser.parse_args(list(argv) if argv is not None else None)

    if not hasattr(args, "func"):
        # 按理说不会发生，因为我们为所有子命令设置了 func
        parser.print_help()
        return 1

    # 调用对应子命令的处理函数
    args.func(args)
    return 0


if __name__ == "__main__":
    # 仅当直接执行 `python src/cli.py` 或 `python -m src.cli` 时才会运行这里
    raise SystemExit(main())

