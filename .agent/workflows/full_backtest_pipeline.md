---
description: How to run the complete AI Backtest Lab pipeline from scratch
---

# Full Backtest Pipeline

## 1. Fetch Data
First, download historical data for the S&P 500 universe. This will fetch daily data and store it in your local SQLite database (`data/market.db`).

```bash
# Fetch data for all S&P 500 symbols (parallel download)
# This may take a few minutes.
python -m src.cli fetch --universe data/universe/sp500.csv --store sqlite --workers 10
```

## 2. Run Batch Backtest
Run a simple Moving Average Crossover strategy on all symbols to find the best performers.

```bash
# Run backtest on all symbols and save top 10 to results/top10.csv
python -m src.cli batch-backtest --universe data/universe/sp500.csv --top 10
```

## 3. Analyze Top Performers
Check the results in `results/top10.csv`. Pick a symbol (e.g., `CVNA.US`) to analyze in detail.

```bash
# View the top 10 results
type results/top10.csv
```

## 4. Detailed Single Backtest
Run a detailed backtest for a specific symbol to generate a visual report.

```bash
# Generate report for a specific symbol (e.g., CVNA.US)
# This creates a PNG chart and HTML report in reports/
python -m src.cli backtest --symbol CVNA.US --report
```

## 5. View Reports
Open the generated HTML report in your browser.
```bash
# Example (adjust filename based on your run)
start reports/CVNA.US_fast20_slow60.html
```
