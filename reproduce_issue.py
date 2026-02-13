
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import pandas as pd
import quantstats as qs
from src.db import load_prices
from src.backtest import run_backtest

# Load data
df = load_prices("SPY.US")
if df.empty:
    print("No data for SPY.US")
    exit(1)

# Run backtest
res = run_backtest(df, fast=20, slow=60)
returns = res["daily_returns"]

# Try to fix layout
# plt.rcParams['figure.figsize'] = (10, 6) # Test this
# plt.rcParams['font.size'] = 8

output_file = "test_report.html"
print(f"Generating {output_file}...")

try:
    qs.reports.html(returns, benchmark=None, output=output_file, title="Test Report")
    print("Done.")
except Exception as e:
    print(f"Error: {e}")
