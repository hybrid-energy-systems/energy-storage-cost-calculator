#!/bin/sh
# Final market-study runs for the paper: S3 under the corrected green rule (all
# sites, 2050, premium 0 and 1 EUR/kg), free mode (floors kept) for all sites
# and years, and free mode without floors for 2050.
cd "/Users/saber/Documents/Documents - Mac/energy-storage-cost-calculator"
PY=".venv/bin/python"
LOG="data/h2_market/run_final.log"
echo "=== start $(date)" >> "$LOG"
"$PY" -u run_h2_market.py S3 all --s-kg 0 >> "$LOG" 2>&1
"$PY" -u run_h2_market.py S3 all --s-kg 1 >> "$LOG" 2>&1
"$PY" -u run_h2_market.py free 50Hertz:2025 TenneT:2025 CAISO:2025 NYISO:2025 \
    50Hertz:2030 TenneT:2030 CAISO:2030 NYISO:2030 50Hertz:2040 TenneT:2040 CAISO:2040 NYISO:2040 \
    50Hertz:2050 TenneT:2050 CAISO:2050 NYISO:2050 >> "$LOG" 2>&1
"$PY" -u run_h2_market.py free0 all >> "$LOG" 2>&1
echo "=== MARKET FINAL DONE $(date)" >> "$LOG"
