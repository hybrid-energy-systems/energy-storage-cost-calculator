#!/bin/sh
# Waits for the Pareto queue and the H2 dispatch queue, then runs the short
# H2 market study (~9 solves): reproduction check, sale at 3 €/kg on all sites,
# and the green rule without / with a 1 €/kg premium for CAISO and 50Hertz.
# Stops after the check if it does not reproduce the Pareto run.
cd "/Users/saber/Documents/Documents - Mac/energy-storage-cost-calculator"
PY=".venv/bin/python"
LOG="data/h2_market/run.log"
mkdir -p data/h2_market

while pgrep -f "queue_combined.sh|queue_2025_det.sh|queue_2025_stoch.sh|queue_h2_dispatch.sh|run_pareto.py|run_h2_dispatch.py" > /dev/null; do
  sleep 300
done

echo "=== start $(date)" >> "$LOG"
"$PY" -u run_h2_market.py check TenneT:2050 > data/h2_market/check.log 2>&1
cat data/h2_market/check.log >> "$LOG"
if grep -q "CHECK\|❌" data/h2_market/check.log || ! grep -q "reproduction" data/h2_market/check.log; then
  echo "=== STOPPED: reproduction check failed $(date)" >> "$LOG"
  exit 1
fi
"$PY" -u run_h2_market.py S1 all --h2-price 3 >> "$LOG" 2>&1
"$PY" -u run_h2_market.py S3 CAISO:2050 50Hertz:2050 --s-kg 0 >> "$LOG" 2>&1
"$PY" -u run_h2_market.py S3 CAISO:2050 50Hertz:2050 --s-kg 1 >> "$LOG" 2>&1
echo "=== H2 MARKET DONE $(date)" >> "$LOG"
