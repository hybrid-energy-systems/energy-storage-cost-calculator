#!/bin/sh
# Waits for the Pareto queue (final_v1, then the 2025 deterministic and
# stochastic runs) to finish, then re-solves the max-profit designs for F5 and
# table T2 (all sites x 2025/2030/2040/2050) and draws F5.
cd "/Users/saber/Documents/Documents - Mac/energy-storage-cost-calculator"
PY=".venv/bin/python"
LOG="data/h2_dispatch/run.log"
mkdir -p data/h2_dispatch

while pgrep -f "queue_combined.sh|queue_2025_det.sh|queue_2025_stoch.sh|run_pareto.py" > /dev/null; do
  sleep 300
done

echo "=== start $(date)" >> "$LOG"
"$PY" -u run_h2_dispatch.py all >> "$LOG" 2>&1
"$PY" -u plot_f5_h2_operation.py >> "$LOG" 2>&1
echo "=== H2 DISPATCH DONE $(date)" >> "$LOG"
