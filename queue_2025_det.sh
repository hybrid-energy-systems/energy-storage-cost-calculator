#!/bin/sh
# Waits for the combined v2+v1 campaign (queue_combined.sh runs both in
# sequence), then runs the deterministic 2025 base case for all four sites.
SP=/private/tmp/claude-501/-Users-saber-Documents-Documents---Mac-energy-storage-cost-calculator/b15f4055-401b-4bfc-a2bf-d88ba150a661/scratchpad
PY="/Users/saber/Documents/Documents - Mac/energy-storage-cost-calculator/.venv/bin/python"
cd "/Users/saber/Documents/Documents - Mac/esc-new-tech-dataset"

while pgrep -f queue_combined.sh > /dev/null; do sleep 120; done

"$PY" -u run_pareto.py \
  --tech-data Vsa5 --config config_Vsa5_kin.yaml \
  --data-version v2 --dataset-tag 2025_deterministic \
  --h2-case both --mip-gap 1e-3 --time-limit 1200 --steps 20 \
  --out-root pareto_runs_2025_deterministic \
  50Hertz:2025 TenneT:2025 CAISO:2025 NYISO:2025 > $SP/run_2025_det.log 2>&1
echo "2025 DETERMINISTIC DONE"
