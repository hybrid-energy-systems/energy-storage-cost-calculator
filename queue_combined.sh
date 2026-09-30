#!/bin/sh
# Wait for the running cavern campaign, then run the combined tank+cavern
# campaign for v2 and then v1: 4 sites x 3 years each, 20 points, gap 1e-3.
SP=/private/tmp/claude-501/-Users-saber-Documents-Documents---Mac-energy-storage-cost-calculator/b15f4055-401b-4bfc-a2bf-d88ba150a661/scratchpad
PY="/Users/saber/Documents/Documents - Mac/energy-storage-cost-calculator/.venv/bin/python"
cd "/Users/saber/Documents/Documents - Mac/esc-new-tech-dataset"

while pgrep -f "CAISO_cavern" > /dev/null; do sleep 120; done

TARGETS="50Hertz:2030 50Hertz:2040 50Hertz:2050 TenneT:2030 TenneT:2040 TenneT:2050 CAISO:2030 CAISO:2040 CAISO:2050 NYISO:2030 NYISO:2040 NYISO:2050"
COMMON="--tech-data Vsa5 --config config_Vsa5_kin.yaml --h2-case both --mip-gap 1e-3 --time-limit 1200 --steps 20"

"$PY" -u run_pareto.py $COMMON --data-version v2 --out-root pareto_runs_final_v2 $TARGETS > $SP/final_v2.log 2>&1
"$PY" -u run_pareto.py $COMMON --data-version v1 --out-root pareto_runs_final_v1 $TARGETS > $SP/final_v1.log 2>&1
echo "ALL DONE"
