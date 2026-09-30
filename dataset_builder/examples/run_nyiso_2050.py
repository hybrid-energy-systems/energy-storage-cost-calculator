"""
Dummy run: NYISO Cider Solar Farm, 2050 scenario + price files.

Mirrors experiment_runner.ipynb cell-for-cell (epsilon_min -> epsilon_max ->
augmented epsilon-constraint sweep), but overrides only the two data paths so
the rest of config.yaml is untouched.
"""
import sys, os, time
sys.path.insert(0, os.path.abspath("."))

import numpy as np
import pandas as pd
import yaml
from pyomo.environ import (
    Objective, SolverFactory, SolverStatus, TerminationCondition,
    minimize, value,
)

from src.loader import (
    load_and_process_scenario_data, load_price_data, load_technology_data_from_db,
)
from src.model import build_model

OUT = os.path.dirname(os.path.abspath(__file__))
SCEN = "data/dataset_v1/US/scenarios/scenarios_US_NYISO_cider_2050_scaled.csv"
PRICE = "data/dataset_v1/US/prices/prices_US_NYISO_cider_2050.csv"

config = yaml.safe_load(open("config.yaml", encoding="utf-8"))
num_steps = config["model_params"]["general"]["epsilon_steps"]

print(f"scenario : {SCEN}")
print(f"prices   : {PRICE}")
print(f"steps    : {num_steps}\n")

e_data, pi_data, scenarios = load_and_process_scenario_data(SCEN)
tech_data = load_technology_data_from_db(config["paths"]["tech_database"],
                                         config["experiment"]["technologies_to_optimize"])
lambda_d, lambda_up, lambda_dw = load_price_data(PRICE)

model = build_model(e_data, pi_data, scenarios, tech_data, config,
                    lambda_d, lambda_up, lambda_dw)

solver = SolverFactory(
    "gurobi", solver_io="nl",
    executable=os.path.abspath(
        ".venv/lib/python3.12/site-packages/ampl_module_gurobi/bin/gurobi"),
)
solver.options.update({"TimeLimit": 300, "MIPGap": 0.005})

# --- epsilon_min -----------------------------------------------------------
print("Finding epsilon_min (minimise Ccapex)...")
model.objective.deactivate()
model.temp_min_capex_obj = Objective(rule=lambda m: m.Ccapex, sense=minimize)
r = solver.solve(model, tee=False)
epsilon_min = value(model.Ccapex)
print(f"  epsilon_min = {epsilon_min:,.2f}  [{r.solver.termination_condition}]")
model.del_component(model.temp_min_capex_obj)
model.objective.activate()

# --- epsilon_max -----------------------------------------------------------
print("\nFinding epsilon_max (unconstrained net-profit solve)...")
t0 = time.time()
r = solver.solve(model, tee=False)
epsilon_max = value(model.Ccapex)
print(f"  net profit  = {value(model.objective):,.2f}")
print(f"  epsilon_max = {epsilon_max:,.2f}  [{r.solver.termination_condition}] "
      f"({time.time()-t0:.1f}s)")

# --- sweep -----------------------------------------------------------------
CAP = 1e-3
rows = []
print(f"\n--- Pareto sweep, {num_steps} steps ---")
for i, eps in enumerate(np.linspace(epsilon_min, epsilon_max, num_steps)):
    model.epsilon_capex.set_value(eps)
    res = solver.solve(model, tee=False, load_solutions=False)
    ok = (res.solver.status == SolverStatus.ok and
          res.solver.termination_condition in
          (TerminationCondition.optimal, TerminationCondition.feasible))
    if not ok:
        print(f"  {i+1:2d}/{num_steps} eps={eps:14,.0f}  INFEASIBLE "
              f"({res.solver.termination_condition})")
        continue
    model.solutions.load_from(res)
    slack = value(model.s_slack)
    net = value(model.objective) - value(model.augmentation_weight) * slack
    bat = [b for b in model.battery_options if value(model.z_cap_battery[b]) > CAP]
    h2 = [h for h in model.hydrogen_options if value(model.z_cap_h2[h]) > CAP]
    el = [e for e in model.electrolyzer_options if value(model.z_cap_el[e]) > CAP]
    fc = [f for f in model.fuel_cell_options if value(model.z_cap_fc[f]) > CAP]
    rows.append({
        "step": i + 1, "epsilon_capex": eps, "ccapex": value(model.Ccapex),
        "net_profit": net, "s_slack": slack,
        "battery_mwh": sum(value(model.z_cap_battery[b]) for b in model.battery_options),
        "h2_mwh": sum(value(model.z_cap_h2[h]) for h in model.hydrogen_options),
        "el_mw": sum(value(model.z_cap_el[e]) for e in model.electrolyzer_options),
        "fc_mw": sum(value(model.z_cap_fc[f]) for f in model.fuel_cell_options),
        "Battery": bat[0] if bat else "None", "Hydrogen": h2[0] if h2 else "None",
        "Electrolyzer": el[0] if el else "None", "FuelCell": fc[0] if fc else "None",
    })
    print(f"  {i+1:2d}/{num_steps} eps={eps:14,.0f}  net={net:16,.0f}  "
          f"capex={value(model.Ccapex):14,.0f}  "
          f"bat={rows[-1]['battery_mwh']:8.1f}MWh  h2={rows[-1]['h2_mwh']:9.1f}MWh")

df = pd.DataFrame(rows)
df.to_csv(os.path.join(OUT, "pareto_nyiso_cider_2050.csv"), index=False)
print(f"\nSaved {len(df)} points -> pareto_nyiso_cider_2050.csv")
