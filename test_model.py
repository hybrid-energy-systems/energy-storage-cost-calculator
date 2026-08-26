from src.loader import load_technology_data_from_db, load_and_process_scenario_data, load_price_data
from src.model import build_model
from pyomo.environ import SolverFactory, value, TerminationCondition
import yaml

# --- 1. Load config and data ---
with open('config.yaml') as f:
    config = yaml.safe_load(f)

tech_data = load_technology_data_from_db(
    config['paths']['tech_database'],
    config['experiment']['technologies_to_optimize']
)
e_data, pi_data, scenarios = load_and_process_scenario_data(config['paths']['scenario_data'])
lambda_d_data, lambda_up_data, lambda_dw_data = load_price_data(config['paths']['price_data'])

# --- 2. Build the model ---
print("\n--- Building model ---")
model = build_model(e_data, pi_data, scenarios, tech_data, config, lambda_d_data, lambda_up_data, lambda_dw_data)

# --- 3. Solve with an effectively unconstrained CAPEX bound ---
# (epsilon_capex defaults to 1e9 inside build_model, which is already
#  loose enough to be non-binding — this first test finds the unconstrained
#  net-profit optimum, i.e. what would become epsilon_max in the sweep.)
print("\n--- Solving (unconstrained CAPEX) ---")
solver = SolverFactory('gurobi_direct')
solver.options['TimeLimit'] = 300
solver.options['MIPGap'] = 0.001
result = solver.solve(model, tee=True)

# --- 4. Report results ---
print("\n" + "=" * 60)
print("SOLVER STATUS:", result.solver.status)
print("TERMINATION CONDITION:", result.solver.termination_condition)
print("=" * 60)

if result.solver.termination_condition in (TerminationCondition.optimal, TerminationCondition.feasible):
    print(f"\nNet Profit (objective): {value(model.objective):,.2f} EUR/yr")
    print(f"Annualised CAPEX (Ccapex): {value(model.Ccapex):,.2f} EUR/yr")
    print(f"Slack (s_slack): {value(model.s_slack):,.4f}")

    # Use z_cap sums (NOT E_batt_bar/H_bar/P_el_bar/P_fc_bar directly) to
    # correctly report 0 capacity when a category is not selected.
    actual_batt_cap = sum(value(model.z_cap_battery[b]) for b in model.battery_options)
    actual_h2_cap = sum(value(model.z_cap_h2[h]) for h in model.hydrogen_options)
    actual_el_cap = sum(value(model.z_cap_el[e]) for e in model.electrolyzer_options)
    actual_fc_cap = sum(value(model.z_cap_fc[fc]) for fc in model.fuel_cell_options)

    print(f"\nActual battery capacity: {actual_batt_cap:,.2f} MWh")
    print(f"Actual hydrogen storage capacity: {actual_h2_cap:,.2f} MWh")
    print(f"Actual electrolyser capacity: {actual_el_cap:,.2f} MW")
    print(f"Actual fuel-cell capacity: {actual_fc_cap:,.2f} MW")

    print("\nSelected technologies:")
    for b in model.battery_options:
        if value(model.select_battery[b]) > 0.5:
            print(f"  Battery: {b}")
    for h in model.hydrogen_options:
        if value(model.select_hydrogen[h]) > 0.5:
            print(f"  Hydrogen storage: {h}")
    for e in model.electrolyzer_options:
        if value(model.select_electrolyzer[e]) > 0.5:
            print(f"  Electrolyser: {e}")
    for fc in model.fuel_cell_options:
        if value(model.select_fuel_cell[fc]) > 0.5:
            print(f"  Fuel cell: {fc}")

    # Sanity check: is battery capacity pinned to its upper bound? (would
    # indicate the old "free-riding" bug is still present)
    M_batt = config['model_params']['general']['battery_capacity_max']
    if abs(actual_batt_cap - M_batt) < 1e-3 and actual_batt_cap > 0:
        print(f"\n⚠️  WARNING: battery capacity is pinned exactly to its upper "
              f"bound ({M_batt} MWh) — this may indicate an unresolved "
              f"free-riding issue. Investigate before trusting results.")
    else:
        print(f"\n✅ Battery capacity ({actual_batt_cap:,.2f} MWh) is NOT pinned "
              f"to the upper bound ({M_batt} MWh) — looks like a genuine "
              f"interior economic optimum.")

    # Sanity check: is battery capacity pinned to its LOWER bound?
    M_batt_min = config['model_params']['general']['battery_capacity_min']
    if actual_batt_cap > 0 and abs(actual_batt_cap - M_batt_min) < 1e-3:
        print(f"ℹ️  Note: battery capacity is pinned exactly to its LOWER "
              f"bound ({M_batt_min} MWh) — could be a genuine corner "
              f"solution (minimum viable size), worth double-checking.")
else:
    print("\n❌ Solve did not reach optimal/feasible. Check the log above for details.")