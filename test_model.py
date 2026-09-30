from src.loader import load_technology_data_from_db, load_combined_scenario_price_data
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

# --- TEMPORARY SENSITIVITY TEST: sweep all storage/conversion CAPEX down to find the threshold ---
COST_MULTIPLIER = 1.0  # <-- change this each run: 1.0, 0.8, 0.6, 0.4, 0.2
for category, cost_keys in [
    ('Battery', ['c_cap_normalized', 'c_fom_normalized']),
    ('Hydrogen Storage', ['c_cap_normalized', 'c_fom_normalized']),
    ('Electrolyzer', ['capex_meur', 'fixed_om_per_mw_annual']),
    ('Fuel Cell', ['capex_meur', 'fixed_om_per_mw_annual']),
]:
    for tech, params in tech_data[category].items():
        for key in cost_keys:
            params[key] *= COST_MULTIPLIER
print(f"ℹ️  All storage/conversion CAPEX & FOM scaled by {COST_MULTIPLIER}")

e_data, pi_data, scenarios, lambda_d_data, lambda_up_data, lambda_dw_data, plant_capacity_mw = load_combined_scenario_price_data(
    config['paths']['scenario_data'], year=2050
)

# Auto-derive absolute capacity bounds from the loaded plant's own capacity,
# so config.yaml's *_ratio values never need manual rescaling per dataset.
if plant_capacity_mw is not None:
    gp = config['model_params']['general']
    gp['producer_capacity'] = plant_capacity_mw
    for tech in ['battery', 'hydrogen', 'electrolyzer', 'fuel_cell']:
        gp[f'{tech}_capacity_min'] = gp[f'{tech}_capacity_min_ratio'] * plant_capacity_mw
        gp[f'{tech}_capacity_max'] = gp[f'{tech}_capacity_max_ratio'] * plant_capacity_mw
    print(f"ℹ️  Auto-scaled capacity bounds to plant capacity = {plant_capacity_mw:.1f} MW")

# --- 2. Build the model ---
print("\n--- Building model ---")
from src.loader import load_day_to_cluster_mapping
h2_day_sequence, _ = load_day_to_cluster_mapping(
    'data/results_usa/day_to_cluster_mapping_US_NYISO_cider_2050.csv',
    year=2050
)

# Override Cluster_Prob-derived weighting to be internally consistent with
# the day-to-cluster mapping (which showed up to 11pp mismatch vs. the
# scenario file's own Cluster_Prob, likely because Cluster_Prob reflects a
# multi-year average while the mapping is a single representative year).
from collections import Counter
season_names = ['Spring', 'Summer', 'Fall', 'Winter']
CLUSTERS_PER_SEASON = 3
k_to_season = {k: season_names[k // CLUSTERS_PER_SEASON] for k in range(12)}
season_day_counts = Counter(k_to_season[k] for k in h2_day_sequence)
k_counts = Counter(h2_day_sequence)
corrected_cluster_prob = {
    k: k_counts[k] / season_day_counts[k_to_season[k]] for k in range(12)
}

import pandas as pd
_raw = pd.read_csv(config['paths']['scenario_data'])
_raw = _raw[_raw['Year'] == 2050]
season_prob_map = _raw.drop_duplicates('Season').set_index('Season')['Season_Prob'].to_dict()
scenario_prob_map = _raw.drop_duplicates('Scenario_ID').set_index('Scenario_ID')['Scenario_Prob'].to_dict()

for (t, scen) in list(pi_data.keys()):
    k = t // 24
    season = k_to_season[k]
    sid = int(scen[1:])  # 'w1' -> 1
    pi_data[(t, scen)] = season_prob_map[season] * corrected_cluster_prob[k] * scenario_prob_map[sid]

print("ℹ️  Corrected pi_data using mapping-derived Cluster_Prob for internal consistency.")

model = build_model(e_data, pi_data, scenarios, tech_data, config, lambda_d_data, lambda_up_data, lambda_dw_data, h2_day_sequence)

# --- Check 1: structural verification of per-day periodicity ---
print("Number of soc_periodicity constraint instances:", len(model.soc_periodicity))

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
    
    # --- Check 2: verify each representative day closes independently ---
    print("\n--- Verifying per-day battery closure ---")
    soc_initial_val = value(model.SOC_initial)
    max_deviation = 0
    for w in model.w:
        for day in range(12):
            end_of_day_t = day * 24 + 23
            soc_end = value(model.SOC[end_of_day_t, w])
            deviation = abs(soc_end - soc_initial_val)
            max_deviation = max(max_deviation, deviation)
            if deviation > 1e-4:
                print(f"  ⚠️ Day {day}, scenario {w}: SOC_end={soc_end:.4f}, SOC_initial={soc_initial_val:.4f}, diff={deviation:.4f}")
    print(f"Max deviation across all days/scenarios: {max_deviation:.6f}")
    if max_deviation < 1e-4:
        print("✅ Every representative day correctly closes independently.")
    else:
        print("❌ Something is wrong — some days don't close.")

    # --- Check 3: verify H2 annual periodicity and capacity bounds ---
    print("\n--- Verifying H2 inter/intra period linking ---")
    hstored_initial_val = value(model.Hstored_initial)
    hstored_min_val = value(model.Hstored_min)
    hstored_max_val = value(model.Hstored_max)
    n_real_days = len(model.real_days)

    # 3a. Annual periodicity: does the year close correctly?
    max_periodicity_deviation = 0
    for w in model.w:
        last_day = n_real_days - 1
        last_k = value(model.day_to_repday[last_day])
        last_end = value(model.Hstored[last_k * 24 + 23, w])
        h_inter_last = value(model.H_inter[last_day, w])
        year_end_level = h_inter_last + last_end
        deviation = abs(year_end_level - hstored_initial_val)
        max_periodicity_deviation = max(max_periodicity_deviation, deviation)
        if deviation > 1e-3:
            print(f"  ⚠️ Scenario {w}: year-end level={year_end_level:.4f}, "
                  f"Hstored_initial={hstored_initial_val:.4f}, diff={deviation:.4f}")
    print(f"Max annual periodicity deviation: {max_periodicity_deviation:.6f}")
    if max_periodicity_deviation < 1e-3:
        print("✅ The 366-day cycle correctly closes back to Hstored_initial.")
    else:
        print("❌ Annual periodicity is violated — something is wrong.")

    # 3b. Capacity bounds: check EVERY real day/hour/scenario for violations
    n_bound_violations = 0
    max_bound_violation = 0
    for w in model.w:
        for day in range(n_real_days):
            k = value(model.day_to_repday[day])
            h_inter_val = value(model.H_inter[day, w])
            for g in range(24):
                t = k * 24 + g
                level = h_inter_val + value(model.Hstored[t, w])
                if level < hstored_min_val - 1e-3:
                    n_bound_violations += 1
                    max_bound_violation = max(max_bound_violation, hstored_min_val - level)
                elif level > hstored_max_val + 1e-3:
                    n_bound_violations += 1
                    max_bound_violation = max(max_bound_violation, level - hstored_max_val)
    print(f"H2 capacity bound violations found: {n_bound_violations} "
          f"(out of {n_real_days * 24 * len(model.w)} checks)")
    if n_bound_violations == 0:
        print("✅ H2 level stays within [Hstored_min, Hstored_max] on every real day/hour.")
    else:
        print(f"❌ Found bound violations, max magnitude: {max_bound_violation:.4f}")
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