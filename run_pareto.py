"""
Pareto sweep driver: runs experiment_runner.ipynb's procedure for any
(site, target year) combination, one independent run at a time.

Identical model logic to the notebook (src/model.py, src/loader.py on this
commit). The only things generalised are the parts the notebook hardwired to
NYISO/2050: the scenario file, the day-to-cluster mapping file, the target
year, the technology vintage (matched to the target year), the plant size the
technology database is averaged for, and the output paths.

Usage:
    python run_pareto.py 50Hertz:2030
    python run_pareto.py all
    python run_pareto.py 50Hertz:2030 --steps 4      # quick smoke test
"""

import argparse
import json
import os
import sys
import time
from collections import Counter

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D

import numpy as np
import pandas as pd
import yaml
from pyomo.environ import (Constraint, NonNegativeReals, Objective, SolverFactory, SolverStatus,
                           Suffix, TerminationCondition, Var, minimize, value)

from src.loader import (clusters_per_season,
                        load_combined_scenario_price_data,
                        load_day_to_cluster_mapping,
                        load_technology_data_from_db)
from src.model import build_model

import build_tech_db_vsa2

# Results land in the main working tree, not in this disposable worktree.
# Results are written to the repository this file lives in, unless
# ESC_MAIN_TREE points somewhere else (used when running from a worktree).
MAIN_TREE = os.environ.get('ESC_MAIN_TREE', os.path.dirname(os.path.abspath(__file__)))

# Dataset versions. v1's five scenarios vary PV only (its price columns are
# identical across scenarios); v2 adds genuinely scenario-dependent day-ahead
# and balancing prices with the same PV, probabilities and day-to-cluster
# mappings, so nothing but the input folder and output root changes.
DATA_VERSIONS = {
    'v1': dict(suffix='', output='pareto_runs'),
    'v2': dict(suffix='_v2', output='pareto_runs_v2'),
}

# The AMPL-driver Gurobi binary carries the academic licence; pip's gurobipy
# only has the size-limited restricted licence, which rejects this model
# ("Model too large for size-limited license"), so 'gurobi_direct' is not usable
# here and the ASL driver is used instead.
# AMPL-driver Gurobi. pip's gurobipy carries only the size-limited licence,
# which rejects this model, so the ASL driver is used instead. Override with
# GUROBI_ASL if the AMPL module lives elsewhere.
GUROBI_ASL = os.environ.get(
    'GUROBI_ASL',
    '/Library/Frameworks/Python.framework/Versions/3.12/lib/python3.12/'
    'site-packages/ampl_module_gurobi/bin/gurobiasl')

SEASON_NAMES = ['Spring', 'Summer', 'Fall', 'Winter']
CAP_THRESHOLD = 1e-3  # ignore numerically-negligible capacities

# File names are <stem>_<tag>; the tag selects which build of the dataset to
# read. '2030-2050_actual' is the three-vintage stochastic build every campaign
# so far has used and stays the default, so existing runs are unaffected.
# '2025-2050_actual' adds the observed 2025 base year, and '2025_deterministic'
# is the single-scenario collapse of that base year (perfect foresight).
DATASET_TAG = '2030-2050_actual'

SITES = {
    '50Hertz': dict(area='50Hertz', region='de', stem='DE_50HZ_weesow'),
    'TenneT': dict(area='TenneT', region='de', stem='DE_TTG_schornhof'),
    'CAISO': dict(area='CAISO', region='usa', stem='US_CAISO_solarstar'),
    'NYISO': dict(area='NYISO', region='usa', stem='US_NYISO_cider'),
}
YEARS = [2030, 2040, 2050]


def site_paths(site_key, version, tag=DATASET_TAG):
    """Scenario and mapping paths for one site, dataset version and build tag."""
    site = SITES[site_key]
    folder = f"data/results_{site['region']}{DATA_VERSIONS[version]['suffix']}"
    return dict(area=site['area'],
                scenario=os.path.join(folder, f"dataset_{site['stem']}_{tag}.csv"),
                mapping=os.path.join(folder,
                                     f"day_to_cluster_mapping_{site['stem']}_{tag}.csv"))


def output_root(version):
    return os.path.join(MAIN_TREE, 'data', DATA_VERSIONS[version]['output'])


def load_config(path='config.yaml'):
    with open(path, 'r', encoding='utf-8') as f:
        return yaml.safe_load(f)


def plant_capacity(scenario_csv, area, year):
    df = pd.read_csv(scenario_csv)
    df = df[df['Year'] == year]
    area_col = 'Area' if 'Area' in df.columns else 'TSO'
    df = df[df[area_col] == area]
    cap_col = 'Farm_MW' if 'Farm_MW' in df.columns else 'Plant_MW'
    return float(df[cap_col].iloc[0]), str(df['Farm'].iloc[0]) if 'Farm' in df.columns else ''


def retarget_tech_years(config, year):
    """Use each technology's vintage for the run's target year."""
    out = {}
    for component, selections in config['experiment']['technologies_to_optimize'].items():
        out[component] = [[name, year, est] for name, _, est in selections]
    return out


def corrected_pi(pi_data, scenario_csv, area, year, day_sequence):
    """
    Re-weight pi_data so the cluster probabilities are internally consistent
    with the day-to-cluster mapping (same correction as the notebook: the
    file's own Cluster_Prob reflects a multi-year average while the mapping is
    a single representative year).
    """
    raw = pd.read_csv(scenario_csv)
    raw = raw[raw['Year'] == year]
    area_col = 'Area' if 'Area' in raw.columns else 'TSO'
    raw = raw[raw[area_col] == area]

    n = clusters_per_season(raw, scenario_csv)   # representative days per season
    days = range(len(SEASON_NAMES) * n)
    k_to_season = {k: SEASON_NAMES[k // n] for k in days}
    season_day_counts = Counter(k_to_season[k] for k in day_sequence)
    k_counts = Counter(day_sequence)
    cluster_prob = {k: k_counts[k] / season_day_counts[k_to_season[k]] for k in days}

    season_prob = raw.drop_duplicates('Season').set_index('Season')['Season_Prob'].to_dict()
    scenario_prob = raw.drop_duplicates('Scenario_ID').set_index('Scenario_ID')['Scenario_Prob'].to_dict()

    for (t, scen) in list(pi_data.keys()):
        k = t // 24
        pi_data[(t, scen)] = (season_prob[k_to_season[k]] * cluster_prob[k]
                              * scenario_prob[int(scen[1:])])
    return pi_data, cluster_prob


def clusters_per_season_of(model):
    """Representative days per season, n, in a built model (3 in the paper's dataset, 5 or 6 in
    the tier-2 variants). Representative day k covers hours 24 k .. 24 k + 23; its season is
    SEASON_NAMES[k // n]."""
    return len(model.t) // (24 * len(SEASON_NAMES))


def selected(model, options, cap_var):
    """(name, size) of the selected technology in one category, or (None, 0)."""
    picked = [(o, value(cap_var[o])) for o in options if value(cap_var[o]) > CAP_THRESHOLD]
    if not picked:
        return 'None', 0.0
    name, size = max(picked, key=lambda p: p[1])
    return name, size


def snapshot(model):
    battery, battery_mwh = selected(model, model.battery_options, model.z_cap_battery)
    hydrogen, hydrogen_mwh = selected(model, model.hydrogen_options, model.z_cap_h2)
    electrolyzer, el_mw = selected(model, model.electrolyzer_options, model.z_cap_el)
    fuel_cell, fc_mw = selected(model, model.fuel_cell_options, model.z_cap_fc)

    batt_power = (value(model.battery_gamma_dis[battery]) * battery_mwh
                  if battery != 'None' else 0.0)
    return dict(
        Battery=battery, battery_capacity_mwh=battery_mwh,
        battery_power_mw=batt_power,
        battery_duration_h=(battery_mwh / batt_power if batt_power > 0 else 0.0),
        Hydrogen=hydrogen, h2_capacity_mwh=hydrogen_mwh,
        Electrolyzer=electrolyzer, el_capacity_mw=el_mw,
        FuelCell=fuel_cell, fc_capacity_mw=fc_mw,
    )


def solve_once(solver, model, label):
    t0 = time.time()
    result = solver.solve(model, tee=False)
    ok = (result.solver.status == SolverStatus.ok
          and result.solver.termination_condition in (TerminationCondition.optimal,
                                                      TerminationCondition.feasible))
    print(f"    [{label}] {result.solver.termination_condition} in {time.time() - t0:.1f}s")
    return ok, result, time.time() - t0


def make_solver(solver_name, mip_gap=0.01, time_limit=600):
    """Solver handle with equivalent settings across the direct and ASL interfaces."""
    if solver_name == 'gurobi_ampl':
        solver = SolverFactory('gurobi_ampl', executable=GUROBI_ASL)
        solver.options.update({'timelim': time_limit, 'mipgap': mip_gap})
    else:
        solver = SolverFactory(solver_name)
        solver.options.update({'TimeLimit': time_limit, 'MIPGap': mip_gap})
    return solver


def strip_storage(config):
    """
    Zero every storage capacity bound: the bare PV plant selling into the
    market, with no battery, hydrogen store, electrolyser or fuel cell.

    This is the reference the Pareto fronts are measured against -- what the
    plant earns with no storage at all. The selection constraints are left as
    they are: a technology may still be 'selected', but its capacity bound is
    zero, so nothing is built and no capital is charged. The sweep collapses to
    a single point, since epsilon_min = epsilon_max = 0.
    """
    gp = config['model_params']['general']
    for tech in ['battery', 'hydrogen', 'electrolyzer', 'fuel_cell']:
        gp[f'{tech}_capacity_min_ratio'] = 0.0
        gp[f'{tech}_capacity_max_ratio'] = 0.0
    gp['technology_capacity_bounds'] = {}
    return config


def restrict_h2(config, case):
    """Limit the Hydrogen Storage options to one technology ('tank' or 'cavern').

    Tank and cavern are not substitutes at these plant scales -- the cavern's
    smallest tabulated size is several times the H2 capacity the model wants --
    and their cost difference is smaller than the solver tolerance, so putting
    them in one selection contest measures tolerance rather than economics.
    Running each case on its own isolates the comparison instead.
    """
    if case == 'both':
        return config
    wanted = {'tank': 'Compressed H2 tanks', 'cavern': 'Salt cavern'}[case]
    opts = config['experiment']['technologies_to_optimize']['Hydrogen Storage']
    kept = [o for o in opts if o[0] == wanted]
    if not kept:
        raise ValueError(f"h2-case '{case}' selected but '{wanted}' is not in the config")
    config['experiment']['technologies_to_optimize']['Hydrogen Storage'] = kept
    return config


def allow_curtailment(model, everywhere=False):
    """Let PV output be curtailed at no cost: e - e_curt replaces e in the energy balance.

    Curtailment is only offered in hours in which at least one of the hour's prices (day-ahead,
    up- or down-regulation) is negative. With all three non-negative, selling the energy (or
    settling it as a surplus) earns at least as much as curtailing it, so this is exact apart
    from a corner in which the grid limit binds; it removes the degeneracy that otherwise slows
    the Pareto points several-fold. everywhere=True offers it in every hour."""
    model.e_curt = Var(model.t, model.w, domain=NonNegativeReals, doc="Curtailed PV [MW]")
    model.curt_limit = Constraint(model.t, model.w, rule=lambda m, t, w: m.e_curt[t, w] <= m.e[t, w])
    if not everywhere:
        for t in model.t:
            for w in model.w:
                if min(value(model.lambdaD[t, w]), value(model.lambdaUP[t, w]),
                       value(model.lambdaDW[t, w])) >= 0:
                    model.e_curt[t, w].fix(0)

    def balance_curt_rule(m, t, w):   # model.py's regulation_rule, plus curtailment
        return (
            m.eUP[t, w] + m.eDW[t, w]
            == m.e[t, w]
               - m.e_curt[t, w]
               - m.eD[t]
               - sum(m.z_charge[b, t, w] for b in m.battery_options)
               + sum(m.z_discharge[b, t, w] for b in m.battery_options)
               - sum(m.z_el_in[e, t, w] for e in m.electrolyzer_options)
               + sum(m.z_fc_out[fc, t, w] for fc in m.fuel_cell_options)
        )
    model.energy_balance.deactivate()
    model.energy_balance_curt = Constraint(model.t, model.w, rule=balance_curt_rule)


def forbid_import(model):
    """No electricity from the grid into the hybrid plant: the day-ahead position is a sale
    (eD >= 0) and the physical flow at the connection point, day-ahead plus balancing, is
    never an import (eD + eUP + eDW >= 0) in any hour and scenario. Battery and electrolyser
    can then only use the plant's own PV output (the EEG 2023 s. 39o configuration)."""
    model.no_import_da = Constraint(model.t, rule=lambda m, t: m.eD[t] >= 0)
    model.no_import = Constraint(model.t, model.w,
                                 rule=lambda m, t, w: m.eD[t] + m.eUP[t, w] + m.eDW[t, w] >= 0)


def apply_operating_rules(model, curtail=False, no_import=False):
    if curtail:
        allow_curtailment(model)
    if no_import:
        forbid_import(model)


def run(site_key, year, config, steps=None, solver_name='gurobi_ampl', version='v1',
        tech_data='Vsa2', out_root=None, h2_case='both', mip_gap=0.01, time_limit=600,
        dataset_tag=DATASET_TAG, no_storage=False, curtail=False, no_import=False,
        keep_time_limited=False):
    config = restrict_h2(config, h2_case)
    if no_storage:
        config = strip_storage(config)
        steps = 1
    site = site_paths(site_key, version, dataset_tag)
    t_start = time.time()
    out_dir = os.path.join(out_root or output_root(version), f"{site_key}_{year}")
    os.makedirs(out_dir, exist_ok=True)

    M, farm = plant_capacity(site['scenario'], site['area'], year)
    print(f"\n{'=' * 78}\n{site_key} {year} — {farm} ({M:g} MW)\n{'=' * 78}")

    # -- technology database, averaged over this plant's own capacity window --
    db_path = build_tech_db_vsa2.build(
        M, config, source_path=build_tech_db_vsa2.TECH_SOURCES[tech_data],
        label=f"M{M:g}_{tech_data}", verbose=False)
    print(f"  tech DB: {db_path}")

    # -- scenario data --
    (e_data, pi_data, scenarios, lambda_d, lambda_up, lambda_dw,
     plant_capacity_mw) = load_combined_scenario_price_data(site['scenario'], year=year,
                                                           area=site['area'])
    tech_data = load_technology_data_from_db(db_path, retarget_tech_years(config, year))

    # Auto-derive absolute capacity bounds from the plant's own capacity.
    gp = config['model_params']['general']
    gp['producer_capacity'] = plant_capacity_mw
    for tech in ['battery', 'hydrogen', 'electrolyzer', 'fuel_cell']:
        gp[f'{tech}_capacity_min'] = gp[f'{tech}_capacity_min_ratio'] * plant_capacity_mw
        gp[f'{tech}_capacity_max'] = gp[f'{tech}_capacity_max_ratio'] * plant_capacity_mw

    day_sequence, _ = load_day_to_cluster_mapping(site['mapping'], year=year, area=site['area'])
    pi_data, _ = corrected_pi(pi_data, site['scenario'], site['area'], year, day_sequence)

    model = build_model(e_data, pi_data, scenarios, tech_data, config,
                        lambda_d, lambda_up, lambda_dw, day_sequence)
    apply_operating_rules(model, curtail=curtail, no_import=no_import)
    if curtail or no_import:
        print(f"  operating rules: curtailment {'allowed' if curtail else 'not allowed'}, "
              f"grid import {'forbidden' if no_import else 'allowed'}")

    solver = make_solver(solver_name, mip_gap=mip_gap, time_limit=time_limit)

    # -- epsilon_min: minimise annualised CAPEX --
    model.objective.deactivate()
    model.temp_min_capex_obj = Objective(rule=lambda m: m.Ccapex, sense=minimize)
    ok_min, _, _ = solve_once(solver, model, 'epsilon_min')
    epsilon_min = value(model.Ccapex) if ok_min else None
    model.del_component(model.temp_min_capex_obj)
    model.objective.activate()

    # -- epsilon_max: unconstrained net-profit solve --
    ok_max, _, _ = solve_once(solver, model, 'epsilon_max')
    epsilon_max = value(model.Ccapex) if ok_max else None
    max_profit_point = snapshot(model) if ok_max else None
    max_profit = (value(model.objective)
                  - value(model.augmentation_weight) * value(model.s_slack)) if ok_max else None

    if epsilon_min is None or epsilon_max is None:
        raise RuntimeError(f"{site_key} {year}: could not bracket epsilon "
                           f"(min={epsilon_min}, max={epsilon_max})")
    print(f"  epsilon_min = {epsilon_min:,.0f}   epsilon_max = {epsilon_max:,.0f}")

    # -- Pareto sweep --
    num_steps = steps or config['model_params']['general']['epsilon_steps']
    rows = []
    if keep_time_limited:
        model.bestbound = Suffix(direction=Suffix.IMPORT)
        if solver_name == 'gurobi_ampl':
            solver.options.update({'bestbound': 1})
    for i, epsilon in enumerate(np.linspace(epsilon_min, epsilon_max, num_steps)):
        model.epsilon_capex.set_value(epsilon)
        t0 = time.time()
        result = solver.solve(model, tee=False, load_solutions=False)
        ok = (result.solver.status == SolverStatus.ok
              and result.solver.termination_condition in (TerminationCondition.optimal,
                                                          TerminationCondition.feasible))
        # gurobiasl reports 'time limit with a feasible solution' (incumbent found) or
        # '... without a feasible solution'; only the first carries primal values, and the
        # sweep reuses one model, so a point without them would show the previous solve's numbers
        has_x = len(result.solution) > 0 and len(result.solution(0).variable) > 0
        at_limit = (keep_time_limited and not ok and has_x
                    and 'with a feasible solution' in str(result.solver.message or ''))
        if not (ok or at_limit):
            print(f"  [{i + 1}/{num_steps}] eps={epsilon:,.0f} -> "
                  f"{result.solver.termination_condition}")
            continue

        model.solutions.load_from(result)
        s_slack = value(model.s_slack)
        net_profit = value(model.objective) - value(model.augmentation_weight) * s_slack
        bound = model.bestbound.get(model.objective) if keep_time_limited else None
        row = dict(point=i + 1, epsilon_capex=epsilon, ccapex=value(model.Ccapex),
                   net_profit=net_profit, s_slack=s_slack,
                   solve_seconds=time.time() - t0,
                   status='time_limit' if at_limit else 'optimal',
                   mip_gap=(abs(bound - value(model.objective)) / abs(value(model.objective))
                            if bound is not None else None))
        row.update(snapshot(model))
        rows.append(row)
        print(f"  [{i + 1}/{num_steps}] eps={epsilon:,.0f} capex={row['ccapex']:,.0f} "
              f"profit={net_profit:,.0f} | {row['Battery']} {row['battery_capacity_mwh']:,.0f} MWh, "
              f"{row['Hydrogen']} {row['h2_capacity_mwh']:,.0f} MWh, "
              f"{row['Electrolyzer']} {row['el_capacity_mw']:,.0f} MW, "
              f"{row['FuelCell']} {row['fc_capacity_mw']:,.0f} MW ({row['solve_seconds']:.0f}s)")

    df = pd.DataFrame(rows)
    ordered = ['point', 'epsilon_capex', 'ccapex', 'net_profit',
               'Battery', 'battery_capacity_mwh', 'battery_power_mw', 'battery_duration_h',
               'Hydrogen', 'h2_capacity_mwh',
               'Electrolyzer', 'el_capacity_mw', 'FuelCell', 'fc_capacity_mw',
               's_slack', 'solve_seconds', 'status', 'mip_gap']
    df = df[[c for c in ordered if c in df.columns]]
    df.insert(0, 'year', year)
    df.insert(0, 'area', site_key)

    df.to_csv(os.path.join(out_dir, f'pareto_{site_key}_{year}.csv'), index=False)
    df.to_excel(os.path.join(out_dir, f'pareto_{site_key}_{year}.xlsx'), index=False)
    plot(df, site_key, year, farm, M, out_dir)

    meta = dict(area=site_key, year=year, farm=farm, plant_capacity_mw=M,
                data_version=version, tech_data=tech_data,
                selection='exactly_one', h2_case=h2_case, dataset_tag=dataset_tag,
                no_storage=no_storage, curtail=curtail, no_import=no_import,
                keep_time_limited=keep_time_limited,
                points_time_limited=int((df['status'] == 'time_limit').sum()) if len(df) else 0,
                mip_gap=mip_gap, time_limit=time_limit,
                h2_options=[o[0] for o in config['experiment']['technologies_to_optimize']['Hydrogen Storage']],
                scenario_file=site['scenario'], mapping_file=site['mapping'],
                tech_db=db_path, tech_vintage=year,
                epsilon_min=epsilon_min, epsilon_max=epsilon_max,
                epsilon_steps=num_steps, points_solved=len(df),
                max_profit=max_profit, max_profit_point=max_profit_point,
                commit=os.popen('git rev-parse HEAD').read().strip(),
                wall_seconds=time.time() - t_start)
    with open(os.path.join(out_dir, 'run_meta.json'), 'w') as f:
        json.dump(meta, f, indent=2, default=str)

    print(f"  ✅ {len(df)} points -> {out_dir}  ({(time.time() - t_start) / 60:.1f} min)")
    return df, meta


def plot(df, site_key, year, farm, M, out_dir):
    if df.empty:
        return
    df = df.copy()
    df['Tech'] = (df['Battery'] + ' + ' + df['Hydrogen'] + ' + '
                  + df['Electrolyzer'] + ' + ' + df['FuelCell'])
    markers = ['o', 's', '^', 'D', 'v', 'P', 'X', '*', '<', '>', 'h', '8', 'p']
    combos = list(df['Tech'].unique())
    marker_of = {c: markers[i % len(markers)] for i, c in enumerate(combos)}

    fig, ax = plt.subplots(figsize=(13, 7.5))
    ordered = df.sort_values('ccapex')
    ax.plot(ordered['ccapex'] / 1e6, ordered['net_profit'] / 1e6,
            '--', lw=1.4, color='gray', alpha=0.8, zorder=1)
    for _, r in df.iterrows():
        ax.scatter(r['ccapex'] / 1e6, r['net_profit'] / 1e6, marker=marker_of[r['Tech']],
                   s=130, color='steelblue', edgecolor='black', alpha=0.9, zorder=2)
        ax.annotate(f"{int(r['point'])}", (r['ccapex'] / 1e6, r['net_profit'] / 1e6),
                    textcoords='offset points', xytext=(6, 5), fontsize=8)

    ax.set_title(f"Pareto front — {site_key} {year}\n{farm}, {M:g} MW PV", fontsize=14)
    ax.set_xlabel('Annualised CAPEX  [M€/yr]', fontsize=11)
    ax.set_ylabel('Expected net profit  [M€/yr]', fontsize=11)
    ax.grid(True, ls='--', lw=0.5, alpha=0.7)
    handles = [Line2D([0], [0], marker=marker_of[c], color='w', markerfacecolor='steelblue',
                      markeredgecolor='black', ls='None', markersize=9, label=c)
               for c in combos]
    ax.legend(handles=handles, title='Technology combination', fontsize=8,
              title_fontsize=9, loc='best')
    fig.tight_layout()
    fig.savefig(os.path.join(out_dir, f'pareto_{site_key}_{year}.png'), dpi=160)
    plt.close(fig)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('targets', nargs='+', help="'Area:Year' pairs, or 'all'")
    ap.add_argument('--steps', type=int, default=None)
    ap.add_argument('--solver', default='gurobi_ampl')
    ap.add_argument('--data-version', dest='version', default='v1', choices=sorted(DATA_VERSIONS))
    ap.add_argument('--tech-data', default='Vsa2', choices=sorted(build_tech_db_vsa2.TECH_SOURCES))
    ap.add_argument('--config', dest='config_path', default='config.yaml')
    ap.add_argument('--dataset-tag', default=DATASET_TAG)
    ap.add_argument('--no-storage', action='store_true',
                    help='bare PV plant: all storage capacity bounds set to zero')
    ap.add_argument('--h2-case', default='both', choices=['both', 'tank', 'cavern'])
    ap.add_argument('--curtail', action='store_true', help='PV may be curtailed at no cost')
    ap.add_argument('--no-import', action='store_true',
                    help='no grid electricity into the hybrid plant (day-ahead and balancing)')
    ap.add_argument('--keep-time-limited', action='store_true',
                    help='keep Pareto points that hit the time limit with a feasible solution (flagged, with gap)')
    ap.add_argument('--mip-gap', type=float, default=0.01)
    ap.add_argument('--time-limit', type=float, default=600)
    ap.add_argument('--out-root', default=None,
                    help='Output folder name under data/ (default: per data-version)')
    args = ap.parse_args()

    root = (os.path.join(MAIN_TREE, 'data', args.out_root) if args.out_root
            else output_root(args.version))
    os.makedirs(root, exist_ok=True)

    if args.targets == ['all']:
        targets = [(s, y) for s in SITES for y in YEARS]
    else:
        targets = []
        for spec in args.targets:
            area, year = spec.split(':')
            targets.append((area, int(year)))

    summaries = []
    for area, year in targets:
        config = load_config(args.config_path)  # fresh copy: run() mutates the capacity bounds
        try:
            df, meta = run(area, year, config, steps=args.steps, solver_name=args.solver,
                           version=args.version, tech_data=args.tech_data, out_root=root,
                           h2_case=args.h2_case, mip_gap=args.mip_gap,
                           time_limit=args.time_limit, dataset_tag=args.dataset_tag,
                           no_storage=args.no_storage, curtail=args.curtail,
                           no_import=args.no_import, keep_time_limited=args.keep_time_limited)
            summaries.append(df)
        except Exception as exc:  # keep the campaign going; report at the end
            print(f"  ❌ {area} {year} failed: {exc}", file=sys.stderr)

    if len(summaries) > 1:
        combined = pd.concat(summaries, ignore_index=True)
        combined.to_csv(os.path.join(root, 'pareto_all_runs.csv'), index=False)
        combined.to_excel(os.path.join(root, 'pareto_all_runs.xlsx'), index=False)
        print(f"\n✅ combined table: {os.path.join(root, 'pareto_all_runs.csv')}")


if __name__ == '__main__':
    main()
