"""
Hourly operation of the max-profit design, for F5 and table T2.

For each site and year, the design at the Pareto run's profit-maximising point
(technologies and capacities from run_meta.json -> max_profit_point) is fixed,
and only the operation is re-optimised with the settings of the final runs.
The re-solved net profit is checked against the run's max_profit.

Outputs (data/h2_dispatch/):
    levels_<site>_<year>.csv   H2 storage level for every real day, hour and
                               scenario: H_inter[d, w] + Hstored[k(d)*24 + h, w]
    summary_<version>.csv      annual flows, full-load hours, battery cycles,
                               capacity factors and H2 level ranges

Model code and config come from the new-tech-dataset worktree (see
run_pv_only.py, whose model-building code is reused here).

Usage:
    python run_h2_dispatch.py CAISO:2050 50Hertz:2050
    python run_h2_dispatch.py all                  # 4 sites x 2025/2030/2040/2050
    python run_h2_dispatch.py all --dry-run        # build and fix the design, no solver
"""

import argparse
import json
import os
import sys
import time

import numpy as np
import pandas as pd
from pyomo.environ import value

import run_pv_only as P   # puts the worktree on sys.path and provides build()

R = P.R
HERE = P.HERE
OUT_DIR = os.path.join(HERE, 'data', 'h2_dispatch')
YEARS = [2025, 2030, 2040, 2050]
PARETO_ROOT = {2025: 'pareto_runs_2025_deterministic', 'default': 'pareto_runs_final_v2'}
MIP_GAP, TIME_LIMIT = 1e-3, 1200   # same as the final Pareto campaigns
PROFIT_TOLERANCE = 2e-3            # relative; the Pareto solve itself has a 1e-3 gap


def pareto_meta(site_key, year):
    root = PARETO_ROOT.get(year, PARETO_ROOT['default'])
    path = os.path.join(HERE, 'data', root, f'{site_key}_{year}', 'run_meta.json')
    if not os.path.exists(path):
        raise FileNotFoundError(f'{path} missing -- the Pareto run has not finished')
    return json.load(open(path)), path


def fix_design(model, design):
    """Fix technology choice and capacities to the max-profit design."""
    choices = [
        (model.select_battery, design['Battery'], model.E_batt_bar, design['battery_capacity_mwh']),
        (model.select_hydrogen, design['Hydrogen'], model.H_bar, design['h2_capacity_mwh']),
        (model.select_electrolyzer, design['Electrolyzer'], model.P_el_bar, design['el_capacity_mw']),
        (model.select_fuel_cell, design['FuelCell'], model.P_fc_bar, design['fc_capacity_mw']),
    ]
    for select, chosen, capacity, size in choices:
        if chosen not in select:
            raise ValueError(f"'{chosen}' is not a technology option in this model")
        for option in select:
            select[option].fix(1 if option == chosen else 0)
        capacity.fix(size)
    # Leave the epsilon constraint slack (as in run_pareto's epsilon_max solve)
    model.epsilon_capex.set_value(1e9)


def scenario_probabilities(meta):
    raw = pd.read_csv(meta['scenario_file'])
    area_col = 'Area' if 'Area' in raw.columns else 'TSO'
    raw = raw[(raw['Year'] == meta['year']) & (raw[area_col] == meta['area'])]
    probs = raw.drop_duplicates('Scenario_ID').set_index('Scenario_ID')['Scenario_Prob']
    return {f'w{int(k)}': float(v) for k, v in probs.items()}


def storage_levels(model, day_sequence, meta, h2_mwh):
    """H2 level for every real day, hour and scenario."""
    probs = scenario_probabilities(meta)
    n = R.clusters_per_season_of(model)   # representative days per season
    rows = []
    for w in model.w:
        for d in model.real_days:
            k = day_sequence[d]
            base = value(model.H_inter[d, w])
            for h in range(24):
                level = base + value(model.Hstored[k * 24 + h, w])
                rows.append((d, h, R.SEASON_NAMES[k // n], w,
                             probs.get(w, np.nan), level, 100 * level / h2_mwh if h2_mwh else np.nan))
    return pd.DataFrame(rows, columns=['day', 'hour', 'season', 'scenario', 'scenario_prob',
                                       'level_mwh', 'level_pct'])


def annual_flows(model, design):
    def annual(var, options):
        return 365 * sum(value(model.pi[t, w]) * sum(value(var[o, t, w]) for o in options)
                         for t in model.t for w in model.w)

    el_in = annual(model.z_el_in, model.electrolyzer_options)
    fc_out = annual(model.z_fc_out, model.fuel_cell_options)
    batt_dis = 365 * sum(value(model.pi[t, w]) * value(model.Edischarge[t, w])
                         for t in model.t for w in model.w)
    el_mw, fc_mw = design['el_capacity_mw'], design['fc_capacity_mw']
    batt_mwh, batt_mw = design['battery_capacity_mwh'], design['battery_power_mw']
    return dict(
        el_in_mwh=el_in, el_full_load_h=el_in / el_mw if el_mw else np.nan,
        h2_produced_mwh=annual(model.z_produced, model.hydrogen_options),
        h2_withdrawn_mwh=annual(model.z_used, model.hydrogen_options),
        fc_out_mwh=fc_out, fc_full_load_h=fc_out / fc_mw if fc_mw else np.nan,
        battery_discharge_mwh=batt_dis,
        battery_full_cycles=batt_dis / batt_mwh if batt_mwh else np.nan,
        cf_electrolyser=el_in / (el_mw * 8760) if el_mw else np.nan,
        cf_reconversion=fc_out / (fc_mw * 8760) if fc_mw else np.nan,
        cf_battery_discharge=batt_dis / (batt_mw * 8760) if batt_mw else np.nan,
    )


def h2_economics(model):
    """Market value of the H2 chain's operation, valued at the day-ahead price
    of each scenario (an attribution: the plant settles one bid plus balancing).
    h2_market_value is net of variable O&M and before fixed costs (for F6)."""
    def annual_value(var, options, price=True):
        return 365 * sum(value(model.pi[t, w]) * (value(model.lambdaD[t, w]) if price else 1)
                         * sum(value(var[o, t, w]) for o in options)
                         for t in model.t for w in model.w)

    def annual_vom(param, var, options):
        return 365 * sum(value(model.pi[t, w]) * sum(value(param[o]) * value(var[o, t, w])
                                                      for o in options)
                         for t in model.t for w in model.w)

    fc_revenue = annual_value(model.z_fc_out, model.fuel_cell_options)
    el_cost = annual_value(model.z_el_in, model.electrolyzer_options)
    vom = (annual_vom(model.el_variable_om, model.z_el_in, model.electrolyzer_options)
           + annual_vom(model.fc_variable_om, model.z_fc_out, model.fuel_cell_options)
           + annual_vom(model.h2_variable_om, model.z_used, model.hydrogen_options))
    return dict(fc_revenue_da=fc_revenue, el_input_cost_da=el_cost, h2_chain_vom=vom,
                h2_market_value=fc_revenue - el_cost - vom,
                cost_electrolyser=value(model.Celectrolyzer), cost_h2_store=value(model.Chydrogen),
                cost_reconversion=value(model.Cfuel_cell))


def level_stats(levels):
    """Across-day range of the end-of-day level, and the largest within-day swing."""
    eod = levels[levels['hour'] == 23].groupby('scenario')['level_pct']
    daily = levels.groupby(['scenario', 'day'])['level_pct']
    swing = (daily.max() - daily.min()).groupby('scenario').max()
    across = eod.max() - eod.min()
    probs = levels.drop_duplicates('scenario').set_index('scenario')['scenario_prob']
    return dict(across_day_range_pct_mean=float((across * probs).sum() / probs.sum()),
                across_day_range_pct_max=float(across.max()),
                within_day_swing_pct_max=float(swing.max()))


def run_target(site_key, year, args, solver, state):
    run_meta, meta_path = pareto_meta(site_key, year)
    design = run_meta['max_profit_point']
    tag = P.dataset_tag_for(year)
    model, meta = P.build(site_key, year, args.config_path, args.version, args.tech_data, tag)
    R.apply_operating_rules(model, curtail=args.curtail, no_import=args.no_import)
    fix_design(model, design)
    print(f"  design: {design['Battery']} {design['battery_capacity_mwh']:,.0f} MWh | "
          f"{design['Hydrogen']} {design['h2_capacity_mwh']:,.0f} MWh | "
          f"{design['Electrolyzer']} {design['el_capacity_mw']:g} MW | "
          f"{design['FuelCell']} {design['fc_capacity_mw']:g} MW")
    if args.dry_run:
        print('  dry run: design fixed, not solved')
        return None

    ok, result, seconds = R.solve_once(solver, model, 'dispatch')
    if not ok:
        raise RuntimeError(f'no solution: {result.solver.termination_condition}')
    net_profit = value(model.objective) - value(model.augmentation_weight) * value(model.s_slack)
    rel = (net_profit - run_meta['max_profit']) / abs(run_meta['max_profit'])
    flag = '' if abs(rel) <= PROFIT_TOLERANCE else '  <-- CHECK: differs from the Pareto run'
    print(f"  net profit {net_profit / 1e6:.3f} M€/yr vs Pareto {run_meta['max_profit'] / 1e6:.3f} "
          f"({rel:+.2%}){flag}")

    # Real-day sequence as used by the model
    day_sequence = [value(model.day_to_repday[d]) for d in model.real_days]
    day_sequence = [int(k) for k in day_sequence]
    levels = storage_levels(model, day_sequence, meta, design['h2_capacity_mwh'])
    os.makedirs(OUT_DIR, exist_ok=True)
    levels.to_csv(os.path.join(OUT_DIR, f'levels_{site_key}_{year}.csv'), index=False)

    row = dict(area=site_key, year=year, dataset_tag=tag, plant_capacity_mw=meta['plant_capacity_mw'],
               **{f'design_{k}': v for k, v in design.items()},
               net_profit=net_profit, pareto_max_profit=run_meta['max_profit'],
               profit_rel_diff=rel, solve_seconds=seconds, pareto_meta=meta_path, **state)
    row.update(annual_flows(model, design))
    row.update(h2_economics(model))
    row.update(level_stats(levels))
    print(f"  electrolyser {row['el_full_load_h']:,.0f} h, reconversion {row['fc_full_load_h']:,.0f} h, "
          f"battery {row['battery_full_cycles']:,.0f} cycles, H2 level range "
          f"{row['across_day_range_pct_mean']:.0f}% (mean over scenarios)")
    return row


def save(rows, version):
    path = os.path.join(OUT_DIR, f'summary_{version}.csv')
    new = pd.DataFrame(rows)
    if os.path.exists(path):   # keep results for targets not re-run this time
        old = pd.read_csv(path)
        key = ['area', 'year', 'dataset_tag']
        old = old[~old.set_index(key).index.isin(new.set_index(key).index)]
        new = pd.concat([old, new], ignore_index=True)
    new.sort_values(['area', 'year']).to_csv(path, index=False)
    return path


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('targets', nargs='+', help="'Area:Year' pairs, or 'all'")
    ap.add_argument('--data-version', dest='version', default='v2', choices=sorted(R.DATA_VERSIONS))
    ap.add_argument('--tech-data', default='Vsa5')
    ap.add_argument('--config', dest='config_path',
                    default=os.path.join(P.DEFAULT_CODE_ROOT, 'config_Vsa5_kin.yaml'))
    ap.add_argument('--solver', default='gurobi_ampl')
    ap.add_argument('--code-root', default=P.DEFAULT_CODE_ROOT,
                    help='worktree holding the model code (resolved before import)')
    ap.add_argument('--dry-run', action='store_true', help='build and fix the design only')
    ap.add_argument('--curtail', action='store_true',
                    help='PV may be curtailed; designs read from the *_curt Pareto runs')
    ap.add_argument('--no-import', action='store_true',
                    help='no grid import; designs read from the *_noimport Pareto runs')
    args = ap.parse_args()

    global OUT_DIR
    if args.version != 'v2':   # the 2025 and later campaigns exist for the v2 data only
        PARETO_ROOT.clear()
        PARETO_ROOT['default'] = f'pareto_runs_final_{args.version}'
    suffix = ('_curt' if args.curtail else '') + ('_noimport' if args.no_import else '')
    if suffix:   # the matching Pareto campaign, and a separate output folder
        for k in PARETO_ROOT:
            PARETO_ROOT[k] += suffix
        OUT_DIR += suffix

    if args.targets == ['all']:
        targets = [(s, y) for s in R.SITES for y in YEARS]
    else:
        targets = [(spec.split(':')[0], int(spec.split(':')[1])) for spec in args.targets]

    state = P.code_state()
    print(f"model code: {P.CODE_ROOT} @ {state['commit'][:7]}"
          f"{' (src/ has uncommitted changes)' if state['src_dirty'] else ''}")
    solver = None if args.dry_run else R.make_solver(args.solver, mip_gap=MIP_GAP,
                                                     time_limit=TIME_LIMIT)
    rows, path = [], None
    for site_key, year in targets:
        print(f"\n{site_key} {year}")
        t0 = time.time()
        try:
            row = run_target(site_key, year, args, solver, state)
        except Exception as exc:  # keep going; report at the end
            print(f"  ❌ {site_key} {year} failed: {exc}", file=sys.stderr)
            continue
        if row:
            rows.append(row)
            path = save(rows, args.version)   # after every target, so partial runs survive
        print(f"  ({time.time() - t0:.0f}s)")
    if path:
        print(f"\n✅ {len(rows)} results -> {path}")


if __name__ == '__main__':
    main()
