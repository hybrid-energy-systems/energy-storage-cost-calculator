"""
Re-solve single points of an existing run_pareto.py front.

For points whose solve was cut short by something outside the model. On 3 December 2026
the Mac slept during the curtailment base case; Gurobi's time limit counts wall-clock
time, so the sleep used up the limit of the points it hit.

Each point is solved as run_pareto.py solves it: the same model build, epsilon, MIP gap,
time limit and flags, read from the front's run_meta.json. Before anything is solved, the
build is checked against run_meta.json: scenario, mapping and technology files, plant
size, hydrogen options and the full technology table.

Starting point. The sweep starts each point from the previous point's solution: the model
keeps the loaded values, and Gurobi uses them as a MIP start (mipstart=1 is the driver's
default). A re-solve rebuilds that start: it fixes the previous point's design, solves the
operation for it (at most WARM_START_LIMIT seconds), frees the design and solves the
point. If the point's own cut-short incumbent has a higher objective, that design is the
start instead, so a re-solve starts from the best design already found.

A re-solve that reaches the MIP gap replaces the old row, even if its objective is a little
lower (by less than the gap): every point is then the result of one complete solve, like
the rest of the front. A re-solve that hits the time limit again replaces the old row only
if its objective is at least as high. Files
updated: the front's CSV, XLSX, PNG and run_meta.json (points_time_limited and a
'resolved_points' record) and the root's pareto_all_runs table. The original files are
copied to data/resolve/<root>/ first. Each point is logged in data/resolve/resolve_log.csv,
and Gurobi's own log goes to data/resolve/gurobi/.

Usage (from the repository root):
    python resolve_points.py pareto_runs_final_v2_curt CAISO:2050 2 3 16
    python resolve_points.py pareto_runs_Vsa5_v2_CAISO_tank_curt CAISO:2050 --verify 3
    python resolve_points.py pareto_runs_Vsa5_v2_CAISO_tank_curt CAISO:2050 1 --time-limit 30
The last two are checks and write nothing but Gurobi logs.
"""

import argparse
import datetime
import json
import os
import shutil
import sys
import time

import numpy as np
import pandas as pd
from pyomo.environ import SolverStatus, Suffix, TerminationCondition, value

import build_tech_db_vsa2
import run_pareto as R
from src.loader import (load_combined_scenario_price_data,
                        load_day_to_cluster_mapping,
                        load_technology_data_from_db)
from src.model import build_model

RESOLVE_DIR = os.path.join('data', 'resolve')   # relative: the driver's option string must not contain spaces
WARM_START_LIMIT = 300                          # s, operation solve for a fixed design
# CSV name and size columns, selection binary, capacity variable and option set per component
DESIGN = [('Battery', 'battery_capacity_mwh', 'select_battery', 'z_cap_battery', 'battery_options'),
          ('Hydrogen', 'h2_capacity_mwh', 'select_hydrogen', 'z_cap_h2', 'hydrogen_options'),
          ('Electrolyzer', 'el_capacity_mw', 'select_electrolyzer', 'z_cap_el', 'electrolyzer_options'),
          ('FuelCell', 'fc_capacity_mw', 'select_fuel_cell', 'z_cap_fc', 'fuel_cell_options')]


def now():
    return datetime.datetime.now().strftime('%H:%M:%S')


def pct(x):
    return 'n/a' if x is None or pd.isna(x) else f'{x:.3%}'


def canonical(x):
    """JSON text with sorted keys, after the same conversion run_pareto used for run_meta.json."""
    return json.dumps(json.loads(json.dumps(x, default=str)), sort_keys=True)


def build(meta, config_path, tech_source):
    """The model exactly as run_pareto.run() builds it, for the front described by meta."""
    site_key, year = meta['area'], int(meta['year'])
    config = R.restrict_h2(R.load_config(config_path), meta['h2_case'])
    site = R.site_paths(site_key, meta['data_version'], meta['dataset_tag'])
    M, farm = R.plant_capacity(site['scenario'], site['area'], year)
    db_path = build_tech_db_vsa2.build(
        M, config, source_path=build_tech_db_vsa2.TECH_SOURCES[tech_source],
        label=f"M{M:g}_{tech_source}", verbose=False)
    (e_data, pi_data, scenarios, lambda_d, lambda_up, lambda_dw,
     plant_capacity_mw) = load_combined_scenario_price_data(site['scenario'], year=year,
                                                           area=site['area'])
    tech = load_technology_data_from_db(db_path, R.retarget_tech_years(config, year))

    gp = config['model_params']['general']
    gp['producer_capacity'] = plant_capacity_mw
    for t in ['battery', 'hydrogen', 'electrolyzer', 'fuel_cell']:
        gp[f'{t}_capacity_min'] = gp[f'{t}_capacity_min_ratio'] * plant_capacity_mw
        gp[f'{t}_capacity_max'] = gp[f'{t}_capacity_max_ratio'] * plant_capacity_mw

    day_sequence, _ = load_day_to_cluster_mapping(site['mapping'], year=year, area=site['area'])
    pi_data, _ = R.corrected_pi(pi_data, site['scenario'], site['area'], year, day_sequence)

    model = build_model(e_data, pi_data, scenarios, tech, config,
                        lambda_d, lambda_up, lambda_dw, day_sequence)
    R.apply_operating_rules(model, curtail=meta['curtail'], no_import=meta['no_import'])

    # run_meta.json's 'tech_data' holds the loaded technology table (run() reuses the name)
    h2_options = [o[0] for o in config['experiment']['technologies_to_optimize']['Hydrogen Storage']]
    checks = dict(scenario_file=(site['scenario'], meta['scenario_file']),
                  mapping_file=(site['mapping'], meta['mapping_file']),
                  tech_db=(db_path, meta['tech_db']),
                  plant_capacity_mw=(M, meta['plant_capacity_mw']),
                  h2_options=(h2_options, meta['h2_options']),
                  technology_table=(canonical(tech), canonical(meta['tech_data'])))
    bad = [k for k, (built, ran) in checks.items() if built != ran]
    if bad:
        sys.exit(f'build differs from the run recorded in run_meta.json: {bad}')
    print(f"  [{now()}] model built; matches run_meta.json ({', '.join(checks)})")
    return model, farm, M


def make_solver(meta, time_limit):
    solver = R.make_solver('gurobi_ampl', mip_gap=meta['mip_gap'], time_limit=time_limit)
    if meta['keep_time_limited']:
        solver.options.update({'bestbound': 1})
    return solver


def solve(model, solver, epsilon, keep_time_limited, logfile):
    """One solve as in run_pareto's sweep. Returns (row, outcome); row is None without a solution."""
    model.epsilon_capex.set_value(epsilon)
    solver.options['logfile'] = logfile
    if keep_time_limited:
        model.bestbound.clear()   # a solve that returns no bound must not report the previous one
    t0 = time.time()
    result = solver.solve(model, tee=False, load_solutions=False)
    ok = (result.solver.status == SolverStatus.ok
          and result.solver.termination_condition in (TerminationCondition.optimal,
                                                      TerminationCondition.feasible))
    has_x = len(result.solution) > 0 and len(result.solution(0).variable) > 0
    at_limit = (keep_time_limited and not ok and has_x
                and 'with a feasible solution' in str(result.solver.message or ''))
    if not (ok or at_limit):
        return None, f'{result.solver.termination_condition}: {result.solver.message}'

    model.solutions.load_from(result)
    s_slack, obj = value(model.s_slack), value(model.objective)
    bound = model.bestbound.get(model.objective) if keep_time_limited else None
    row = dict(epsilon_capex=epsilon, ccapex=value(model.Ccapex),
               net_profit=obj - value(model.augmentation_weight) * s_slack, s_slack=s_slack,
               solve_seconds=time.time() - t0,
               status='time_limit' if at_limit else 'optimal',
               mip_gap=abs(bound - obj) / abs(obj) if bound is not None else None)
    row.update(R.snapshot(model))
    return row, row['status']


def fix_design(model, r):
    for name_col, size_col, sel, cap, opts in DESIGN:
        for o in getattr(model, opts):
            on = o == r[name_col]
            getattr(model, sel)[o].fix(1 if on else 0)
            getattr(model, cap)[o].fix(float(r[size_col]) if on else 0.0)


def free_design(model):
    for _, _, sel, cap, opts in DESIGN:
        for o in getattr(model, opts):
            getattr(model, sel)[o].unfix()
            getattr(model, cap)[o].unfix()


def design_text(r):
    return ', '.join(f"{r[n]} {float(r[s]):,.0f}" for n, s, *_ in DESIGN)


def objective_at(r, epsilon, aug):
    """Objective of row r's design at epsilon: the slack takes up the unused budget."""
    return r['net_profit'] + aug * (epsilon - r['ccapex'])


def row_of(df, k):
    hit = df[df['point'] == k]
    return hit.iloc[0] if len(hit) else None


def backup(root, root_dir, front_dir, front):
    """Copy the front's files and the root's combined table once, before the first change."""
    dst = os.path.join(RESOLVE_DIR, root, front)
    if not os.path.exists(dst):
        shutil.copytree(front_dir, dst)
    for ext in ('csv', 'xlsx'):
        src = os.path.join(root_dir, f'pareto_all_runs.{ext}')
        out = os.path.join(RESOLVE_DIR, root, f'pareto_all_runs.{ext}')
        if os.path.exists(src) and not os.path.exists(out):
            shutil.copy2(src, out)
    return dst


def write_front(df, front_dir, site_key, year, farm, M):
    stem = os.path.join(front_dir, f'pareto_{site_key}_{year}')
    df.to_csv(stem + '.csv', index=False)
    df.to_excel(stem + '.xlsx', index=False)
    R.plot(df, site_key, year, farm, M, front_dir)


def put_row(table, mask, row):
    for c in table.columns:
        if c in row:
            table.loc[mask, c] = row[c]


def update_combined(root_dir, site_key, year, k, row):
    path = os.path.join(root_dir, 'pareto_all_runs.csv')
    if not os.path.exists(path):
        return
    comb = pd.read_csv(path)
    mask = (comb['area'] == site_key) & (comb['year'] == year) & (comb['point'] == k)
    if mask.sum() != 1:
        print(f'  ! {path}: {int(mask.sum())} rows for {site_key} {year} point {k}; not updated')
        return
    put_row(comb, mask, row)
    comb.to_csv(path, index=False)
    comb.to_excel(os.path.join(root_dir, 'pareto_all_runs.xlsx'), index=False)


def update_meta(meta_path, df, record):
    with open(meta_path) as f:
        meta = json.load(f)
    meta['points_time_limited'] = int((df['status'] == 'time_limit').sum())
    meta.setdefault('resolved_points', []).append(record)
    with open(meta_path, 'w') as f:
        json.dump(meta, f, indent=2, default=str)


def append_log(entry):
    path = os.path.join(RESOLVE_DIR, 'resolve_log.csv')
    new = pd.DataFrame([entry])
    if os.path.exists(path):
        new = pd.concat([pd.read_csv(path), new], ignore_index=True)
    new.to_csv(path, index=False)


def code_state():
    commit = os.popen('git rev-parse HEAD').read().strip()
    dirty = os.popen('git status --porcelain resolve_points.py run_pareto.py src').read().strip()
    return commit, (f'uncommitted: {dirty}' if dirty else 'clean')


def main():
    ap = argparse.ArgumentParser(description='Re-solve single points of a run_pareto.py front.')
    ap.add_argument('root', help='results folder under data/, e.g. pareto_runs_final_v2_curt')
    ap.add_argument('target', help="'Area:Year', e.g. CAISO:2050")
    ap.add_argument('points', nargs='*', type=int, help='point numbers as in the CSV (1 = epsilon_min)')
    ap.add_argument('--config', dest='config_path', default='config_Vsa5_kin.yaml')
    ap.add_argument('--tech-data', default='Vsa5', choices=sorted(build_tech_db_vsa2.TECH_SOURCES))
    ap.add_argument('--verify', type=int, metavar='P',
                    help="check the build: fix point P's design, solve its operation and compare "
                         "with the CSV; nothing is written")
    ap.add_argument('--time-limit', type=float, default=None,
                    help="override the front's time limit (a test: nothing is written)")
    ap.add_argument('--dry-run', action='store_true', help='solve, but write nothing')
    ap.add_argument('--reason', default='Mac sleep during the original solve counted against its time limit')
    args = ap.parse_args()

    os.chdir(R.MAIN_TREE)   # run_pareto's data paths are relative to the repository root
    site_key, year = args.target.split(':')
    year = int(year)
    front = f'{site_key}_{year}'
    root_dir = os.path.join('data', args.root)
    front_dir = os.path.join(root_dir, front)
    meta_path = os.path.join(front_dir, 'run_meta.json')
    with open(meta_path) as f:
        meta = json.load(f)
    df = pd.read_csv(os.path.join(front_dir, f'pareto_{front}.csv'))
    if meta.get('no_storage'):
        sys.exit('a no-storage front has a single point: re-run it with run_pareto.py')
    test = args.dry_run or args.time_limit is not None or args.verify is not None
    eps_grid = np.linspace(meta['epsilon_min'], meta['epsilon_max'], meta['epsilon_steps'])
    for k in args.points + ([args.verify] if args.verify else []):
        if not 1 <= k <= len(eps_grid):
            sys.exit(f'point {k} outside 1..{len(eps_grid)}')
        old = row_of(df, k)
        if old is not None and abs(old['epsilon_capex'] - eps_grid[k - 1]) > 1e-9 * abs(eps_grid[k - 1]):
            sys.exit(f"point {k}: CSV epsilon {old['epsilon_capex']} differs from the grid {eps_grid[k - 1]}")

    commit, state = code_state()
    print(f"{'=' * 78}\n{args.root} / {front}: points {args.points or '-'}"
          f"{' (test, nothing written)' if test else ''}\n"
          f"  gap {meta['mip_gap']:g}, time limit {args.time_limit or meta['time_limit']:g} s, "
          f"h2 case {meta['h2_case']}, curtail {meta['curtail']}, no import {meta['no_import']}; "
          f"code {commit[:7]} ({state})\n{'=' * 78}")

    model, farm, M = build(meta, args.config_path, args.tech_data)
    keep = meta['keep_time_limited']
    if keep:
        model.bestbound = Suffix(direction=Suffix.IMPORT)
    solver = make_solver(meta, args.time_limit or meta['time_limit'])
    ws_solver = make_solver(meta, WARM_START_LIMIT)
    aug = value(model.augmentation_weight)
    gdir = os.path.join(RESOLVE_DIR, 'gurobi')
    os.makedirs(gdir, exist_ok=True)
    glog = lambda k, part: os.path.join(gdir, f"{'test_' if test else ''}{args.root}_{front}_p{k}{part}.log")

    if args.verify:
        r = row_of(df, args.verify)
        fix_design(model, r)
        got, outcome = solve(model, ws_solver, eps_grid[args.verify - 1], keep, glog(args.verify, '_verify'))
        free_design(model)
        if got is None:
            sys.exit(f'verify: no solution ({outcome})')
        print(f"  [{now()}] verify point {args.verify} ({r['status']} in the CSV): {design_text(r)}\n"
              f"    net profit CSV {r['net_profit']:,.0f}  rebuilt model {got['net_profit']:,.0f}  "
              f"difference {(got['net_profit'] - r['net_profit']) / abs(r['net_profit']):+.2e} "
              f"(operation solve {outcome}, {got['solve_seconds']:.0f} s)")
        return

    if not test:
        print(f'  originals copied to {backup(args.root, root_dir, front_dir, front)}')
    for k in sorted(args.points):
        eps = eps_grid[k - 1]
        old, prev = row_of(df, k), row_of(df, k - 1)
        candidates = [(lbl, r) for lbl, r in (('previous point', prev), ('own incumbent', old))
                      if r is not None]
        start_label, start = max(candidates, key=lambda c: objective_at(c[1], eps, aug))
        was = (f"was {old['status']} (gap {pct(old['mip_gap'])}, profit {old['net_profit']:,.0f})"
               if old is not None else 'not in the CSV')
        print(f"\n  [{now()}] point {k}: eps={eps:,.0f}; {was}")
        print(f"    start from {start_label} ({design_text(start)}, CSV profit {start['net_profit']:,.0f})")

        fix_design(model, start)
        ws, ws_outcome = solve(model, ws_solver, eps, keep, glog(k, '_start'))
        free_design(model)
        print(f"    start solution: {ws_outcome}" + (f", profit {ws['net_profit']:,.0f} "
              f"({ws['solve_seconds']:.0f} s)" if ws else ' -- solving without a start'))

        row, outcome = solve(model, solver, eps, keep, glog(k, ''))
        if row is None:
            print(f'    ❌ no solution: {outcome}')
            continue
        row['point'] = k
        new_obj = row['net_profit'] + aug * row['s_slack']
        old_obj = objective_at(old, eps, aug) if old is not None else -np.inf
        use_new = row['status'] == 'optimal' or new_obj >= old_obj - 1e-9 * abs(old_obj)
        change = (new_obj - old_obj) / abs(old_obj) if old is not None else float('nan')
        print(f"    [{now()}] {outcome} in {row['solve_seconds']:.0f} s, gap "
              f"{pct(row['mip_gap'])}, profit {row['net_profit']:,.0f} | {design_text(row)}\n"
              f"      objective {change:+.4%} against the old row -> "
              f"{'replaces it' if use_new else 'old row kept (time-limited again, lower objective)'}")
        if test:
            continue

        full = dict(area=site_key, year=year, **row)
        if use_new:
            mask = df['point'] == k
            if mask.any():
                put_row(df, mask, full)
            else:
                df = pd.concat([df, pd.DataFrame([full])[df.columns]], ignore_index=True)
                df = df.sort_values('point', ignore_index=True)
            write_front(df, front_dir, site_key, year, farm, M)
            update_combined(root_dir, site_key, year, k, full)
        stamp = datetime.datetime.now().isoformat(timespec='seconds')
        record = dict(point=k, date=stamp, reason=args.reason, kept='new' if use_new else 'old',
                      start=start_label, warm_start_status=ws_outcome,
                      old_status=None if old is None else old['status'],
                      old_mip_gap=None if old is None else old['mip_gap'],
                      old_net_profit=None if old is None else old['net_profit'],
                      new_status=row['status'], new_mip_gap=row['mip_gap'],
                      new_net_profit=row['net_profit'], new_solve_seconds=row['solve_seconds'],
                      objective_change=change,
                      script='resolve_points.py', code_commit=commit, code_state=state)
        update_meta(meta_path, df, record)
        append_log(dict(root=args.root, area=site_key, year=year, **record,
                        start_design=design_text(start),
                        new_design=design_text(row), epsilon_capex=eps))
    print(f"\n  [{now()}] done: {args.root} / {front}")


if __name__ == '__main__':
    main()
