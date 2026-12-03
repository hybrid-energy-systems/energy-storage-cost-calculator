"""
Robustness cases for the reviewer comments, at the profit-maximising point.

The model is built exactly as run_pareto.py builds it (run_pv_only.build) and
then modified in place, without touching src/model.py:

  battery=False   battery removed: capacities, selection and charge binaries fixed
                  at zero, "exactly one battery" dropped
  mode            pv (all storage removed), free (at most one of each component,
                  minimum sizes kept), free0 (technology-specific minimum sizes only)
                  or forced (one battery and one complete hydrogen chain, as in the
                  Pareto runs)
  store=cavern    compressed tanks excluded, so the hydrogen store is the salt cavern
  fast_cavern     the cavern's injection/withdrawal limit (E/857 h) is removed, so it
                  charges as fast as the electrolyser and reconversion unit allow;
                  no compressor cost is added, an upper bound for the cavern
  curt            PV may be curtailed at no cost (run_pv_only.allow_curtailment)
  h2=False        hydrogen chain removed (capacities, selections and binaries fixed at zero)
  pv_zero         PV output set to zero in the scenario data: a standalone battery at the
                  same node, with the same prices, grid limit and size bounds
  battery_from    battery technology and size fixed to those of another case's design
                  (same site and year, read from results.csv)
  wear            battery wear cost [EUR per MWh discharged] added to the objective, a
                  linear stand-in for degradation (replacement cost / cycle life)
  no_import       no grid electricity into the hybrid plant, day-ahead or balancing
                  (run_pareto.forbid_import; the EEG 2023 s. 39o configuration)
  compress        daily price spreads shrunk by this share: every day-ahead, up- and
                  down-regulation price moves towards its day's mean, which is kept
                  (a proxy for many batteries arbitraging the same node)
  cap_price, cap_hours
                  capacity payment [EUR/kW/yr] for firm capacity accredited by duration,
                  for battery and hydrogen alike: firm MW <= power and <= usable energy /
                  cap_hours (battery 10-90 % state of charge; hydrogen 10-90 % of the store,
                  converted at the reconversion efficiency). No holding obligation, as in
                  duration-based de-rating (e.g. Great Britain's capacity market)
  cycles          battery cycle budget: annual discharge <= cycle_life / lifetime x capacity,
                  per chemistry, with cycle lives from the Vsa5 workbook ('data') or
                  overridden per chemistry, e.g. {'Sodium-ion': 6000}

Case groups:
  repro   no curtailment, battery, free and forced: must reproduce the Pareto runs
          (50Hertz 2050: 25.90 and 24.07 MEUR/yr)
  batch   curtailment references (pv, free, forced with battery), hydrogen without
          a battery (free, free0, forced) and the cavern checks

Results: data/robustness/results.csv (one row per site, year and case). With --dataset-tag,
another build of the dataset is read instead of the paper's (e.g. the tier-2 representative-day
variants 2050_k5, 2050_k5s and 2050_k3x) and the rows go to results_repdays.csv, one per site,
year, case and dataset tag, so results.csv only ever holds the paper's dataset.

Usage:
    python run_robustness.py 50Hertz:2050 --cases repro
    python run_robustness.py all --cases batch            # 4 sites, 2050
    python run_robustness.py CAISO:2050 --cases h2_forced_cavfast --dry-run
    python run_robustness.py 50Hertz:2050 CAISO:2050 --cases refs ref_forced --dataset-tag 2050_k5
"""

import argparse
import json
import os
import sys
import time

import pandas as pd
from pyomo.environ import Constraint, NonNegativeReals, Suffix, Var, value

import run_pv_only as P   # model code from this repository; build() identical to run_pareto
import run_h2_market as H
import run_seasonal_amplitude as SA

R = P.R
HERE = P.HERE
OUT_DIR = os.path.join(HERE, 'data', 'robustness')
MIP_GAP, TIME_LIMIT = 1e-3, 1200
DEFAULT_YEAR = 2050
TANK, CAVERN = 'Compressed H2 tanks', 'Salt cavern'
H2_COMPONENTS = ['Hydrogen Storage', 'Electrolyzer', 'Fuel Cell']
KEY = ['area', 'year', 'case', 'dataset_tag']   # the paper's dataset has one tag per site and year

CASE_DEFAULTS = dict(battery=True, mode='forced', store='both', fast_cavern=False, curt=True,
                     h2=True, pv_zero=False, battery_from=None, wear=0.0, no_import=False,
                     compress=0.0, cap_price=0.0, cap_hours=None, cycles=None)
CASES = {
    'repro_free': dict(mode='free', curt=False),
    'repro_forced': dict(mode='forced', curt=False),
    'ref_pv': dict(mode='pv'),
    'ref_free': dict(mode='free'),
    'ref_forced': dict(mode='forced'),
    'h2_free': dict(battery=False, mode='free'),
    'h2_free0': dict(battery=False, mode='free0'),
    'h2_forced': dict(battery=False, mode='forced'),
    'h2_forced_cavfast': dict(battery=False, mode='forced', store='cavern', fast_cavern=True),
    'h2_forced_cav': dict(battery=False, mode='forced', store='cavern'),
    'h2_free0_cavfast': dict(battery=False, mode='free0', fast_cavern=True),
    'batt_forced_cavfast': dict(mode='forced', store='cavern', fast_cavern=True),
    'batt_forced_cav': dict(mode='forced', store='cavern'),
    # standalone battery at the same node (no PV, so curtailment is irrelevant)
    'sa_battery_free': dict(mode='free', h2=False, pv_zero=True, curt=False),
    'sa_battery_fixed': dict(mode='free', h2=False, pv_zero=True, curt=False, battery_from='ref_free'),
    # degradation: wear cost per MWh discharged for cycle lives of 10,000 / 6,000 / 4,000
    'deg_4': dict(mode='free', wear=4.0),
    'deg_7': dict(mode='free', wear=7.0),
    'deg_10.5': dict(mode='free', wear=10.5),
    # no grid import into the hybrid plant (the EEG 2023 s. 39o configuration)
    'ni_pv': dict(mode='pv', no_import=True),
    'ni_free': dict(mode='free', no_import=True),
    'ni_forced': dict(mode='forced', no_import=True),
    # spread compression: many batteries at one node
    'sc_25': dict(mode='free', compress=0.25),
    'sc_50': dict(mode='free', compress=0.50),
    # degradation by chemistry: dataset cycle lives, and pessimistic sodium-ion
    'cyc_data': dict(mode='free', cycles='data'),
    'cyc_na6000': dict(mode='free', cycles={'Sodium-ion': 6000}),
}
# capacity payments: firm capacity accredited by duration, battery and hydrogen alike
for _h in (4, 24, 72):
    for _p in (50, 100, 150, 200):
        CASES[f'cap_{_h}h_{_p}'] = dict(mode='free', cap_price=float(_p), cap_hours=float(_h))
GROUPS = {
    'repro': ['repro_free', 'repro_forced'],
    'batch': [c for c in CASES if not c.startswith(('repro', 'sa_', 'deg_'))],
    'refs': ['ref_pv', 'ref_free'],
    'standalone': ['sa_battery_free', 'sa_battery_fixed'],
    'degradation': ['deg_4', 'deg_7', 'deg_10.5'],
    'noimport': ['ni_pv', 'ni_free', 'ni_forced'],
    'compression': ['sc_25', 'sc_50'],
    'cycles': ['cyc_data', 'cyc_na6000'],
    'capacity': [c for c in CASES if c.startswith('cap_')],
}


# ------------------------------------------------------------------------------
# Model modifications
# ------------------------------------------------------------------------------

def remove_battery(m):
    for b in m.battery_options:
        m.select_battery[b].fix(0)
        m.z_cap_battery[b].fix(0)
    m.E_batt_bar.fix(0)
    m.one_battery_constraint.deactivate()
    for idx in m.y_bat_ch:
        m.y_bat_ch[idx].fix(0)


def cavern_only(m):
    m.select_hydrogen[TANK].fix(0)
    m.z_cap_h2[TANK].fix(0)


def remove_cavern_rate_limit(m):
    for (h, t, w) in list(m.h2_kinetic_prod.keys()):
        if h == CAVERN:
            m.h2_kinetic_prod[h, t, w].deactivate()
            m.h2_kinetic_used[h, t, w].deactivate()


def remove_h2(m):
    for h in m.hydrogen_options:
        m.select_hydrogen[h].fix(0)
        m.z_cap_h2[h].fix(0)
    for e in m.electrolyzer_options:
        m.select_electrolyzer[e].fix(0)
        m.z_cap_el[e].fix(0)
    for f in m.fuel_cell_options:
        m.select_fuel_cell[f].fix(0)
        m.z_cap_fc[f].fix(0)
    for v in (m.H_bar, m.P_el_bar, m.P_fc_bar):
        v.fix(0)
    for con in (m.one_hydrogen_constraint, m.one_electrolyzer_constraint, m.one_fuel_cell_constraint):
        con.deactivate()
    for idx in m.y_h2_ch:
        m.y_h2_ch[idx].fix(0)


def fix_battery(m, name, size):
    """Battery technology and size fixed (a missing technology means no battery)."""
    if not isinstance(name, str) or name == 'None' or size <= 0:
        remove_battery(m)
        return
    for b in m.battery_options:
        m.select_battery[b].fix(1 if b == name else 0)
        m.z_cap_battery[b].fix(size if b == name else 0)
    m.E_batt_bar.fix(size)


def add_wear_cost(m, wear):
    """Wear cost per MWh discharged, weighted and annualised like the objective's other terms."""
    m.wear_cost = 365 * wear * sum(m.pi[t, w] * sum(m.z_discharge[b, t, w] for b in m.battery_options)
                                   for t in m.t for w in m.w)
    m.objective.expr = m.objective.expr - m.wear_cost


def add_capacity_market(m, price, hours, config):
    """Capacity payment [EUR/kW/yr] for firm capacity accredited by duration (see module doc).

    Accreditation uses the capacities of the selected technologies (z_cap_*): the continuous
    H_bar and E_batt_bar are unconstrained when no technology is selected, so they must not be
    used here. Firm MW is limited by
      battery:   discharge power, and usable energy (10-90 %) x discharge efficiency / hours
      hydrogen:  reconversion power, the store's withdrawal rate (kinetic limit) x reconversion
                 efficiency, and usable stored hydrogen (10-90 %) x reconversion efficiency / hours
      together:  the grid connection (1.5 x plant MW)."""
    kinetic = config['model_params']['general'].get('kinetic_limited_h2_techs', [])
    m.firm_b = Var(domain=NonNegativeReals, doc='Accredited battery capacity [MW]')
    m.firm_f = Var(m.fuel_cell_options, domain=NonNegativeReals, doc='Accredited H2-to-power capacity [MW]')
    m.firm_b_power = Constraint(expr=m.firm_b <= sum(m.battery_gamma_dis[b] * m.z_cap_battery[b]
                                                     for b in m.battery_options))
    m.firm_b_energy = Constraint(expr=hours * m.firm_b <= 0.8 * sum(
        m.battery_discharge_efficiency[b] * m.z_cap_battery[b] for b in m.battery_options))
    m.firm_f_power = Constraint(m.fuel_cell_options, rule=lambda m, f: m.firm_f[f] <= m.z_cap_fc[f])
    h2_needed = sum(m.firm_f[f] / m.fc_efficiency[f] for f in m.fuel_cell_options)   # MW of H2
    m.firm_f_energy = Constraint(expr=hours * h2_needed <= 0.8 * sum(
        m.h2_discharge_efficiency[h] * m.z_cap_h2[h] for h in m.hydrogen_options))
    if any(h in kinetic for h in m.hydrogen_options):
        m.firm_f_rate = Constraint(expr=h2_needed <= sum(
            m.h2_gamma_dis[h] * m.z_cap_h2[h] if h in kinetic else m.P_fc_bar.ub * m.select_hydrogen[h]
            for h in m.hydrogen_options))
    m.firm_grid = Constraint(expr=m.firm_b + sum(m.firm_f[f] for f in m.fuel_cell_options)
                             <= 1.5 * m.Emax)
    m.capacity_revenue = price * 1e3 * (m.firm_b + sum(m.firm_f[f] for f in m.fuel_cell_options))
    m.objective.expr = m.objective.expr + m.capacity_revenue


def cycle_lives(year, overrides=None, source=None):
    """Cycle life per battery chemistry from the Vsa5 workbook (equivalent full cycles to 80 %)."""
    src = source or os.path.join(P.CODE_ROOT, R.build_tech_db_vsa2.TECH_SOURCES['Vsa5'])
    xl = pd.ExcelFile(src)
    out = {}
    for sheet in xl.sheet_names:
        if sheet.endswith(f'_{year}'):
            df = xl.parse(sheet)
            if 'cycle_life' in df.columns and df['cycle_life'].notna().any():
                out[sheet[:-len(f'_{year}')]] = float(df['cycle_life'].dropna().iloc[0])
    out.update(overrides or {})
    return out


def add_cycle_budget(m, lives):
    """Annual discharge of each chemistry <= cycle_life / calendar lifetime x its capacity."""
    def rule(m, b):
        if b not in lives:
            return Constraint.Skip
        per_year = lives[b] / value(m.battery_lifetime[b])
        return (365 * sum(m.pi[t, w] * m.z_discharge[b, t, w] for t in m.t for w in m.w)
                <= per_year * m.z_cap_battery[b])
    m.cycle_budget = Constraint(m.battery_options, rule=rule)


def apply_case(m, config, case, battery_design=None, year=None):
    if case['mode'] == 'pv':
        P.remove_storage(m)
    else:
        if not case['battery']:
            remove_battery(m)
        if case['mode'] in ('free', 'free0'):
            comps = H2_COMPONENTS + (['Battery'] if case['battery'] else [])
            H.remove_mandate(m, config, comps, keep_floor=case['mode'] == 'free')
        if not case['h2']:
            remove_h2(m)
        if battery_design is not None:
            fix_battery(m, *battery_design)
        if case['store'] == 'cavern':
            cavern_only(m)
        if case['fast_cavern']:
            remove_cavern_rate_limit(m)
        if case['wear']:
            add_wear_cost(m, case['wear'])
        if case['cap_price']:
            add_capacity_market(m, case['cap_price'], case['cap_hours'], config)
        if case['cycles']:
            add_cycle_budget(m, cycle_lives(year, None if case['cycles'] == 'data' else case['cycles']))
    if case['curt']:
        P.allow_curtailment(m)
    if case['no_import']:
        P.forbid_import(m)


def transformed_file(site_key, year, version, tag, pv_zero=False, compress=0.0):
    """Copy of the site's scenario data for this year with PV set to zero and/or every price
    column's within-day deviations from its day's mean shrunk by the share `compress`."""
    paths = SA.DATASET_PATHS(site_key, version, tag)
    df = pd.read_csv(os.path.join(HERE, paths['scenario']))
    df = df[(df['Year'] == year) & (df['Area'] == paths['area'])].copy()
    if pv_zero:
        df[[f'PV_Hour_{h}' for h in range(24)]] = 0.0
    if compress:
        for prefix in ('Price', 'Price_Up', 'Price_Down'):
            cols = [f'{prefix}_Hour_{h}' for h in range(24)]
            mean = df[cols].mean(axis=1)
            df[cols] = df[cols].sub(mean, axis=0).mul(1 - compress).add(mean, axis=0)
    label = ('_pv0' if pv_zero else '') + (f'_sc{int(round(100 * compress))}' if compress else '')
    path = os.path.join(OUT_DIR, 'inputs', f"dataset_{R.SITES[site_key]['stem']}_{year}{label}.csv")
    os.makedirs(os.path.dirname(path), exist_ok=True)
    df.to_csv(path, index=False)
    return path


def design_of(site_key, year, case_name):
    """(battery technology, size) of an earlier case's design at the same site and year."""
    path = os.path.join(OUT_DIR, 'results.csv')
    df = pd.read_csv(path) if os.path.exists(path) else pd.DataFrame()
    hit = df[(df.get('area') == site_key) & (df.get('year') == year) & (df.get('case') == case_name)] \
        if len(df) else df
    if hit.empty:
        raise RuntimeError(f'design {case_name} for {site_key} {year} not in {path}: run it first')
    r = hit.iloc[-1]
    return r['Battery'], float(r['battery_capacity_mwh'])


# ------------------------------------------------------------------------------
# Solve and report
# ------------------------------------------------------------------------------

def chain_fixed_cost(m):
    """Annualised capital plus fixed O&M of the hydrogen chain (the paper's C_fix)."""
    store = sum((value(m.h2_capex_normalized[h]) * value(m.CRF_h2[h]) + value(m.h2_fixed_om[h]))
                * value(m.z_cap_h2[h]) for h in m.hydrogen_options)
    el = sum((value(m.el_capex[e]) * value(m.CRF_el[e]) + value(m.el_fixed_om[e]))
             * value(m.z_cap_el[e]) for e in m.electrolyzer_options)
    fc = sum((value(m.fc_capex[f]) * value(m.CRF_fc[f]) + value(m.fc_fixed_om[f]))
             * value(m.z_cap_fc[f]) for f in m.fuel_cell_options)
    return store + el + fc


def run_case(site_key, year, name, args, solver, state):
    case = dict(CASE_DEFAULTS, **CASES[name])
    tag = P.dataset_tag_for(year, args.dataset_tag)
    battery_design = design_of(site_key, year, case['battery_from']) if case['battery_from'] else None
    if case['pv_zero'] or case['compress']:
        SA.use_scenario_file(site_key, transformed_file(site_key, year, args.version, tag,
                                                        case['pv_zero'], case['compress']))
    try:
        model, meta = P.build(site_key, year, args.config_path, args.version, args.tech_data, tag)
    finally:
        R.site_paths = SA.DATASET_PATHS   # every other case reads the dataset's own files
    config = R.load_config(args.config_path)
    for h in (TANK, CAVERN):
        if h not in model.hydrogen_options:
            raise RuntimeError(f'{h!r} not among the hydrogen options {list(model.hydrogen_options)}')
    apply_case(model, config, case, battery_design, year)
    if case['mode'] != 'pv':
        model.epsilon_capex.set_value(1e9)   # epsilon constraint slack: max-profit solve
    if args.dry_run:
        return None, 0.0

    model.bestbound = Suffix(direction=Suffix.IMPORT)
    ok, result, seconds = R.solve_once(solver, model, name)
    at_limit = not ok and 'with a feasible solution' in str(result.solver.message or '')
    if not (ok or at_limit):
        raise RuntimeError(f'no solution: {result.solver.termination_condition}')
    row = SA.report(model)
    bound, obj = model.bestbound.get(model.objective), value(model.objective)
    c_fix = chain_fixed_cost(model)
    chain_cost = row['cost_store'] + row['cost_el'] + row['cost_fc']
    vom = chain_cost - c_fix
    built = row['el_capacity_mw'] > 0 and row['fc_capacity_mw'] > 0   # snapshot zeroes values below 1e-3
    row.update(status='time_limit' if at_limit else str(result.solver.termination_condition),
               best_bound=bound, mip_gap=abs(bound - obj) / abs(obj) if bound is not None else None,
               battery_wear_cost=value(model.wear_cost) if case['wear'] else 0.0,
               capacity_revenue=value(model.capacity_revenue) if case['cap_price'] else 0.0,
               firm_battery_mw=value(model.firm_b) if case['cap_price'] else None,
               firm_h2_mw=(sum(value(model.firm_f[f]) for f in model.fuel_cell_options)
                           if case['cap_price'] else None),
               chain_fixed_cost=c_fix, chain_vom=vom,
               chain_recovery=(row['h2_da_value'] - vom) / c_fix if built and c_fix > 0 else None)
    kw = meta['plant_capacity_mw'] * 1e3
    return dict(area=site_key, year=year, case=name, **case, data_version=args.version,
                tech_data=args.tech_data, config=os.path.basename(args.config_path),
                plant_capacity_mw=meta['plant_capacity_mw'], dataset_tag=tag,
                net_profit_per_kw=row['net_profit'] / kw, solve_seconds=seconds,
                **row, **state), seconds


def results_name(args):
    """results.csv for the paper's dataset; results_repdays.csv for another build (--dataset-tag)."""
    return 'results_repdays.csv' if args.dataset_tag else 'results.csv'


def save(rows, name='results.csv'):
    os.makedirs(OUT_DIR, exist_ok=True)
    path = os.path.join(OUT_DIR, name)
    new = pd.DataFrame(rows)
    if os.path.exists(path):   # a re-run replaces the same case
        old = pd.read_csv(path)
        old = old[~old.set_index(KEY).index.isin(new.set_index(KEY).index)]
        new = pd.concat([old, new], ignore_index=True)
    new.to_csv(path, index=False)
    return path


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('targets', nargs='+', help=f"'Area:Year' pairs, or 'all' (4 sites, {DEFAULT_YEAR})")
    ap.add_argument('--cases', nargs='+', default=['batch'],
                    help=f"case names or groups: {sorted(GROUPS)} + {list(CASES)}")
    ap.add_argument('--data-version', dest='version', default='v2', choices=sorted(R.DATA_VERSIONS))
    ap.add_argument('--tech-data', default='Vsa5')
    ap.add_argument('--dataset-tag', default=None,
                    help="dataset build to read instead of the paper's, e.g. 2050_k5 "
                         "(results then go to results_repdays.csv)")
    ap.add_argument('--config', dest='config_path',
                    default=os.path.join(P.DEFAULT_CODE_ROOT, 'config_Vsa5_kin.yaml'))
    ap.add_argument('--solver', default='gurobi_ampl')
    ap.add_argument('--time-limit', type=float, default=TIME_LIMIT, help='per solve [s]')
    ap.add_argument('--code-root', default=P.DEFAULT_CODE_ROOT)
    ap.add_argument('--dry-run', action='store_true', help='build and modify the models only')
    args = ap.parse_args()

    targets = ([(s, DEFAULT_YEAR) for s in R.SITES] if args.targets == ['all'] else
               [(t.split(':')[0], int(t.split(':')[1])) for t in args.targets])
    names = []
    for c in args.cases:
        for n in GROUPS.get(c, [c]):
            if n not in CASES:
                sys.exit(f'unknown case {n!r}')
            if n not in names:
                names.append(n)

    state = P.code_state()
    print(f"model code: {P.CODE_ROOT} @ {state['commit'][:7]}"
          f"{' (src/ has uncommitted changes)' if state['src_dirty'] else ''}")
    solver = None
    if not args.dry_run:
        solver = R.make_solver(args.solver, mip_gap=MIP_GAP, time_limit=args.time_limit)
        if args.solver == 'gurobi_ampl':
            solver.options.update({'bestbound': 1})   # .bestbound suffix on the objective

    rows, path = [], None
    for name in names:   # each case completes for every site before the next starts
        for site_key, year in targets:
            t0 = time.time()
            try:
                row, _ = run_case(site_key, year, name, args, solver, state)
            except Exception as exc:
                print(f'  ❌ {site_key} {year} {name}: {exc}', file=sys.stderr)
                continue
            if row is None:
                print(f'  {site_key} {year} [{name}] built, not solved ({time.time() - t0:.0f}s)')
                continue
            rows.append(row)
            path = save([row], results_name(args))
            rec = row['chain_recovery']
            print(f"  {site_key} {year}{' ' + args.dataset_tag if args.dataset_tag else ''} [{name}] {row['status']} | profit {row['net_profit'] / 1e6:.2f} M€/yr "
                  f"({row['net_profit_per_kw']:.1f} €/kW) | {row['Battery']} {row['battery_capacity_mwh']:.0f} MWh | "
                  f"{row['Electrolyzer']} {row['el_capacity_mw']:.1f} MW, {row['Hydrogen']} "
                  f"{row['h2_capacity_mwh']:.0f} MWh, {row['FuelCell']} {row['fc_capacity_mw']:.1f} MW | "
                  f"recovery {'-' if rec is None else f'{rec:.0%}'} ({time.time() - t0:.0f}s)")
    if path:
        print(f'\n✅ {len(rows)} solves -> {path}')
        meta_name = 'run_meta_repdays.json' if args.dataset_tag else 'run_meta.json'
        with open(os.path.join(OUT_DIR, meta_name), 'w') as f:
            json.dump(dict(args=vars(args), cases={n: dict(CASE_DEFAULTS, **CASES[n]) for n in names},
                           **state), f, indent=2)


if __name__ == '__main__':
    main()
