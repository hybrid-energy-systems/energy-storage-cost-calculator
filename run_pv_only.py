"""
PV-only reference for the storage Pareto runs.

The Pareto runs report the net profit of the whole plant, which includes the
PV plant's own market revenue. This script solves the same plant with every
storage and hydrogen component fixed at zero, so that the value added by
storage at each Pareto point is

    V(eps) = net_profit(eps) - Pi_PV

The model has no curtailment variable, so all PV output must be sold even at
negative prices. Each site and year is therefore solved twice:

    no_curt   exactly the market model of the Pareto runs
    curt      PV may be curtailed at no cost (0 <= e_curt <= e)

which brackets the storage value (storage and curtailment both absorb
negative-price energy, so curtailment is worth more without storage):

    net_profit(eps) - Pi_PV[curt]  <=  V(eps)  <=  net_profit(eps) - Pi_PV[no_curt]

Model code, config and technology database are imported from the
new-tech-dataset worktree, i.e. the code that produced the Pareto runs. This
folder's src/ is an older model version and must not be used here. Scenario
data are read from this folder's data/ (written by dataset_builder; the v2
files are identical to the worktree copies).

Usage:
    python run_pv_only.py all                     # 4 sites x 2025/2030/2040/2050
    python run_pv_only.py CAISO:2050 50Hertz:2025
    python run_pv_only.py all --dry-run           # build and check, no solver
"""

import argparse
import json
import os
import subprocess
import sys
import time

import pandas as pd

HERE = os.path.dirname(os.path.abspath(__file__))
DEFAULT_CODE_ROOT = os.path.join(os.path.dirname(HERE), 'esc-new-tech-dataset')


def _code_root_from_argv(argv):
    """Resolve --code-root before the model imports below need it."""
    for i, arg in enumerate(argv):
        if arg == '--code-root' and i + 1 < len(argv):
            return os.path.abspath(argv[i + 1])
        if arg.startswith('--code-root='):
            return os.path.abspath(arg.split('=', 1)[1])
    return DEFAULT_CODE_ROOT


CODE_ROOT = _code_root_from_argv(sys.argv)
sys.path.insert(0, CODE_ROOT)  # must shadow this folder's older src/

from pyomo.environ import Constraint, NonNegativeReals, Var, value  # noqa: E402

import run_pareto as R  # noqa: E402
import src.model  # noqa: E402
from src.loader import (load_combined_scenario_price_data,  # noqa: E402
                        load_day_to_cluster_mapping,
                        load_technology_data_from_db)
from src.model import build_model  # noqa: E402

if not os.path.realpath(src.model.__file__).startswith(os.path.realpath(CODE_ROOT)):
    sys.exit(f"src.model was imported from {src.model.__file__}, not from {CODE_ROOT}")

YEARS = [2025, 2030, 2040, 2050]
TAG_2025 = '2025_deterministic'   # same dataset build as the 2025 Pareto runs
OUT_DIR = os.path.join(HERE, 'data', 'pv_only')


def dataset_tag_for(year, override=None):
    if override:
        return override
    return TAG_2025 if year == 2025 else R.DATASET_TAG


def code_state():
    """Commit of the model code, and whether src/ has uncommitted changes."""
    def git(*args):
        return subprocess.run(['git', '-C', CODE_ROOT, *args],
                              capture_output=True, text=True).stdout.strip()
    return dict(commit=git('rev-parse', 'HEAD'),
                src_dirty=bool(git('status', '--porcelain', 'src')))


# ------------------------------------------------------------------------------
# Model
# ------------------------------------------------------------------------------

def build(site_key, year, config_path, version, tech_data, tag):
    """Build the model exactly as run_pareto.run() does, before any solve."""
    config = R.load_config(config_path)
    site = R.site_paths(site_key, version, tag)
    scenario_csv = os.path.join(HERE, site['scenario'])
    mapping_csv = os.path.join(HERE, site['mapping'])

    M, farm = R.plant_capacity(scenario_csv, site['area'], year)
    db_path = os.path.join(CODE_ROOT, build_db_relpath(M, tech_data))
    if not os.path.exists(db_path):
        raise FileNotFoundError(f"{db_path} missing -- run run_pareto.py for this plant size first")

    (e_data, pi_data, scenarios, lambda_d, lambda_up, lambda_dw,
     plant_capacity_mw) = load_combined_scenario_price_data(scenario_csv, year=year,
                                                           area=site['area'])
    tech = load_technology_data_from_db(db_path, R.retarget_tech_years(config, year))

    gp = config['model_params']['general']
    gp['producer_capacity'] = plant_capacity_mw   # also sets the 1.5 x Emax grid limit
    for component in ['battery', 'hydrogen', 'electrolyzer', 'fuel_cell']:
        gp[f'{component}_capacity_min'] = gp[f'{component}_capacity_min_ratio'] * plant_capacity_mw
        gp[f'{component}_capacity_max'] = gp[f'{component}_capacity_max_ratio'] * plant_capacity_mw

    day_sequence, _ = load_day_to_cluster_mapping(mapping_csv, year=year, area=site['area'])
    pi_data, _ = R.corrected_pi(pi_data, scenario_csv, site['area'], year, day_sequence)

    model = build_model(e_data, pi_data, scenarios, tech, config,
                        lambda_d, lambda_up, lambda_dw, day_sequence)
    meta = dict(area=site_key, year=year, farm=farm, plant_capacity_mw=M,
                data_version=version, dataset_tag=tag, scenarios=len(scenarios),
                scenario_file=scenario_csv, mapping_file=mapping_csv,
                config=config_path, tech_db=db_path)
    return model, meta


def build_db_relpath(M, tech_data):
    """Path of the technology database run_pareto builds for plant size M."""
    return os.path.join('data', 'tech_db',
                        f"energy_storage_components_data_M{M:g}_{tech_data}_melted_long.csv")


def remove_storage(model):
    """Fix every storage and hydrogen capacity, and every binary, at zero."""
    for cap in (model.E_batt_bar, model.H_bar, model.P_el_bar, model.P_fc_bar):
        cap.fix(0)
    # "exactly one technology per category" becomes "none selected"
    for con in (model.one_battery_constraint, model.one_hydrogen_constraint,
                model.one_electrolyzer_constraint, model.one_fuel_cell_constraint):
        con.deactivate()
    for var in model.component_objects(Var, active=True):
        for v in var.values():
            if v.is_binary():
                v.fix(0)
    # Ccapex is now 0, so the epsilon constraint forces s_slack = 0 and the
    # objective equals the expected annual profit of the PV plant alone.
    model.epsilon_capex.set_value(0)


def allow_curtailment(model):
    """Replace the energy balance with one that lets PV output be curtailed."""
    model.e_curt = Var(model.t, model.w, domain=NonNegativeReals, doc="Curtailed PV [MW]")

    def curt_limit_rule(m, t, w):
        return m.e_curt[t, w] <= m.e[t, w]
    model.curt_limit = Constraint(model.t, model.w, rule=curt_limit_rule)

    # Same terms as model.py's regulation_rule, plus curtailment
    def balance_curt_rule(m, t, w):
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


# ------------------------------------------------------------------------------
# Reporting
# ------------------------------------------------------------------------------

def annual(model, f):
    """Probability-weighted annual sum of f(t, w), same weighting as the objective."""
    return 365 * sum(value(model.pi[t, w]) * f(t, w) for t in model.t for w in model.w)


def naive_da_revenue(model):
    """All PV sold day-ahead with perfect foresight -- a sanity check only."""
    return annual(model, lambda t, w: value(model.lambdaD[t, w]) * value(model.e[t, w]))


def solved_row(model):
    m = model
    profit = value(m.objective) - value(m.augmentation_weight) * value(m.s_slack)
    if abs(value(m.Ccapex)) > 1e-6 or abs(value(m.s_slack)) > 1e-3:
        raise RuntimeError(f"storage not removed: Ccapex={value(m.Ccapex)}, s_slack={value(m.s_slack)}")
    curtailed = (annual(m, lambda t, w: value(m.e_curt[t, w])) if hasattr(m, 'e_curt') else 0.0)
    return dict(
        pi_pv=profit,
        da_revenue=annual(m, lambda t, w: value(m.lambdaD[t, w]) * value(m.eD[t])),
        balancing_revenue=annual(m, lambda t, w: value(m.lambdaUP[t, w]) * value(m.eUP[t, w])
                                 + value(m.lambdaDW[t, w]) * value(m.eDW[t, w])),
        curtailed_mwh=curtailed,
    )


def save(rows, version):
    os.makedirs(OUT_DIR, exist_ok=True)
    path = os.path.join(OUT_DIR, f'pv_only_{version}.csv')
    new = pd.DataFrame(rows)
    if os.path.exists(path):   # keep results for targets not re-run this time
        old = pd.read_csv(path)
        key = ['area', 'year', 'dataset_tag', 'variant']
        old = old[~old.set_index(key).index.isin(new.set_index(key).index)]
        new = pd.concat([old, new], ignore_index=True)
    new.sort_values(['area', 'year', 'variant']).to_csv(path, index=False)
    return path


# ------------------------------------------------------------------------------
# Driver
# ------------------------------------------------------------------------------

def run_target(site_key, year, args, solver, state):
    tag = dataset_tag_for(year, args.dataset_tag)
    t0 = time.time()
    model, meta = build(site_key, year, args.config_path, args.version, args.tech_data, tag)
    remove_storage(model)
    base = dict(meta, **state, naive_da_revenue=naive_da_revenue(model),
                pv_mwh=annual(model, lambda t, w: value(model.e[t, w])))
    print(f"  built in {time.time() - t0:.0f}s | PV {base['pv_mwh'] / 1e3:,.1f} GWh/yr, "
          f"naive DA revenue {base['naive_da_revenue'] / 1e6:.2f} M€/yr")

    rows = []
    for variant in ['no_curt', 'curt']:
        if variant == 'curt':
            allow_curtailment(model)
        if args.dry_run:
            print(f"    [{variant}] dry run: model built, not solved")
            continue
        ok, result, seconds = R.solve_once(solver, model, variant)
        if not ok:
            print(f"    [{variant}] no solution: {result.solver.termination_condition}")
            continue
        row = dict(base, variant=variant, solve_seconds=seconds, **solved_row(model))
        row['pi_pv_eur_per_kw'] = row['pi_pv'] / (meta['plant_capacity_mw'] * 1e3)
        rows.append(row)
        print(f"    [{variant}] Pi_PV = {row['pi_pv'] / 1e6:.3f} M€/yr "
              f"({row['pi_pv_eur_per_kw']:.1f} €/kW-yr), curtailed "
              f"{row['curtailed_mwh'] / 1e3:,.1f} GWh/yr")
    return rows


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('targets', nargs='+', help="'Area:Year' pairs, or 'all'")
    ap.add_argument('--data-version', dest='version', default='v2', choices=sorted(R.DATA_VERSIONS))
    ap.add_argument('--tech-data', default='Vsa5')
    ap.add_argument('--config', dest='config_path',
                    default=os.path.join(DEFAULT_CODE_ROOT, 'config_Vsa5_kin.yaml'))
    ap.add_argument('--dataset-tag', default=None,
                    help=f"override the dataset build (default: {TAG_2025} for 2025, "
                         f"{R.DATASET_TAG} otherwise)")
    ap.add_argument('--solver', default='gurobi_ampl')
    ap.add_argument('--time-limit', type=float, default=600)
    ap.add_argument('--code-root', default=DEFAULT_CODE_ROOT,
                    help='worktree holding the model code (resolved before import)')
    ap.add_argument('--dry-run', action='store_true', help='build and check the models only')
    args = ap.parse_args()

    if args.targets == ['all']:
        targets = [(s, y) for s in R.SITES for y in YEARS]
    else:
        targets = [(spec.split(':')[0], int(spec.split(':')[1])) for spec in args.targets]

    state = code_state()
    print(f"model code: {CODE_ROOT} @ {state['commit'][:7]}"
          f"{' (src/ has uncommitted changes)' if state['src_dirty'] else ''}")
    solver = None if args.dry_run else R.make_solver(args.solver, mip_gap=1e-6,
                                                     time_limit=args.time_limit)

    rows = []
    for site_key, year in targets:
        print(f"\n{site_key} {year}")
        try:
            rows += run_target(site_key, year, args, solver, state)
        except Exception as exc:  # keep going; report at the end
            print(f"  ❌ {site_key} {year} failed: {exc}", file=sys.stderr)
        if rows:
            path = save(rows, args.version)   # after every target, so partial runs survive

    if rows:
        print(f"\n✅ {len(rows)} results -> {path}")
        with open(os.path.join(OUT_DIR, f'pv_only_{args.version}_meta.json'), 'w') as f:
            json.dump(dict(args=vars(args), **state), f, indent=2)


if __name__ == '__main__':
    main()
