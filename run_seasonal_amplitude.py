"""
Seasonal-amplitude sensitivity: does hydrogen start to compete with batteries
when the seasonal swing grows?

A price-taking plant only gains from seasonal storage through seasonal price
differences, so the lever is the seasonal amplitude of prices. Each season's
day-ahead, up- and down-regulation prices are shifted by the same amount,

    lambda'_{s,t} = lambda_{s,t} + (k - 1) (m_s - m),     m = sum_s P_s m_s,

where m_s is the probability-weighted mean day-ahead price of season s and
P_s the season probability of the objective. k = 1 is the dataset; k = 2
doubles every season's distance from the annual mean. The annual mean price
and every daily price shape (the battery's arbitrage spreads) are unchanged.

A second lever scales the seasonal amplitude of PV output in the same form,
E'_s = E_s + (k_pv - 1)(E_s - E) for the mean daily energy E_s of season s,
by scaling each season's hourly profiles (clipped at the plant rating), to
show that output seasonality alone does not create value for a price-taker.
The weakest season reaches zero output near k_pv = 1.66 at the German sites.

Larger k pushes spring prices far below zero. The market model of the paper
has no curtailment, so any sink would earn from avoiding negative-price
sales; curtailment is therefore allowed by default (run_pv_only's
allow_curtailment), and --no-curt reproduces the paper's model at k = 1.

Modes, each a max-profit solve:
    pv      all storage removed (reference Pi_PV for the storage value)
    forced  one battery, one H2 store, one electrolyser, one reconversion unit
            at the paper's minimum sizes (the Pareto runs' max-profit point)
    free    at most one of each, minimum sizes kept if built (paper's free mode)
    free0   at most one of each, technology-specific minimum sizes only

Results: data/seasonal_amplitude/results.csv (one row per k, PV scale, mode, curtailment).

--no-import forbids grid electricity into the plant, day-ahead and balancing (the EEG 2023 §39o
configuration: run_pv_only.forbid_import, as in run_robustness's ni_* cases). Its rows go to
results_noimport.csv, so results.csv and every reader of it are unchanged.

Usage:
    python run_seasonal_amplitude.py 50Hertz:2050 --k 1 2 3 4 6 8
    python run_seasonal_amplitude.py 50Hertz:2050 --k 1 --kpv 2
    python run_seasonal_amplitude.py 50Hertz:2050 --k 1 --no-curt --modes forced free
    python run_seasonal_amplitude.py 50Hertz:2050 --k 1 4 8 --dry-run
    python run_seasonal_amplitude.py 50Hertz:2050 --k 1 --kpv 1 1.5 --no-import
"""

import argparse
import json
import os
import sys
import time
from collections import Counter

import numpy as np
import pandas as pd
from pyomo.environ import Suffix, value

import run_pv_only as P   # worktree on sys.path; build() identical to run_pareto
import run_h2_market as H

R = P.R
HERE = P.HERE
OUT_DIR = os.path.join(HERE, 'data', 'seasonal_amplitude')
MIP_GAP, TIME_LIMIT = 1e-3, 1200
SEASONS = R.SEASON_NAMES
HOURS = range(24)
PRICE_COLS = [f'{p}_Hour_{h}' for p in ('Price', 'Price_Up', 'Price_Down') for h in HOURS]
DA_COLS = [f'Price_Hour_{h}' for h in HOURS]
PV_COLS = [f'PV_Hour_{h}' for h in HOURS]
ALL_COMPONENTS = ['Battery', 'Hydrogen Storage', 'Electrolyzer', 'Fuel Cell']
KEY = ['area', 'year', 'k_price', 'k_pv', 'curtailment', 'mode']
DATASET_PATHS = R.site_paths   # the dataset's own files, kept before use_scenario_file patches R


# ------------------------------------------------------------------------------
# Scaled scenario data
# ------------------------------------------------------------------------------

def site_rows(site_key, year, version, tag):
    paths = DATASET_PATHS(site_key, version, tag)
    df = pd.read_csv(os.path.join(HERE, paths['scenario']))
    df = df[(df['Year'] == year) & (df['Area'] == paths['area'])].reset_index(drop=True)
    mp = pd.read_csv(os.path.join(HERE, paths['mapping']))
    mp = mp[(mp['Year'] == year) & (mp['Area'] == paths['area'])]
    return df, mp


def day_weights(df, mp):
    """Weight of each row within its season: mapping-corrected cluster share x scenario probability
    (the weighting corrected_pi gives the objective)."""
    days, season_days = Counter(zip(mp['Season'], mp['Cluster'])), Counter(mp['Season'])
    return np.array([days[(s, c)] / season_days[s] * p
                     for s, c, p in zip(df['Season'], df['Cluster'], df['Scenario_Prob'])])


def season_stats(df, w):
    """Mean day-ahead price and mean daily PV energy per season, and the season probabilities."""
    price = pd.Series(df[DA_COLS].mean(axis=1).values * w).groupby(df['Season']).sum()
    pv = pd.Series(df[PV_COLS].sum(axis=1).values * w).groupby(df['Season']).sum()
    prob = df.drop_duplicates('Season').set_index('Season')['Season_Prob']
    return price[SEASONS], pv[SEASONS], prob[SEASONS]


def scale(df, w, k_price, k_pv):
    """Stretch the seasonal amplitude of prices by k_price and of PV energy by k_pv."""
    price, pv, prob = season_stats(df, w)
    out = df.copy()
    shift = (k_price - 1) * (price - (prob * price).sum())
    out[PRICE_COLS] = out[PRICE_COLS].add(out['Season'].map(shift).values, axis=0)
    factor = 1 + (k_pv - 1) * (1 - (prob * pv).sum() / pv)   # E'_s = E_s + (k_pv - 1)(E_s - E)
    if (factor <= 0).any():
        raise ValueError(f'k_pv={k_pv} gives a non-positive PV factor: {factor.round(2).to_dict()}')
    scaled = out[PV_COLS].mul(out['Season'].map(factor).values, axis=0)
    out[PV_COLS] = scaled.clip(upper=out['Farm_MW'].iloc[0], axis=None)
    return out


def describe(df, w):
    price, pv, prob = season_stats(df, w)
    neg = pd.Series((df[DA_COLS].values < 0).mean(axis=1) * w).groupby(df['Season']).sum()[SEASONS]
    d = {f'price_{s.lower()}': price[s] for s in SEASONS}
    d.update({f'pv_flh_day_{s.lower()}': pv[s] / df['Farm_MW'].iloc[0] for s in SEASONS})
    d.update({f'neg_share_{s.lower()}': neg[s] for s in SEASONS})
    d.update(price_mean=(prob * price).sum(), pv_mwh_day=(prob * pv).sum(),
             spread_winter_spring=price['Winter'] - price['Spring'],
             spread_max_min=price.max() - price.min())
    return d


def write_inputs(site_key, year, version, tag, k_price, k_pv):
    df, mp = site_rows(site_key, year, version, tag)
    w = day_weights(df, mp)
    scaled = scale(df, w, k_price, k_pv)
    stem = R.SITES[site_key]['stem']
    path = os.path.join(OUT_DIR, 'inputs', f'dataset_{stem}_{year}_kp{k_price:g}_kv{k_pv:g}.csv')
    os.makedirs(os.path.dirname(path), exist_ok=True)
    scaled.to_csv(path, index=False)
    return path, describe(scaled, w)


def use_scenario_file(site_key, path):
    """Point run_pareto.site_paths (used by run_pv_only.build) at the scaled file;
    the day-to-cluster mapping stays the dataset's."""
    def patched(key, version, tag=R.DATASET_TAG):
        paths = DATASET_PATHS(key, version, tag)
        return dict(paths, scenario=path) if key == site_key else paths
    R.site_paths = patched


# ------------------------------------------------------------------------------
# Solve and report
# ------------------------------------------------------------------------------

def annual(m, f):
    return 365 * sum(value(m.pi[t, w]) * f(t, w) for t in m.t for w in m.w)


def by_season(m, f):
    """Probability-weighted annual sum of f(t, w) per season. The season index is t // (24 n)
    for n representative days per season (t // 72 in the paper's dataset)."""
    out = dict.fromkeys(SEASONS, 0.0)
    hours_per_season = 24 * R.clusters_per_season_of(m)
    for t in m.t:
        s = SEASONS[t // hours_per_season]
        out[s] += 365 * sum(value(m.pi[t, w]) * f(t, w) for w in m.w)
    return out


def h2_levels(m):
    """Expected range of the H2 level over the year, total and inter-day (seasonal) part [MWh]."""
    pw = {w: sum(value(m.pi[t, w]) for t in m.t) for w in m.w}
    norm = sum(pw.values())
    total, inter = 0.0, 0.0
    for w in m.w:
        base = np.array([value(m.H_inter[d, w]) for d in m.real_days])
        intra = np.array([[value(m.Hstored[m.day_to_repday[d] * 24 + g, w]) for g in HOURS]
                          for d in m.real_days])
        level = base[:, None] + intra
        total += pw[w] / norm * (level.max() - level.min())
        inter += pw[w] / norm * (base.max() - base.min())
    return total, inter


def report(m):
    el_in = lambda t, w: sum(value(m.z_el_in[e, t, w]) for e in m.electrolyzer_options)
    fc_out = lambda t, w: sum(value(m.z_fc_out[f, t, w]) for f in m.fuel_cell_options)
    ch = lambda t, w: sum(value(m.z_charge[b, t, w]) for b in m.battery_options)
    dis = lambda t, w: sum(value(m.z_discharge[b, t, w]) for b in m.battery_options)
    lam = lambda t, w: value(m.lambdaD[t, w])
    row = dict(net_profit=value(m.objective) - value(m.augmentation_weight) * value(m.s_slack),
               ccapex=value(m.Ccapex),
               cost_battery=value(m.Cbattery), cost_store=value(m.Chydrogen),
               cost_el=value(m.Celectrolyzer), cost_fc=value(m.Cfuel_cell),
               h2_da_value=annual(m, lambda t, w: lam(t, w) * (fc_out(t, w) - el_in(t, w))),
               battery_da_value=annual(m, lambda t, w: lam(t, w) * (dis(t, w) - ch(t, w))),
               el_in_mwh=annual(m, el_in), fc_out_mwh=annual(m, fc_out),
               battery_throughput_mwh=annual(m, dis),
               curtailed_mwh=annual(m, lambda t, w: value(m.e_curt[t, w])) if hasattr(m, 'e_curt') else 0.0,
               **R.snapshot(m))
    row['h2_chain_net'] = row['h2_da_value'] - row['cost_store'] - row['cost_el'] - row['cost_fc']
    if row['el_capacity_mw'] > 0:
        row['el_full_load_h'] = row['el_in_mwh'] / row['el_capacity_mw']
        row.update({f'el_in_{s.lower()}': v for s, v in by_season(m, el_in).items()})
        row.update({f'fc_out_{s.lower()}': v for s, v in by_season(m, fc_out).items()})
    if row['h2_capacity_mwh'] > 0:
        row['h2_level_range_mwh'], row['h2_inter_range_mwh'] = h2_levels(m)
    return row


def run_mode(site_key, year, mode, curt, args, solver):
    tag = P.dataset_tag_for(year)
    model, meta = P.build(site_key, year, args.config_path, args.version, args.tech_data, tag)
    config = R.load_config(args.config_path)
    if mode == 'pv':
        P.remove_storage(model)
    elif mode in ('free', 'free0'):
        H.remove_mandate(model, config, ALL_COMPONENTS, keep_floor=mode == 'free')
    if curt:
        P.allow_curtailment(model)
    if args.no_import:
        P.forbid_import(model)
    if args.dry_run:
        return meta, None, 0.0
    model.bestbound = Suffix(direction=Suffix.IMPORT)
    ok, result, seconds = R.solve_once(solver, model, mode)
    at_limit = not ok and 'with a feasible solution' in str(result.solver.message or '')
    if not (ok or at_limit):   # a time-limited incumbent is kept, flagged, with its gap
        raise RuntimeError(f'no solution: {result.solver.termination_condition}')
    row = report(model)
    bound, obj = model.bestbound.get(model.objective), value(model.objective)
    row.update(status='time_limit' if at_limit else str(result.solver.termination_condition),
               best_bound=bound, mip_gap=abs(bound - obj) / abs(obj) if bound is not None else None)
    return meta, row, seconds


def save(rows, name='results.csv'):
    path = os.path.join(OUT_DIR, name)
    new = pd.DataFrame(rows)
    if os.path.exists(path):   # a re-run replaces the same case
        old = pd.read_csv(path)
        old = old[~old.set_index(KEY).index.isin(new.set_index(KEY).index)]
        new = pd.concat([old, new], ignore_index=True)
    new.sort_values(KEY).to_csv(path, index=False)
    return path


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('target', help="'Area:Year', e.g. 50Hertz:2050")
    ap.add_argument('--k', type=float, nargs='+', default=[1.0], help='price amplitude factors')
    ap.add_argument('--kpv', type=float, nargs='+', default=[1.0], help='PV amplitude factors')
    ap.add_argument('--modes', nargs='+', default=['pv', 'free', 'forced'],
                    choices=['pv', 'forced', 'free', 'free0'])
    ap.add_argument('--no-curt', action='store_true', help="the paper's market model (no curtailment)")
    ap.add_argument('--no-import', action='store_true',
                    help='no grid electricity into the plant (EEG 2023 §39o); rows go to results_noimport.csv')
    ap.add_argument('--data-version', dest='version', default='v2', choices=sorted(R.DATA_VERSIONS))
    ap.add_argument('--tech-data', default='Vsa5')
    ap.add_argument('--config', dest='config_path',
                    default=os.path.join(P.DEFAULT_CODE_ROOT, 'config_Vsa5_kin.yaml'))
    ap.add_argument('--solver', default='gurobi_ampl')
    ap.add_argument('--time-limit', type=float, default=TIME_LIMIT, help='per solve [s]')
    ap.add_argument('--code-root', default=P.DEFAULT_CODE_ROOT)
    ap.add_argument('--dry-run', action='store_true', help='write the scaled inputs and build the models only')
    args = ap.parse_args()

    site_key, year = args.target.split(':')[0], int(args.target.split(':')[1])
    curt = not args.no_curt
    results_name = 'results_noimport.csv' if args.no_import else 'results.csv'
    state = P.code_state()
    print(f"model code: {P.CODE_ROOT} @ {state['commit'][:7]}"
          f"{' (src/ has uncommitted changes)' if state['src_dirty'] else ''}")
    solver = None if args.dry_run else R.make_solver(args.solver, mip_gap=MIP_GAP, time_limit=args.time_limit)
    if args.solver == 'gurobi_ampl' and solver is not None:
        solver.options.update({'bestbound': 1})   # .bestbound suffix on the objective

    rows, path = [], None
    for k_pv in args.kpv:
        for k_price in args.k:
            tag = P.dataset_tag_for(year)
            csv, stats = write_inputs(site_key, year, args.version, tag, k_price, k_pv)
            use_scenario_file(site_key, csv)
            print(f"\n{site_key} {year}{'  no import' if args.no_import else ''}  k_price={k_price:g} k_pv={k_pv:g}  "
                  f"winter-spring {stats['spread_winter_spring']:.1f} €/MWh, "
                  f"season means " + ' / '.join(f"{stats[f'price_{s.lower()}']:.1f}" for s in SEASONS)
                  + f", negative hours spring {stats['neg_share_spring']:.0%}")
            for mode in args.modes:
                t0 = time.time()
                try:
                    meta, row, seconds = run_mode(site_key, year, mode, curt, args, solver)
                except Exception as exc:
                    print(f'  ❌ {mode}: {exc}', file=sys.stderr)
                    continue
                if row is None:
                    print(f'    [{mode}] built, not solved ({time.time() - t0:.0f}s)')
                    continue
                row = dict(area=site_key, year=year, k_price=k_price, k_pv=k_pv, curtailment=curt,
                           mode=mode, plant_capacity_mw=meta['plant_capacity_mw'],
                           scenario_file=os.path.relpath(csv, HERE), solve_seconds=seconds,
                           **stats, **row, **state)
                if args.no_import:
                    row['no_import'] = True
                rows.append(row)
                path = save([row], results_name)   # after every solve, so partial runs survive
                print(f"    [{mode}] profit {row['net_profit'] / 1e6:.2f} M€/yr | "
                      f"{row['Battery']} {row['battery_capacity_mwh']:.0f} MWh | {row['Electrolyzer']} "
                      f"{row['el_capacity_mw']:.1f} MW, {row['Hydrogen']} {row['h2_capacity_mwh']:.0f} MWh, "
                      f"{row['FuelCell']} {row['fc_capacity_mw']:.1f} MW | H2 chain net "
                      f"{row['h2_chain_net'] / 1e6:+.2f} M€/yr ({time.time() - t0:.0f}s)")
    if path:
        print(f'\n✅ {len(rows)} solves -> {path}')
        meta_name = 'run_meta_noimport.json' if args.no_import else 'run_meta.json'
        with open(os.path.join(OUT_DIR, meta_name), 'w') as f:
            json.dump(dict(args=vars(args), **state), f, indent=2)


if __name__ == '__main__':
    main()
