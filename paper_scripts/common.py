"""
Shared paths, style and data loaders for the revision figures and tables.

Base case: PV curtailment allowed. Every loader here reads the curtailment runs
(Pareto roots *_curt, robustness rows with curt=True, case C rows with curt=True).
The old scripts (make_nature_*.py, plot_f*.py) and their outputs are not touched:
figures go to paper_scripts/figures, tables to paper_scripts/tables.
"""

import glob
import json
import os
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.abspath(os.path.join(HERE, '..'))
if ROOT not in sys.path:
    sys.path.insert(0, ROOT)

import numpy as np
import pandas as pd

import ne_style as S

DATA = os.path.join(ROOT, 'data')
FIG_DIR = os.path.join(HERE, 'figures')
TAB_DIR = os.path.join(HERE, 'tables')
S.OUT_DIR = FIG_DIR          # S.save() now writes the new figures here, never to the old folder

SITES = ['50Hertz', 'TenneT', 'CAISO', 'NYISO']
YEARS = [2025, 2030, 2040, 2050]
BATTERY_MAX_RATIO = 10.0     # config_Vsa5*: battery_capacity_max_ratio
PER_KW = 'EUR kW$_{\\mathrm{PV}}^{-1}$ yr$^{-1}$'
SITE_SHORT = {'50Hertz': 'Weesow-Willmersdorf', 'TenneT': 'Schornhof',
              'CAISO': 'Solar Star', 'NYISO': 'Cider Solar Farm'}

PARETO_ROOT = {2025: 'pareto_runs_2025_deterministic_curt', 'default': 'pareto_runs_final_v2_curt'}
CAISO_STORE_ROOT = {'tank': 'pareto_runs_Vsa5_v2_CAISO_tank_curt',
                    'cavern': 'pareto_runs_Vsa5_v2_CAISO_cavern_curt'}
DISPATCH_DIR = os.path.join(DATA, 'h2_dispatch_curt')
ROBUST_CSV = os.path.join(DATA, 'robustness', 'results.csv')
MARKET_CSV = os.path.join(DATA, 'h2_market', 'results_v2.csv')
# Free choice without minimum sizes, curtailment allowed (run 2026-12-05), kept in its own file: the old
# make_nature_tables.py takes the last matching row without a curtailment filter, so these rows in
# results_v2.csv would change the old Table 2. (Likewise results_v2_S3_other_prices.csv, unused here.)
MARKET_FREE0_CSV = os.path.join(DATA, 'h2_market', 'results_v2_free0_curt.csv')
CO2_CASES_CSV = os.path.join(DATA, 'h2_market', 'co2_cases.csv')
CO2_STEPS_CSV = os.path.join(DATA, 'h2_market', 'co2_steps.csv')


def pareto_root(year):
    return PARETO_ROOT.get(year, PARETO_ROOT['default'])


def load_front(site, year, root=None):
    """Pareto front of the curtailment base case, sorted by annualised storage CAPEX."""
    folder = os.path.join(DATA, root or pareto_root(year), f'{site}_{year}')
    df = pd.read_csv(glob.glob(os.path.join(folder, 'pareto_*.csv'))[0])
    meta = json.load(open(os.path.join(folder, 'run_meta.json')))
    if meta.get('curtail') is not True:
        raise ValueError(f'{folder} is not a curtailment run')
    return df.sort_values('ccapex').reset_index(drop=True), meta


def robustness():
    """Robustness results of the curtailment base case (latest row per case, site and year)."""
    r = pd.read_csv(ROBUST_CSV)
    r = r[r['curt'] == True]
    return r.drop_duplicates(['case', 'area', 'year'], keep='last').set_index(['case', 'area', 'year'])


def robust_row(rob, case, site, year=2050):
    return rob.loc[(case, site, year)]


def pv_only(rob, site, year):
    """Expected annual net profit of the PV plant without storage (EUR/yr), curtailment allowed."""
    return float(robust_row(rob, 'ref_pv', site, year)['net_profit'])


def market():
    """Case C and related hydrogen-market rows of the curtailment base case, with grid import."""
    m = pd.concat([pd.read_csv(MARKET_CSV), pd.read_csv(MARKET_FREE0_CSV)], ignore_index=True)
    m = m[m['curt'] == True].copy()
    m['no_import'] = m['no_import'].fillna(False).astype(bool)
    return m


def market_row(m, site, year=2050, study='C', **match):
    sub = m[(m['area'] == site) & (m['year'] == year) & (m['study'] == study)]
    for k, v in match.items():
        sub = sub[np.isclose(sub[k].astype(float), v)] if isinstance(v, float) else sub[sub[k] == v]
    return None if sub.empty else sub.iloc[-1]


def fmt(v, nd=0, dash='--'):
    """Number for LaTeX: thousands separator {,}, proper minus sign, dash if missing."""
    if v is None or (isinstance(v, float) and np.isnan(v)):
        return dash
    s = f'{v:,.{nd}f}'.replace(',', '{,}')
    return s.replace('-', '$-$') if v < 0 else s
