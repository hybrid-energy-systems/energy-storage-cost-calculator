"""
Main-text tables for the Nature Energy submission (LaTeX, booktabs).

    Table 1  profit-maximising designs and storage value, all sites and years
    Table 2  counterfactual and policy cases, 2050

Inputs: Pareto runs (final_v2, 2025 deterministic), PV-only runs, H2 dispatch
summary, H2 market study (data/h2_market/results_v2.csv) and the capacity-price
register (reports/Hydrogen economics parameter sources.md, rows K2, K3, K5).
Numbers are also written to data/discussion/ as CSV.

Usage:
    python make_nature_tables.py
"""

import json
import os

import numpy as np
import pandas as pd

from plot_f1_pareto import SITES, load_pv_only
from plot_f6_waterfall import load_site as load_bridge

HERE = os.path.dirname(os.path.abspath(__file__))
DATA = os.path.join(HERE, 'data')
OUT = os.path.join(HERE, 'paper', 'tables')
BATT_SHORT = {'Li-ion LFP': 'LFP', 'Sodium-ion': 'Na-ion', 'Li-ion NMC': 'NMC',
              'Vanadium RFB': 'VRFB', 'Na-S': 'NaS'}
SITE_ROW = {'50Hertz': 'Weesow-Willmersdorf', 'TenneT': 'Schornhof',
            'CAISO': 'Solar Star', 'NYISO': 'Cider Solar Farm'}
# Capacity prices in EUR2025 per kW-yr (register K2, K3, K5); per installed kW
CAPACITY_BENCHMARK = {'50Hertz': '$\\leq$207$^{f}$', 'TenneT': '$\\leq$207$^{f}$',
                      'CAISO': '119--126$^{g}$', 'NYISO': '45$^{h}$'}


def fmt(v, nd=0, dash='--'):
    if v is None or (isinstance(v, float) and np.isnan(v)):
        return dash
    s = f'{v:,.{nd}f}'.replace(',', '{,}')
    return s.replace('-', '$-$') if v < 0 else s


# ------------------------------------------------------------------------------
# Table 1
# ------------------------------------------------------------------------------

def table1():
    t = pd.read_csv(os.path.join(DATA, 'discussion', 'table1_designs.csv'))
    lines = [
        '\\begin{table}[!htbp]',
        '\\centering',
        '\\caption{\\textbf{Profit-maximising storage designs and the value they add.} Forced mode '
        '(one battery and one complete hydrogen chain must be built). Monetary values in EUR$_{2025}$ '
        'per kW of PV capacity and year; storage value is the plant\'s expected annual net profit '
        'minus that of the same plant without storage. Sizes refer to the profit-maximising point.}',
        '\\label{tab:designs}',
        '\\footnotesize',
        '\\setlength{\\tabcolsep}{3.5pt}',
        '\\begin{tabular}{@{}llrcccrrrrr@{}}',
        '\\toprule',
        ' & & PV & \\multicolumn{3}{c}{Profit-maximising design} & \\multicolumn{2}{c}{Storage CAPEX$^{a}$} '
        '& \\multicolumn{2}{c}{Storage value} & \\\\',
        '\\cmidrule(lr){4-6}\\cmidrule(lr){7-8}\\cmidrule(lr){9-10}',
        'Site & Year & only$^{e}$ & Battery & Battery & H$_2$ store & Min. & Max. & at min. & at max. & Break-even \\\\',
        ' & & & & (MWh\\,MW$^{-1}$) & (MWh\\,MW$^{-1}$) & & & CAPEX & profit & CAPEX$^{b}$ \\\\',
        '\\midrule',
    ]
    for k, site in enumerate(SITES):
        sub = t[t['site'] == site]
        for j, (_, r) in enumerate(sub.iterrows()):
            name = SITE_ROW[site] if j == 0 else ''
            batt = f"{r['batt_h']:.1f}" + ('$^{c}$' if r['batt_bound'] else '')
            h2 = f"{r['h2_mwh'] / r['M']:.2f}"
            year = f"{int(r['year'])}" + ('$^{d}$' if r['pts'] != '20/20' else '')
            lines.append(f"{name} & {year} & {fmt(r['pv_only'])} & {BATT_SHORT.get(r['batt'], r['batt'])} & {batt} & {h2} & "
                         f"{fmt(r['capex_min'])} & {fmt(r['capex_max'])} & {fmt(r['value_min'])} & "
                         f"{fmt(r['value_max'])} & {fmt(r['breakeven_capex'])} \\\\")
        if k < len(SITES) - 1:
            lines.append('\\addlinespace')
    lines += [
        '\\bottomrule',
        '\\end{tabular}',
        '\\begin{flushleft}',
        '\\footnotesize',
        '$^{a}$ Annualised capital expenditure at the two ends of the Pareto front. '
        '$^{b}$ Storage CAPEX at which the value added by storage turns positive (linear '
        'interpolation between Pareto points); -- if it stays negative. '
        '$^{c}$ Battery at its upper size bound of 10\\,MWh per MW of PV. '
        '$^{d}$ Pareto points solved within the time limit: 11 of 20 (2040) and 17 of 20 (2050). '
        'The hydrogen chain at the profit-maximising point is always a PEM electrolyser and a hydrogen '
        'engine of 0.1\\,MW per MW of PV (their minimum sizes) with compressed-gas tanks; the store '
        'exceeds its minimum of 1\\,MWh per MW only where shown. Battery power is a quarter of its '
        'energy capacity (4-h duration). $^{e}$ Expected annual net profit of the PV plant without storage.',
        '\\end{flushleft}',
        '\\end{table}',
    ]
    return '\n'.join(lines)


# ------------------------------------------------------------------------------
# Table 2
# ------------------------------------------------------------------------------

def market_row(res, site, study, **match):
    sub = res[(res['area'] == site) & (res['year'] == 2050) & (res['study'] == study)]
    for k, v in match.items():
        sub = sub[np.isclose(sub[k].astype(float), v)] if isinstance(v, float) else sub[sub[k] == v]
    if study == 'S3' and 'region' in sub.columns:   # only runs with the corrected green rule
        sub = sub[sub['region'].notna()]
    return None if sub.empty else sub.iloc[-1]


def table2():
    res = pd.read_csv(os.path.join(DATA, 'h2_market', 'results_v2.csv'))
    pv = load_pv_only()
    cols = {}
    for site in SITES:
        meta = json.load(open(os.path.join(DATA, 'pareto_runs_final_v2', f'{site}_2050', 'run_meta.json')))
        M = meta['plant_capacity_mw']
        kw = M * 1e3
        bridge = load_bridge(site, 2050, 3.0)
        free = market_row(res, site, 'free')
        free0 = market_row(res, site, 'free0')
        s1 = market_row(res, site, 'S1', h2_price=3.0)
        g0 = market_row(res, site, 'S3', s_kg=0.0)
        g1 = market_row(res, site, 'S3', s_kg=1.0)

        def profit(r):
            return None if r is None else r['net_profit'] / kw

        def h2_built(r):
            if r is None:
                return None
            if max(r['el_capacity_mw'], r['h2_capacity_mwh'], r['fc_capacity_mw']) <= 1e-3:
                return 'none'
            return (f"{r['el_capacity_mw'] / M:.2f}/{r['h2_capacity_mwh'] / M:.2f}/"
                    f"{r['fc_capacity_mw'] / M:.2f}")

        extra = None
        if g0 is not None and g1 is not None:
            d_kt = g1['h2_sold_kt'] - g0['h2_sold_kt']
            paid = g1['subsidy_paid'] / 1e6
            extra = (d_kt, paid, 100 * d_kt / g1['h2_sold_kt'] if g1['h2_sold_kt'] > 0 else np.nan)
        cols[site] = dict(
            pv=pv.loc[(site, 2050), 'no_curt'] / kw, forced=meta['max_profit'] / kw,
            chain=bridge['steps']['p2p'], missing=bridge['missing_money_per_kw_fc'],
            free=profit(free), free_h2=h2_built(free), free0=profit(free0), free0_h2=h2_built(free0),
            s1=profit(s1), s1_el=None if s1 is None else s1['el_capacity_mw'] / M,
            s1_kt=None if s1 is None else s1['h2_sold_kt'],
            g0=profit(g0), g0_el=None if g0 is None else g0['el_capacity_mw'] / M,
            g0_kt=None if g0 is None else g0['h2_sold_kt'],
            g1=profit(g1), g1_extra=extra)
    c = pd.DataFrame(cols).T
    c.to_csv(os.path.join(DATA, 'discussion', 'table2_cases.csv'))

    def row(label, key, nd=1, f=None):
        cells = []
        for s in SITES:
            v = c.loc[s, key]
            cells.append(f(v) if f else fmt(v, nd))
        return f'{label} & ' + ' & '.join(cells) + ' \\\\'

    lines = [
        '\\begin{table}[!htbp]',
        '\\centering',
        '\\caption{\\textbf{Counterfactual and policy cases, 2050.} Expected annual net profit of the '
        'plant at its profit-maximising design in EUR$_{2025}$ per kW of PV capacity and year, '
        'unless stated otherwise. In cases B and C every component may be omitted; in C the plant may '
        'also sell hydrogen at 3\\,EUR\\,kg$^{-1}$.}',
        '\\label{tab:cases}',
        '\\footnotesize',
        '\\setlength{\\tabcolsep}{4pt}',
        '\\begin{tabular}{@{}lrrrr@{}}',
        '\\toprule',
        'Case & ' + ' & '.join(SITE_ROW[s] for s in SITES) + ' \\\\',
        '\\midrule',
        '\\multicolumn{5}{@{}l}{\\textit{A. Mandated hydrogen chain (forced mode)}} \\\\',
        row('PV plant without storage', 'pv'),
        row('Forced mode, battery and hydrogen chain', 'forced'),
        row('\\quad of which hydrogen chain (net)$^{a}$', 'chain'),
        row('\\quad missing money (EUR per kW of H$_2$-to-power)$^{b}$', 'missing', 0),
        '\\addlinespace',
        '\\multicolumn{5}{@{}l}{\\textit{B. Free choice, no hydrogen sale}} \\\\',
        row('Free mode, minimum sizes kept', 'free'),
        row('\\quad hydrogen chain built$^{c}$', 'free_h2', f=lambda v: v if isinstance(v, str) else '--'),
        row('Free mode, no minimum sizes', 'free0'),
        row('\\quad hydrogen chain built$^{c}$', 'free0_h2', f=lambda v: v if isinstance(v, str) else '--'),
        '\\addlinespace',
        '\\multicolumn{5}{@{}l}{\\textit{C. Hydrogen sold at 3\\,EUR\\,kg$^{-1}$, no mandate}} \\\\',
        row('Any electricity$^{d}$', 's1'),
        row('\\quad electrolyser (MW per MW of PV); H$_2$ sold (kt\\,yr$^{-1}$)', 's1_el',
            f=None) .replace('\\\\', '\\\\'),
    ]
    # electrolyser size and volume in one cell
    lines[-1] = ('\\quad electrolyser (MW\\,MW$^{-1}$); H$_2$ sold (kt\\,yr$^{-1}$) & ' + ' & '.join(
        f"{fmt(c.loc[s, 's1_el'], 2)}; {fmt(c.loc[s, 's1_kt'], 1)}" for s in SITES) + ' \\\\')
    lines += [
        row('Renewable electricity only$^{e}$', 'g0'),
        '\\quad electrolyser (MW\\,MW$^{-1}$); H$_2$ sold (kt\\,yr$^{-1}$) & ' + ' & '.join(
            f"{fmt(c.loc[s, 'g0_el'], 2)}; {fmt(c.loc[s, 'g0_kt'], 1)}" for s in SITES) + ' \\\\',
        row('\\quad plus a premium of 1\\,EUR\\,kg$^{-1}$ for 10 years', 'g1'),
        '\\quad additional H$_2$ (kt\\,yr$^{-1}$); premium paid (MEUR\\,yr$^{-1}$)$^{i}$ & ' + ' & '.join(
            (f"{fmt(c.loc[s, 'g1_extra'][0], 2)}; {fmt(c.loc[s, 'g1_extra'][1], 1)}"
             if isinstance(c.loc[s, 'g1_extra'], tuple) else '--') for s in SITES) + ' \\\\',
        '\\addlinespace',
        '\\multicolumn{5}{@{}l}{\\textit{D. Capacity-market benchmark (EUR per kW and year)}} \\\\',
        'Capacity price available to the H$_2$-to-power unit & ' +
        ' & '.join(CAPACITY_BENCHMARK[s] for s in SITES) + ' \\\\',
        '\\bottomrule',
        '\\end{tabular}',
        '\\begin{flushleft}',
        '\\footnotesize',
        '$^{a}$ Market value of the chain\'s operation at day-ahead prices minus its annualised '
        'capital and fixed O\\&M cost (Fig.~\\ref{fig:bridge}). '
        '$^{b}$ Annual payment per kW of hydrogen-to-power capacity that would make the mandated '
        'chain break even. '
        '$^{c}$ Electrolyser (MW), hydrogen store (MWh) and hydrogen-to-power (MW) per MW of PV; '
        '``none\'\' if no component is built. '
        '$^{d}$ The electrolyser may draw grid electricity in any hour; its size reaches the upper '
        'bound of 1.5\\,MW per MW of PV at the US sites. '
        '$^{e}$ Germany: Delegated Regulation (EU) 2023/1184 as implemented in Methods (hourly '
        'matching from 2030; grid electricity only when the day-ahead price is below '
        'max(20, 0.36$\\times$EUA)\\,EUR\\,MWh$^{-1}$ and within the plant\'s unused PV output). '
        'United States: hourly matching with the plant\'s own PV output (45V rule). '
        '$^{f}$ German StromVKG bid cap per installed kW of a hydrogen-ready engine (first awards '
        'due November 2026). $^{g}$ CAISO system resource adequacy, 2025. '
        '$^{h}$ NYISO rest-of-state capacity price, 2025/26 (New York City: 117). '
        '$^{i}$ Premium levelised over the electrolyser lifetime (factor 0.60).',
        '\\end{flushleft}',
        '\\end{table}',
    ]
    return '\n'.join(lines)


if __name__ == '__main__':
    os.makedirs(OUT, exist_ok=True)
    for name, fn in (('Table1', table1), ('Table2', table2)):
        tex = fn()
        with open(os.path.join(OUT, f'{name}.tex'), 'w') as f:
            f.write(tex + '\n')
        print(f'saved paper/tables/{name}.tex')
