"""
Main-text tables of the revised paper (LaTeX, booktabs), curtailment base case.

    Table 1        counterfactual and policy cases, 2050 (cases table; Table 1 in the latest version)
    Table 2        profit-maximising designs and the value they add, all sites and years
    ED_robustness  Extended Data: robustness and sensitivity of storage value and H2 cost recovery, 2050
    ED_robustness_v2  the same numbers, narrower (2026-12-08): plant names on two lines, shorter labels
    ED_co2inputs   Extended Data (2026-12-08): inputs of the CO2 accounting and the plants' emissions,
                   from co2_metric.py and data/h2_market/co2_cases.csv

Inputs (all with PV curtailment allowed):
    Pareto runs        data/pareto_runs_final_v2_curt, data/pareto_runs_2025_deterministic_curt
    max-profit solves  data/robustness/results.csv (ref_*, sa_battery_free, ni_*, sc_*, cyc_soft_*,
                       batt_forced_cavfast), data/robustness/results_repdays.csv
                       (the capacity-payment runs cap_* are not reported: dropped from the paper 2026-12-06)
    full-year checks   data/full_year/results.csv (base designs dispatched over the 2025 hours)
    hydrogen sale      data/h2_market/results_v2.csv (case C, premium rows) and
                       results_v2_free0_curt.csv (free choice without minimum sizes)

Outputs: paper_scripts/tables/Table1.tex, Table2.tex, ED_robustness.tex, ED_robustness_v2.tex and the
numbers as CSV.

Usage:
    python paper_scripts/make_tables.py
"""

import os

import numpy as np
import pandas as pd

import common as C

BATT_SHORT = {'Li-ion LFP': 'LFP', 'Sodium-ion': 'Na-ion', 'Li-ion NMC': 'NMC',
              'Vanadium RFB': 'VRFB', 'Na-S': 'NaS'}
# Table 1 column heads: long plant names on two lines, to keep the table narrow
HEAD = {'50Hertz': '\\shortstack[r]{Weesow-\\\\Willmersdorf}', 'TenneT': 'Schornhof',
        'CAISO': 'Solar Star', 'NYISO': '\\shortstack[r]{Cider\\\\Solar Farm}'}


# ------------------------------------------------------------------------------
# Table 2: designs
# ------------------------------------------------------------------------------

def designs(rob):
    rows = []
    for site in C.SITES:
        for year in C.YEARS:
            df, meta = C.load_front(site, year)
            M = meta['plant_capacity_mw']
            kw = M * 1e3
            pv = C.pv_only(rob, site, year)
            top = df.loc[df['net_profit'].idxmax()]
            value = (df['net_profit'] - pv) / kw
            capex = df['ccapex'] / kw
            breakeven = np.nan          # first crossing from negative to non-negative storage value
            for i in range(1, len(df)):
                if value.iloc[i - 1] < 0 <= value.iloc[i]:
                    x0, x1, y0, y1 = capex.iloc[i - 1], capex.iloc[i], value.iloc[i - 1], value.iloc[i]
                    breakeven = x0 + (0 - y0) * (x1 - x0) / (y1 - y0)
                    break
            if value.iloc[0] >= 0:
                breakeven = capex.iloc[0]
            tl = df['status'] == 'time_limit'
            rows.append(dict(
                site=site, year=year, M=M, pv_only=pv / kw,
                batt=top['Battery'], batt_h=top['battery_capacity_mwh'] / M,
                batt_bound=bool(top['battery_capacity_mwh'] >= C.BATTERY_MAX_RATIO * M * 0.999),
                h2=top['Hydrogen'], h2_mwh=top['h2_capacity_mwh'], el=top['Electrolyzer'],
                el_mw=top['el_capacity_mw'], fc=top['FuelCell'], fc_mw=top['fc_capacity_mw'],
                capex_min=capex.iloc[0], capex_max=top['ccapex'] / kw,
                value_min=value.iloc[0], value_max=value.max(), breakeven_capex=breakeven,
                ret_first=(df['net_profit'].iloc[1] - df['net_profit'].iloc[0]) /
                          (df['ccapex'].iloc[1] - df['ccapex'].iloc[0]),
                points=len(df), time_limited=int(tl.sum()),
                time_limited_max_gap=float(df.loc[tl, 'mip_gap'].max()) if tl.any() else np.nan))
    t = pd.DataFrame(rows)
    t.to_csv(os.path.join(C.TAB_DIR, 'table2_designs.csv'), index=False)

    # facts the footnotes state, checked against the data
    chain_min = (np.isclose(t['el_mw'] / t['M'], 0.1, atol=1e-3).all()
                 and np.isclose(t['fc_mw'] / t['M'], 0.1, atol=1e-3).all())
    print('designs: electrolyser and H2-to-power at 0.1 MW/MW everywhere:', chain_min,
          '| electrolysers', sorted(t['el'].unique()), '| H2-to-power', sorted(t['fc'].unique()),
          '| stores', sorted(t['h2'].unique()))
    return t


def table2(t):
    notes = []   # (key, text) in order of first use; letters follow that order

    def fn(key, text):
        if key not in [k for k, _ in notes]:
            notes.append((key, text))
        return f"$^{{{'abcdefghij'[[k for k, _ in notes].index(key)]}}}$"

    tl = t[t['time_limited'] > 0]
    tl_note = '; '.join(f"{C.SITE_SHORT[r.site]} {r.year}: {r.time_limited} of {r.points}"
                        for r in tl.itertuples())
    tl_gap = tl['time_limited_max_gap'].max() * 100
    # header first (left to right), then the body, so that the note letters follow the reading order
    head = [
        ' & PV & \\multicolumn{2}{c}{Profit-maximising design} & \\multicolumn{2}{c}{Storage CAPEX'
        + fn('capex', 'Annualised capital expenditure at the two ends of the capital-budget frontier.')
        + '} & \\multicolumn{2}{c}{Storage value} & Break-even \\\\',
        '\\cmidrule(lr){3-4}\\cmidrule(lr){5-6}\\cmidrule(lr){7-8}',
        'Year & only' + fn('pv', 'Expected annual net profit of the PV plant without storage.')
        + ' & Battery & H$_2$ store & Min. & Max. & at min. & at max. & CAPEX'
        + fn('breakeven', 'Storage CAPEX at which the value added by storage turns positive (linear '
                          'interpolation between frontier points); -- if it stays negative.') + ' \\\\',
        ' & & (MWh\\,MW$^{-1}$) & (MWh\\,MW$^{-1}$) & & & CAPEX & profit & \\\\',
    ]
    body = []
    for k, site in enumerate(C.SITES):
        body.append(f'\\multicolumn{{9}}{{@{{}}l}}{{\\textit{{{C.S.SITE_LABEL[site]}}}}} \\\\')
        for _, r in t[t['site'] == site].iterrows():
            year = f"{int(r['year'])}"
            if r['time_limited'] > 0:
                year += fn('tl', f'Frontier points that reached the 1,200-s time limit ({tl_note}), with '
                                 f'optimality gaps of at most {tl_gap:.2f}\\%.')
            batt = f"{BATT_SHORT.get(r['batt'], r['batt'])}, {r['batt_h']:.1f}"
            if r['batt_bound']:
                batt += fn('bound', 'Battery at its upper size bound of 10\\,MWh per MW of PV.')
            body.append(f"{year} & {C.fmt(r['pv_only'])} & {batt} & {r['h2_mwh'] / r['M']:.2f} & "
                        f"{C.fmt(r['capex_min'])} & {C.fmt(r['capex_max'])} & {C.fmt(r['value_min'])} & "
                        f"{C.fmt(r['value_max'])} & {C.fmt(r['breakeven_capex'])} \\\\")
        if k < len(C.SITES) - 1:
            body.append('\\addlinespace')
    lines = [
        '\\begin{table}[!htbp]',
        '\\centering',
        '\\caption{\\textbf{Profit-maximising storage designs and the value they add.} Forced mode '
        '(one battery and one complete hydrogen chain must be built), PV curtailment allowed. Monetary '
        'values in EUR$_{2025}$ per kW of PV capacity and year; storage value is the plant\'s expected '
        'annual net profit minus that of the same plant without storage. Sizes refer to the '
        'profit-maximising point.}',
        '\\label{tab:designs}',
        '\\footnotesize',
        '\\setlength{\\tabcolsep}{3.5pt}',
        '\\begin{tabular}{@{}lrrrrrrrr@{}}',
        '\\toprule',
        *head,
        '\\midrule',
        *body,
        '\\bottomrule',
        '\\end{tabular}',
        '\\begin{flushleft}',
        '\\footnotesize',
        ' '.join(f"$^{{{'abcdefghij'[i]}}}$ {text}" for i, (_, text) in enumerate(notes))
        + ' The hydrogen chain at the profit-maximising point is always a PEM electrolyser and a hydrogen '
        'engine of 0.1\\,MW per MW of PV (their minimum sizes) with compressed-gas tanks; the store '
        'exceeds its minimum of 1\\,MWh per MW only where shown. Battery power is a quarter of its '
        'energy capacity (4-h duration).',
        '\\end{flushleft}',
        '\\end{table}',
    ]
    return '\n'.join(lines)


# ------------------------------------------------------------------------------
# Table 1: cases, 2050
# ------------------------------------------------------------------------------

def cases(rob):
    mkt = C.market()
    raw = pd.read_csv(C.ROBUST_CSV)
    cols = {}
    for site in C.SITES:
        df, meta = C.load_front(site, 2050)
        M = meta['plant_capacity_mw']
        kw = M * 1e3
        ref_pv = C.robust_row(rob, 'ref_pv', site)
        free = C.robust_row(rob, 'ref_free', site)
        forced = C.robust_row(rob, 'ref_forced', site)
        ni_free = C.robust_row(rob, 'ni_free', site)
        ni_forced = C.robust_row(rob, 'ni_forced', site)
        # the standalone battery has no PV, so curtailment does not apply (rows carry curt=False)
        sa = raw[(raw['case'] == 'sa_battery_free') & (raw['area'] == site) & (raw['year'] == 2050)].iloc[-1]

        def built(r):
            if max(r['el_capacity_mw'], r['h2_capacity_mwh'], r['fc_capacity_mw']) <= 1e-3:
                return 'none'
            return (f"{r['el_capacity_mw'] / M:.2f}/{r['h2_capacity_mwh'] / M:.2f}/"
                    f"{r['fc_capacity_mw'] / M:.2f}")

        free0 = C.market_row(mkt, site, study='free0')
        any_el = C.market_row(mkt, site, h2_price=3.0, matching='none', el_cost='dea', s_kg=0.0,
                              no_import=False)
        green = C.market_row(mkt, site, h2_price=3.0, matching='hourly', el_cost='dea', s_kg=0.0,
                             no_import=False)
        prem = C.market_row(mkt, site, h2_price=3.0, matching='hourly', el_cost='dea', s_kg=1.0,
                            no_import=False)
        battery_value = (free['net_profit'] - ref_pv['net_profit']) / kw
        cols[site] = dict(
            pv=ref_pv['net_profit'] / kw,
            forced=forced['net_profit'] / kw,
            chain=forced['h2_chain_net'] / kw,
            recovery=100 * forced['chain_recovery'],
            missing=-forced['h2_chain_net'] / (forced['fc_capacity_mw'] * 1e3),
            free=free['net_profit'] / kw, free_h2=built(free),
            free0=None if free0 is None else free0['net_profit'] / kw,
            free0_h2=None if free0 is None else built(free0),
            standalone=sa['net_profit'] / kw,
            standalone_share=100 * (sa['net_profit'] / kw) / battery_value,
            any=any_el['net_profit'] / kw, any_el=any_el['el_capacity_mw'] / M, any_kt=any_el['h2_sold_kt'],
            green=green['net_profit'] / kw, green_el=green['el_capacity_mw'] / M, green_kt=green['h2_sold_kt'],
            prem=None if prem is None else prem['net_profit'] / kw,
            prem_extra_kt=None if prem is None else prem['h2_sold_kt'] - green['h2_sold_kt'],
            prem_paid=None if prem is None else prem['subsidy_paid'] / 1e6,
            ni_free=ni_free['net_profit'] / kw, ni_free_h2=built(ni_free),
            ni_battery_loss=100 * (1 - (ni_free['net_profit'] - ref_pv['net_profit']) /
                                   (free['net_profit'] - ref_pv['net_profit'])),
            ni_forced=ni_forced['net_profit'] / kw, ni_recovery=100 * ni_forced['chain_recovery'])
    c = pd.DataFrame(cols).T
    c.to_csv(os.path.join(C.TAB_DIR, 'table1_cases.csv'))
    return c


def table1(c):
    notes = []   # (key, text) in order of first use; letters follow that order

    def fn(key, text):
        if key not in [k for k, _ in notes]:
            notes.append((key, text))
        return f"$^{{{'abcdefghijklmn'[[k for k, _ in notes].index(key)]}}}$"

    def row(label, key, nd=1, f=None):
        cells = [f(c.loc[s, key]) if f else C.fmt(c.loc[s, key], nd) for s in C.SITES]
        return f'{label} & ' + ' & '.join(cells) + ' \\\\'

    def pair(label, k1, n1, k2, n2):
        return f'{label} & ' + ' & '.join(f"{C.fmt(c.loc[s, k1], n1)}; {C.fmt(c.loc[s, k2], n2)}"
                                           for s in C.SITES) + ' \\\\'

    def free_rows(label, key, key_h2):
        """One row if no hydrogen component is built at any plant; otherwise a second row with the sizes."""
        if all(c.loc[s, key_h2] == 'none' for s in C.SITES):
            return [row(f'{label}; no H$_2$ built', key)]
        note = fn('built', 'Electrolyser (MW), hydrogen store (MWh) and hydrogen-to-power (MW) per MW '
                           'of PV; ``none\'\' if no component is built.')
        return [row(label, key), row(f'\\quad hydrogen chain built{note}', key_h2,
                                     f=lambda v: v if isinstance(v, str) else '--')]

    body = [
        '\\multicolumn{5}{@{}l}{\\textit{A. Mandated hydrogen chain (forced mode)}} \\\\',
        row('PV plant without storage', 'pv'),
        row('Forced mode, battery and hydrogen chain', 'forced'),
        row('\\quad of which hydrogen chain (net)' + fn('chain', 'Market value of the chain\'s operation at '
            'day-ahead prices minus its annualised capital and fixed O\\&M cost.'), 'chain'),
        row('\\quad share of the chain\'s cost recovered (\\%)', 'recovery', 0),
        row('\\quad missing money (EUR per kW of H$_2$-to-power)' + fn('missing', 'Annual payment per kW of '
            'hydrogen-to-power capacity that would make the mandated chain break even.'), 'missing', 0),
        '\\addlinespace',
        '\\multicolumn{5}{@{}l}{\\textit{B. Free choice, no hydrogen sale}} \\\\',
        *free_rows('Free mode, minimum sizes kept', 'free', 'free_h2'),
        *free_rows('Free mode, no minimum sizes', 'free0', 'free0_h2'),
        row('Battery alone at the same node, no PV' + fn('alone', 'Same prices, grid connection and size '
            'bounds, PV output set to zero; per kW of the PV plant it replaces.'), 'standalone'),
        row('\\quad share of the co-located battery\'s value (\\%)', 'standalone_share', 0),
        '\\addlinespace',
        '\\multicolumn{5}{@{}l}{\\textit{C. Hydrogen sold at 3\\,EUR\\,kg$^{-1}$, no mandate}} \\\\',
        row('Any electricity' + fn('any', 'The electrolyser may draw grid electricity in any hour; at the US '
            'plants it reaches its upper bound of 1.5\\,MW per MW of PV.'), 'any'),
        pair('\\quad electrolyser (MW\\,MW$^{-1}$); H$_2$ sold (kt\\,yr$^{-1}$)', 'any_el', 2, 'any_kt', 1),
        row('Renewable electricity only' + fn('green', 'Germany: EU rules for renewable hydrogen (Delegated '
            'Regulation (EU) 2023/1184) as implemented in Methods, with hourly matching from 2030. United '
            'States: hourly matching with the plant\'s own PV output, a scenario, as the 45V credit requires '
            'construction to start by the end of 2027.'), 'green'),
        pair('\\quad electrolyser (MW\\,MW$^{-1}$); H$_2$ sold (kt\\,yr$^{-1}$)', 'green_el', 2, 'green_kt', 1),
        row('\\quad plus a premium of 1\\,EUR\\,kg$^{-1}$ for 10 years', 'prem'),
        pair('\\quad additional H$_2$ (kt\\,yr$^{-1}$); premium paid (MEUR\\,yr$^{-1}$)' + fn('premium',
             'Premium levelised over the electrolyser lifetime (factor 0.60).'), 'prem_extra_kt', 2, 'prem_paid', 1),
        '\\addlinespace',
        '\\multicolumn{5}{@{}l}{\\textit{D. No grid electricity into the plant}} \\\\',
        *free_rows('Free mode', 'ni_free', 'ni_free_h2'),
        row('\\quad loss of the battery\'s value against case B (\\%)', 'ni_battery_loss', 0),
        row('Forced mode, battery and hydrogen chain', 'ni_forced'),
        row('\\quad share of the chain\'s cost recovered (\\%)', 'ni_recovery', 0),
    ]
    lines = [
        '\\begin{table}[!htbp]',
        '\\centering',
        '\\caption{\\textbf{Counterfactual and policy cases, 2050.} Expected annual net profit at the '
        'profit-maximising design in EUR$_{2025}$ per kW of PV capacity and year, unless stated otherwise; '
        'PV curtailment allowed. In cases B--D every component may be omitted; in C the plant may also '
        'sell hydrogen at 3\\,EUR\\,kg$^{-1}$.}',
        '\\label{tab:cases}',
        '\\footnotesize',
        '\\setlength{\\tabcolsep}{4pt}',
        '\\begin{tabular}{@{}lrrrr@{}}',
        '\\toprule',
        'Case & ' + ' & '.join(HEAD[s] for s in C.SITES) + ' \\\\',
        '\\midrule',
        *body,
        '\\bottomrule',
        '\\end{tabular}',
        '\\begin{flushleft}',
        '\\footnotesize',
        ' '.join(f"$^{{{'abcdefghijklmn'[i]}}}$ {text}" for i, (_, text) in enumerate(notes)),
        '\\end{flushleft}',
        '\\end{table}',
    ]
    return '\n'.join(lines)


# ------------------------------------------------------------------------------
# Extended Data table: robustness and sensitivity, 2050
# ------------------------------------------------------------------------------

REPDAY_TAGS = (('A', '2050_k5'), ('A-scaled', '2050_k5s'), ('B', '2050_k3x'))


def _num(v, nd=0):
    """Rounded number for LaTeX, without a negative zero; -- if missing."""
    if v is None or (isinstance(v, float) and np.isnan(v)):
        return '--'
    r = round(float(v), nd)
    return C.fmt(0.0 if r == 0 else r, nd)


def robustness(rob):
    """Numbers of the Extended Data robustness table, per site: storage value (EUR per kW of PV and
    year, free choice) and the H2 chain's cost recovery (%, chain mandated)."""
    raw = pd.read_csv(C.ROBUST_CSV)
    rd = pd.read_csv(os.path.join(C.DATA, 'robustness', 'results_repdays.csv'))
    rd = rd[rd['year'] == 2050].drop_duplicates(['case', 'area', 'dataset_tag'], keep='last') \
        .set_index(['case', 'area', 'dataset_tag'])
    fy = pd.read_csv(os.path.join(C.DATA, 'full_year', 'results.csv'))
    fy = fy[(fy['year'] == 2050) & (fy['input'] == 'hourly_2025')] \
        .drop_duplicates(['design', 'area'], keep='last').set_index(['design', 'area'])
    out = {}
    for site in C.SITES:
        _, meta = C.load_front(site, 2050)
        kw = meta['plant_capacity_mw'] * 1e3

        def p(case):
            return float(C.robust_row(rob, case, site)['net_profit'])

        def rec(case):
            return 100 * float(C.robust_row(rob, case, site)['chain_recovery'])
        base = (p('ref_free') - p('ref_pv')) / kw
        sa = raw[(raw['case'] == 'sa_battery_free') & (raw['area'] == site) & (raw['year'] == 2050)].iloc[-1]
        r = dict(value_base=base,
                 value_sc25=(p('sc_25') - p('sc_25_pv')) / kw,
                 value_sc50=(p('sc_50') - p('sc_50_pv')) / kw,
                 value_wear_data=(p('cyc_soft_data') - p('ref_pv')) / kw,
                 value_wear_na40=(p('cyc_soft_na40') - p('ref_pv')) / kw,
                 standalone_share=100 * (sa['net_profit'] / kw) / base,
                 value_ni=(p('ni_free') - p('ni_pv')) / kw,
                 rec_base=rec('ref_forced'),
                 rec_hourly=100 * float(fy.loc[('ref_forced', site), 'h2_recovery']),
                 rec_hourly_nobatt=100 * float(fy.loc[('h2_forced', site), 'h2_recovery']),
                 rec_cavern=rec('batt_forced_cavfast'),
                 rec_ni=rec('ni_forced'))
        for label, tag in REPDAY_TAGS:
            if ('ref_pv', site, tag) in rd.index:
                g = lambda case: float(rd.loc[(case, site, tag), 'net_profit'])
                r[f'value_rd_{label}'] = (g('ref_free') - g('ref_pv')) / kw
                r[f'value_rd_ni_{label}'] = (g('ni_free') - g('ni_pv')) / kw
                r[f'rec_rd_{label}'] = 100 * float(rd.loc[('ref_forced', site, tag), 'chain_recovery'])
                r[f'rec_rd_ni_{label}'] = 100 * float(rd.loc[('ni_forced', site, tag), 'chain_recovery'])
        out[site] = r
    pd.DataFrame(out).to_csv(os.path.join(C.TAB_DIR, 'ed_robustness.csv'))
    return out


def robustness_table(rows):
    def line(label, key):
        return f'{label} & ' + ' & '.join(_num(rows[s].get(key)) for s in C.SITES) + ' \\\\'

    def triple(label, prefix):
        cells = []
        for s in C.SITES:
            vals = [rows[s].get(f'{prefix}_{lab}') for lab, _ in REPDAY_TAGS]
            cells.append('--' if vals[0] is None else '; '.join(_num(v) for v in vals))
        return f'{label} & ' + ' & '.join(cells) + ' \\\\'

    lines = [
        '\\begin{table}[!htbp]',
        '\\centering',
        '\\caption{\\textbf{Robustness and sensitivity, 2050.} PV curtailment allowed and grid '
        'electricity allowed unless stated. Storage value: expected annual net profit with storage '
        'minus that of the same plant without storage, components chosen freely, in EUR$_{2025}$ per kW '
        'of PV capacity and year. Cost recovery: market value of the hydrogen chain\'s operation as a '
        'share of its annual cost, with the chain mandated at its minimum sizes.}',
        '\\label{tab:robustness}',
        '\\footnotesize',
        '\\setlength{\\tabcolsep}{4pt}',
        '\\begin{tabular}{@{}lrrrr@{}}',
        '\\toprule',
        'Test & ' + ' & '.join(C.SITE_SHORT[s] for s in C.SITES) + ' \\\\',
        '\\midrule',
        '\\multicolumn{5}{@{}l}{\\textit{A. Value added by storage (EUR\\,kW$^{-1}$\\,yr$^{-1}$)}} \\\\',
        line('Base case', 'value_base'),
        line('Daily price swings 25\\,\\% smaller$^{a}$', 'value_sc25'),
        line('Daily price swings 50\\,\\% smaller$^{a}$', 'value_sc50'),
        line('Battery wear, cycle lives of the dataset$^{b}$', 'value_wear_data'),
        line('Battery wear, Na-ion at 40\\,\\% of its cycle life$^{b}$', 'value_wear_na40'),
        line('Battery alone at the node, share of the co-located value (\\%)$^{c}$', 'standalone_share'),
        line('No grid electricity into the plant$^{d}$', 'value_ni'),
        triple('Other representative days A; A-scaled; B$^{e}$', 'value_rd'),
        triple('\\quad without grid electricity', 'value_rd_ni'),
        '\\addlinespace',
        '\\multicolumn{5}{@{}l}{\\textit{B. Share of the hydrogen chain\'s cost recovered (\\%)}} \\\\',
        line('Base case', 'rec_base'),
        triple('Other representative days A; A-scaled; B$^{e}$', 'rec_rd'),
        line('All 8,760 hours of 2025 prices$^{f}$', 'rec_hourly'),
        line('\\quad without battery', 'rec_hourly_nobatt'),
        line('Salt cavern instead of tanks$^{g}$', 'rec_cavern'),
        line('No grid electricity into the plant$^{d}$', 'rec_ni'),
        triple('\\quad other representative days A; A-scaled; B$^{e}$', 'rec_rd_ni'),
        '\\bottomrule',
        '\\end{tabular}',
        '\\begin{flushleft}',
        '\\footnotesize',
        '$^{a}$ Each day\'s hourly day-ahead and balancing prices moved towards that day\'s mean, which is '
        'kept. '
        '$^{b}$ Soft cycle limit: each battery type may do its cycle life divided by its calendar life in '
        'full cycles a year at no extra cost; every further MWh pays for new cells at 60\\,\\% of the '
        'energy-related battery cost divided by the cycle life. NMC\'s cycle life is capped at LFP\'s. '
        '$^{c}$ Same prices and grid connection, PV output set to zero. '
        '$^{d}$ Neither the electrolyser nor the battery may draw electricity from the grid (Table 1, case D). '
        '$^{e}$ Run at Weesow-Willmersdorf and Solar Star. A: five weather regimes per season (20 days); '
        'A-scaled: A with solar output scaled to the base dataset\'s annual energy; B: the 12 base days '
        'plus three extreme 2025 days per season projected to 2050 (24 days). '
        '$^{f}$ The base-case design dispatched over every hour of 2025 prices with 2050 technology. '
        '$^{g}$ Salt cavern without a limit on its filling and emptying rates; battery present.',
        '\\end{flushleft}',
        '\\end{table}',
    ]
    return '\n'.join(lines)


def robustness_table_v2(rows):
    """Narrower Extended Data robustness table (2026-12-08). The first version ran past the text width:
    plant names now go on two lines, as in Table 1, and the longest row label is shorter. Numbers,
    caption and notes are those of robustness_table; ED_robustness.tex itself is left unchanged."""
    def line(label, key):
        return f'{label} & ' + ' & '.join(_num(rows[s].get(key)) for s in C.SITES) + ' \\\\'

    def triple(label, prefix):
        cells = []
        for s in C.SITES:
            vals = [rows[s].get(f'{prefix}_{lab}') for lab, _ in REPDAY_TAGS]
            cells.append('--' if vals[0] is None else '; '.join(_num(v) for v in vals))
        return f'{label} & ' + ' & '.join(cells) + ' \\\\'

    old = robustness_table(rows).split('\n')
    head = old[:old.index('\\toprule') + 1]           # table, caption, label, font, tabular spec
    notes = old[old.index('\\bottomrule'):]            # end of tabular, notes, end of table
    body = [
        'Test & ' + ' & '.join(HEAD[s] for s in C.SITES) + ' \\\\',
        '\\midrule',
        '\\multicolumn{5}{@{}l}{\\textit{A. Value added by storage (EUR\\,kW$^{-1}$\\,yr$^{-1}$)}} \\\\',
        line('Base case', 'value_base'),
        line('Daily price swings 25\\,\\% smaller$^{a}$', 'value_sc25'),
        line('Daily price swings 50\\,\\% smaller$^{a}$', 'value_sc50'),
        line('Battery wear, cycle lives of the dataset$^{b}$', 'value_wear_data'),
        line('Battery wear, Na-ion cycle life at 40\\,\\%$^{b}$', 'value_wear_na40'),
        line('Battery alone, \\% of co-located value$^{c}$', 'standalone_share'),
        line('No grid electricity into the plant$^{d}$', 'value_ni'),
        triple('Other representative days A; A-scaled; B$^{e}$', 'value_rd'),
        triple('\\quad without grid electricity', 'value_rd_ni'),
        '\\addlinespace',
        '\\multicolumn{5}{@{}l}{\\textit{B. Share of the hydrogen chain\'s cost recovered (\\%)}} \\\\',
        line('Base case', 'rec_base'),
        triple('Other representative days A; A-scaled; B$^{e}$', 'rec_rd'),
        line('All 8,760 hours of 2025 prices$^{f}$', 'rec_hourly'),
        line('\\quad without battery', 'rec_hourly_nobatt'),
        line('Salt cavern instead of tanks$^{g}$', 'rec_cavern'),
        line('No grid electricity into the plant$^{d}$', 'rec_ni'),
        triple('\\quad other representative days A; A-scaled; B$^{e}$', 'rec_rd_ni'),
    ]
    return '\n'.join(head + body + notes)


# ------------------------------------------------------------------------------
# Extended Data: inputs of the CO2 accounting (2026-12-08, cited in methods_v5)
# ------------------------------------------------------------------------------

def co2_inputs_table():
    """Inputs of the CO2 accounting and the emissions of the plants' hydrogen (case C, DEA costs).
    Parameters are read from co2_metric.py and results from data/h2_market/co2_cases.csv, so the table
    matches what produced the Results. Label tab:co2inputs (cited twice in the CO2 section of methods_v5)."""
    import sys
    sys.path.insert(0, C.ROOT)
    import co2_metric as M

    d = pd.read_csv(os.path.join(C.ROOT, 'data', 'h2_market', 'co2_cases.csv'))
    d = d[d.el_cost == 'dea']
    d['g'] = d.grid_mwh * 1e3 / (d.h2_kt * 1e6)                 # kWh grid electricity per kg sold

    def pick(year, rule, price, col):
        r = d[(d.year == year) & (d.matching == rule) & (d.h2_price == price)].set_index('area')
        return [r.loc[s, col] for s in C.SITES]

    def f(v, nd):
        v = 0.0 if abs(v) < 0.5 * 10 ** -nd else v
        return f'{v:,.{nd}f}'.replace(',', '{,}')

    def per_site(label, vals, nd):
        return f'{label} & ' + ' & '.join(f(v, nd) for v in vals) + ' \\\\'

    def pair(label, a, b, nd):
        return f'{label} & ' + ' & '.join(f'{f(x, nd)}; {f(y, nd)}' for x, y in zip(a, b)) + ' \\\\'

    def by_region(label, de, ca, ny):
        return f'{label} & \\multicolumn{{2}}{{c}}{{{de}}} & {ca} & {ny} \\\\'

    def by_country(label, de, us):
        return f'{label} & \\multicolumn{{2}}{{c}}{{{de}}} & \\multicolumn{{2}}{{c}}{{{us}}} \\\\'

    def all4(label, v):
        return f'{label} & \\multicolumn{{4}}{{c}}{{{v}}} \\\\'

    gp, lg, cp = M.GRID_PROJECTION, M.LEGAL_GRID, M.CARBON_PRICE
    # measured 2025 averages, recovered from the check column: e_own_today / g
    r = d[(d.g > 0) & (d.year == 2050)]
    today = {s: (r[r.area == s].e_own_today_avg * 1e3 / r[r.area == s].g).median() for s in C.SITES}
    de_today = today['50Hertz']
    assert abs(de_today - today['TenneT']) < 0.5
    grey = {k: {y: M.GAS[k][0] * M.GAS[k][1][y] / 1e3 + M.NON_FUEL for y in (2030, 2050)} for k in M.GAS}
    for s, k in zip(C.SITES, ('DE', 'DE', 'US', 'US')):          # same grey cost as the results file
        for y in (2030, 2050):
            assert abs(d[(d.area == s) & (d.year == y)].grey_cost.iloc[0] - grey[k][y]) < 1e-3

    def yy(a, b, nd=0):
        return f'{a:.{nd}f}; {b:.{nd}f}'

    head = [
        '\\begin{table}[!htbp]',
        '\\centering',
        '\\caption{\\textbf{Inputs of the CO$_2$ accounting and emissions of the plants\' hydrogen.} '
        'Case~C (hydrogen sold at a fixed plant-gate price, design chosen freely), electrolyser costs of the '
        'technology dataset. Section A gives the emission factors of grid electricity, section B the cost '
        'and emissions of grey hydrogen from unabated steam methane reforming, section C the carbon prices '
        'with which the break-even CO$_2$ price $c^{\\mathrm{CO_2}}$ (Eq.~\\eqref{eq:co2}) is compared, and '
        'section D the plants\' grid electricity, own emissions and $c^{\\mathrm{CO_2}}$ in the cases '
        'reported in the text. Per kg of hydrogen; values in EUR$_{2025}$; pairs separated by a semicolon.}',
        '\\label{tab:co2inputs}',
        '\\footnotesize',
        '\\setlength{\\tabcolsep}{4pt}',
        '\\begin{tabular}{@{}lrrrr@{}}',
        '\\toprule',
        ' & ' + ' & '.join(HEAD[s] for s in C.SITES) + ' \\\\',
        '\\midrule',
    ]
    e1 = pick(2050, 'hourly', 3.0, 'g')
    body = [
        '\\multicolumn{5}{@{}l}{\\textit{A. Grid electricity (g CO$_2$\\,kWh$^{-1}$)}} \\\\',
        by_region('Projected annual average $f$, 2030; 2050$^{a}$',
                  yy(gp['DE'][2030], gp['DE'][2050]), yy(gp['CAISO'][2030], gp['CAISO'][2050]),
                  yy(gp['NYISO'][2030], gp['NYISO'][2050])),
        by_region('Measured 2025 average (check)$^{b}$', f'{de_today:.0f}', f'{today["CAISO"]:.0f}',
                  f'{today["NYISO"]:.0f}'),
        by_region('Regulatory default (legal count)$^{c}$', f'{lg["DE"]:.1f}', f'{lg["CAISO"]:.0f}',
                  f'{lg["NYISO"]:.0f}'),
        '\\addlinespace',
        '\\multicolumn{5}{@{}l}{\\textit{B. Grey hydrogen}} \\\\',
        by_country('Gas use (kWh\\,kg$^{-1}$)$^{d}$', f'{M.GAS["DE"][0]:.1f} (LHV)',
                   f'{M.GAS["US"][0]:.2f} (HHV)'),
        by_country('Gas price, 2030; 2050 (EUR\\,MWh$^{-1}$)$^{d}$', yy(*M.GAS['DE'][1].values(), nd=1),
                   yy(*M.GAS['US'][1].values(), nd=1)),
        all4('Non-fuel cost, new reformer (EUR\\,kg$^{-1}$)$^{e}$', f'{M.NON_FUEL:.2f}'),
        by_country('Cost $c^{\\mathrm{grey}}$, 2030; 2050 (EUR\\,kg$^{-1}$)',
                   yy(grey['DE'][2030], grey['DE'][2050], 2), yy(grey['US'][2030], grey['US'][2050], 2)),
        all4('Direct emissions $e^{\\mathrm{grey}}$ (kg CO$_2$\\,kg$^{-1}$)$^{f}$', f'{M.GREY_EMISSIONS:.1f}'),
        '\\addlinespace',
        '\\multicolumn{5}{@{}l}{\\textit{C. Comparison values}} \\\\',
        by_region('Local carbon price, 2030; 2050 (EUR\\,t$^{-1}$)$^{g}$',
                  yy(cp['DE'][2030], cp['DE'][2050], 1), yy(cp['CAISO'][2030], cp['CAISO'][2050], 1), 'none'),
        all4('IEA benchmark (EUR\\,t$^{-1}$)$^{h}$', f'{M.IEA_BENCHMARK:.0f}'),
        all4('EU limit, renewable H$_2$ (kg CO$_2$e\\,kg$^{-1}$)$^{c}$', f'{M.EU_LIMIT:.3f}'),
        '\\addlinespace',
        '\\multicolumn{5}{@{}l}{\\textit{D. Plants\' hydrogen}} \\\\',
        per_site('Grid electricity $g$ (kWh\\,kg$^{-1}$), 2050$^{i}$', e1, 1),
        pair('\\quad 2030, hourly; monthly matching$^{j}$', pick(2030, 'hourly', 4.0, 'g'),
             pick(2030, 'monthly', 4.0, 'g'), 1),
        per_site('Own emissions $e^{\\mathrm{own}}=gf$ (kg CO$_2$\\,kg$^{-1}$), 2050$^{i}$',
                 pick(2050, 'hourly', 3.0, 'e_own_grid_avg'), 2),
        pair('\\quad 2030, hourly; monthly matching$^{j}$', pick(2030, 'hourly', 4.0, 'e_own_grid_avg'),
             pick(2030, 'monthly', 4.0, 'e_own_grid_avg'), 2),
        per_site('Break-even CO$_2$ price $c^{\\mathrm{CO_2}}$ (EUR\\,t$^{-1}$), 2050$^{i}$',
                 pick(2050, 'hourly', 3.0, 'breakeven_grid_avg'), 0),
        per_site('\\quad with the measured 2025 averages$^{b}$', pick(2050, 'hourly', 3.0, 'breakeven_today_avg'), 0),
        per_site('\\quad with the 2025 hourly pattern$^{k}$', pick(2050, 'hourly', 3.0, 'breakeven_grid_hourly'), 0),
        '\\bottomrule',
        '\\end{tabular}',
    ]
    notes = [
        '\\begin{flushleft}',
        '\\footnotesize',
        '$^{a}$ Germany: emission factor of electricity generation, with-measures scenario\\chk{ref: UBA '
        'Treibhausgas-Projektionen 2026}; United States: EIA AEO2026 reference case\\cite{eia2026aeo}. '
        'The same value is used in every hour. '
        '$^{b}$ Consumed electricity in 2025: Germany, time average of hourly values\\chk{ref: CO2Map.de}; '
        'CAISO and NYISO, total CO$_2$ divided by total consumption\\chk{ref: EIA-930}. '
        '$^{c}$ Grid electricity accepted by the matching rule counts as zero, other grid electricity at '
        'these values (Germany: Delegated Regulation (EU) 2023/1185, Part C\\cite{da2023_1185}; United '
        'States: 45VH2-GREET regional averages\\cite{doe2026greet}). The EU limit is a 70\\,\\% saving '
        'against 94\\,g CO$_2$e\\,MJ$^{-1}$, applied to all plants as a common yardstick; on this count all '
        'plants emit zero under every matching rule. '
        '$^{d}$ Reformer efficiency 76\\,\\% (LHV); gas prices on the calorific basis of the source: '
        'Germany\\cite{uba2026rahmendaten}, Henry Hub\\cite{eia2026aeo}. '
        '$^{e}$ Capital and operating cost of a new plant\\cite{iea2025ghrannex}; amortised reformers are '
        'about 0.27\\,EUR\\,kg$^{-1}$ cheaper. '
        '$^{f}$ Unabated reforming\\cite{iea2019hydrogen}; life-cycle emissions are about '
        '11.3\\,kg CO$_2$e per kg. '
        '$^{g}$ EU emissions trading\\cite{uba2026rahmendaten}; California price floor, the 2050 value '
        'assuming the programme continues beyond its scheduled end in 2046\\cite{carb2026auction,lao2025capinvest}; '
        'New York has no carbon price on hydrogen production\\cite{rggi2026}. '
        f'$^{{h}}$ USD\\,250 per tonne\\cite{{iea2026ghr}}. '
        '$^{i}$ At 3\\,EUR\\,kg$^{-1}$ under hourly matching. '
        '$^{j}$ At 4\\,EUR\\,kg$^{-1}$, as in Fig.~\\ref{fig:sales}f. '
        '$^{k}$ The 2025 hourly intensity in local standard time, averaged over the 2025 calendar days of '
        'each representative day and rescaled to the projected annual average. '
        f'US values are converted at {M.USD_PER_EUR:.2f}\\,USD\\,EUR$^{{-1}}$.',
        '\\end{flushleft}',
        '\\end{table}',
    ]
    return '\n'.join(head + body + notes)


if __name__ == '__main__':
    os.makedirs(C.TAB_DIR, exist_ok=True)
    with open(os.path.join(C.TAB_DIR, 'ED_co2inputs.tex'), 'w') as f:
        f.write(co2_inputs_table() + '\n')
    print('saved paper_scripts/tables/ED_co2inputs.tex')
    rob = C.robustness()
    t = designs(rob)
    c = cases(rob)
    rr = robustness(rob)
    for name, tex in (('Table1', table1(c)), ('Table2', table2(t)), ('ED_robustness', robustness_table(rr)),
                      ('ED_robustness_v2', robustness_table_v2(rr))):
        with open(os.path.join(C.TAB_DIR, f'{name}.tex'), 'w') as f:
            f.write(tex + '\n')
        print(f'saved {os.path.relpath(os.path.join(C.TAB_DIR, name + ".tex"), C.ROOT)}')
    pd.set_option('display.width', 200)
    print('\nTable 1 numbers:\n', c.T.to_string())
    print('\nTable 2 numbers:\n', t[['site', 'year', 'pv_only', 'batt', 'batt_h', 'batt_bound', 'h2_mwh',
                                     'capex_min', 'capex_max', 'value_min', 'value_max',
                                     'breakeven_capex', 'time_limited']].round(2).to_string())
