"""
Figures of the revised paper, curtailment base case. Writes only to paper_scripts/figures.

Reused from make_nature_figures.py (same style, data redirected at runtime; old files untouched):
    fig1         plant, markets and price-duration curves (inputs do not depend on curtailment)
    ed_seasonal  seasonal price amplitude (its runs already allow curtailment)
    ed_marginal  marginal return on storage capital (Pareto roots redirected to *_curt)
Copied with the curtailment data paths:
    fig3         the hydrogen chain in the optimal designs, 2050
    ed_levels    hydrogen storage level over the year, all sites
    ed_cavern    tanks versus salt cavern at Solar Star
New:
    fig2         value added by storage along the capital-budget frontiers
    fig4         robustness of the H2 chain's cost recovery, and the break-even map ("what it would take")
    fig5         profit bridge 2050 with the battery split into node value and co-location gain
    fig6         selling hydrogen: sales by matching rule and break-even CO2 price (case C); bottom row
                 2030 hourly, 2030 monthly (the rule until 2029, under EU review) and 2050 hourly
    ed_case_c    sales by matching rule for 2030 (both electrolyser costs) and 2050 (IEA cost)

Usage:
    python paper_scripts/make_figures.py              # all
    python paper_scripts/make_figures.py fig2 fig6    # selected
"""

import os
import sys

import common as C   # first: sets up sys.path and redirects S.OUT_DIR to paper_scripts/figures

import matplotlib.pyplot as plt
from matplotlib.gridspec import GridSpec, GridSpecFromSubplotSpec
from matplotlib.lines import Line2D
from matplotlib.patches import Patch, Rectangle
import numpy as np
import pandas as pd

import ne_style as S
import plot_f1_pareto as F1
import plot_f2_capex_split as F2
import make_nature_figures as OLD
from plot_f5_h2_operation import season_runs

# point the old loaders at the curtailment base case (module settings only; files unchanged)
F1.SOURCES = {2025: [C.PARETO_ROOT[2025]], 'default': [C.PARETO_ROOT['default']]}
F1.FALLBACK = {}
F2.DATA = os.path.join(C.DATA, C.PARETO_ROOT['default'])

GREY = '#9a9893'
# matching rules from loose to strict: a light-to-dark neutral ramp, so they never clash with the
# site colours used for the break-even panels; "no rule" is dotted
RULES = [('none', 'No matching rule', '#b8b6b1', (0, (1, 1.2))), ('annual', 'Annual matching', '#9a9893', '-'),
         ('monthly', 'Monthly matching', '#5c5b57', '-'), ('hourly', 'Hourly matching', S.INK, '-')]


def _rename(old, new):
    for ext in ('.pdf', '.png'):
        src = os.path.join(C.FIG_DIR, old + ext)
        if os.path.exists(src):
            os.replace(src, os.path.join(C.FIG_DIR, new + ext))
    print(f'  -> renamed {old} to {new}')


def _label(ax, site, loc='left'):
    x = 0.02 if loc == 'left' else 0.98
    ax.text(x, 0.97, S.SITE_LABEL[site], transform=ax.transAxes, va='top', ha=loc, fontsize=6.3,
            fontweight='bold')


# ------------------------------------------------------------------------------
# Reused figures
# ------------------------------------------------------------------------------

def fig1():
    OLD.fig1()


def ed_seasonal():
    OLD.fig6()
    _rename('Fig_seasonal', 'ED_seasonal')


def ed_marginal():
    OLD.ed_marginal()
    _rename('ED_Fig4', 'ED_marginal')


# ------------------------------------------------------------------------------
# Fig. 2: value added by storage along the capital-budget frontiers
# ------------------------------------------------------------------------------

def fig2():
    rob = C.robustness()
    fig, axes = plt.subplots(2, 2, figsize=(S.DOUBLE, 112 * S.MM))
    for i, (ax, site) in enumerate(zip(axes.flat, C.SITES)):
        for year in C.YEARS:
            df, meta = C.load_front(site, year)
            M = meta['plant_capacity_mw']
            kw = M * 1e3
            x = df['ccapex'] / kw
            y = (df['net_profit'] - C.pv_only(rob, site, year)) / kw
            color = S.YEAR_COLOR[year]
            ax.plot(x, y, color=color, lw=1.1, zorder=2)
            at_bound = df['battery_capacity_mwh'] >= C.BATTERY_MAX_RATIO * M * 0.999
            for h2, marker in (('Compressed H2 tanks', 'o'), ('Salt cavern', 's')):
                sel = df['Hydrogen'] == h2
                for hollow in (False, True):
                    s = sel & (at_bound == hollow)
                    if s.any():
                        ax.scatter(x[s], y[s], marker=marker, s=9, lw=0.7, zorder=3,
                                   facecolor='white' if hollow else color, edgecolor=color)
        ax.axhline(0, color=S.MUTED, lw=0.5)
        ax.set_xlim(left=0)
        S.grid(ax, 'both')
        _label(ax, site)
        S.panel(ax, 'abcd'[i], x=-0.1)
        if i % 2 == 0:
            ax.set_ylabel(f'Value added by storage ({C.PER_KW})')
        if i // 2 == 1:
            ax.set_xlabel(f'Annualised storage CAPEX ({C.PER_KW})')
    handles = [Line2D([0], [0], color=S.YEAR_COLOR[y], lw=1.2, label=str(y)) for y in C.YEARS]
    handles += [Line2D([0], [0], marker='o', color=S.MUTED, ls='None', ms=3, label='H$_2$ tanks'),
                Line2D([0], [0], marker='s', color=S.MUTED, ls='None', ms=3, label='Salt cavern'),
                Line2D([0], [0], marker='o', mfc='white', mec=S.MUTED, ls='None', ms=3,
                       label='Battery at its upper size bound')]
    fig.legend(handles=handles, loc='lower center', ncol=7, bbox_to_anchor=(0.5, 0.0))
    fig.subplots_adjust(left=0.07, right=0.99, top=0.95, bottom=0.13, hspace=0.3, wspace=0.18)
    S.save(fig, 'Fig2')


# ------------------------------------------------------------------------------
# Fig. 3: the hydrogen chain in the optimal designs (dispatch of the curtailment designs)
# ------------------------------------------------------------------------------

def _dispatch_summary(year=2050):
    s = pd.read_csv(os.path.join(C.DISPATCH_DIR, 'summary_v2.csv'))
    return s[s['year'] == year].set_index('area')


def _levels(ax, site, year=2050):
    levels = pd.read_csv(os.path.join(C.DISPATCH_DIR, f'levels_{site}_{year}.csv'))
    for s0, s1, season in season_runs(levels):
        if season in ('Winter', 'Summer'):
            ax.axvspan(s0, s1, color='#f0efec', lw=0, zorder=0)
        if s1 - s0 > 40:
            ax.text((s0 + s1) / 2, 101, season[:3], ha='center', va='bottom', fontsize=5.5, color=S.MUTED)
    eod = levels[levels['hour'] == 23].pivot(index='day', columns='scenario', values='level_pct')
    for w in eod.columns:
        ax.plot(eod.index, eod[w], color='#86b6ef', lw=0.4, zorder=2)
    wl = (levels.assign(x=levels['level_pct'] * levels['scenario_prob'])
          .groupby(['day', 'hour'])[['x', 'scenario_prob']].sum())
    wl = (wl['x'] / wl['scenario_prob']).rename('level').reset_index()
    daily = wl.groupby('day')['level'].agg(['mean', 'min', 'max'])
    ax.fill_between(daily.index, daily['min'], daily['max'], color='#1c5cab', alpha=0.15, lw=0, zorder=1)
    ax.plot(daily.index, daily['mean'], color='#1c5cab', lw=1.0, zorder=3)
    for lim in (10, 90):
        ax.axhline(lim, color=S.MUTED, lw=0.4, ls=(0, (3, 2)))
    ax.set_xlim(0, levels['day'].max() + 1)
    ax.set_ylim(0, 110)
    ax.set_yticks([0, 50, 100])


def fig3():
    summary = _dispatch_summary()
    fig = plt.figure(figsize=(S.DOUBLE, 118 * S.MM))
    gs = GridSpec(2, 3, figure=fig, height_ratios=[1.05, 1], hspace=0.5, wspace=0.3,
                  left=0.07, right=0.99, top=0.95, bottom=0.1)
    ax = fig.add_subplot(gs[0, :])
    comps = [('electrolyser', 'Electrolyser', S.C_EL), ('h2_store', 'H$_2$ store', S.C_STORE),
             ('reconversion', 'H$_2$-to-power', S.C_FC), ('battery', 'Battery', S.C_BATTERY)]
    x0, ticks = 0, []
    for site in C.SITES:
        parts, _ = F2.load(site, 2050)
        x = np.arange(len(parts)) + x0
        bottom = np.zeros(len(parts))
        for key, _, color in comps:
            ax.bar(x, parts[key], bottom=bottom, width=0.8, color=color, lw=0)
            bottom += parts[key].to_numpy()
        h2 = parts[['electrolyser', 'h2_store', 'reconversion']].sum(axis=1)
        tot = parts.sum(axis=1)
        for j in (0, len(parts) - 1):
            ax.text(x[j], tot.iloc[j] + 1.5, f'{h2.iloc[j] / tot.iloc[j]:.0%}', ha='center',
                    fontsize=5.3, color=S.INK)
        ticks.append((x.mean(), S.SITE_LABEL[site]))
        x0 += len(parts) + 3
    ax.set_xticks([t[0] for t in ticks])
    ax.set_xticklabels([t[1] for t in ticks])
    ax.tick_params(axis='x', length=0)
    ax.set_ylabel(f'Annualised CAPEX ({C.PER_KW})')
    S.grid(ax)
    S.panel(ax, 'a', x=-0.05)
    ax.legend(handles=[Patch(facecolor=c, label=l) for _, l, c in reversed(comps)],
              loc='upper left', ncol=4, bbox_to_anchor=(0.0, 1.12))
    ax.text(1.0, 1.06, 'bars: frontier points from minimum CAPEX to maximum profit; '
                       'numbers: hydrogen share of CAPEX', transform=ax.transAxes, ha='right',
            fontsize=5.5, color=S.MUTED)

    for k, site in enumerate(('50Hertz', 'NYISO')):
        a = fig.add_subplot(gs[1, k])
        _levels(a, site)
        r = summary.loc[site]
        a.set_title(f"{S.SITE_LABEL[site].split(' (')[0]}, tanks {r['design_h2_capacity_mwh']:.0f} MWh "
                    f"({r['design_h2_capacity_mwh'] / r['plant_capacity_mw']:.1f} h)",
                    fontsize=5.8, loc='left', pad=8)
        a.set_xlabel('Day of year')
        if k == 0:
            a.set_ylabel('H$_2$ level (% of capacity)')
        S.panel(a, 'bc'[k], x=-0.16, y=1.08)

    a = fig.add_subplot(gs[1, 2])
    bars = [('cf_electrolyser', 'Electrolyser', S.C_EL), ('cf_reconversion', 'H$_2$-to-power', S.C_FC),
            ('cf_battery_discharge', 'Battery discharge', S.C_BATTERY)]
    width = 0.26
    top = 0
    for j, (col, label, color) in enumerate(bars):
        vals = [100 * summary.loc[s, col] for s in C.SITES]
        xs = np.arange(len(C.SITES)) + (j - 1) * width
        a.bar(xs, vals, width=width * 0.92, color=color, label=label)
        for xi, v in zip(xs, vals):
            a.text(xi, v + 0.4, f'{v:.0f}', ha='center', fontsize=5, color=S.INK)
        top = max(top, max(vals))
    a.set_xticks(range(len(C.SITES)))
    a.set_xticklabels(C.SITES, fontsize=5.6)
    a.set_ylabel('Capacity factor (%)')
    a.set_ylim(0, max(33, top * 1.35))
    S.grid(a)
    a.legend(loc='upper left', ncol=1, fontsize=5.5)
    S.panel(a, 'd', x=-0.2, y=1.08)
    S.save(fig, 'Fig3')


def ed_levels():
    summary = _dispatch_summary()
    fig, axes = plt.subplots(2, 2, figsize=(S.DOUBLE, 100 * S.MM), sharey=True)
    for i, (ax, site) in enumerate(zip(axes.flat, C.SITES)):
        _levels(ax, site)
        r = summary.loc[site]
        ax.set_title(f"{S.SITE_LABEL[site]}: tanks {r['design_h2_capacity_mwh']:.0f} MWh", fontsize=6,
                     loc='left', pad=8)
        S.panel(ax, 'abcd'[i], x=-0.1, y=1.06)
        if i % 2 == 0:
            ax.set_ylabel('H$_2$ level (% of capacity)')
        if i // 2 == 1:
            ax.set_xlabel('Day of year')
    handles = [Line2D([0], [0], color='#86b6ef', lw=0.6, label='Scenario, end of day'),
               Line2D([0], [0], color='#1c5cab', lw=1.0, label='Probability-weighted daily mean'),
               Patch(facecolor='#1c5cab', alpha=0.15, label='Within-day range'),
               Line2D([0], [0], color=S.MUTED, lw=0.4, ls=(0, (3, 2)), label='10% and 90% limits')]
    fig.legend(handles=handles, loc='lower center', ncol=4, bbox_to_anchor=(0.5, 0.0))
    fig.subplots_adjust(left=0.07, right=0.99, top=0.93, bottom=0.14, hspace=0.45, wspace=0.08)
    S.save(fig, 'ED_levels')


def ed_cavern():
    runs = [(C.CAISO_STORE_ROOT['tank'], 'Tanks only', S.C_BATTERY, 'o', '-'),
            (C.CAISO_STORE_ROOT['cavern'], 'Salt cavern only', S.C_EL, 's', '-'),
            (C.PARETO_ROOT['default'], 'Both available', S.INK, None, (0, (2, 1.5)))]
    fig, axes = plt.subplots(1, 3, figsize=(S.DOUBLE, 62 * S.MM))
    for i, (ax, year) in enumerate(zip(axes, (2030, 2040, 2050))):
        fronts = {}
        for root, label, color, marker, ls in runs:
            df, meta = C.load_front('CAISO', year, root=root)
            M = meta['plant_capacity_mw']
            kw = M * 1e3
            x, y = df['ccapex'] / kw, df['net_profit'] / kw
            fronts[label] = (df, kw)
            ax.plot(x, y, color=color, lw=1.0 if marker else 0.8, ls=ls, zorder=2 if marker else 4)
            if marker:
                at_bound = df['battery_capacity_mwh'] >= C.BATTERY_MAX_RATIO * M * 0.999
                ax.scatter(x, y, marker=marker, s=8, lw=0.6, edgecolor=color, zorder=3,
                           facecolor=[('white' if b else color) for b in at_bound])
        (t, kw), (c, _) = fronts['Tanks only'], fronts['Salt cavern only']
        dcap = (t['ccapex'].iloc[0] - c['ccapex'].iloc[0]) / kw
        dnp = (t['net_profit'].iloc[0] - c['net_profit'].iloc[0]) / kw
        lo, hi = ax.get_ylim()
        ax.set_ylim(lo, hi + 0.25 * (hi - lo))
        ax.text(0.03, 0.97, f'{year}\ncavern at minimum CAPEX:\n−{dcap:.2f} CAPEX, −{dnp:.2f} profit',
                transform=ax.transAxes, va='top', fontsize=5.6)
        S.grid(ax, 'both')
        S.panel(ax, 'abc'[i], x=-0.15)
        ax.set_xlabel(f'Annualised CAPEX ({C.PER_KW})')
        if i == 0:
            ax.set_ylabel(f'Net profit ({C.PER_KW})')
    handles = [Line2D([0], [0], color=c, lw=1.0, marker=m, ms=3, ls=l if m else (0, (2, 1.5)), label=lab)
               for _, lab, c, m, l in runs]
    fig.legend(handles=handles, loc='lower center', ncol=3, bbox_to_anchor=(0.5, 0.0))
    fig.subplots_adjust(left=0.07, right=0.99, top=0.9, bottom=0.27, wspace=0.28)
    S.save(fig, 'ED_cavern')


# ------------------------------------------------------------------------------
# Fig. 4: robustness of the H2 chain's cost recovery, and what it would take (break-even map)
# ------------------------------------------------------------------------------

FULL_YEAR = os.path.join(C.DATA, 'full_year')
REPDAYS_CSV = os.path.join(C.DATA, 'robustness', 'results_repdays.csv')
SEASONAL_DIR = os.path.join(C.DATA, 'seasonal_amplitude')
BUILT_MW = 1e-3          # electrolyser capacity below this counts as not built (solver noise)
ROW_SHADE, CELL_OFF = '#f6f5f2', '#ecebe7'


def _seasonal_recovery(rob, ks=(1.0, 3.0, 6.0), site='50Hertz', year=2050):
    """Cost recovery of the mandated chain in the seasonal-amplitude runs, defined as in Table 1 and every
    other row of Fig. 4a: (market value - variable O&M) / (annualised capital + fixed O&M). Those runs store
    only the chain's total cost, so the variable O&M is rebuilt from the flows as in run_full_year.py. At x1
    (the base-case design) the fixed cost must then equal Table 1's, which is checked."""
    import json
    meta = json.load(open(os.path.join(C.DATA, C.pareto_root(year), f'{site}_{year}', 'run_meta.json')))
    tech = meta['tech_data']
    sa = pd.read_csv(os.path.join(SEASONAL_DIR, 'results.csv'))
    sa = sa[(sa['area'] == site) & (sa['year'] == year) & (sa['mode'] == 'forced') & sa['curtailment']
            & (sa['k_pv'] == 1.0)].drop_duplicates('k_price', keep='last').set_index('k_price')

    def split(r):   # (variable O&M, fixed cost) of the chain in one run
        st, el, fc = (tech['Hydrogen Storage'][r['Hydrogen']], tech['Electrolyzer'][r['Electrolyzer']],
                      tech['Fuel Cell'][r['FuelCell']])
        vom = ((st.get('var_om_per_mwh', 0.0) / fc['discharge_efficiency'] + fc.get('var_om_per_mwh', 0.0))
               * r['fc_out_mwh'] + el.get('var_om_per_mwh', 0.0) * r['el_in_mwh'])
        return vom, r['cost_store'] + r['cost_el'] + r['cost_fc'] - vom

    base, r1 = C.robust_row(rob, 'ref_forced', site, year), sa.loc[1.0]
    same = all(np.isclose(r1[c], base[c]) for c in ('h2_capacity_mwh', 'el_capacity_mw', 'fc_capacity_mw'))
    if same and not np.isclose(split(r1)[1], base['chain_fixed_cost'], rtol=1e-6):
        raise ValueError('seasonal runs: fixed cost of the base design differs from Table 1')
    out = []
    for k in ks:
        vom, fixed = split(sa.loc[k])
        out.append((sa.loc[k, 'h2_da_value'] - vom) / fixed)
    return out


def _recovery_rows(rob):
    """Rows of Fig. 4a, 2050: (label, {site: [cost recovery, ...]}, note). Cost recovery is the chain's
    market value at day-ahead prices minus its variable O&M, over its annualised capital and fixed O&M
    (Table 1's definition), with the chain mandated at its minimum sizes."""
    def case(name):
        return {s: [float(C.robust_row(rob, name, s)['chain_recovery'])] for s in C.SITES}
    rd = pd.read_csv(REPDAYS_CSV)
    rd = rd[(rd['case'] == 'ref_forced') & (rd['year'] == 2050)].drop_duplicates(['area', 'dataset_tag'], keep='last')
    fy = pd.read_csv(os.path.join(FULL_YEAR, 'results.csv'))
    fy = fy[(fy['year'] == 2050) & (fy['input'] == 'hourly_2025')]

    def hourly(design):
        d = fy[fy['design'] == design].drop_duplicates('area', keep='last').set_index('area')['h2_recovery']
        return {s: [float(d[s])] for s in C.SITES}
    seasonal = _seasonal_recovery(rob)
    free0 = [float(C.robust_row(rob, 'h2_free0', s)['el_capacity_mw']) for s in C.SITES]
    return [('Base case', case('ref_forced'), None),
            ('Other representative days', {s: list(rd[rd['area'] == s]['chain_recovery']) for s in C.SITES
                                           if (rd['area'] == s).any()}, None),
            ('All 8,760 hours (2025 prices)', hourly('ref_forced'), None),
            ('All hours, no battery', hourly('h2_forced'), None),
            ('Salt cavern instead of tanks', case('batt_forced_cavfast'), None),
            ('No grid electricity', case('ni_forced'), None),
            ('Seasonal price gap ×1, ×3, ×6', {'50Hertz': list(seasonal)}, 'seasonal'),
            ('No minimum sizes', {}, 'built somewhere' if max(free0) > BUILT_MW else 'not built at any plant')]


def _free_choice_builds(rob):
    """True if any free-choice run behind Fig. 4a builds hydrogen (then the panel's note is dropped)."""
    built = [float(C.robust_row(rob, c, s)['el_capacity_mw']) > BUILT_MW
             for c in ('ref_free', 'h2_free0', 'h2_free0_cavfast', 'ni_free') for s in C.SITES]
    rd = pd.read_csv(REPDAYS_CSV)
    built += list(rd[(rd['case'] == 'ref_free') & (rd['year'] == 2050)]['el_capacity_mw'] > BUILT_MW)
    sz = pd.read_csv(os.path.join(FULL_YEAR, 'sizing_results.csv'))
    built += list(sz[(sz['year'] == 2050) & (sz['k'] == 1.0)]['h2_built'].astype(bool))
    sa = pd.read_csv(os.path.join(SEASONAL_DIR, 'results.csv'))
    built += list(sa[(sa['mode'] == 'free') & sa['curtailment'] & (sa['k_pv'] == 1.0)
                     & sa['k_price'].isin([1.0, 3.0, 6.0])]['el_capacity_mw'] > BUILT_MW)
    return any(built)


def _check_points(rob):
    """Main-model solves at squares of the break-even map: {site: {(rt, cost): H2 built}}. The paper's own
    design (first row and column) is checked by the free-choice run without minimum sizes."""
    out = {s: {} for s in C.SITES}
    for name in ('be_r50_c25', 'be_r44_c35', 'be_r50_c35'):
        for s in C.SITES:
            if (name, s, 2050) in rob.index:
                r = rob.loc[(name, s, 2050)]
                out[s][(float(r['h2_rt']), float(r['h2_cost']))] = float(r['el_capacity_mw']) > BUILT_MW
    for s in C.SITES:
        out[s][(None, 1.0)] = float(C.robust_row(rob, 'h2_free0', s)['el_capacity_mw']) > BUILT_MW
    return out


def fig4():
    rob = C.robustness()
    rows = _recovery_rows(rob)
    fig = plt.figure(figsize=(S.DOUBLE, 104 * S.MM))

    # (a) cost recovery under each test, one dot per plant
    ax = fig.add_axes([0.2, 0.235, 0.33, 0.7])
    n = len(rows)
    dodge = dict(zip(C.SITES, (0.27, 0.09, -0.09, -0.27)))
    for i, (label, vals, note) in enumerate(rows):
        y = n - 1 - i
        if i % 2 == 0:
            ax.axhspan(y - 0.5, y + 0.5, color=ROW_SHADE, lw=0, zorder=0)
        for site, v in vals.items():
            v = [100 * x for x in v]
            yy = y if note == 'seasonal' else y + dodge[site]
            color = S.SITE_COLOR[site]
            if note == 'seasonal':
                ax.plot(v, [yy] * len(v), color=color, lw=0.7, zorder=2)
                for x, k in zip(v, ('×1', '×3', '×6')):
                    ax.text(x, yy + 0.17, k, ha='center', va='bottom', fontsize=5.0, color=S.MUTED)
            elif len(v) > 1:
                ax.plot([min(v), max(v)], [yy, yy], color=color, lw=2.2, alpha=0.45,
                        solid_capstyle='round', zorder=2)
            ax.scatter(v, [yy] * len(v), s=10 if len(v) == 1 or note == 'seasonal' else 6, color=color,
                       lw=0, zorder=3)
        if note and note != 'seasonal':
            ax.text(1.5, y, note, va='center', fontsize=5.8, color=S.INK)
    ax.axvline(100, color=S.INK, lw=0.8, ls=(0, (4, 2)), zorder=1)
    ax.text(98.5, -0.42, 'pays for\nitself', ha='right', va='bottom', fontsize=5.4, color=S.INK)
    ax.axvline(0, color=S.MUTED, lw=0.5, zorder=1)
    if not _free_choice_builds(rob):
        ax.text(98.5, n - 0.58, 'free to choose, the model\nbuilds no H$_2$ in any test', ha='right',
                va='top', fontsize=5.4, color=S.MUTED)
    ax.set_yticks(range(n))
    ax.set_yticklabels([r[0] for r in rows][::-1], fontsize=6)
    ax.tick_params(axis='y', length=0)
    ax.set_ylim(-0.5, n - 0.5)
    ax.set_xlim(-12, 105)
    ax.set_xticks([0, 25, 50, 75, 100])
    ax.set_xlabel("Share of the H$_2$ chain's annual cost recovered, 2050 (%)")
    S.grid(ax, 'x')
    ax.spines['left'].set_visible(False)
    S.panel(ax, 'a', x=-0.6, y=1.0)

    # (b) break-even map: free choice over every hour of a real year, battery present
    be = pd.read_csv(os.path.join(FULL_YEAR, 'breakeven_results.csv'))
    be = be[(be['year'] == 2050) & (be['battery_mode'] == 'fixed') & (be['input'] == 'hourly_2025')]
    rts = sorted(be['rt_target'].unique())
    costs = sorted(be['cost_mult'].unique(), reverse=True)
    checks = _check_points(rob)
    w, h = 0.165, 0.165 * S.DOUBLE / (104 * S.MM)
    boxes = [(0.63, 0.605), (0.82, 0.605), (0.63, 0.235), (0.82, 0.235)]
    for k, site in enumerate(C.SITES):
        m = fig.add_axes([boxes[k][0], boxes[k][1], w, h])
        d = be[be['area'] == site]
        for i, rt in enumerate(rts):
            for j, cm in enumerate(costs):
                cell = d[np.isclose(d['rt_target'], rt) & np.isclose(d['cost_mult'], cm)].iloc[-1]
                built = bool(cell['h2_built'])
                m.add_patch(Rectangle((j, i), 1, 1, facecolor=S.SITE_COLOR[site] if built else CELL_OFF,
                                      edgecolor='white', lw=1.0))
                if built:
                    m.text(j + 0.5, i + 0.45, f"{100 * cell['h2_recovery']:.0f}", ha='center', va='center',
                           fontsize=4.8, color='white', fontweight='bold')
        m.add_patch(Rectangle((0.06, 0.06), 0.88, 0.88, fill=False, edgecolor=S.INK, lw=0.8))
        for (rt, cm), ok in checks[site].items():
            i = 0 if rt is None else int(np.argmin([abs(r - rt) for r in rts]))
            j = int(np.argmin([abs(c - cm) for c in costs]))
            m.plot(j + 0.8, i + 0.8, marker='*', ms=4.2, mfc=S.INK if ok else 'white', mec=S.INK, mew=0.5,
                   ls='None', zorder=5)
        m.set_xlim(0, len(costs))
        m.set_ylim(0, len(rts))
        m.set_aspect('equal')
        m.set_xticks(np.arange(len(costs)) + 0.5)
        m.set_xticklabels([f'{100 * c:.0f}' for c in costs], fontsize=5.5)
        m.set_yticks(np.arange(len(rts)) + 0.5)
        m.set_yticklabels([f'{100 * r:.0f}' for r in rts], fontsize=5.5)
        m.tick_params(length=0, pad=1.5)
        for sp in m.spines.values():
            sp.set_visible(False)
        m.set_title(S.SITE_LABEL[site].split(' (')[0], fontsize=6, pad=3, loc='left', fontweight='bold')
        if k % 2 == 0:
            m.set_ylabel('Round trip (%)', fontsize=6)
        if k // 2 == 1:
            m.set_xlabel('H$_2$ chain cost\n(% of 2050 projection)', fontsize=6)
        if k == 0:   # level with panel a's label (figure height 0.935)
            S.panel(m, 'b', x=-0.42, y=(0.935 - boxes[0][1]) / h)

    handles = [Line2D([0], [0], marker='o', color=S.SITE_COLOR[s], ls='None', ms=3.5,
                      label=S.SITE_LABEL[s].split(' (')[0]) for s in C.SITES]
    handles += [Line2D([0], [0], color=S.MUTED, lw=2.2, alpha=0.45, label='Range over sets of days'),
                Patch(facecolor=S.MUTED, label='H$_2$ built when free (number: % of cost recovered)'),
                Patch(facecolor=CELL_OFF, label='Not built'),
                Line2D([0], [0], marker='*', mfc=S.INK, mec=S.INK, ls='None', ms=5, label='Main model: built'),
                Line2D([0], [0], marker='*', mfc='white', mec=S.INK, ls='None', ms=5,
                       label='Main model: not built'),
                Patch(facecolor='white', edgecolor=S.INK, label="Paper's design")]
    fig.legend(handles=handles, loc='lower center', ncol=6, bbox_to_anchor=(0.5, 0.0), fontsize=5.6)
    S.save(fig, 'Fig4')


# ------------------------------------------------------------------------------
# Fig. 5: profit bridge 2050, battery split into node value and co-location gain
# ------------------------------------------------------------------------------

def _bridge(site, rob, mkt, h2_price=3.0):
    raw = pd.read_csv(C.ROBUST_CSV)
    _, meta = C.load_front(site, 2050)
    kw = meta['plant_capacity_mw'] * 1e3
    pv = C.robust_row(rob, 'ref_pv', site)['net_profit'] / kw
    free = C.robust_row(rob, 'ref_free', site)['net_profit'] / kw
    forced_row = C.robust_row(rob, 'ref_forced', site)
    forced = forced_row['net_profit'] / kw
    # no PV in the standalone run, so curtailment does not apply (its rows carry curt=False)
    alone = raw[(raw['case'] == 'sa_battery_free') & (raw['area'] == site)
                & (raw['year'] == 2050)].iloc[-1]['net_profit'] / kw

    def sale(p):
        r = C.market_row(mkt, site, h2_price=p, matching='hourly', el_cost='dea', s_kg=0.0, no_import=False)
        return r['net_profit'] / kw

    final = sale(h2_price)
    return dict(pv=pv, alone=alone, coloc=free - pv - alone, mandate=forced - free, forced=forced,
                swap=final - forced, final=final, sens={2: sale(2.0), 4: sale(4.0)},
                missing=-forced_row['h2_chain_net'] / (forced_row['fc_capacity_mw'] * 1e3))


def fig5(h2_price=3.0):
    rob, mkt = C.robustness(), C.market()
    fig, axes = plt.subplots(2, 2, figsize=(S.DOUBLE, 112 * S.MM))
    labels = ['PV\nonly', 'Battery\nalone', 'Co-\nlocation', 'H$_2$\nchain', 'Forced\ndesign',
              'Sell\nH$_2$', 'Selling\nH$_2$']
    coloc_color = '#86b6ef'
    for i, (ax, site) in enumerate(zip(axes.flat, C.SITES)):
        b = _bridge(site, rob, mkt, h2_price)
        bars = [(0, b['pv'], GREY), (b['pv'], b['alone'], S.C_BATTERY),
                (b['pv'] + b['alone'], b['coloc'], coloc_color),
                (b['pv'] + b['alone'] + b['coloc'], b['mandate'], S.C_FC), (0, b['forced'], GREY),
                (b['forced'], b['swap'], S.C_SALE), (0, b['final'], GREY)]
        span = max(b['pv'] + b['alone'] + b['coloc'], b['final'], b['forced'])
        for j, (bottom, h, color) in enumerate(bars):
            ax.bar(j, h, bottom=bottom, width=0.62, color=color, lw=0, zorder=2)
            txt = f'{h:+.0f}' if j in (1, 2, 3, 5) else f'{h:.0f}'
            ax.text(j, bottom + max(h, 0) + 0.015 * span, txt.replace('-', '−'), ha='center',
                    va='bottom', fontsize=5.8)
            if j < len(bars) - 1:
                ax.plot([j + 0.31, j + 0.69], [bottom + h] * 2, color=S.MUTED, lw=0.5)
        for p, v in b['sens'].items():
            ax.plot([6.33, 6.48], [v, v], color=S.INK, lw=0.7)
            ax.text(6.52, v, f'{p} EUR kg$^{{-1}}$', va='center', fontsize=5.2, color=S.MUTED)
        ax.set_xticks(range(len(labels)))
        ax.set_xticklabels(labels, fontsize=5.6)
        ax.tick_params(axis='x', length=0)
        ax.set_xlim(-0.5, 7.5)
        ax.set_ylim(0, span * 1.45)
        S.grid(ax)
        _label(ax, site)
        ax.text(0.02, 0.89, f"missing money of the H$_2$ chain: {b['missing']:.0f} "
                            f"EUR yr$^{{-1}}$ per kW of H$_2$-to-power",
                transform=ax.transAxes, va='top', fontsize=5.6, color=S.INK)
        S.panel(ax, 'abcd'[i], x=-0.1)
        if i % 2 == 0:
            ax.set_ylabel(f'Annual profit ({C.PER_KW})')
    handles = [Patch(facecolor=GREY, label='Total'),
               Patch(facecolor=S.C_BATTERY, label='Battery alone at the node'),
               Patch(facecolor=coloc_color, label='Co-location gain'),
               Patch(facecolor=S.C_FC, label='Mandated H$_2$ chain (power-to-power)'),
               Patch(facecolor=S.C_SALE, label=f'Swap reconversion for H$_2$ sales at {h2_price:g} EUR kg$^{{-1}}$')]
    fig.legend(handles=handles, loc='lower center', ncol=5, bbox_to_anchor=(0.5, 0.0), fontsize=5.6)
    fig.subplots_adjust(left=0.07, right=0.96, top=0.96, bottom=0.13, hspace=0.35, wspace=0.18)
    S.save(fig, 'Fig5')


# ------------------------------------------------------------------------------
# Fig. 6: selling hydrogen (case C): sales by matching rule, break-even CO2 price
# ------------------------------------------------------------------------------

SMALL_KT = 0.5   # sales below this (kt/yr) are within the solver's tolerance: open markers
# 2030 under monthly matching (the rule until 2029, under EU review in 2026): 'dash' adds it to the 2030
# panel as dashed lines, 'panel' gives it its own panel between 2030 and 2050 hourly, None leaves it out
MONTHLY_2030 = 'panel'
MONTHLY_LS = (0, (3, 1.6))
CLEAN_LINES = [('50Hertz', (0, (4, 2))), ('CAISO', (0, (1, 1.5)))]   # zero own CO2: Germany, US
REF_LS = (0, (5, 2, 1, 2))                                             # carbon prices and IEA benchmark


def _case_c(mkt, year, el_cost='dea'):
    m = mkt[(mkt['study'] == 'C') & (mkt['year'] == year) & (~mkt['no_import'])
            & (mkt['el_cost'] == el_cost)]
    for col in ('s_kg', 's_cap', 'grant', 'delivery_cost'):
        m = m[m[col].fillna(0) == 0]
    return m.drop_duplicates(['area', 'matching', 'h2_price'], keep='last')


def _rule_legend(fig, y, ncol=5):
    """Legend of the matching rules and the grey-hydrogen marker (Fig. 6 and its Extended Data twin)."""
    handles = [Line2D([0], [0], color=c, lw=1.1, ls=l, marker='o', ms=2.4, label=lab) for _, lab, c, l in RULES]
    handles.append(Line2D([0], [0], marker='^', color=S.INK, ls='None', ms=4,
                          label='Grey H$_2$ incl. carbon price (buyer\'s view)'))
    fig.legend(handles=handles, loc='center', ncol=ncol, bbox_to_anchor=(0.5, y), fontsize=5.6)


def _sales_panel(ax, sub, grey, site, ylabel=None, title=True, letter=None):
    """One plant's H2 sales against the H2 price under each matching rule (case C), with the price of
    grey hydrogen including the carbon price, as a buyer sees it."""
    ruled = sub[sub['matching'] != 'none']['h2_sold_kt']
    ymax = 1.3 * ruled.max() if ruled.max() > 0 else 1.0
    for rule, label, color, ls in RULES:
        r = sub[sub['matching'] == rule].sort_values('h2_price')
        ax.plot(r['h2_price'], r['h2_sold_kt'], color=color, lw=1.1, ls=ls,
                marker='o', ms=2.6, zorder=3 if rule != 'none' else 2)
        if rule == 'none' and r['h2_sold_kt'].max() > ymax:   # leaves the panel at the top
            top = r['h2_sold_kt'].max()
            # the note goes on the side the line does not cross: find where it enters the top band
            x, y, band = r['h2_price'].values, r['h2_sold_kt'].values, 0.85 * ymax
            k = int(np.argmax(y >= band))
            entry = x[k] if k == 0 else x[k - 1] + (band - y[k - 1]) * (x[k] - x[k - 1]) / (y[k] - y[k - 1])
            right = entry <= 2.3
            ax.text(0.97 if right else 0.04, 0.97,
                    f'no rule: {top:.0f} kt\nat {r["h2_price"].max():g} EUR kg$^{{-1}}$',
                    transform=ax.transAxes, ha='right' if right else 'left', va='top', fontsize=5.0,
                    color=S.MUTED)
        elif rule == 'none':   # hidden under the annual-matching line when the two coincide
            annual = sub[sub['matching'] == 'annual'].sort_values('h2_price')['h2_sold_kt'].values
            if len(annual) == len(r) and np.allclose(annual, r['h2_sold_kt'].values, atol=0.01):
                ax.text(0.04, 0.97, 'no rule: same as annual', transform=ax.transAxes, ha='left',
                        va='top', fontsize=5.0, color=S.MUTED)
    grey_buyer = grey['grey_cost'] + 8.9 * grey['carbon_price'] / 1e3
    ax.plot([grey_buyer], [0], marker='^', ms=4.5, color=S.INK, clip_on=False, zorder=5,
            transform=ax.get_xaxis_transform())
    ax.text(grey_buyer, 0.06, 'grey', transform=ax.get_xaxis_transform(), ha='center',
            fontsize=4.8, color=S.INK)
    ax.set_ylim(0, ymax)
    ax.set_xlim(0.8, 4.2)
    ax.set_xticks([1, 2, 3, 4])
    S.grid(ax, 'both')
    if title:
        ax.set_title(S.SITE_LABEL[site].replace(' (', '\n('), fontsize=5.8, loc='left', pad=3)
    ax.set_xlabel('H$_2$ price (EUR kg$^{-1}$)', fontsize=5.8)
    if ylabel:
        ax.set_ylabel(ylabel)
    if letter:
        S.panel(ax, letter, x=-0.3, y=1.08)


def fig6(year_top=2050):
    mkt = C.market()
    co2 = pd.read_csv(C.CO2_CASES_CSV)
    fig = plt.figure(figsize=(S.DOUBLE, 132 * S.MM))
    gs = GridSpec(2, 4, figure=fig, height_ratios=[1, 1.15], hspace=0.72, wspace=0.42,
                  left=0.07, right=0.985, top=0.95, bottom=0.17)
    _rule_legend(fig, 0.535)
    sales = _case_c(mkt, year_top)
    for i, site in enumerate(C.SITES):
        ax = fig.add_subplot(gs[0, i])
        grey = co2[(co2['area'] == site) & (co2['year'] == year_top)].iloc[0]
        _sales_panel(ax, sales[sales['area'] == site], grey, site,
                     ylabel=f'H$_2$ sold, {year_top} (kt yr$^{{-1}}$)' if i == 0 else None, letter='abcd'[i])

    if MONTHLY_2030 == 'panel':   # 2030 hourly, 2030 monthly, 2050 hourly side by side, one y-scale
        bottom = GridSpecFromSubplotSpec(1, 3, subplot_spec=gs[1, :], wspace=0.16)
        specs = [(bottom[0, 0], 2030, 'hourly'), (bottom[0, 1], 2030, 'monthly'), (bottom[0, 2], 2050, 'hourly')]
        ylim, ref_x = (-60, 700), 4.58
    else:
        specs = [(gs[1, 0:2], 2030, 'hourly'), (gs[1, 2:4], 2050, 'hourly')]
        ylim, ref_x = ((-60, 700) if MONTHLY_2030 == 'dash' else (-60, 420)), 4.58
    for k, (spec, year, rule) in enumerate(specs):
        ax = fig.add_subplot(spec)
        d = co2[(co2['year'] == year) & (co2['el_cost'] == 'dea')]
        dashed = MONTHLY_2030 == 'dash' and year == 2030
        for site in C.SITES:
            color = S.SITE_COLOR[site]
            for m, ls, marker in ((rule, '-', 'o'),) + ((('monthly', MONTHLY_LS, 's'),) if dashed else ()):
                r = d[(d['area'] == site) & (d['matching'] == m) & (d['h2_kt'] > 1e-3)].sort_values('h2_price')
                ax.plot(r['h2_price'], r['breakeven_grid_avg'], color=color, lw=1.1, ls=ls, zorder=3)
                big = r['h2_kt'] >= SMALL_KT
                ax.scatter(r['h2_price'][big], r['breakeven_grid_avg'][big], s=9, color=color, marker=marker,
                           zorder=4)
                ax.scatter(r['h2_price'][~big], r['breakeven_grid_avg'][~big], s=9, facecolor='white',
                           edgecolor=color, lw=0.7, marker=marker, zorder=4)
        p = np.linspace(0.9, 4.1, 50)
        for area, ls in CLEAN_LINES:
            g = d[d['area'] == area]['grey_cost'].iloc[0]
            ax.plot(p, (p - g) * 1e3 / 8.9, color=S.MUTED, lw=0.7, ls=ls, zorder=2)
        refs = [(d[d['area'] == '50Hertz']['carbon_price'].iloc[0], S.SITE_COLOR['50Hertz'], 'top'),
                (d[d['area'] == 'CAISO']['carbon_price'].iloc[0], S.SITE_COLOR['CAISO'], 'bottom'),
                (d['iea_benchmark'].iloc[0], S.INK, 'bottom')]
        span = ylim[1] - ylim[0]
        for val, color, va in refs:   # value at the right end of its line
            if MONTHLY_2030 is not None:   # above its line, unless another line is just above it
                va = 'top' if any(0 < o - val < 0.06 * span for o, _, _ in refs) else 'bottom'
            ax.axhline(val, color=color, lw=0.7, ls=REF_LS, zorder=1)
            ax.text(ref_x, val + (5 if va == 'bottom' else -5) * span / 480, f'{val:.0f}',
                    fontsize=5.0, color=color, va=va, ha='right')
        ax.axhline(0, color=S.MUTED, lw=0.5)
        ax.set_xlim(0.9, 4.6)
        ax.set_ylim(*ylim)
        ax.set_xticks([1, 1.5, 2, 2.5, 3, 4] if MONTHLY_2030 != 'panel' else [1, 2, 3, 4])
        S.grid(ax, 'both')
        ax.set_xlabel('H$_2$ price (EUR kg$^{-1}$)')
        if k == 0:
            ax.set_ylabel('Break-even CO$_2$ price (EUR t$^{-1}$)')
        elif MONTHLY_2030 == 'panel':
            ax.tick_params(labelleft=False)
        title = (f'{year}, hourly (solid) and\nmonthly (dashed) matching' if dashed
                 else f'{year}, {rule} matching')
        ax.text(0.02, 0.97, title, transform=ax.transAxes, va='top', fontsize=6.3, fontweight='bold')
        S.panel(ax, 'efg'[k], x=-0.1 if MONTHLY_2030 != 'panel' else -0.16, y=1.04)
    handles = [Line2D([0], [0], color=S.SITE_COLOR[s], lw=1.2, label=S.SITE_LABEL[s].split(' (')[0])
               for s in C.SITES]
    if MONTHLY_2030 == 'dash':
        handles.append(Line2D([0], [0], color=S.INK, lw=1.0, ls=MONTHLY_LS, marker='s', ms=2.6,
                              label='Monthly matching, 2030'))
    handles += [Line2D([0], [0], marker='o', mfc='white', mec=S.MUTED, ls='None', ms=3,
                       label=f'Sales below {SMALL_KT:g} kt yr$^{{-1}}$'),
                Line2D([0], [0], color=S.MUTED, lw=0.8, ls=CLEAN_LINES[0][1], label='Clean H$_2$, Germany'),
                Line2D([0], [0], color=S.MUTED, lw=0.8, ls=CLEAN_LINES[1][1], label='Clean H$_2$, US'),
                Line2D([0], [0], color=S.SITE_COLOR['50Hertz'], lw=0.8, ls=REF_LS, label='EU carbon price'),
                Line2D([0], [0], color=S.SITE_COLOR['CAISO'], lw=0.8, ls=REF_LS, label='California carbon price'),
                Line2D([0], [0], color=S.INK, lw=0.8, ls=REF_LS, label='IEA benchmark, USD 250 t$^{-1}$')]
    fig.legend(handles=handles, loc='lower center', ncol=5, bbox_to_anchor=(0.5, 0.0), fontsize=5.6)
    S.save(fig, 'Fig6')


# ------------------------------------------------------------------------------
# Extended Data: selling hydrogen in the other years and with the other electrolyser cost
# (Fig. 6a-d shows 2050 with the Danish Energy Agency cost)
# ------------------------------------------------------------------------------

EL_COST_LABEL = {'dea': 'DEA electrolyser cost', 'iea': 'IEA electrolyser cost'}


def ed_case_c(variants=((2030, 'dea'), (2030, 'iea'), (2050, 'iea'))):
    mkt = C.market()
    co2 = pd.read_csv(C.CO2_CASES_CSV)
    fig = plt.figure(figsize=(S.DOUBLE, 160 * S.MM))
    gs = GridSpec(len(variants), 4, figure=fig, hspace=0.62, wspace=0.42,
                  left=0.08, right=0.985, top=0.95, bottom=0.11)
    for k, (year, el_cost) in enumerate(variants):
        sales = _case_c(mkt, year, el_cost)
        for i, site in enumerate(C.SITES):
            ax = fig.add_subplot(gs[k, i])
            grey = co2[(co2['area'] == site) & (co2['year'] == year)].iloc[0]
            _sales_panel(ax, sales[sales['area'] == site], grey, site, title=k == 0,
                         ylabel=f'{year}, {EL_COST_LABEL[el_cost]}\nH$_2$ sold (kt yr$^{{-1}}$)' if i == 0 else None,
                         letter='abcdefghijkl'[4 * k + i])
    _rule_legend(fig, 0.025)
    S.save(fig, 'ED_case_c')


# ------------------------------------------------------------------------------
# Extended Data: reconverting versus selling hydrogen (formerly Fig. 6), with a 70 % reconversion line
# ------------------------------------------------------------------------------

def _design_efficiencies(site, year):
    import json
    meta = json.load(open(os.path.join(C.DATA, C.pareto_root(year), f'{site}_{year}', 'run_meta.json')))
    d, tech = meta['max_profit_point'], meta['tech_data']
    el, st, fc = (tech['Electrolyzer'][d['Electrolyzer']], tech['Hydrogen Storage'][d['Hydrogen']],
                  tech['Fuel Cell'][d['FuelCell']])
    return dict(eta_el=el['charge_efficiency'], eta_st=st['charge_efficiency'] * st['discharge_efficiency'],
                eta_fc=fc['discharge_efficiency'], vom_fc=fc.get('var_om_per_mwh', 0.0))


def ed_reconvert(year=2050, eta_better=0.70, p_better=2.0):
    from plot_discussion_h2_value import LHV, weighted_percentile, weighted_prices
    summary = _dispatch_summary(year)
    fig, (a, b) = plt.subplots(1, 2, figsize=(S.DOUBLE, 68 * S.MM))
    p = np.linspace(0, 6, 61)
    for k, site in enumerate(C.SITES):
        e = _design_efficiencies(site, year)
        prices, w = weighted_prices(site, year)
        rte = e['eta_el'] * e['eta_st'] * e['eta_fc']
        p50, p95 = (weighted_percentile(prices, w, q) for q in (50, 95))
        color = S.SITE_COLOR[site]
        xpos = 6.05 + 0.12 * k
        a.plot([xpos, xpos], [rte * p50, rte * p95], color=color, lw=3, solid_capstyle='butt')
        r = summary.loc[site]
        if r['el_in_mwh'] > 0:
            a.plot(xpos, r['fc_revenue_da'] / r['el_in_mwh'], 'o', ms=3, mfc='white', mec=color, mew=0.8, zorder=4)
        a.axhline(rte * p95, color=color, lw=0.5, ls=(0, (3, 2)), xmax=0.94)
        a.plot(rte * p95 * LHV / e['eta_el'], rte * p95, 'o', ms=3, color=color, zorder=4)
        if k == 0:
            a.plot(p, p * e['eta_el'] / LHV, color=S.INK, lw=1.2)
    a.set_xlim(0, 6.6)
    a.set_xticks(range(7))
    a.set_ylim(0, 125)
    a.set_xlabel('Hydrogen price (EUR kg$^{-1}$)')
    a.set_ylabel('Value of 1 MWh of electricity (EUR MWh$^{-1}$)')
    S.grid(a, 'both')
    S.panel(a, 'a', x=-0.13)
    a.text(0.02, 0.97, 'reconversion value: bar = price P50–P95 × round trip;\n'
                       'open circle = realised in dispatch; filled circle = break-even with selling',
           transform=a.transAxes, va='top', fontsize=5.5, color=S.MUTED)

    top = 0
    for site in C.SITES:
        prices, w = weighted_prices(site, year)
        order = np.argsort(prices)[::-1]
        hours = np.concatenate([[0], np.cumsum(w[order])])
        b.step(hours, np.concatenate([[prices[order][0]], prices[order]]), where='pre',
               color=S.SITE_COLOR[site], lw=1.0)
        top = max(top, prices.max())
    e = _design_efficiencies('50Hertz', year)
    for ph2 in (2, 3, 5):
        lam = ph2 / (LHV * e['eta_fc']) + e['vom_fc']
        b.axhline(lam, color=S.INK, lw=0.6, ls=(0, (3, 2)))
        b.text(8700, lam + 5, f'{ph2} EUR kg$^{{-1}}$: λ* = {lam:.0f}', ha='right', fontsize=5.5)
        top = max(top, lam)
    lam = p_better / (LHV * eta_better) + e['vom_fc']
    b.axhline(lam, color=S.C_FC, lw=0.8, ls=(0, (1, 1.2)))
    b.text(8700, lam + 5, f'{p_better:g} EUR kg$^{{-1}}$, {eta_better:.0%} efficient reconversion: λ* = {lam:.0f}',
           ha='right', fontsize=5.5, color=S.C_FC)
    b.axhline(0, color=S.MUTED, lw=0.4)
    b.set_xlim(0, 8760)
    b.set_ylim(min(0, b.get_ylim()[0]), top * 1.1)
    b.set_xlabel('Hours per year at or above price')
    b.set_ylabel('Day-ahead price (EUR MWh$^{-1}$)')
    S.grid(b)
    S.panel(b, 'b', x=-0.13)
    handles = [Line2D([0], [0], color=S.SITE_COLOR[s], lw=1.5, label=S.SITE_LABEL[s]) for s in C.SITES]
    handles.append(Line2D([0], [0], color=S.INK, lw=1.2, label='Sell H$_2$ (a)'))
    fig.legend(handles=handles, loc='lower center', ncol=5, bbox_to_anchor=(0.5, 0.0))
    fig.subplots_adjust(left=0.07, right=0.99, top=0.9, bottom=0.25, wspace=0.25)
    S.save(fig, 'ED_reconvert')


# ------------------------------------------------------------------------------
# Revised designs of 2026-12-07 (after the user's review). New files Fig4_v2 and Fig6_v2; the functions
# and files above (Fig4, Fig6, ED_reconvert) are kept unchanged.
#   Fig4_v2 (a) the tests in three groups; the free-choice result (no hydrogen in any test) moves to the
#           caption; axis to 70 %. (b) cell numbers = profit the hydrogen chain adds, EUR per kW of PV a year.
#   Fig6_v2 (a-d) as Fig6; (e) value of 1 MWh sold or reconverted (Extended Data reconvert, panel a);
#           (f) CO2 of the hydrogen in 2030 under hourly and monthly matching; (g) share of the extra money
#           of a price step (standing for a premium) that buys new hydrogen, 2050, hourly matching.
# ------------------------------------------------------------------------------

EU_RFNBO_LIMIT = 3.384   # kg CO2e per kg H2: the EU's 70 % saving threshold (Delegated Regulation 2023/1185)


def _recovery_groups(rob):
    """Fig4_v2 a, 2050, in three groups: [(group, [(label, {site: [cost recovery, ...]})])]. Cost recovery as in
    Table 1: the mandated chain's market value minus variable O&M over its annualised capital and fixed O&M."""
    def case(name):
        return {s: [float(C.robust_row(rob, name, s)['chain_recovery'])] for s in C.SITES}
    rd = pd.read_csv(REPDAYS_CSV)
    rd = rd[(rd['case'] == 'ref_forced') & (rd['year'] == 2050)].drop_duplicates(['area', 'dataset_tag'], keep='last')
    fy = pd.read_csv(os.path.join(FULL_YEAR, 'results.csv'))
    fy = fy[(fy['year'] == 2050) & (fy['input'] == 'hourly_2025')]

    def hourly(design):
        d = fy[fy['design'] == design].drop_duplicates('area', keep='last').set_index('area')['h2_recovery']
        return {s: [float(d[s])] for s in C.SITES}
    x3, x6 = _seasonal_recovery(rob, ks=(3.0, 6.0))
    return [('Time and operation',
             [('Base case', case('ref_forced')),
              ('Other representative days', {s: list(rd[rd['area'] == s]['chain_recovery']) for s in C.SITES
                                             if (rd['area'] == s).any()}),
              ('All 8,760 hours of 2025', hourly('ref_forced')),
              ('All hours, no battery', hourly('h2_forced'))]),
            ('Store and grid',
             [('Salt cavern, no rate limit', case('batt_forced_cavfast')),
              ('No grid electricity', case('ni_forced'))]),
            ('Stronger seasons (Weesow-W.)',
             [('Seasonal price gap ×3', {'50Hertz': [x3]}),
              ('Seasonal price gap ×6', {'50Hertz': [x6]})])]


def fig4_v2():
    rob = C.robustness()
    groups = _recovery_groups(rob)
    if _free_choice_builds(rob):   # the caption states that a free choice builds no hydrogen in any test
        print('WARNING fig4_v2: a free-choice run behind panel a builds hydrogen; revise the caption and text')
    fig = plt.figure(figsize=(S.DOUBLE, 104 * S.MM))

    # (a) cost recovery of the mandated chain under each test, one dot per plant, tests in three groups
    ax = fig.add_axes([0.2, 0.235, 0.33, 0.7])
    slots = []
    for gi, (head, rows) in enumerate(groups):
        slots.append((gi, head, None))
        slots += [(gi, label, vals) for label, vals in rows]
    n = len(slots)
    dodge = dict(zip(C.SITES, (0.27, 0.09, -0.09, -0.27)))
    for i, (gi, label, vals) in enumerate(slots):
        y = n - 1 - i
        if gi % 2 == 0:
            ax.axhspan(y - 0.5, y + 0.5, color=ROW_SHADE, lw=0, zorder=0)
        if vals is None:
            continue
        for site, v in vals.items():
            v = [100 * x for x in v]
            yy = y + (dodge[site] if len(vals) > 1 else 0.0)
            color = S.SITE_COLOR[site]
            if len(v) > 1:
                ax.plot([min(v), max(v)], [yy, yy], color=color, lw=2.2, alpha=0.45,
                        solid_capstyle='round', zorder=2)
            ax.scatter(v, [yy] * len(v), s=10 if len(v) == 1 else 6, color=color, lw=0, zorder=3)
    ax.axvline(0, color=S.MUTED, lw=0.5, zorder=1)
    ax.text(71, n - 1, '100 % = pays for itself →', ha='right', va='center', fontsize=5.4, color=S.MUTED)
    ax.set_yticks(range(n))
    ax.set_yticklabels([s[1] for s in slots][::-1], fontsize=6)
    for tick, (gi, label, vals) in zip(ax.get_yticklabels(), slots[::-1]):
        if vals is None:   # group headings
            tick.set_fontweight('bold')
            tick.set_color(S.INK)
    ax.tick_params(axis='y', length=0)
    ax.set_ylim(-0.5, n - 0.5)
    ax.set_xlim(-5, 72)
    ax.set_xticks([0, 20, 40, 60])
    ax.set_xlabel("Share of the mandated H$_2$ chain's annual cost recovered, 2050 (%)")
    S.grid(ax, 'x')
    ax.spines['left'].set_visible(False)
    S.panel(ax, 'a', x=-0.6, y=1.0)

    # (b) break-even map: free choice over every hour of 2025 projected to 2050, battery present
    be = pd.read_csv(os.path.join(FULL_YEAR, 'breakeven_results.csv'))
    be = be[(be['year'] == 2050) & (be['battery_mode'] == 'fixed') & (be['input'] == 'hourly_2025')]
    rts = sorted(be['rt_target'].unique())
    costs = sorted(be['cost_mult'].unique(), reverse=True)
    checks = _check_points(rob)
    w, h = 0.165, 0.165 * S.DOUBLE / (104 * S.MM)
    boxes = [(0.63, 0.605), (0.82, 0.605), (0.63, 0.235), (0.82, 0.235)]
    for k, site in enumerate(C.SITES):
        m = fig.add_axes([boxes[k][0], boxes[k][1], w, h])
        d = be[be['area'] == site]
        for i, rt in enumerate(rts):
            for j, cm in enumerate(costs):
                cell = d[np.isclose(d['rt_target'], rt) & np.isclose(d['cost_mult'], cm)].iloc[-1]
                built = bool(cell['h2_built'])
                m.add_patch(Rectangle((j, i), 1, 1, facecolor=S.SITE_COLOR[site] if built else CELL_OFF,
                                      edgecolor='white', lw=1.0))
                if built:   # profit the hydrogen chain adds to the plant, EUR per kW of PV per year
                    gain = cell['h2_gain_per_kw']
                    m.text(j + 0.5, i + 0.45, f'{gain:.1f}' if gain < 9.95 else f'{gain:.0f}', ha='center',
                           va='center', fontsize=4.8, color='white', fontweight='bold')
        m.add_patch(Rectangle((0.06, 0.06), 0.88, 0.88, fill=False, edgecolor=S.INK, lw=0.8))
        for (rt, cm), ok in checks[site].items():
            i = 0 if rt is None else int(np.argmin([abs(r - rt) for r in rts]))
            j = int(np.argmin([abs(c - cm) for c in costs]))
            m.plot(j + 0.8, i + 0.8, marker='*', ms=4.2, mfc=S.INK if ok else 'white', mec=S.INK, mew=0.5,
                   ls='None', zorder=5)
        m.set_xlim(0, len(costs))
        m.set_ylim(0, len(rts))
        m.set_aspect('equal')
        m.set_xticks(np.arange(len(costs)) + 0.5)
        m.set_xticklabels([f'{100 * c:.0f}' for c in costs], fontsize=5.5)
        m.set_yticks(np.arange(len(rts)) + 0.5)
        m.set_yticklabels([f'{100 * r:.0f}' for r in rts], fontsize=5.5)
        m.tick_params(length=0, pad=1.5)
        for sp in m.spines.values():
            sp.set_visible(False)
        m.set_title(S.SITE_LABEL[site].split(' (')[0], fontsize=6, pad=3, loc='left', fontweight='bold')
        if k % 2 == 0:
            m.set_ylabel('Round trip (%)', fontsize=6)
        if k // 2 == 1:
            m.set_xlabel('H$_2$ chain cost\n(% of 2050 projection)', fontsize=6)
        if k == 0:   # level with panel a's label (figure height 0.935)
            S.panel(m, 'b', x=-0.42, y=(0.935 - boxes[0][1]) / h)

    handles = [Line2D([0], [0], marker='o', color=S.SITE_COLOR[s], ls='None', ms=3.5,
                      label=S.SITE_LABEL[s].split(' (')[0]) for s in C.SITES]
    handles += [Line2D([0], [0], color=S.MUTED, lw=2.2, alpha=0.45, label='Range over sets of days'),
                Patch(facecolor=S.MUTED, label='H$_2$ built when free (number: profit it adds, EUR kW$^{-1}$ yr$^{-1}$)'),
                Patch(facecolor=CELL_OFF, label='Not built'),
                Line2D([0], [0], marker='*', mfc=S.INK, mec=S.INK, ls='None', ms=5, label='Main model: built'),
                Line2D([0], [0], marker='*', mfc='white', mec=S.INK, ls='None', ms=5,
                       label='Main model: not built'),
                Patch(facecolor='white', edgecolor=S.INK, label="Paper's design")]
    fig.legend(handles=handles, loc='lower center', ncol=4, bbox_to_anchor=(0.5, 0.0), fontsize=5.6)
    S.save(fig, 'Fig4_v2')


def _reconvert_panel(ax, year=2050):
    """Value of 1 MWh of electricity sent into the electrolyser if the hydrogen is sold (line) or reconverted
    (bars: round trip x median to 95th-percentile day-ahead price; open circles: realised in the dispatch);
    filled circles: hydrogen price above which selling beats reconversion at the 95th-percentile price."""
    from plot_discussion_h2_value import LHV, weighted_percentile, weighted_prices
    summary = _dispatch_summary(year)
    p = np.linspace(0, 6, 61)
    top = 0
    for k, site in enumerate(C.SITES):
        e = _design_efficiencies(site, year)
        prices, w = weighted_prices(site, year)
        rte = e['eta_el'] * e['eta_st'] * e['eta_fc']
        p50, p95 = (weighted_percentile(prices, w, q) for q in (50, 95))
        color = S.SITE_COLOR[site]
        xpos = 6.05 + 0.12 * k
        ax.plot([xpos, xpos], [rte * p50, rte * p95], color=color, lw=3, solid_capstyle='butt')
        r = summary.loc[site]
        if r['el_in_mwh'] > 0:
            ax.plot(xpos, r['fc_revenue_da'] / r['el_in_mwh'], 'o', ms=3, mfc='white', mec=color, mew=0.8,
                    zorder=4)
        ax.axhline(rte * p95, color=color, lw=0.5, ls=(0, (3, 2)), xmax=0.94)
        ax.plot(rte * p95 * LHV / e['eta_el'], rte * p95, 'o', ms=3, color=color, zorder=4)
        top = max(top, rte * p95)
        if k == 0:
            ax.plot(p, p * e['eta_el'] / LHV, color=S.INK, lw=1.2)
            ax.text(3.9, 3.9 * e['eta_el'] / LHV + 6, 'sold', ha='right', va='bottom', fontsize=5.4, color=S.INK)
    ax.text(6.23, top + 5, 'reconverted', ha='center', va='bottom', fontsize=5.0, color=S.INK)
    ax.set_xlim(0, 6.6)
    ax.set_xticks(range(7))
    ax.set_ylim(0, 125)
    ax.set_xlabel('H$_2$ price (EUR kg$^{-1}$)')
    ax.set_ylabel('Value of 1 MWh of electricity\n(EUR MWh$^{-1}$)')
    S.grid(ax, 'both')


def _co2_rule_panel(ax, co2, year=2030, price=4.0):
    """CO2 of the plant's hydrogen (grid electricity at the projected average emission factor) under hourly
    and monthly matching, at one hydrogen price, with the EU limit for renewable hydrogen."""
    d = co2[(co2['year'] == year) & (co2['el_cost'] == 'dea') & np.isclose(co2['h2_price'], price)]
    for k, site in enumerate(C.SITES):
        for j, (rule, hatch) in enumerate((('hourly', None), ('monthly', '//////'))):
            v = float(d[(d['area'] == site) & (d['matching'] == rule)]['e_own_grid_avg'].iloc[0])
            x = k + (j - 0.5) * 0.38
            color = S.SITE_COLOR[site]
            ax.bar(x, v, width=0.36, facecolor=color if hatch is None else 'white', edgecolor=color,
                   hatch=hatch, lw=0.7)
            ax.text(x, v + 0.06, f'{v:.1f}', ha='center', va='bottom', fontsize=4.8, color=S.INK)
    ax.axhline(EU_RFNBO_LIMIT, color=S.INK, lw=0.7, ls=(0, (4, 2)))
    ax.text(-0.55, EU_RFNBO_LIMIT + 0.08, 'EU limit', ha='left', va='bottom', fontsize=5.2, color=S.INK)
    ax.set_xlim(-0.6, 3.65)
    ax.set_ylim(0, 5.0)
    ax.set_xticks(range(len(C.SITES)))
    ax.set_xticklabels(['Weesow', 'Schornhof', 'Solar Star', 'Cider'], fontsize=5.5)
    ax.tick_params(axis='x', length=0)
    ax.set_ylabel(f'CO$_2$ of the hydrogen, {year}\n(kg per kg of H$_2$)')
    S.grid(ax)
    ax.legend(handles=[Patch(facecolor=S.MUTED, edgecolor=S.MUTED, label='hourly matching'),
                       Patch(facecolor='white', edgecolor=S.MUTED, hatch='//////', label='monthly matching')],
              loc='upper left', fontsize=5.2, frameon=False)


def _premium_share_panel(ax, steps, year=2050):
    """Share of the extra money paid for a step in the hydrogen price (standing for a premium of the same size)
    that buys additional hydrogen, i.e. 1 - windfall share, 2050, hourly matching; two examples are labelled
    with the cost per additional tonne of CO2 avoided."""
    st = steps[(steps['year'] == year) & (steps['matching'] == 'hourly') & (steps['el_cost'] == 'dea')
               & (steps['basis'] == 'grid_avg')]
    for site in C.SITES:
        r = st[st['area'] == site].sort_values('price_from')
        if r.empty:
            continue
        share = 100 * (1 - r['windfall_share'].to_numpy())
        x = np.append(r['price_from'].to_numpy(), r['price_to'].to_numpy()[-1])
        ax.step(x, np.append(share, share[-1]), where='post', color=S.SITE_COLOR[site], lw=1.2, zorder=3)
    wsite = st[st['area'] == '50Hertz']
    for p_from, (tx, ty) in ((2.0, (2.1, 81)), (3.0, (3.5, 40))):
        q = wsite[np.isclose(wsite['price_from'], p_from)].iloc[0]
        cost = q['cost_per_additional_t']
        label = f'{cost:,.0f}' if cost < 1000 else f'{round(cost, -2):,.0f}'
        x = (q['price_from'] + q['price_to']) / 2
        y = 100 * (1 - q['windfall_share'])
        ax.annotate(f'{label} EUR t$^{{-1}}$', xy=(x, y + 1), xytext=(tx, ty), ha='center', va='bottom',
                    fontsize=5.0, color=S.SITE_COLOR['50Hertz'],
                    arrowprops=dict(arrowstyle='-', lw=0.5, color=S.SITE_COLOR['50Hertz']))
    ax.set_xlim(0.9, 4.1)
    ax.set_ylim(0, 108)
    ax.set_xticks([1, 2, 3, 4])
    ax.set_xlabel('H$_2$ price (EUR kg$^{-1}$)')
    ax.set_ylabel('Extra money that buys\nnew hydrogen (%)')
    S.grid(ax, 'both')


def fig6_v2(year_top=2050):
    mkt = C.market()
    co2 = pd.read_csv(C.CO2_CASES_CSV)
    steps = pd.read_csv(C.CO2_STEPS_CSV)
    fig = plt.figure(figsize=(S.DOUBLE, 132 * S.MM))
    gs = GridSpec(2, 4, figure=fig, height_ratios=[1, 1.15], hspace=0.72, wspace=0.42,
                  left=0.07, right=0.985, top=0.95, bottom=0.15)
    _rule_legend(fig, 0.535)
    sales = _case_c(mkt, year_top)
    for i, site in enumerate(C.SITES):   # (a-d) as in Fig. 6
        ax = fig.add_subplot(gs[0, i])
        grey = co2[(co2['area'] == site) & (co2['year'] == year_top)].iloc[0]
        _sales_panel(ax, sales[sales['area'] == site], grey, site,
                     ylabel=f'H$_2$ sold, {year_top} (kt yr$^{{-1}}$)' if i == 0 else None, letter='abcd'[i])
    bottom = GridSpecFromSubplotSpec(1, 3, subplot_spec=gs[1, :], wspace=0.5)
    e, f, g = (fig.add_subplot(bottom[0, k]) for k in range(3))
    _reconvert_panel(e)
    _co2_rule_panel(f, co2)
    _premium_share_panel(g, steps)
    for ax, letter in ((e, 'e'), (f, 'f'), (g, 'g')):
        S.panel(ax, letter, x=-0.3, y=1.06)
    handles = [Line2D([0], [0], color=S.SITE_COLOR[s], lw=1.2, label=S.SITE_LABEL[s].split(' (')[0])
               for s in C.SITES]
    fig.legend(handles=handles, loc='lower center', ncol=4, bbox_to_anchor=(0.5, 0.0), fontsize=5.6)
    S.save(fig, 'Fig6_v2')


# ------------------------------------------------------------------------------
# Two options for Fig. 6g (user, 2026-12-07: v2's step lines looked messy; no heat table like Fig. 4b).
# Both compare, per plant, the price step at which supply rises most with the step from 3 to 4 EUR/kg.
#   Fig6_v3: dumbbell on a log scale, cost per extra tonne of CO2 avoided, against the EU carbon price.
#   Fig6_v4: where the extra money goes: share buying new hydrogen vs windfall, cost per tonne as labels.
# Fig6_v2 and its functions are unchanged.
# ------------------------------------------------------------------------------

EU_ETS_2050 = 205.0   # EUR/t, projected EU allowance price 2050 (UBA/Prognos 2026), as in co2_metric.py


def _premium_steps(steps, year=2050):
    """Per plant: the price step at which hydrogen output rises most ('rise') and the step from 3 to
    4 EUR/kg ('flat'), 2050, hourly matching, DEA electrolyser cost, grid-average CO2 basis."""
    st = steps[(steps['year'] == year) & (steps['matching'] == 'hourly') & (steps['el_cost'] == 'dea')
               & (steps['basis'] == 'grid_avg')]
    out = {}
    for site in C.SITES:
        r = st[st['area'] == site]
        rise = r.loc[(r['h2_to_kt'] - r['h2_from_kt']).idxmax()]
        flat = r[np.isclose(r['price_from'], 3.0) & np.isclose(r['price_to'], 4.0)].iloc[0]
        out[site] = dict(rise=rise, flat=flat)
    return out


def _step_label(q):
    return f"{q['price_from']:g}→{q['price_to']:g}"


def _cost_label(v):
    """Two significant figures from 100 up (850, 1,200, 15,000), whole numbers below."""
    if v < 100:
        return f'{v:.0f}'
    return f'{round(v, -(int(np.floor(np.log10(v))) - 1)):,.0f}'


def _premium_dumbbell_panel(ax, steps):
    """Option 1: cost per extra tonne of CO2 avoided while supply still rises (open) and once it has
    levelled off (filled), log scale, with the projected EU carbon price for 2050."""
    data = _premium_steps(steps)
    ax.axvline(EU_ETS_2050, color=S.INK, lw=0.7, ls=(0, (4, 2)), zorder=1)
    ax.text(EU_ETS_2050 * 1.08, 3.62, 'EU carbon\nprice, 2050', ha='left', va='top', fontsize=5.0, color=S.INK)
    for k, site in enumerate(C.SITES):
        y = len(C.SITES) - 1 - k
        color = S.SITE_COLOR[site]
        a, b = data[site]['rise'], data[site]['flat']
        ca, cb = a['cost_per_additional_t'], b['cost_per_additional_t']
        ax.plot([ca, cb], [y, y], color=color, lw=1.4, zorder=2)
        ax.plot(ca, y, 'o', ms=4.5, mfc='white', mec=color, mew=1.1, zorder=3)
        ax.plot(cb, y, 'o', ms=4.5, color=color, zorder=3)
        ax.text(ca / 1.25, y, _cost_label(ca), ha='right', va='center', fontsize=5.2, color=S.INK)
        ax.text(cb * 1.25, y, _cost_label(cb), ha='left', va='center', fontsize=5.2, color=S.INK)
        ax.text(ca, y - 0.3, _step_label(a), ha='center', va='top', fontsize=4.6, color=S.MUTED)
        ax.text(cb, y - 0.3, _step_label(b), ha='center', va='top', fontsize=4.6, color=S.MUTED)
    ax.set_xscale('log')
    ax.set_xlim(20, 60000)
    ax.set_xticks([100, 1000, 10000])
    ax.set_xticklabels(['100', '1,000', '10,000'])
    ax.set_ylim(-0.75, len(C.SITES) - 0.35)
    ax.set_yticks(range(len(C.SITES)))
    ax.set_yticklabels(['Cider', 'Solar Star', 'Schornhof', 'Weesow'], fontsize=5.8)
    ax.tick_params(axis='y', length=0)
    ax.set_xlabel('Cost per extra tonne of CO$_2$ avoided\n(EUR t$^{-1}$, log scale)')
    S.grid(ax, 'x')
    ax.spines['left'].set_visible(False)
    ax.legend(handles=[Line2D([0], [0], marker='o', ls='None', ms=4, mfc='white', mec=S.MUTED, mew=1.0,
                              label='supply still rising'),
                       Line2D([0], [0], marker='o', ls='None', ms=4, color=S.MUTED,
                              label='supply levelled off')],
              loc='lower right', fontsize=5.0, frameon=False, handletextpad=0.3, borderaxespad=0.2)


def _premium_split_panel(ax, steps):
    """Option 2: where the extra money goes while supply still rises and once it has levelled off: the share
    that buys new hydrogen (dark) and the windfall on hydrogen made anyway (light), cost per extra tonne
    of CO2 avoided as labels."""
    data = _premium_steps(steps)
    names = dict(zip(C.SITES, ('Weesow', 'Schornhof', 'Solar Star', 'Cider')))
    ticks, labels = [], []
    for k, site in enumerate(C.SITES):
        color = S.SITE_COLOR[site]
        base = (len(C.SITES) - 1 - k) * 1.25
        for j, key in enumerate(('rise', 'flat')):
            q = data[site][key]
            y = base + 0.22 - 0.48 * j
            new = 100 * (1 - q['windfall_share'])
            ax.barh(y, new, height=0.4, color=color, lw=0)
            ax.barh(y, 100 - new, left=new, height=0.4, color=color, alpha=0.22, lw=0)
            ax.text(103, y, f"{_cost_label(q['cost_per_additional_t'])} EUR t$^{{-1}}$", ha='left', va='center',
                    fontsize=5.0, color=S.INK)
            ticks.append(y)
            labels.append(f"{names[site]}  {_step_label(q)}" if j == 0 else _step_label(q))
    ax.set_yticks(ticks)
    ax.set_yticklabels(labels, fontsize=5.2)
    ax.tick_params(axis='y', length=0)
    ax.set_xlim(0, 160)
    ax.set_xticks([0, 50, 100])
    ax.set_xlabel('Extra money paid for a price step (%)')
    ax.spines['left'].set_visible(False)
    ax.legend(handles=[Patch(facecolor=S.MUTED, label='buys new H$_2$'),
                       Patch(facecolor=S.MUTED, alpha=0.22, label='H$_2$ made anyway')],
              loc='upper center', bbox_to_anchor=(0.42, 1.13), ncol=2, fontsize=5.0, frameon=False,
              handlelength=1.2, columnspacing=0.8)


def _fig6_with(g_panel, name, year_top=2050):
    """Fig. 6 as in Fig6_v2, with panel g drawn by g_panel(ax, steps)."""
    mkt = C.market()
    co2 = pd.read_csv(C.CO2_CASES_CSV)
    steps = pd.read_csv(C.CO2_STEPS_CSV)
    fig = plt.figure(figsize=(S.DOUBLE, 132 * S.MM))
    gs = GridSpec(2, 4, figure=fig, height_ratios=[1, 1.15], hspace=0.72, wspace=0.42,
                  left=0.07, right=0.985, top=0.95, bottom=0.15)
    _rule_legend(fig, 0.535)
    sales = _case_c(mkt, year_top)
    for i, site in enumerate(C.SITES):
        ax = fig.add_subplot(gs[0, i])
        grey = co2[(co2['area'] == site) & (co2['year'] == year_top)].iloc[0]
        _sales_panel(ax, sales[sales['area'] == site], grey, site,
                     ylabel=f'H$_2$ sold, {year_top} (kt yr$^{{-1}}$)' if i == 0 else None, letter='abcd'[i])
    bottom = GridSpecFromSubplotSpec(1, 3, subplot_spec=gs[1, :], wspace=0.5)
    e, f, g = (fig.add_subplot(bottom[0, k]) for k in range(3))
    _reconvert_panel(e)
    _co2_rule_panel(f, co2)
    g_panel(g, steps)
    for ax, letter in ((e, 'e'), (f, 'f'), (g, 'g')):
        S.panel(ax, letter, x=-0.3, y=1.06)
    handles = [Line2D([0], [0], color=S.SITE_COLOR[s], lw=1.2, label=S.SITE_LABEL[s].split(' (')[0])
               for s in C.SITES]
    fig.legend(handles=handles, loc='lower center', ncol=4, bbox_to_anchor=(0.5, 0.0), fontsize=5.6)
    S.save(fig, name)


def fig6_v3():
    _fig6_with(_premium_dumbbell_panel, 'Fig6_v3')


def fig6_v4():
    _fig6_with(_premium_split_panel, 'Fig6_v4')


# Fig6_v5 (user, 2026-12-10): Fig6_v3 without the value-of-electricity panel (old e). The bottom row keeps
# the CO2-by-rule panel (old f, now e) and the cost-per-tonne dumbbell of Fig6_v3 (old g, now f).
def fig6_v5(year_top=2050):
    mkt = C.market()
    co2 = pd.read_csv(C.CO2_CASES_CSV)
    steps = pd.read_csv(C.CO2_STEPS_CSV)
    fig = plt.figure(figsize=(S.DOUBLE, 132 * S.MM))
    gs = GridSpec(2, 4, figure=fig, height_ratios=[1, 1.15], hspace=0.72, wspace=0.42,
                  left=0.07, right=0.985, top=0.95, bottom=0.15)
    _rule_legend(fig, 0.535)
    sales = _case_c(mkt, year_top)
    for i, site in enumerate(C.SITES):
        ax = fig.add_subplot(gs[0, i])
        grey = co2[(co2['area'] == site) & (co2['year'] == year_top)].iloc[0]
        _sales_panel(ax, sales[sales['area'] == site], grey, site,
                     ylabel=f'H$_2$ sold, {year_top} (kt yr$^{{-1}}$)' if i == 0 else None, letter='abcd'[i])
    bottom = GridSpecFromSubplotSpec(1, 2, subplot_spec=gs[1, :], wspace=0.38)
    e, f = (fig.add_subplot(bottom[0, k]) for k in range(2))
    _co2_rule_panel(e, co2)
    _premium_dumbbell_panel(f, steps)
    S.panel(e, 'e', x=-0.16, y=1.06)
    S.panel(f, 'f', x=-0.22, y=1.06)
    handles = [Line2D([0], [0], color=S.SITE_COLOR[s], lw=1.2, label=S.SITE_LABEL[s].split(' (')[0])
               for s in C.SITES]
    fig.legend(handles=handles, loc='lower center', ncol=4, bbox_to_anchor=(0.5, 0.0), fontsize=5.6)
    S.save(fig, 'Fig6_v5')


# Fig6_v6 (user, 2026-12-10, from their sketch Fig6_v4_suggestion.pdf): no value-of-electricity panel.
# (a-d) shade the price step where output rises most (amber) and the step from 3 to 4 EUR/kg (grey);
# (e) CO2 by matching rule as before; (f) the split bars of Fig6_v4 regrouped by the two steps, with the
# share buying new hydrogen printed on the bar and the cost per extra tonne of CO2 avoided in a column.
RISE_BAND, FLAT_BAND = '#fbe7b0', '#e4e2dc'
OVERLAP_TOL = 0.01   # 'matching rules almost overlap' when the rules differ by under 1 % at 3 and 4 EUR/kg


def _step_bands(ax, sub, q):
    """Shade the two price steps of panel f on one plant's sales panel."""
    ax.axvspan(q['rise']['price_from'], q['rise']['price_to'], color=RISE_BAND, lw=0, zorder=0)
    ax.axvspan(3.0, 4.0, color=FLAT_BAND, lw=0, zorder=0)
    ruled = sub[(sub['matching'] != 'none') & sub['h2_price'].isin([3.0, 4.0])]
    spread = ruled.groupby('h2_price')['h2_sold_kt'].agg(lambda v: (v.max() - v.min()) / v.max())
    if (spread < OVERLAP_TOL).all():
        ax.text(3.5, 0.45, 'matching rules\nalmost overlap', transform=ax.get_xaxis_transform(),
                ha='center', va='center', fontsize=4.8, color=S.MUTED, zorder=4)


def _premium_split_panel_v2(ax, steps):
    """Where the extra money of a price step goes, grouped by step: the share that buys new hydrogen
    (solid, % printed) and the windfall on hydrogen made anyway (light); cost per extra tonne of CO2
    avoided in the right-hand column."""
    data = _premium_steps(steps)
    names = dict(zip(C.SITES, ('Weesow', 'Schornhof', 'Solar Star', 'Cider')))
    trans = ax.get_yaxis_transform()   # x in axes fraction, y in data
    y, ticks, labels = 0.0, [], []
    groups = (('rise', 'Price step where output rises most', RISE_BAND),
              ('flat', 'Price step from 3 to 4 EUR kg$^{-1}$', FLAT_BAND))
    for key, title, band in groups:
        ax.add_patch(Rectangle((-0.36, y - 0.22), 0.035, 0.44, transform=trans, facecolor=band,
                               edgecolor=S.MUTED, lw=0.3, clip_on=False))
        ax.text(-0.31, y, title, transform=trans, ha='left', va='center', fontsize=5.2, color=S.INK)
        y += 1.0
        for site in C.SITES:
            q, color = data[site][key], S.SITE_COLOR[site]
            new = 100 * (1 - q['windfall_share'])
            ax.barh(y, new, height=0.66, color=color, lw=0)
            ax.barh(y, 100 - new, left=new, height=0.66, color=color, alpha=0.25, lw=0)
            inside = new >= 40
            ax.text(new - 2 if inside else new + 2, y, f'{new:.0f}%', ha='right' if inside else 'left',
                    va='center', fontsize=5.0, color='white' if inside else S.INK)
            ax.text(1.30, y, _cost_label(q['cost_per_additional_t']), transform=trans, ha='right',
                    va='center', fontsize=5.4, color=S.INK)
            ticks.append(y)
            labels.append(names[site])
            ax.text(-0.02, y, _step_label(q) if key == 'rise' else '', transform=trans, ha='right',
                    va='center', fontsize=4.6, color=S.MUTED)
            y += 1.0
        y += 0.35
    ax.set_yticks(ticks)
    ax.set_yticklabels(labels, fontsize=5.6)
    ax.tick_params(axis='y', length=0, pad=22)
    ax.set_ylim(y - 0.6, -0.7)
    ax.set_xlim(0, 100)
    ax.set_xticks([0, 50, 100])
    ax.set_xlabel('What the price rise pays for (%)')
    for side in ('left', 'top', 'right'):
        ax.spines[side].set_visible(False)
    ax.text(1.30, 0.0, 'EUR per extra tonne\nof CO$_2$ avoided', transform=trans, ha='right', va='center',
            fontsize=5.0, color=S.MUTED)
    ax.legend(handles=[Patch(facecolor=S.MUTED, label='new hydrogen'),
                       Patch(facecolor=S.MUTED, alpha=0.35, label='hydrogen made anyway')],
              loc='lower left', bbox_to_anchor=(-0.36, 1.06), ncol=2, fontsize=5.2, frameon=False,
              handlelength=1.4, columnspacing=1.2, borderaxespad=0)


def fig6_v6(year_top=2050):
    mkt = C.market()
    co2 = pd.read_csv(C.CO2_CASES_CSV)
    steps = pd.read_csv(C.CO2_STEPS_CSV)
    q = _premium_steps(steps, year_top)
    fig = plt.figure(figsize=(S.DOUBLE, 132 * S.MM))
    gs = GridSpec(2, 4, figure=fig, height_ratios=[1, 1.15], hspace=0.72, wspace=0.42,
                  left=0.07, right=0.985, top=0.95, bottom=0.15)
    _rule_legend(fig, 0.535)
    sales = _case_c(mkt, year_top)
    for i, site in enumerate(C.SITES):
        ax = fig.add_subplot(gs[0, i])
        grey = co2[(co2['area'] == site) & (co2['year'] == year_top)].iloc[0]
        sub = sales[sales['area'] == site]
        _sales_panel(ax, sub, grey, site,
                     ylabel=f'H$_2$ sold, {year_top} (kt yr$^{{-1}}$)' if i == 0 else None, letter='abcd'[i])
        _step_bands(ax, sub, q[site])
    bottom = GridSpecFromSubplotSpec(1, 2, subplot_spec=gs[1, :], wspace=0.3, width_ratios=[1, 0.9])
    e, f = (fig.add_subplot(bottom[0, k]) for k in range(2))
    _co2_rule_panel(e, co2)
    pe, pf = e.get_position(), f.get_position()   # room right for the cost column, above for the bar legend
    f.set_position([pf.x0 + 0.02, pf.y0, pf.width - 0.11, pf.height - 0.05])
    _premium_split_panel_v2(f, steps)
    S.panel(e, 'e', x=-0.16, y=1.06)
    pf = f.get_position()   # letter f level with letter e, at the left edge of the bottom-right cell
    S.panel(f, 'f', x=(pe.x1 + 0.035 - pf.x0) / pf.width, y=(pe.y0 + 1.06 * pe.height - pf.y0) / pf.height)
    handles = [Line2D([0], [0], color=S.SITE_COLOR[s], lw=1.2, label=S.SITE_LABEL[s].split(' (')[0])
               for s in C.SITES]
    fig.legend(handles=handles, loc='lower center', ncol=4, bbox_to_anchor=(0.5, 0.0), fontsize=5.6)
    S.save(fig, 'Fig6_v6')


# ------------------------------------------------------------------------------
# Redrawn input figure of 2026-12-08: representative-day regimes with the model's weights
# ------------------------------------------------------------------------------
# The first version (fig_pv_clusters, made before the revision) printed the eleven-year
# shares stored in the dataset (column Cluster_Prob). The model instead weights each regime by its share
# of the days of its season in the calendar year mapped to the horizon (run_pareto.corrected_pi; 2021 for
# 2030), and the Methods say so. The curves are unchanged; only the printed shares and the style differ.
STEM = {'50Hertz': ('de', 'DE_50HZ_weesow'), 'TenneT': ('de', 'DE_TTG_schornhof'),
        'CAISO': ('usa', 'US_CAISO_solarstar'), 'NYISO': ('usa', 'US_NYISO_cider')}
REGIMES = [(0, 'Low-yield regime', '#86b6ef'), (1, 'Intermediate regime', '#3987e5'),
           (2, 'High-yield regime', '#0d366b')]


def _regimes(site, year=2030, tag='2030-2050_actual'):
    """Mean output of each (season, regime) over its five scenarios, in p.u. of the AC rating; each
    regime's share of the days of its season in the mapped calendar year (the model's weights) and,
    for comparison, the eleven-year share stored in the dataset; and the mapped year."""
    reg, stem = STEM[site]
    folder = os.path.join(C.DATA, f'results_{reg}_v2')
    d = pd.read_csv(os.path.join(folder, f'dataset_{stem}_{tag}.csv'))
    m = pd.read_csv(os.path.join(folder, f'day_to_cluster_mapping_{stem}_{tag}.csv'))
    d = d[(d.Year == year) & (d.Area == site)]
    m = m[(m.Year == year) & (m.Area == site)]
    pv = [f'PV_Hour_{h}' for h in range(24)]
    profiles = d.groupby(['Season', 'Cluster'])[pv].mean() / float(d.Farm_MW.iloc[0])
    shares = m.groupby('Season')['Cluster'].value_counts(normalize=True)
    eleven = d.drop_duplicates(['Season', 'Cluster']).set_index(['Season', 'Cluster'])['Cluster_Prob']
    return profiles, shares, eleven, str(m.Date.min())[:4]


def ed_pv_clusters_v2(year=2030, seasons=('Summer', 'Winter')):
    fig, axes = plt.subplots(len(seasons), len(C.SITES), figsize=(S.DOUBLE, 92 * S.MM), sharex=True,
                             sharey=True)
    mapped = set()
    for j, site in enumerate(C.SITES):
        profiles, shares, eleven, myear = _regimes(site, year)
        mapped.add(myear)
        for i, season in enumerate(seasons):
            ax = axes[i, j]
            S.grid(ax)
            for k, _, color in REGIMES:
                ax.plot(range(24), profiles.loc[(season, k)].to_numpy(), color=color, lw=1.1)
            txt = ' / '.join(f'{100 * shares.loc[(season, k)]:.0f}' for k, _, _ in REGIMES) + '%'
            ax.text(0.97, 0.96, txt, transform=ax.transAxes, ha='right', va='top', fontsize=6, color=S.MUTED)
            old = ' / '.join(f'{100 * eleven.loc[(season, k)]:.0f}' for k, _, _ in REGIMES)
            print(f'  {site:8s} {season:6s} shares {myear}: {txt:16s} (eleven-year: {old}%)')
            ax.set_xlim(0, 23)
            ax.set_xticks([0, 6, 12, 18, 23])
            ax.set_ylim(0, 1.0)
            ax.set_yticks([0, 0.25, 0.5, 0.75, 1.0])
            if i == 0:
                ax.set_title(S.SITE_LABEL[site], fontsize=6.3, fontweight='bold', pad=6)
            if j == 0:
                ax.set_ylabel(f'{season}\noutput (p.u. of AC rating)')
            if i == len(seasons) - 1:
                ax.set_xlabel('Hour (local standard time)')
    assert len(mapped) == 1, mapped
    handles = [Line2D([0], [0], color=c, lw=1.1, label=lab) for _, lab, c in REGIMES]
    fig.legend(handles=handles, loc='lower center', ncol=3, bbox_to_anchor=(0.5, 0.0))
    fig.subplots_adjust(left=0.08, right=0.99, top=0.92, bottom=0.17, hspace=0.18, wspace=0.16)
    S.save(fig, 'fig_pv_clusters_v2')
    print(f'  mapped calendar year for {year}: {mapped.pop()}')


FIGURES = {'fig1': fig1, 'fig2': fig2, 'fig3': fig3, 'fig4': fig4, 'fig5': fig5, 'fig6': fig6,
           'ed_levels': ed_levels, 'ed_cavern': ed_cavern, 'ed_marginal': ed_marginal,
           'ed_seasonal': ed_seasonal, 'ed_reconvert': ed_reconvert, 'ed_case_c': ed_case_c,
           'fig4_v2': fig4_v2, 'fig6_v2': fig6_v2, 'fig6_v3': fig6_v3, 'fig6_v4': fig6_v4,
           'fig6_v5': fig6_v5, 'fig6_v6': fig6_v6, 'ed_pv_clusters_v2': ed_pv_clusters_v2}


if __name__ == '__main__':
    S.apply()
    os.makedirs(C.FIG_DIR, exist_ok=True)
    for key in (sys.argv[1:] or FIGURES):
        print(key)
        FIGURES[key]()
