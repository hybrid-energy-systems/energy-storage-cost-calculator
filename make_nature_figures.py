"""
Main and Extended Data figures for the Nature Energy submission.

Data come from the same loaders as the draft figures (plot_f*.py,
plot_discussion_*.py), so the numbers are identical; only layout and style
follow the journal (ne_style.py). Titles live in the LaTeX captions.

    Fig. 1  plant, markets and price-duration curves of the four sites
    Fig. 2  value added by storage along the Pareto fronts (forced mode)
    Fig. 3  the hydrogen chain in the optimal design (CAPEX, storage level, use)
    Fig. 4  profit bridge at the profit-maximising design, 2050
    Fig. 5  reconvert or sell: value per MWh and reconversion break-even prices
    Fig_seasonal  seasonal price amplitude: when would hydrogen compete with batteries?
    ED Fig. 4  marginal return on storage capital
    ED Fig. 5  compressed tanks vs salt cavern (CAISO)
    ED Fig. 6  hydrogen storage level over the year, all sites
    ED Fig. 7  green hydrogen cost vs willingness to pay (formerly Fig. 6)

Usage:
    python make_nature_figures.py            # all
    python make_nature_figures.py 1 3 ed5    # selected
"""

import json
import os
import sys

import matplotlib.pyplot as plt
from matplotlib.gridspec import GridSpec
from matplotlib.lines import Line2D
from matplotlib.patches import FancyBboxPatch, Patch
import numpy as np
import pandas as pd

import ne_style as S
from plot_f1_pareto import BATTERY_MAX_RATIO, SITES, YEARS, load_front, load_pv_only
from plot_f2_capex_split import load as load_capex_split
from plot_f3_marginal_return import segments
from plot_f5_h2_operation import season_runs
from plot_f6_waterfall import load_site as load_bridge, scenario_hours
from plot_discussion_h2_value import (LHV, design_efficiencies, realised_reconversion_value,
                                      weighted_percentile, weighted_prices)
from plot_discussion_lcoh_wtp import WTP, WTP_REGION, lcoh

HERE = os.path.dirname(os.path.abspath(__file__))
DATA = os.path.join(HERE, 'data')
PER_KW = 'EUR kW$_{\\mathrm{PV}}^{-1}$ yr$^{-1}$'


# ------------------------------------------------------------------------------
# Fig. 1
# ------------------------------------------------------------------------------

def _box(ax, x, y, w, h, text, fc='white', ec=S.INK, ls='-', fs=6.2, bold=False):
    ax.add_patch(FancyBboxPatch((x, y), w, h, boxstyle='round,pad=0.006,rounding_size=0.012',
                                fc=fc, ec=ec, lw=0.7, ls=ls, transform=ax.transAxes))
    ax.text(x + w / 2, y + h / 2, text, ha='center', va='center', fontsize=fs,
            fontweight='bold' if bold else 'normal', transform=ax.transAxes)


def _arrow(ax, a, b, both=False, ls='-', color=S.INK):
    ax.annotate('', xy=b, xytext=a, xycoords='axes fraction', textcoords='axes fraction',
                arrowprops=dict(arrowstyle='<|-|>' if both else '-|>', lw=0.7, color=color,
                                ls=ls, shrinkA=0, shrinkB=0, mutation_scale=6))


GEO = os.path.join(DATA, 'geo')
# German TSO control areas approximated by federal states (standard simplification)
TSO_STATES = {
    '50Hertz': ['Berlin', 'Brandenburg', 'Hamburg', 'Mecklenburg-Vorpommern', 'Sachsen',
                'Sachsen-Anhalt', 'Thüringen'],
    'TenneT': ['Schleswig-Holstein', 'Niedersachsen', 'Bremen', 'Hessen', 'Bayern'],
    'Amprion': ['Nordrhein-Westfalen', 'Rheinland-Pfalz', 'Saarland'],
    'TransnetBW': ['Baden-Württemberg'],
}
PLANTS = {  # lon, lat (Supplementary Table 1), label
    '50Hertz': (13.74, 52.66, 'Weesow-Willmersdorf\n150 MW, fixed tilt'),
    'TenneT': (11.22, 48.65, 'Schornhof\n100 MW, fixed tilt'),
    'CAISO': (-118.40, 34.83, 'Solar Star\n579 MW, tracking'),
    'NYISO': (-78.19, 43.07, 'Cider Solar Farm\n500 MW, tracking'),
}


def _tint(hex_color, share=0.32):
    """Mix a colour with white (share = colour weight)."""
    h = hex_color.lstrip('#')
    rgb = [int(h[i:i + 2], 16) for i in (0, 2, 4)]
    return '#' + ''.join(f'{round(255 - share * (255 - c)):02x}' for c in rgb)


def _load_geo():
    import geopandas as gpd
    states = gpd.read_file('zip://' + os.path.join(GEO, 'ne_10m_admin_1_states_provinces.zip'))
    countries = gpd.read_file('zip://' + os.path.join(GEO, 'ne_10m_admin_0_countries.zip'))
    iso = gpd.read_file(os.path.join(GEO, 'iso_caiso_nyiso.geojson'))
    states.columns = [c.lower() if c != 'geometry' else c for c in states.columns]
    countries.columns = [c.lower() if c != 'geometry' else c for c in countries.columns]
    return gpd, states, countries, iso


def _plant(ax, gpd, site, crs, dx, dy, ha='left'):
    lon, lat, label = PLANTS[site]
    pt = gpd.GeoSeries.from_xy([lon], [lat], crs=4326).to_crs(crs).iloc[0]
    ax.scatter(pt.x, pt.y, s=16, color=S.SITE_COLOR[site], edgecolor='white', lw=0.7, zorder=6)
    ax.annotate(label, (pt.x, pt.y), textcoords='offset points', xytext=(dx, dy), ha=ha, va='center',
                fontsize=5.2, zorder=7,
                arrowprops=dict(arrowstyle='-', lw=0.4, color=S.MUTED, shrinkA=0, shrinkB=2))


def _map_germany(ax, gpd, states, countries):
    crs = 3035
    de = states[states['admin'] == 'Germany'].to_crs(crs)
    near = countries[countries['admin'].isin(['France', 'Belgium', 'Netherlands', 'Luxembourg',
                                                 'Switzerland', 'Austria', 'Czechia', 'Poland',
                                                 'Denmark', 'Italy', 'Slovenia', 'Hungary',
                                                 'Slovakia', 'Liechtenstein'])].to_crs(crs)
    for tso, names in TSO_STATES.items():
        part = de[de['name'].isin(names)]
        fill = _tint(S.SITE_COLOR[tso]) if tso in S.SITE_COLOR else '#e4e3df'
        part.plot(ax=ax, color=fill, edgecolor='white', lw=0.25)
        c = part.dissolve().representative_point().iloc[0]
        off = {'50Hertz': (60e3, -40e3), 'TenneT': (-60e3, 40e3)}.get(tso, (0, 0))
        ax.text(c.x + off[0], c.y + off[1], tso, fontsize=5.4, ha='center', va='center',
                color=S.INK if tso in S.SITE_COLOR else S.MUTED,
                fontweight='bold' if tso in S.SITE_COLOR else 'normal', zorder=5)
    zone = countries[countries['admin'].isin(['Germany', 'Luxembourg'])].to_crs(crs).dissolve()
    zone.boundary.plot(ax=ax, color=S.INK, lw=0.6, linestyle='--', zorder=4)
    _plant(ax, gpd, '50Hertz', crs, 6, 14)
    _plant(ax, gpd, 'TenneT', crs, 30, -2)
    xmin, ymin, xmax, ymax = de.total_bounds
    ax.set_xlim(xmin - 60e3, xmax + 60e3)
    ax.set_ylim(ymin - 30e3, ymax + 30e3)
    ax.set_aspect('equal')
    ax.set_axis_off()
    ax.text(0.0, 0.0, 'DE–LU bidding zone', transform=ax.transAxes, fontsize=5.0, color=S.INK,
            va='bottom')


def _map_us(ax, gpd, states, iso):
    crs = 5070
    us = states[(states['admin'] == 'United States of America')
                & ~states['name'].isin(['Alaska', 'Hawaii'])].to_crs(crs)
    us['geometry'] = us.geometry.simplify(2000)
    us.plot(ax=ax, color='#f4f3f0', edgecolor='white', lw=0.3)
    names = {'CALIFORNIA INDEPENDENT SYSTEM OPERATOR': 'CAISO', 'NEW YORK INDEPENDENT SYSTEM OPERATOR': 'NYISO'}
    iso = iso.to_crs(crs)
    iso['geometry'] = iso.geometry.simplify(2000)
    for _, r in iso.iterrows():
        key = names[r['NAME']]
        gpd.GeoSeries([r.geometry], crs=crs).plot(ax=ax, color=_tint(S.SITE_COLOR[key], 0.45),
                                                  edgecolor=S.SITE_COLOR[key], lw=0.4)
        c = r.geometry.representative_point()
        dx = -350e3 if key == 'CAISO' else 250e3
        dy = 300e3 if key == 'CAISO' else 250e3
        ax.text(c.x + dx, c.y + dy, key, fontsize=5.4, fontweight='bold', ha='center', zorder=5)
    _plant(ax, gpd, 'CAISO', crs, 16, -16)
    _plant(ax, gpd, 'NYISO', crs, -10, -22, ha='right')
    xmin, ymin, xmax, ymax = us.total_bounds
    ax.set_xlim(xmin - 50e3, xmax + 50e3)
    ax.set_ylim(ymin - 50e3, ymax + 50e3)
    ax.set_aspect('equal')
    ax.set_axis_off()


def fig1():
    fig = plt.figure(figsize=(S.DOUBLE, 112 * S.MM))
    outer = GridSpec(2, 1, figure=fig, height_ratios=[1.3, 1], hspace=0.3,
                     left=0.02, right=0.99, top=0.97, bottom=0.09)
    top = outer[0].subgridspec(1, 3, width_ratios=[5, 2.8, 4.2], wspace=0.06)
    bottom = outer[1].subgridspec(1, 5, width_ratios=[0.22, 1, 1, 1, 1], wspace=0.4)
    ax = fig.add_subplot(top[0])
    ax.set_axis_off()
    S.panel(ax, 'a', x=0.0, y=1.0)
    light = '#f4f3f0'
    fs = 5.3
    _box(ax, 0.02, 0.70, 0.22, 0.16, 'PV plant\n$e^{\\mathrm{ren}}_{t,w}$', fc='#fdf1d8', fs=fs)
    _box(ax, 0.02, 0.44, 0.22, 0.16, 'Battery\n5 chemistries', fc='#dce9fa', fs=fs)
    _box(ax, 0.02, 0.05, 0.22, 0.18, 'Electrolyser\nAEC, PEM', fc='#fbe0d4', fs=fs)
    _box(ax, 0.29, 0.05, 0.26, 0.18, 'H$_2$ store\ntank or\nsalt cavern', fc='#d6f0e5', fs=fs)
    _box(ax, 0.60, 0.05, 0.25, 0.18, 'H$_2$-to-power\nfuel cell, engine,\nturbine', fc='#fbeccc', fs=fs)
    _box(ax, 0.36, 0.44, 0.20, 0.42, 'Plant\nbus', fc=light, bold=True, fs=fs)
    _box(ax, 0.63, 0.55, 0.17, 0.21, 'Grid\nconnection\n$\\leq 1.5\\,P^{\\mathrm{PV}}$', fc=light, fs=fs)
    _box(ax, 0.84, 0.66, 0.15, 0.20, 'Day-ahead\nmarket\n$\\lambda^{\\mathrm{D}}$', fc='white', fs=fs)
    _box(ax, 0.84, 0.40, 0.15, 0.20, 'Balancing\nmarket\n$\\lambda^{\\mathrm{UP}},\\lambda^{\\mathrm{DW}}$',
         fc='white', fs=fs)
    _box(ax, 0.88, 0.05, 0.11, 0.18, 'H$_2$\nbuyer', fc='white', ls='--', ec=S.MUTED, fs=fs)
    _arrow(ax, (0.24, 0.78), (0.36, 0.78))
    _arrow(ax, (0.24, 0.52), (0.36, 0.52), both=True)
    _arrow(ax, (0.46, 0.44), (0.13, 0.23))
    _arrow(ax, (0.24, 0.14), (0.29, 0.14))
    _arrow(ax, (0.55, 0.14), (0.60, 0.14))
    _arrow(ax, (0.72, 0.23), (0.52, 0.44))
    _arrow(ax, (0.56, 0.65), (0.63, 0.65), both=True)
    _arrow(ax, (0.80, 0.70), (0.84, 0.76), both=True)
    _arrow(ax, (0.80, 0.61), (0.84, 0.50), both=True)
    _arrow(ax, (0.85, 0.14), (0.88, 0.14), ls='--', color=S.MUTED)
    ax.text(0.02, 0.985, 'Stage 1: technologies, sizes, day-ahead bids. Stage 2: operation and\n'
                         'balancing in 5 scenarios. Battery closed daily; H$_2$ store linked over '
                         '365 days.', transform=ax.transAxes, fontsize=5.1, color=S.MUTED, va='top')

    gpd, states, countries, iso = _load_geo()
    ax_de = fig.add_subplot(top[1])
    _map_germany(ax_de, gpd, states, countries)
    S.panel(ax_de, 'b', x=0.0, y=1.0)
    ax_us = fig.add_subplot(top[2])
    _map_us(ax_us, gpd, states, iso)
    S.panel(ax_us, 'c', x=0.0, y=0.93)
    ax_de.set_zorder(ax_us.get_zorder() + 1)   # German labels may overlap the US axes
    ax_de.patch.set_visible(False)

    for i, site in enumerate(SITES):
        a = fig.add_subplot(bottom[i + 1])
        for year in (2025, 2050):
            prices, w = weighted_prices(site, year)
            order = np.argsort(prices)[::-1]
            hours = np.concatenate([[0], np.cumsum(w[order])])
            a.step(hours, np.concatenate([[prices[order][0]], prices[order]]), where='pre',
                   color=S.YEAR_COLOR[year], lw=1.0, label=str(year))
        pv, _, wr = scenario_hours(site, 2050)
        meta = json.load(open(os.path.join(DATA, 'pareto_runs_final_v2', f'{site}_2050', 'run_meta.json')))
        cf = (wr * pv).sum() / (meta['plant_capacity_mw'] * 8760)
        a.axhline(0, color=S.MUTED, lw=0.4)
        a.set_xlim(0, 8760)
        a.set_xticks([0, 4000, 8000])
        S.grid(a)
        a.set_title(f"{S.SITE_LABEL[site].split(' (')[0]} ({site})\nCF {cf:.0%} in 2050",
                    fontsize=5.6, loc='left', pad=2)
        S.panel(a, 'defg'[i], x=-0.27, y=1.04)
        if i == 0:
            a.set_ylabel('Day-ahead price (EUR MWh$^{-1}$)')
        a.set_xlabel('Hours per year')
        if i == 3:
            a.legend(loc='upper right', fontsize=5.4)
    S.save(fig, 'Fig1')


# ------------------------------------------------------------------------------
# Fig. 2
# ------------------------------------------------------------------------------

def fig2():
    pv_only = load_pv_only()
    fig, axes = plt.subplots(2, 2, figsize=(S.DOUBLE, 112 * S.MM))
    for i, (ax, site) in enumerate(zip(axes.flat, SITES)):
        for year in YEARS:
            df, M, _, _ = load_front(site, year)
            if df is None:
                continue
            kw = M * 1e3
            x = df['ccapex'] / kw
            y = (df['net_profit'] - pv_only.loc[(site, year), 'no_curt']) / kw
            color = S.YEAR_COLOR[year]
            ax.plot(x, y, color=color, lw=1.1, zorder=2)
            at_bound = df['battery_capacity_mwh'] >= BATTERY_MAX_RATIO * M * 0.999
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
        ax.text(0.02, 0.97, S.SITE_LABEL[site], transform=ax.transAxes, va='top', fontsize=6.3,
                fontweight='bold')
        S.panel(ax, 'abcd'[i], x=-0.1)
        if i % 2 == 0:
            ax.set_ylabel(f'Value added by storage ({PER_KW})')
        if i // 2 == 1:
            ax.set_xlabel(f'Annualised storage CAPEX ({PER_KW})')
    handles = [Line2D([0], [0], color=S.YEAR_COLOR[y], lw=1.2, label=str(y)) for y in YEARS]
    handles += [Line2D([0], [0], marker='o', color=S.MUTED, ls='None', ms=3, label='H$_2$ tanks'),
                Line2D([0], [0], marker='s', color=S.MUTED, ls='None', ms=3, label='Salt cavern'),
                Line2D([0], [0], marker='o', mfc='white', mec=S.MUTED, ls='None', ms=3,
                       label='Battery at its upper size bound')]
    fig.legend(handles=handles, loc='lower center', ncol=7, bbox_to_anchor=(0.5, 0.0))
    fig.subplots_adjust(left=0.07, right=0.99, top=0.95, bottom=0.13, hspace=0.3, wspace=0.18)
    S.save(fig, 'Fig2')


# ------------------------------------------------------------------------------
# Fig. 3
# ------------------------------------------------------------------------------

def _levels(ax, site, year=2050):
    levels = pd.read_csv(os.path.join(DATA, 'h2_dispatch', f'levels_{site}_{year}.csv'))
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
    summary = pd.read_csv(os.path.join(DATA, 'h2_dispatch', 'summary_v2.csv'))
    summary = summary[summary['year'] == 2050].set_index('area')
    fig = plt.figure(figsize=(S.DOUBLE, 118 * S.MM))
    gs = GridSpec(2, 3, figure=fig, height_ratios=[1.05, 1], hspace=0.5, wspace=0.3,
                  left=0.07, right=0.99, top=0.95, bottom=0.1)

    ax = fig.add_subplot(gs[0, :])
    comps = [('electrolyser', 'Electrolyser', S.C_EL), ('h2_store', 'H$_2$ store', S.C_STORE),
             ('reconversion', 'H$_2$-to-power', S.C_FC), ('battery', 'Battery', S.C_BATTERY)]
    x0, ticks = 0, []
    for site in SITES:
        parts, _ = load_capex_split(site, 2050)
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
    ax.set_ylabel(f'Annualised CAPEX ({PER_KW})')
    S.grid(ax)
    S.panel(ax, 'a', x=-0.05)
    ax.legend(handles=[Patch(facecolor=c, label=l) for _, l, c in reversed(comps)],
              loc='upper left', ncol=4, bbox_to_anchor=(0.0, 1.12))
    ax.text(1.0, 1.06, 'bars: Pareto points from minimum CAPEX to maximum profit; '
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
    for j, (col, label, color) in enumerate(bars):
        vals = [100 * summary.loc[s, col] for s in SITES]
        xs = np.arange(len(SITES)) + (j - 1) * width
        a.bar(xs, vals, width=width * 0.92, color=color, label=label)
        for xi, v in zip(xs, vals):
            a.text(xi, v + 0.4, f'{v:.0f}', ha='center', fontsize=5, color=S.INK)
    a.set_xticks(range(len(SITES)))
    a.set_xticklabels(SITES, fontsize=5.6)
    a.set_ylabel('Capacity factor (%)')
    a.set_ylim(0, 33)
    S.grid(a)
    a.legend(loc='upper left', ncol=1, fontsize=5.5)
    S.panel(a, 'd', x=-0.2, y=1.08)
    S.save(fig, 'Fig3')


# ------------------------------------------------------------------------------
# Fig. 4
# ------------------------------------------------------------------------------

def fig4(h2_price=3.0):
    fig, axes = plt.subplots(2, 2, figsize=(S.DOUBLE, 110 * S.MM))
    labels = ['PV\nonly', 'Battery', 'H$_2$\nchain', 'As\nmodelled', 'Sell\nH$_2$', 'Selling\nH$_2$']
    for i, (ax, site) in enumerate(zip(axes.flat, SITES)):
        s = load_bridge(site, 2050, h2_price)
        st = s['steps']
        bars = [(0, st['pv'], '#9a9893'), (st['pv'], st['battery'], S.C_BATTERY),
                (st['pv'] + st['battery'], st['p2p'], S.C_FC), (0, st['model'], '#9a9893'),
                (st['model'], st['sale'], S.C_SALE), (0, st['final'], '#9a9893')]
        span = max(st['pv'] + st['battery'], st['final'], st['model'])
        for j, (bottom, h, color) in enumerate(bars):
            ax.bar(j, h, bottom=bottom, width=0.62, color=color, lw=0, zorder=2)
            txt = f'{h:+.0f}' if j in (1, 2, 4) else f'{h:.0f}'
            ax.text(j, bottom + max(h, 0) + 0.015 * span, txt.replace('-', '−'), ha='center',
                    va='bottom', fontsize=5.8)
            if j < len(bars) - 1:
                ax.plot([j + 0.31, j + 0.69], [bottom + h] * 2, color=S.MUTED, lw=0.5)
        for p, v in s['sens'].items():
            ax.plot([5.33, 5.48], [v, v], color=S.INK, lw=0.7)
            ax.text(5.52, v, f'{p} EUR kg$^{{-1}}$', va='center', fontsize=5.2, color=S.MUTED)
        ax.set_xticks(range(6))
        ax.set_xticklabels(labels, fontsize=5.8)
        ax.tick_params(axis='x', length=0)
        ax.set_xlim(-0.5, 6.4)
        ax.set_ylim(0, span * 1.45)
        S.grid(ax)
        ax.text(0.02, 0.97, S.SITE_LABEL[site], transform=ax.transAxes, va='top', fontsize=6.3,
                fontweight='bold')
        ax.text(0.02, 0.89, f"missing money of the H$_2$ chain: {s['missing_money_per_kw_fc']:.0f} "
                            f"EUR yr$^{{-1}}$ per kW of H$_2$-to-power",
                transform=ax.transAxes, va='top', fontsize=5.6, color=S.INK)
        S.panel(ax, 'abcd'[i], x=-0.1)
        if i % 2 == 0:
            ax.set_ylabel(f'Annual profit ({PER_KW})')
    handles = [Patch(facecolor='#9a9893', label='Total'), Patch(facecolor=S.C_BATTERY, label='Battery'),
               Patch(facecolor=S.C_FC, label='Mandated H$_2$ chain (power-to-power)'),
               Patch(facecolor=S.C_SALE, label=f'Swap reconversion for H$_2$ sales at {h2_price:g} EUR kg$^{{-1}}$')]
    fig.legend(handles=handles, loc='lower center', ncol=4, bbox_to_anchor=(0.5, 0.0))
    fig.subplots_adjust(left=0.07, right=0.97, top=0.96, bottom=0.14, hspace=0.35, wspace=0.18)
    S.save(fig, 'Fig4')


# ------------------------------------------------------------------------------
# Fig. 5
# ------------------------------------------------------------------------------

def fig5(year=2050):
    fig, (a, b) = plt.subplots(1, 2, figsize=(S.DOUBLE, 68 * S.MM))
    p = np.linspace(0, 6, 61)
    sell_done = False
    for k, site in enumerate(SITES):
        e = design_efficiencies(site, year)
        prices, w = weighted_prices(site, year)
        rte = e['eta_el'] * e['eta_st'] * e['eta_fc']
        p50, p95 = (weighted_percentile(prices, w, q) for q in (50, 95))
        color = S.SITE_COLOR[site]
        xpos = 6.05 + 0.12 * k
        a.plot([xpos, xpos], [rte * p50, rte * p95], color=color, lw=3, solid_capstyle='butt')
        realised = realised_reconversion_value(site, year)
        a.plot(xpos, realised, 'o', ms=3, mfc='white', mec=color, mew=0.8, zorder=4)
        a.axhline(rte * p95, color=color, lw=0.5, ls=(0, (3, 2)), xmax=0.94)
        cross = rte * p95 * LHV / e['eta_el']
        a.plot(cross, rte * p95, 'o', ms=3, color=color, zorder=4)
        if not sell_done:
            a.plot(p, p * e['eta_el'] / LHV, color=S.INK, lw=1.2, label='sell H$_2$')
            sell_done = True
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
    for site in SITES:
        prices, w = weighted_prices(site, year)
        order = np.argsort(prices)[::-1]
        hours = np.concatenate([[0], np.cumsum(w[order])])
        b.step(hours, np.concatenate([[prices[order][0]], prices[order]]), where='pre',
               color=S.SITE_COLOR[site], lw=1.0)
        top = max(top, prices.max())
    e = design_efficiencies('50Hertz', year)
    for ph2 in (2, 3, 5):
        lam = ph2 / (LHV * e['eta_fc']) + e['vom_fc']
        b.axhline(lam, color=S.INK, lw=0.6, ls=(0, (3, 2)))
        b.text(8700, lam + 5, f'{ph2} EUR kg$^{{-1}}$: λ* = {lam:.0f}', ha='right', fontsize=5.5)
        top = max(top, lam)
    b.axhline(0, color=S.MUTED, lw=0.4)
    b.set_xlim(0, 8760)
    b.set_ylim(min(0, b.get_ylim()[0]), top * 1.1)
    b.set_xlabel('Hours per year at or above price')
    b.set_ylabel('Day-ahead price (EUR MWh$^{-1}$)')
    S.grid(b)
    S.panel(b, 'b', x=-0.13)
    handles = [Line2D([0], [0], color=S.SITE_COLOR[s], lw=1.5, label=S.SITE_LABEL[s]) for s in SITES]
    handles.append(Line2D([0], [0], color=S.INK, lw=1.2, label='Sell H$_2$ (a)'))
    fig.legend(handles=handles, loc='lower center', ncol=5, bbox_to_anchor=(0.5, 0.0))
    fig.subplots_adjust(left=0.07, right=0.99, top=0.9, bottom=0.25, wspace=0.25)
    S.save(fig, 'Fig5')


# ------------------------------------------------------------------------------
# Fig. 6
# ------------------------------------------------------------------------------

def _range(ax, x, lo, hi, color, mid=None, ymax=7.5):
    ax.plot([x, x], [lo, min(hi, ymax)], color=color, lw=1.4, solid_capstyle='butt', zorder=4)
    for v in (lo, min(hi, ymax)):
        ax.plot([x - 0.03, x + 0.03], [v, v], color=color, lw=0.7, zorder=4)
    if mid is not None:
        ax.plot(x, mid, 'o', ms=2.6, color=color, zorder=5)
    if hi > ymax:
        ax.text(x, ymax + 0.08, f'↑{hi:.0f}', ha='center', fontsize=5.2, color=color)


def ed_lcoh(el_ratio=0.5):
    fig, axes = plt.subplots(2, 2, figsize=(S.DOUBLE, 112 * S.MM), sharey=True)
    c_grey, c_quota, c_diesel = S.INK, '#1baf7a', '#eda100'
    rows_all = []
    for i, (ax, site) in enumerate(zip(axes.flat, SITES)):
        rows = [lcoh(site, y, el_ratio) for y in YEARS]
        rows_all += rows
        wtp = WTP[WTP_REGION[site]]
        for k, r in enumerate(rows):
            x = k - 0.2
            up = 0.0
            for key, color, hatch in (('capex_om', S.C_EL, None), ('electricity', '#4a3aa7', None),
                                      ('delivery', '#9a9893', '////')):
                ax.bar(x, r[key], bottom=up, width=0.32, lw=0.6, color='white' if hatch else color,
                       edgecolor=color, hatch=hatch, zorder=3)
                up += r[key]
            ax.plot([x - 0.18, x + 0.18], [r['plant_gate']] * 2, color=S.INK, lw=0.8, zorder=5)
            ax.text(x, up + 0.08, f"{r['delivered']:.1f}", ha='center', fontsize=5.4)
            lo, mid, hi = wtp['grey'][r['year']]
            _range(ax, k + 0.06, lo, hi, c_grey, mid)
            if 'quota' in wtp:
                q_lo, q_hi = wtp['quota'][r['year']]
                _range(ax, k + 0.18, mid + q_lo, mid + q_hi, c_quota)
            d = wtp['diesel'][r['year']]
            if d is None:
                ax.text(k + 0.3, 0.1, '<0', ha='center', fontsize=5.2, color=c_diesel)
            else:
                _range(ax, k + 0.3, d[0], d[2], c_diesel, d[1])
        ax.set_xticks(range(len(rows)))
        ax.set_xticklabels([r['year'] for r in rows])
        ax.tick_params(axis='x', length=0)
        ax.set_xlim(-0.55, len(rows) - 0.45)
        ax.set_ylim(0, 8)
        S.grid(ax)
        ax.set_title(S.SITE_LABEL[site], loc='left', fontsize=6.3, fontweight='bold', pad=4)
        S.panel(ax, 'abcd'[i], x=-0.1, y=1.02)
        if i % 2 == 0:
            ax.set_ylabel('Cost or willingness to pay (EUR kg$^{-1}$)')
    handles = [Patch(facecolor=S.C_EL, label='Electrolyser CAPEX and O&M'),
               Patch(facecolor='#4a3aa7', label='Electricity (opportunity cost)'),
               Patch(facecolor='white', edgecolor='#9a9893', hatch='////', label='Delivery to industry'),
               Line2D([0], [0], color=S.INK, lw=0.8, label='Plant-gate cost'),
               Line2D([0], [0], color=c_grey, lw=1.4, marker='o', ms=2.6, label='Grey H$_2$'),
               Line2D([0], [0], color=c_quota, lw=1.4, label='Grey H$_2$ + German transport-quota credit'),
               Line2D([0], [0], color=c_diesel, lw=1.4, marker='o', ms=2.6, label='Diesel parity at plant gate')]
    fig.legend(handles=handles, loc='lower center', ncol=4, bbox_to_anchor=(0.5, 0.0))
    fig.subplots_adjust(left=0.07, right=0.99, top=0.95, bottom=0.16, hspace=0.35, wspace=0.08)
    S.save(fig, 'ED_Fig7')
    pd.DataFrame(rows_all).round(3).to_csv(os.path.join(DATA, 'discussion', 'ed_fig7_lcoh.csv'), index=False)


AMP_SITE, AMP_YEAR = '50Hertz', 2050
AMP_K_SHOWN = (1, 2, 4, 6)   # largest converged case is k = 6
AMP_K_COLOR = ['#86b6ef', '#3987e5', '#1c5cab', '#0d366b']
SEASONS = ['Spring', 'Summer', 'Fall', 'Winter']


def _season_means(scenario_csv, mapping_csv, site, year):
    """Mean day-ahead price per season and per calendar day, weighted like run_pareto.corrected_pi."""
    df = pd.read_csv(scenario_csv)
    df = df[(df['Year'] == year) & (df['Area'] == site)]
    mp = pd.read_csv(mapping_csv)
    mp = mp[(mp['Year'] == year) & (mp['Area'] == site)].sort_values('Date')
    share = mp.groupby(['Season', 'Cluster']).size() / mp.groupby('Season').size()
    daily = df[[f'Price_Hour_{h}' for h in range(24)]].mean(axis=1).to_numpy()
    rep = (pd.Series(daily * df['Scenario_Prob'].to_numpy())
           .groupby([df['Season'].to_numpy(), df['Cluster'].to_numpy()]).sum())
    w = np.array([share.get((s, c), 0) for s, c in zip(df['Season'], df['Cluster'])])
    season = (pd.Series(daily * w * df['Scenario_Prob'].to_numpy()).groupby(df['Season'].to_numpy()).sum())
    calendar = np.array([rep[(s, c)] for s, c in zip(mp['Season'], mp['Cluster'])])
    return season[SEASONS], calendar


def _observed_spread(site, year):
    from plot_f6_waterfall import SITE_FILES
    folder, stem = SITE_FILES[site]
    season, _ = _season_means(os.path.join(DATA, folder, f'dataset_{stem}_2030-2050_actual.csv'),
                              os.path.join(DATA, folder, f'day_to_cluster_mapping_{stem}_2030-2050_actual.csv'),
                              site, year)
    return season['Winter'] - season['Spring']


def amplitude_table():
    """One row per price-amplitude factor k: free vs forced design, chain revenue and cost."""
    df = pd.read_csv(os.path.join(DATA, 'seasonal_amplitude', 'results.csv'))
    df = df[(df['area'] == AMP_SITE) & (df['year'] == AMP_YEAR) & (df['k_pv'] == 1)
            & (df['curtailment'].astype(str) == 'True')]
    rows = []
    for k, g in df.groupby('k_price'):
        g = g.set_index('mode')
        if not {'free', 'forced'} <= set(g.index):
            continue
        kw = g['plant_capacity_mw'].iloc[0] * 1e3
        f, h = g.loc['free'], g.loc['forced']
        fc = h['fc_out_mwh'] if h['fc_out_mwh'] > 0 else np.nan
        rows.append(dict(
            k=k, spread=f['spread_winter_spring'], spring_mean=f['price_spring'],
            mandate_cost=(f['net_profit'] - h['net_profit']) / kw,
            free_h2_mw=f['el_capacity_mw'], free_store=f['Hydrogen'],
            storage_value=(f['net_profit'] - g.loc['pv', 'net_profit']) / kw if 'pv' in g.index else np.nan,
            chain_revenue=h['h2_da_value'] / kw,
            chain_cost=(h['cost_store'] + h['cost_el'] + h['cost_fc']) / kw,
            store=h['Hydrogen'], store_mwh_per_mw=h['h2_capacity_mwh'] / g['plant_capacity_mw'].iloc[0],
            fc_warm_gwh=(h['fc_out_spring'] + h['fc_out_summer']) / 1e3,
            fc_cold_gwh=(h['fc_out_fall'] + h['fc_out_winter']) / 1e3,
            fc_share_fall_winter=(h['fc_out_fall'] + h['fc_out_winter']) / fc,
            el_warm_gwh=(h['el_in_spring'] + h['el_in_summer']) / 1e3,
            el_cold_gwh=(h['el_in_fall'] + h['el_in_winter']) / 1e3,
            inter_swing_share=h.get('h2_inter_range_mwh', np.nan) / h['h2_capacity_mwh'],
            el_full_load_h=h['el_full_load_h'],
            time_limited=any(str(x.get('status', '')) == 'time_limit' for x in (f, h)),
            max_gap=max([x.get('mip_gap') for x in (f, h) if pd.notna(x.get('mip_gap'))], default=np.nan)))
    t = pd.DataFrame(rows).sort_values('k')
    return t[~t['time_limited']]   # only converged cases (k = 8 stopped at the time limit)


def fig6():
    t = amplitude_table()
    from plot_f6_waterfall import SITE_FILES
    folder, stem = SITE_FILES[AMP_SITE]
    mapping = os.path.join(DATA, folder, f'day_to_cluster_mapping_{stem}_2030-2050_actual.csv')
    inputs = os.path.join(DATA, 'seasonal_amplitude', 'inputs')

    fig, axes = plt.subplots(2, 2, figsize=(S.DOUBLE, 118 * S.MM))
    axes = axes.flat
    face = lambda r, c: 'white' if r['time_limited'] else c   # open marker: solved to the time limit
    x_label = 'Winter minus spring mean price (EUR MWh$^{-1}$)'

    # a  the lever: seasonal cycle of the day-ahead price, stretched around its annual mean
    ax = axes[0]
    for k, color in zip(AMP_K_SHOWN, AMP_K_COLOR):
        path = os.path.join(inputs, f'dataset_{stem}_{AMP_YEAR}_kp{k:g}_kv1.csv')
        if not os.path.exists(path):
            continue
        _, cal = _season_means(path, mapping, AMP_SITE, AMP_YEAR)
        smooth = pd.Series(np.r_[cal[-7:], cal, cal[:7]]).rolling(15, center=True).mean().to_numpy()[7:-7]
        ax.plot(np.arange(1, len(cal) + 1), smooth, color=color, lw=1.0, label=f'×{k:g}')
    ax.axhline(0, color=S.MUTED, lw=0.5)
    ax.set_xlim(1, 365)
    ax.set_xticks([1, 91, 182, 274, 365])
    ax.set_xlabel('Day of year')
    ax.set_ylabel('Day-ahead price (EUR MWh$^{-1}$)')
    ax.legend(title='Seasonal amplitude', loc='upper center', ncol=4, title_fontsize=6,
              handlelength=1.0, columnspacing=0.8)
    lo, hi = ax.get_ylim()
    ax.set_ylim(lo, hi + 0.18 * (hi - lo))
    S.grid(ax)
    S.panel(ax, 'a', x=-0.13)

    # b  cost of the mandated hydrogen chain against the seasonal spread, with its linear trend
    ax = axes[1]
    ax.plot(t['spread'], t['mandate_cost'], '-', color=S.C_FC, lw=1.0, zorder=3)
    for _, r in t.iterrows():
        ax.plot(r['spread'], r['mandate_cost'], 'o', ms=3, mec=S.C_FC, mfc=face(r, S.C_FC), zorder=4)
        ax.text(r['spread'], r['mandate_cost'] + 0.6, f"×{r['k']:g}", ha='center', fontsize=5.4)
        if r['free_h2_mw'] > 1e-3:
            ax.plot(r['spread'], r['mandate_cost'], 'o', ms=6, mfc='none', mec=S.INK, mew=0.7, zorder=5)
    tail = t[t['k'] >= 3]
    x_zero = None
    if len(tail) >= 2 and (t['mandate_cost'] > 0).all():
        slope, icpt = np.polyfit(tail['spread'], tail['mandate_cost'], 1)
        if slope < 0:
            x_zero = -icpt / slope
            x0 = t['spread'].iloc[-1]
            ax.plot([x0, x_zero], [slope * x0 + icpt, 0], ls=(0, (3, 2)), color=S.C_FC, lw=0.8)
            ax.plot(x_zero, 0, 'o', ms=3, color=S.INK, zorder=5)
            ax.annotate(f'linear trend reaches zero\nat ≈{x_zero:.0f} EUR MWh$^{{-1}}$',
                        (x_zero, 0), xytext=(x_zero, 6.2), ha='right', fontsize=5.6,
                        arrowprops=dict(arrowstyle='-', lw=0.5, color=S.MUTED))
    ax.axhline(0, color=S.INK, lw=0.6)
    ax.set_ylim(-1.2, max(t['mandate_cost'].max() * 1.2, 1))
    for site in SITES:
        ax.plot(_observed_spread(site, AMP_YEAR), -1.2, marker='^', ms=4, color=S.SITE_COLOR[site],
                clip_on=False, zorder=6)
    ax.set_xlim(0, 1.06 * max(t['spread'].max(), x_zero or 0))
    ax.set_xlabel(x_label)
    ax.set_ylabel(f'Cost of the H$_2$ mandate ({PER_KW})')
    S.grid(ax)
    S.panel(ax, 'b', x=-0.13)

    # c  cost of the mandated chain against the market value of its operation
    ax = axes[2]
    ax.fill_between(t['spread'], t['chain_revenue'], t['chain_cost'], color=S.C_FC, alpha=0.15, lw=0)
    ax.plot(t['spread'], t['chain_cost'], '-', color=S.INK, lw=1.0)
    ax.plot(t['spread'], t['chain_revenue'], '-', color=S.C_FC, lw=1.0)
    for _, r in t.iterrows():
        ax.plot(r['spread'], r['chain_cost'], 'o', ms=3, mec=S.INK, mfc=face(r, S.INK))
        ax.plot(r['spread'], r['chain_revenue'], 's', ms=3, mec=S.C_FC, mfc=face(r, S.C_FC))
        store = 'cavern' if 'cavern' in str(r['store']).lower() else 'tanks'
        ax.text(r['spread'], r['chain_cost'] + 0.6, f"{store}\n{r['store_mwh_per_mw']:.1f} h",
                ha='center', va='bottom', fontsize=5.0, color=S.MUTED)
    ax.set_xlim(0, t['spread'].max() * 1.08)
    lo, hi = ax.get_ylim()
    ax.set_ylim(min(0, lo), hi + 0.3 * (hi - lo))
    ax.set_xlabel(x_label)
    ax.set_ylabel(f'Mandated H$_2$ chain ({PER_KW})')
    S.grid(ax)
    S.panel(ax, 'c', x=-0.13)

    # d  when the chain reconverts: spring-summer against fall-winter output
    ax = axes[3]
    pos = np.arange(len(t))
    c_warm, c_cold = '#c9c8c3', '#0d366b'
    ax.bar(pos, t['fc_warm_gwh'], width=0.6, color=c_warm, zorder=3)
    ax.bar(pos, t['fc_cold_gwh'], bottom=t['fc_warm_gwh'], width=0.6, color=c_cold, zorder=3)
    for p, (_, r) in zip(pos, t.iterrows()):
        ax.text(p, r['fc_warm_gwh'] + r['fc_cold_gwh'] + 0.1, f"{100 * r['fc_share_fall_winter']:.0f}%",
                ha='center', fontsize=5.6, color=c_cold)
    ax.set_xticks(pos)
    ax.set_xticklabels([f"×{k:g}\n{s:.0f}" for k, s in zip(t['k'], t['spread'])])
    ax.tick_params(axis='x', length=0)
    ax.set_xlabel('Seasonal amplitude and winter minus spring price (EUR MWh$^{-1}$)')
    ax.set_ylabel('Reconversion output (GWh yr$^{-1}$)')
    lo, hi = ax.get_ylim()
    ax.set_ylim(0, hi * 1.15)
    ax.legend(handles=[Patch(color=c_warm, label='Spring and summer'),
                       Patch(color=c_cold, label='Autumn and winter (share in %)')], loc='upper left')
    S.grid(ax)
    S.panel(ax, 'd', x=-0.13)

    handles = [Line2D([0], [0], color=S.C_FC, marker='o', ms=3, lw=1.0, label='Cost of the H$_2$ mandate (b)'),
               Line2D([0], [0], marker='o', ms=6, mfc='none', mec=S.INK, ls='None',
                      label='H$_2$ built in free mode (b)'),
               Line2D([0], [0], color=S.INK, marker='o', ms=3, lw=1.0, label='Chain cost: CAPEX and O&M (c)'),
               Line2D([0], [0], color=S.C_FC, marker='s', ms=3, lw=1.0, label='Market value of its operation (c)')]
    handles += [Line2D([0], [0], marker='^', color=S.SITE_COLOR[s], ls='None', ms=4,
                       label=S.SITE_LABEL[s] + ', 2050') for s in SITES]
    if t['time_limited'].any():
        handles.append(Line2D([0], [0], marker='o', ms=3, mfc='white', mec=S.MUTED, ls='None',
                              label=f"Solved to time limit (gap ≤{100 * t['max_gap'].max():.1f}%)"))
    fig.legend(handles=handles, loc='lower center', ncol=4, bbox_to_anchor=(0.5, 0.0))
    fig.subplots_adjust(left=0.07, right=0.99, top=0.96, bottom=0.17, hspace=0.42, wspace=0.2)
    S.save(fig, 'Fig_seasonal')
    t.round(3).to_csv(os.path.join(DATA, 'seasonal_amplitude', 'fig6_table.csv'), index=False)


# ------------------------------------------------------------------------------
# Extended Data
# ------------------------------------------------------------------------------

def ed_marginal():
    fig, axes = plt.subplots(2, 2, figsize=(S.DOUBLE, 105 * S.MM), sharey=True)
    ymax = 4.5
    for i, (ax, site) in enumerate(zip(axes.flat, SITES)):
        for year in YEARS:
            df, M, _, incomplete = load_front(site, year)
            if df is None:
                continue
            edges, ret, switches, h2 = segments(df, M)
            if len(ret) == 0:
                continue
            ax.stairs(np.minimum(ret, ymax), edges, color=S.YEAR_COLOR[year], lw=1.0, baseline=None)
            for j in switches:
                if ret[j] >= 2 * np.median(ret):
                    ax.text(edges[j + 1] + 1, min(ret[j], ymax) - 0.1,
                            f'{year}: cavern → tank' + (f' (↑{ret[j]:.0f})' if ret[j] > ymax else ''),
                            fontsize=5.3, va='top')
            at_bound = df['battery_capacity_mwh'].iloc[-1] >= BATTERY_MAX_RATIO * M * 0.999
            steps = int(incomplete.split('/')[-1]) if incomplete else None
            if steps is None or df['point'].max() == steps:
                ax.plot(edges[-1], min(ret[-1], ymax), 'o', ms=3, color=S.YEAR_COLOR[year],
                        mfc='white' if at_bound else S.YEAR_COLOR[year], mew=0.8)
        ax.axhline(0, color=S.MUTED, lw=0.5)
        ax.set_ylim(-0.3, ymax)
        ax.set_xlim(left=0)
        S.grid(ax, 'both')
        ax.text(0.98, 0.97, S.SITE_LABEL[site], transform=ax.transAxes, va='top', ha='right',
                fontsize=6.3, fontweight='bold')
        S.panel(ax, 'abcd'[i], x=-0.1)
        if i % 2 == 0:
            ax.set_ylabel('Marginal return (EUR EUR$^{-1}$)')
        if i // 2 == 1:
            ax.set_xlabel(f'Annualised storage CAPEX ({PER_KW})')
    handles = [Line2D([0], [0], color=S.YEAR_COLOR[y], lw=1.2, label=str(y)) for y in YEARS]
    handles += [Line2D([0], [0], marker='o', color=S.MUTED, ls='None', ms=3, label='Front ends by economics'),
                Line2D([0], [0], marker='o', mfc='white', mec=S.MUTED, ls='None', ms=3,
                       label='Front ends at battery size bound')]
    fig.legend(handles=handles, loc='lower center', ncol=6, bbox_to_anchor=(0.5, 0.0))
    fig.subplots_adjust(left=0.07, right=0.99, top=0.94, bottom=0.14, hspace=0.38, wspace=0.08)
    S.save(fig, 'ED_Fig4')


def ed_cavern():
    runs = [('pareto_runs_Vsa5_v2_CAISO_tank', 'Tanks only', S.C_BATTERY, 'o', '-'),
            ('pareto_runs_Vsa5_v2_CAISO_cavern', 'Salt cavern only', S.C_EL, 's', '-'),
            ('pareto_runs_final_v2', 'Both available', S.INK, None, (0, (2, 1.5)))]
    fig, axes = plt.subplots(1, 3, figsize=(S.DOUBLE, 62 * S.MM))
    for i, (ax, year) in enumerate(zip(axes, (2030, 2040, 2050))):
        fronts = {}
        for root, label, color, marker, ls in runs:
            folder = os.path.join(DATA, root, f'CAISO_{year}')
            df = pd.read_csv([os.path.join(folder, f) for f in os.listdir(folder)
                              if f.startswith('pareto_') and f.endswith('.csv')][0]).sort_values('ccapex')
            M = json.load(open(os.path.join(folder, 'run_meta.json')))['plant_capacity_mw']
            kw = M * 1e3
            x, y = df['ccapex'] / kw, df['net_profit'] / kw
            fronts[label] = (df, kw)
            ax.plot(x, y, color=color, lw=1.0 if marker else 0.8, ls=ls, zorder=2 if marker else 4)
            if marker:
                at_bound = df['battery_capacity_mwh'] >= BATTERY_MAX_RATIO * M * 0.999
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
        ax.set_xlabel(f'Annualised CAPEX ({PER_KW})')
        if i == 0:
            ax.set_ylabel(f'Net profit ({PER_KW})')
    handles = [Line2D([0], [0], color=c, lw=1.0, marker=m, ms=3, ls=l if m else (0, (2, 1.5)), label=lab)
               for _, lab, c, m, l in runs]
    fig.legend(handles=handles, loc='lower center', ncol=3, bbox_to_anchor=(0.5, 0.0))
    fig.subplots_adjust(left=0.07, right=0.99, top=0.9, bottom=0.27, wspace=0.28)
    S.save(fig, 'ED_Fig5')


def ed_levels():
    summary = pd.read_csv(os.path.join(DATA, 'h2_dispatch', 'summary_v2.csv'))
    summary = summary[summary['year'] == 2050].set_index('area')
    fig, axes = plt.subplots(2, 2, figsize=(S.DOUBLE, 100 * S.MM), sharey=True)
    for i, (ax, site) in enumerate(zip(axes.flat, SITES)):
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
    S.save(fig, 'ED_Fig6')


FIGURES = {'1': fig1, '2': fig2, '3': fig3, '4': fig4, '5': fig5, '6': fig6,
           'ed4': ed_marginal, 'ed5': ed_cavern, 'ed6': ed_levels, 'ed7': ed_lcoh}


if __name__ == '__main__':
    S.apply()
    for key in (sys.argv[1:] or FIGURES):
        FIGURES[key]()
