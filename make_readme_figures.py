"""
Generate the figures embedded in README.md and RUNS.md.

Three panels, written as PNG to docs/img/ so they render on GitHub:

  sites.png       the four case-study plants on their national maps
  scenarios.png   representative-day generation regimes and the price draws
  pareto.png      an example Pareto front with the technologies selected

Run from the repository root:  python make_readme_figures.py
"""

import os

import geopandas as gpd
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

ROOT = os.path.dirname(os.path.abspath(__file__))
GEO = os.path.join(ROOT, 'data', 'geo')
OUT = os.path.join(ROOT, 'docs', 'img')

SITES = [
    dict(name='Weesow-Willmersdorf', op='50Hertz', lat=52.66, lon=13.74, mw=150,
         country='Germany', dx=10, dy=10),
    dict(name='Schornhof', op='TenneT', lat=48.65, lon=11.22, mw=100,
         country='Germany', dx=10, dy=-12),
    dict(name='Solar Star I+II', op='CAISO', lat=34.83, lon=-118.40, mw=579,
         country='United States of America', dx=10, dy=-14),
    dict(name='Cider Solar Farm', op='NYISO', lat=43.07, lon=-78.19, mw=500,
         country='United States of America', dx=-10, dy=12),
]

BLUE, ORANGE, GREY = '#2c6fbb', '#d8632a', '#8c8c8c'
SEASONS = ['Spring', 'Summer', 'Fall', 'Winter']


def fig_sites():
    countries = gpd.read_file('zip://' + os.path.join(GEO, 'ne_10m_admin_0_countries.zip'))
    states = gpd.read_file('zip://' + os.path.join(GEO, 'ne_10m_admin_1_states_provinces.zip'))

    fig, axes = plt.subplots(1, 2, figsize=(11.5, 4.4),
                             gridspec_kw=dict(width_ratios=[1, 1.75]))
    for ax, country, extent in [
            (axes[0], 'Germany', (5.5, 15.5, 47.0, 55.2)),
            (axes[1], 'United States of America', (-125, -66, 24, 50))]:
        land = countries[countries.NAME == country]
        neighbours = countries.cx[extent[0]:extent[1], extent[2]:extent[3]]
        neighbours.plot(ax=ax, color='#f2f2f2', edgecolor='white', linewidth=0.6)
        land.plot(ax=ax, color='#e4ebf4', edgecolor=GREY, linewidth=0.7)
        sub = states[states.admin == country]
        sub.boundary.plot(ax=ax, color='white', linewidth=0.5)

        for s in (x for x in SITES if x['country'] == country):
            ax.scatter(s['lon'], s['lat'], s=40 + s['mw'] / 4, color=ORANGE,
                       edgecolor='black', linewidth=0.7, zorder=5)
            ax.annotate(f"{s['name']}\n{s['op']} · {s['mw']} MW",
                        (s['lon'], s['lat']), textcoords='offset points',
                        xytext=(s['dx'], s['dy']), fontsize=8.5, va='center',
                        ha='right' if s['dx'] < 0 else 'left',
                        bbox=dict(boxstyle='round,pad=0.25', fc='white', ec='none', alpha=0.75))

        ax.set_xlim(extent[0], extent[1]); ax.set_ylim(extent[2], extent[3])
        ax.set_aspect(1 / np.cos(np.deg2rad(np.mean(extent[2:]))))
        ax.set_xticks([]); ax.set_yticks([])
        ax.set_xlabel(''); ax.set_ylabel('')
        for spine in ax.spines.values():
            spine.set_color(GREY); spine.set_linewidth(0.6)

    axes[0].set_title('Germany — DE-LU bidding zone', fontsize=10.5)
    axes[1].set_title('United States — CAISO and NYISO', fontsize=10.5)
    fig.suptitle('Case-study photovoltaic plants', fontsize=12.5, y=0.99)
    fig.tight_layout(rect=[0, 0, 1, 0.96])
    fig.savefig(os.path.join(OUT, 'sites.png'), dpi=160)
    plt.close(fig)
    print('  docs/img/sites.png')


def fig_scenarios(site='data/results_de_v2/dataset_DE_50HZ_weesow_2025-2050_actual.csv',
                  year=2030, label='Weesow-Willmersdorf (50Hertz), 2030'):
    d = pd.read_csv(os.path.join(ROOT, site))
    d = d[d.Year == year]
    pv = [f'PV_Hour_{h}' for h in range(24)]
    pr = [f'Price_Hour_{h}' for h in range(24)]
    mw = d.Farm_MW.iloc[0]

    fig, axes = plt.subplots(1, 2, figsize=(11, 4.0))

    # left: the twelve representative days, one line per (season, cluster)
    for si, season in enumerate(SEASONS):
        g = d[d.Season == season]
        for cl in sorted(g.Cluster.unique()):
            prof = g[g.Cluster == cl][pv].mean(axis=0).to_numpy() / mw * 100
            axes[0].plot(range(24), prof, lw=1.6, alpha=0.9,
                         color=plt.cm.viridis(si / 3.0),
                         label=season if cl == 0 else None)
    axes[0].set_xlabel('Hour of day'); axes[0].set_ylabel('Output [% of AC nameplate]')
    axes[0].set_title('Representative-day generation regimes', fontsize=10.5)
    axes[0].legend(fontsize=8, frameon=False, ncol=2)
    axes[0].grid(True, ls='--', lw=0.4, alpha=0.6)

    # right: the five price draws for one cluster against their mean
    g = d[(d.Season == 'Summer') & (d.Cluster == d.Cluster.max())]
    for _, row in g.iterrows():
        axes[1].plot(range(24), row[pr].to_numpy(), color=GREY, lw=1.0, alpha=0.8)
    axes[1].plot(range(24), g[pr].mean(axis=0).to_numpy(), color='black', lw=2.2,
                 label='probability-weighted mean')
    axes[1].plot([], [], color=GREY, lw=1.0, label='five scenario draws')
    axes[1].set_xlabel('Hour of day'); axes[1].set_ylabel('Day-ahead price [EUR/MWh]')
    axes[1].set_title('Within-cluster price scenarios (high-yield summer)', fontsize=10.5)
    axes[1].legend(fontsize=8, frameon=False)
    axes[1].grid(True, ls='--', lw=0.4, alpha=0.6)

    fig.suptitle(f'Scenario inputs — {label}', fontsize=12.5, y=0.99)
    fig.tight_layout(rect=[0, 0, 1, 0.94])
    fig.savefig(os.path.join(OUT, 'scenarios.png'), dpi=160)
    plt.close(fig)
    print('  docs/img/scenarios.png')


def fig_pareto(run='data/pareto_runs_final_v2/50Hertz_2050/pareto_50Hertz_2050.csv',
               baseline='data/pareto_runs_pvonly_v2/50Hertz_2050/pareto_50Hertz_2050.csv'):
    d = pd.read_csv(os.path.join(ROOT, run)).sort_values('ccapex')
    base = pd.read_csv(os.path.join(ROOT, baseline)).net_profit.iloc[0] / 1e6

    fig, ax = plt.subplots(figsize=(7.2, 4.6))
    ax.axhline(base, color=GREY, ls=':', lw=1.4)
    ax.annotate(f'no storage: {base:.1f} M EUR/yr', (d.ccapex.max() / 1e6, base),
                textcoords='offset points', xytext=(-4, 7), fontsize=8.5,
                color=GREY, ha='right')
    ax.plot(d.ccapex / 1e6, d.net_profit / 1e6, '-', color=BLUE, lw=1.4, zorder=1)
    ax.scatter(d.ccapex / 1e6, d.net_profit / 1e6, s=42, color=BLUE,
               edgecolor='black', linewidth=0.6, zorder=2)

    lo, hi = d.iloc[0], d.iloc[-1]
    for row, dx, dy in [(lo, 14, 2), (hi, -10, -34)]:
        ax.annotate(f"{row.Battery} {row.battery_capacity_mwh:,.0f} MWh\n"
                    f"{row.Hydrogen} {row.h2_capacity_mwh:,.0f} MWh",
                    (row.ccapex / 1e6, row.net_profit / 1e6),
                    textcoords='offset points', xytext=(dx, dy), fontsize=8,
                    ha='right' if dx < 0 else 'left',
                    va='top' if dy < -20 else 'center',
                    bbox=dict(boxstyle='round,pad=0.3', fc='white', ec=GREY, lw=0.5, alpha=0.9))

    ax.set_xlabel('Annualised CAPEX [M EUR/yr]')
    ax.set_ylabel('Expected net profit [M EUR/yr]')
    ax.set_title('Pareto front — 50Hertz 2050 (Vsa5 costs, v2 scenarios)', fontsize=10.5)
    ax.margins(y=0.13)
    ax.grid(True, ls='--', lw=0.4, alpha=0.6)
    fig.tight_layout()
    fig.savefig(os.path.join(OUT, 'pareto.png'), dpi=160)
    plt.close(fig)
    print('  docs/img/pareto.png')


if __name__ == '__main__':
    os.makedirs(OUT, exist_ok=True)
    print('writing README figures:')
    fig_sites()
    fig_scenarios()
    fig_pareto()
