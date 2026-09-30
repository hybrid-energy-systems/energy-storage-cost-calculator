"""
F2: where the capital goes along the Pareto front.

One panel per site for the target year: each Pareto point is a stacked bar of
annualised CAPEX per kW of PV, split into battery, electrolyser, H2 store and
reconversion unit. Component CAPEX is rebuilt from the chosen capacities and
the technology data stored in run_meta.json (capex x CRF), and checked against
the model's own total (ccapex).

Usage:
    python plot_f2_capex_split.py            # 2050
    python plot_f2_capex_split.py --year 2040
"""

import argparse
import glob
import json
import os

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.patches import Patch
import pandas as pd

HERE = os.path.dirname(os.path.abspath(__file__))
DATA = os.path.join(HERE, 'data', 'pareto_runs_final_v2')
FIG_DIR = os.path.join(HERE, 'paper', 'figures')

SITES = ['50Hertz', 'TenneT', 'CAISO', 'NYISO']
DISCOUNT_RATE = 0.07   # config_Vsa5*: discount_rate
# Fixed categorical order (reference palette slots 1-4); H2 parts stacked first
# so the constant hydrogen block sits on the baseline and the battery on top.
COMPONENTS = [
    ('electrolyser', 'Electrolyser', '#eb6834'),
    ('h2_store', 'H$_2$ store', '#1baf7a'),
    ('reconversion', 'Reconversion (engine/turbine)', '#eda100'),
    ('battery', 'Battery', '#2a78d6'),
]
INK, MUTED, GRID = '#1f1f1d', '#6b6a66', '#e4e3df'


def crf(n, r=DISCOUNT_RATE):
    return r * (1 + r) ** n / ((1 + r) ** n - 1)


def component_capex(row, tech):
    """Annualised CAPEX [€/yr] of each component at one Pareto point."""
    def per_mwh(cat, name, size):   # battery and H2 store: normalised per MWh
        p = tech[cat][name]
        return p['c_cap_normalized'] * crf(p['lifetime_years']) * size

    def per_mw(cat, name, size):    # electrolyser and fuel cell: € per MW
        p = tech[cat][name]
        return p['capex_meur'] * crf(p['lifetime_years']) * size

    return dict(
        battery=per_mwh('Battery', row['Battery'], row['battery_capacity_mwh']),
        h2_store=per_mwh('Hydrogen Storage', row['Hydrogen'], row['h2_capacity_mwh']),
        electrolyser=per_mw('Electrolyzer', row['Electrolyzer'], row['el_capacity_mw']),
        reconversion=per_mw('Fuel Cell', row['FuelCell'], row['fc_capacity_mw']),
    )


def load(site, year):
    folder = os.path.join(DATA, f'{site}_{year}')
    files = glob.glob(os.path.join(folder, 'pareto_*.csv'))
    if not files:
        return None, None
    meta = json.load(open(os.path.join(folder, 'run_meta.json')))
    df = pd.read_csv(files[0]).sort_values('ccapex').reset_index(drop=True)
    parts = pd.DataFrame([component_capex(r, meta['tech_data']) for _, r in df.iterrows()])
    gap = (parts.sum(axis=1) - df['ccapex']).abs().max() / df['ccapex'].max()
    if gap > 1e-3:
        raise ValueError(f'{site} {year}: rebuilt CAPEX differs from ccapex by {gap:.2%}')
    kw = meta['plant_capacity_mw'] * 1e3
    return parts / kw, meta


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--year', type=int, default=2050)
    year = ap.parse_args().year

    plt.rcParams.update({'font.size': 9, 'axes.edgecolor': MUTED, 'xtick.color': MUTED,
                         'ytick.color': MUTED, 'axes.labelcolor': INK})
    fig, axes = plt.subplots(2, 2, figsize=(7.2, 6.0))

    for ax, site in zip(axes.flat, SITES):
        parts, meta = load(site, year)
        ax.set_title(site, loc='left', fontsize=10, color=INK, fontweight='bold')
        for side in ('top', 'right'):
            ax.spines[side].set_visible(False)
        if parts is None:
            ax.text(0.5, 0.5, 'runs pending', transform=ax.transAxes, ha='center',
                    va='center', color=MUTED)
            ax.set_xticks([]); ax.set_yticks([])
            continue

        x = range(1, len(parts) + 1)
        bottom = 0
        for key, _, color in COMPONENTS:
            # white edge = 2px surface gap between stacked segments
            ax.bar(x, parts[key], bottom=bottom, width=0.8, color=color,
                   edgecolor='white', linewidth=0.8)
            bottom = bottom + parts[key]

        # Selective labels: hydrogen share of CAPEX at both ends of the front
        h2 = parts[['electrolyser', 'h2_store', 'reconversion']].sum(axis=1)
        total = parts.sum(axis=1)
        for i in (0, len(parts) - 1):
            ax.annotate(f'H$_2$ {h2[i] / total[i]:.0%}', (i + 1, total[i]),
                        textcoords='offset points', xytext=(0, 3), ha='center',
                        fontsize=7.5, color=INK)
        ax.set_ylim(0, total.max() * 1.12)
        ax.set_xlim(0.3, len(parts) + 0.7)
        ax.set_xticks([1, len(parts)])
        ax.set_xticklabels(['min\nCAPEX', 'max\nprofit'])
        ax.grid(True, axis='y', color=GRID, lw=0.6)
        ax.set_axisbelow(True)
        if meta['points_solved'] < meta['epsilon_steps']:
            ax.text(0.02, 0.95, f"{meta['points_solved']}/{meta['epsilon_steps']} points solved",
                    transform=ax.transAxes, fontsize=7, color=MUTED, va='top')

    for ax in axes[:, 0]:
        ax.set_ylabel('Annualised CAPEX [€/kW$_{PV}$·yr]')
    for ax in axes[1, :]:
        ax.set_xlabel(f'Pareto points, {year}')

    handles = [Patch(facecolor=c, label=l) for _, l, c in reversed(COMPONENTS)]
    fig.legend(handles=handles, loc='lower center', ncol=4, frameon=False, fontsize=8,
               bbox_to_anchor=(0.5, 0.0))
    fig.tight_layout(rect=(0, 0.05, 1, 1))

    out = os.path.join(FIG_DIR, f'fig_capex_split_{year}')
    os.makedirs(FIG_DIR, exist_ok=True)
    fig.savefig(out + '.pdf')
    fig.savefig(out + '.png', dpi=200)
    print(f'saved {out}.pdf / .png')


if __name__ == '__main__':
    main()
