"""
F4: CAISO -- compressed H2 tanks vs salt cavern.

One panel per year: the tank-only and cavern-only Pareto fronts (10 epsilon
points each) and the combined run (both stores available, 20 points) on top.
Both axes per kW of PV. The panel note quantifies the cavern paradox at the
minimum-CAPEX point: the cavern saves a little CAPEX but earns clearly less.

All three runs share commit, technology database and kinetic-limit config
(the combined run's min-CAPEX point reproduces the cavern-only run exactly).

Usage:
    python plot_f4_caiso_h2_store.py
"""

import glob
import json
import os

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
import pandas as pd

from plot_f1_pareto import BATTERY_MAX_RATIO, GRID, INK, MUTED

HERE = os.path.dirname(os.path.abspath(__file__))
DATA = os.path.join(HERE, 'data')
OUT = os.path.join(HERE, 'paper', 'figures', 'fig_caiso_tank_vs_cavern')

YEARS = [2030, 2040, 2050]
# Categorical slots 1-2 of the reference palette; combined run in ink
RUNS = [
    ('tank', 'pareto_runs_Vsa5_v2_CAISO_tank', 'Tanks only', '#2a78d6', 'o'),
    ('cavern', 'pareto_runs_Vsa5_v2_CAISO_cavern', 'Salt cavern only', '#eb6834', 's'),
    ('both', 'pareto_runs_final_v2', 'Both available', INK, None),
]


def load(root, year):
    folder = os.path.join(DATA, root, f'CAISO_{year}')
    files = glob.glob(os.path.join(folder, 'pareto_*.csv'))
    if not files:
        return None, None
    meta = json.load(open(os.path.join(folder, 'run_meta.json')))
    return pd.read_csv(files[0]).sort_values('ccapex').reset_index(drop=True), meta


def main():
    plt.rcParams.update({'font.size': 9, 'axes.edgecolor': MUTED, 'xtick.color': MUTED,
                         'ytick.color': MUTED, 'axes.labelcolor': INK})
    fig, axes = plt.subplots(1, 3, figsize=(7.2, 3.3))
    solved = []

    for ax, year in zip(axes, YEARS):
        fronts = {}
        for key, root, label, color, marker in RUNS:
            df, meta = load(root, year)
            if df is None:
                continue
            M = meta['plant_capacity_mw']
            kw = M * 1e3
            x, y = df['ccapex'] / kw, df['net_profit'] / kw
            fronts[key] = (df, kw)
            if key == 'both':    # combined run: thin ink line over the two single-store fronts
                ax.plot(x, y, color=color, lw=1.1, ls=(0, (2, 1.5)), zorder=4)
            else:
                ax.plot(x, y, color=color, lw=2, zorder=2)
                at_bound = df['battery_capacity_mwh'] >= BATTERY_MAX_RATIO * M * 0.999
                ax.scatter(x, y, marker=marker, s=24, zorder=3, linewidth=1.3, edgecolor=color,
                           facecolor=[('white' if b else color) for b in at_bound])
            if meta['points_solved'] < meta['epsilon_steps']:
                solved.append(f"{key} {year} {meta['points_solved']}/{meta['epsilon_steps']}")

        # Cavern paradox at the minimum-CAPEX point
        if 'tank' in fronts and 'cavern' in fronts:
            (t, kw), (c, _) = fronts['tank'], fronts['cavern']
            d_capex = (t['ccapex'].iloc[0] - c['ccapex'].iloc[0]) / kw
            d_profit = (t['net_profit'].iloc[0] - c['net_profit'].iloc[0]) / kw
            # top-left is empty in every panel: the fronts rise to the right
            ax.text(0.03, 0.98, f'Cavern at min CAPEX:\n−{d_capex:.2f} CAPEX, −{d_profit:.2f} profit',
                    transform=ax.transAxes, ha='left', va='top', fontsize=7, color=INK)

        lo, hi = ax.get_ylim()
        ax.set_ylim(lo, hi + 0.22 * (hi - lo))   # headroom for the note
        ax.set_title(str(year), loc='left', fontsize=10, color=INK, fontweight='bold')
        ax.grid(True, color=GRID, lw=0.6)
        ax.set_axisbelow(True)
        for side in ('top', 'right'):
            ax.spines[side].set_visible(False)
        ax.set_xlabel('Annualised CAPEX [€/kW$_{PV}$·yr]')
    axes[0].set_ylabel('Expected net profit [€/kW$_{PV}$·yr]')

    handles = [Line2D([0], [0], color=c, lw=2, marker=m, markersize=5, label=l)
               for _, _, l, c, m in RUNS[:2]]
    handles += [Line2D([0], [0], color=INK, lw=1.1, ls=(0, (2, 1.5)), label=RUNS[2][2]),
                Line2D([0], [0], marker='o', markerfacecolor='white', markeredgecolor=MUTED,
                       ls='None', markersize=5, label='Battery at upper bound')]
    fig.legend(handles=handles, loc='lower center', ncol=4, frameon=False, fontsize=8,
               bbox_to_anchor=(0.5, 0.095))
    fig.tight_layout(rect=(0, 0.19, 1, 1))
    if solved:
        fig.text(0.01, 0.01, 'Points solved: ' + ', '.join(solved)
                 + '.\nFronts ending early lack their highest-CAPEX points (solver time limit).',
                 fontsize=6.5, color=MUTED)

    os.makedirs(os.path.dirname(OUT), exist_ok=True)
    fig.savefig(OUT + '.pdf')
    fig.savefig(OUT + '.png', dpi=200)
    print(f'saved {OUT}.pdf / .png')


if __name__ == '__main__':
    main()
