"""
F3: marginal return on capital along the Pareto front.

For each segment between consecutive Pareto points, dNP/dCAPEX = extra expected
net profit per extra € of annualised CAPEX (net profit already subtracts the
annualised cost, so > 0 means the extra investment still pays). Drawn as a
step over the segment's CAPEX interval, one line per year, one panel per site.
A hollow end marker means the battery hit its upper bound: the front, and
the positive return there, is truncated by the bound rather than by economics.

Usage:
    python plot_f3_marginal_return.py
"""

import os

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
import numpy as np

from plot_f1_pareto import (BATTERY_MAX_RATIO, GRID, INK, MUTED, SITES, YEAR_COLOR,
                            YEARS, load_front)

HERE = os.path.dirname(os.path.abspath(__file__))
OUT = os.path.join(HERE, 'paper', 'figures', 'fig_marginal_return')
Y_MAX = 4.5       # clip tall technology-switch spikes; their value is labelled
MIN_STEP = 0.05   # €/kW-yr: merge points whose CAPEX barely differs (tech-switch ties)


def segments(df, M):
    """CAPEX edges [€/kW-yr] and marginal return per segment."""
    kw = M * 1e3
    x = (df['ccapex'] / kw).to_numpy()
    y = (df['net_profit'] / kw).to_numpy()
    keep = [0]
    for i in range(1, len(x)):
        if x[i] - x[keep[-1]] >= MIN_STEP:
            keep.append(i)
        else:                 # same CAPEX: keep the more profitable point
            if y[i] > y[keep[-1]]:
                keep[-1] = i
    x, y = x[keep], y[keep]
    h2 = df['Hydrogen'].to_numpy()[keep]
    switches = [i for i in range(len(h2) - 1) if h2[i] != h2[i + 1]]
    return x, np.diff(y) / np.diff(x), switches, h2


def main():
    plt.rcParams.update({'font.size': 9, 'axes.edgecolor': MUTED, 'xtick.color': MUTED,
                         'ytick.color': MUTED, 'axes.labelcolor': INK})
    fig, axes = plt.subplots(2, 2, figsize=(7.2, 6.0), sharey=True)
    missing = []

    for ax, site in zip(axes.flat, SITES):
        drawn = False
        for year in YEARS:
            df, M, _, incomplete = load_front(site, year)
            if df is None:
                continue
            edges, ret, switches, h2 = segments(df, M)
            if len(ret) == 0:
                continue
            drawn = True
            color = YEAR_COLOR[year]
            ax.stairs(ret, edges, color=color, lw=2, baseline=None)
            short = {'Salt cavern': 'cavern', 'Compressed H2 tanks': 'tank'}
            for i in switches:   # H2 store switch: a technology swap, not battery return
                if ret[i] < 2 * np.median(ret):
                    continue     # blended with battery growth; label only clear spikes
                clipped = ret[i] > Y_MAX
                ax.annotate(f'{year}: {short.get(h2[i], h2[i])} → {short.get(h2[i + 1], h2[i + 1])}'
                            + (f' (↑ {ret[i]:.0f})' if clipped else ''),
                            (edges[i + 1], min(ret[i], Y_MAX)), textcoords='offset points',
                            xytext=(6, -2 - 11 * len(ax.texts)), fontsize=7.5, color=INK, va='top')
            at_bound = df['battery_capacity_mwh'].iloc[-1] >= BATTERY_MAX_RATIO * M * 0.999
            steps = int(incomplete.split('/')[-1]) if incomplete else None
            if steps is None or df['point'].max() == steps:   # no end marker if max-profit point failed
                ax.plot(edges[-1], ret[-1], 'o', ms=5.5, color=color,
                        markerfacecolor='white' if at_bound else color, markeredgewidth=1.4)
            if incomplete:
                missing.append(incomplete)

        ax.set_title(site, loc='left', fontsize=10, color=INK, fontweight='bold')
        ax.axhline(0, color=MUTED, lw=0.8)
        ax.grid(True, color=GRID, lw=0.6)
        ax.set_axisbelow(True)
        for side in ('top', 'right'):
            ax.spines[side].set_visible(False)
        if drawn:
            ax.set_xlim(left=0)
            ax.set_ylim(-0.3, Y_MAX)
        else:
            ax.text(0.5, 0.5, 'runs pending', transform=ax.transAxes, ha='center',
                    va='center', color=MUTED)
            ax.set_xticks([])

    for ax in axes[:, 0]:
        ax.set_ylabel('Marginal return  ΔNP / ΔCAPEX  [€/€]')
    for ax in axes[1, :]:
        ax.set_xlabel('Annualised CAPEX [€/kW$_{PV}$·yr]')

    handles = [Line2D([0], [0], color=YEAR_COLOR[y], lw=2, label=str(y)) for y in YEARS]
    handles += [
        Line2D([0], [0], marker='o', color=MUTED, ls='None', markersize=5, label='Front ends by economics'),
        Line2D([0], [0], marker='o', markerfacecolor='white', markeredgecolor=MUTED, ls='None',
               markersize=5, label='Front ends at battery bound'),
    ]
    fig.legend(handles=handles, loc='lower center', ncol=6, frameon=False, fontsize=8,
               bbox_to_anchor=(0.5, 0.025), handlelength=1.6, columnspacing=1.0)
    fig.tight_layout(rect=(0, 0.08, 1, 1))
    if missing:
        fig.text(0.01, 0.005, 'Points solved: ' + '; '.join(missing), fontsize=7, color=MUTED)

    os.makedirs(os.path.dirname(OUT), exist_ok=True)
    fig.savefig(OUT + '.pdf')
    fig.savefig(OUT + '.png', dpi=200)
    print(f'saved {OUT}.pdf / .png')


if __name__ == '__main__':
    main()
