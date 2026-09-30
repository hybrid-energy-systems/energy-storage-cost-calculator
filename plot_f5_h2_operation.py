"""
F5: how the hydrogen chain is actually operated at the max-profit design.

(a) One panel per site: H2 storage level across the year as % of store
    capacity. Thin lines = end-of-day level per scenario; bold line =
    probability-weighted daily mean; pale band = daily min-max of the
    weighted level (the within-day cycle); dashed = 10 % / 90 % limits.
(b) Utilisation on one axis: capacity factor of electrolyser, reconversion
    unit and battery discharge.

Reads data/h2_dispatch/ written by run_h2_dispatch.py. Note for the caption:
every day repeats one of 12 representative days, so the within-day pattern
recurs; only the across-day level is a continuous year.

Usage:
    python plot_f5_h2_operation.py                 # 2050
    python plot_f5_h2_operation.py --year 2040
"""

import argparse
import os

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.gridspec import GridSpec
from matplotlib.lines import Line2D
from matplotlib.patches import Patch
import numpy as np
import pandas as pd

from plot_f1_pareto import GRID, INK, MUTED, SITES

HERE = os.path.dirname(os.path.abspath(__file__))
DATA_DIR = os.path.join(HERE, 'data', 'h2_dispatch')
FIG_DIR = os.path.join(HERE, 'paper', 'figures')

SCENARIO_COLOR, MEAN_COLOR = '#86b6ef', '#1c5cab'   # blue ramp steps 250 / 550
SEASON_FILL = {'Winter': '#f0efec', 'Summer': '#f0efec'}   # shade two of four, label all
UTILISATION = [   # same component colours as F2
    ('cf_electrolyser', 'Electrolyser', '#eb6834'),
    ('cf_reconversion', 'Reconversion', '#eda100'),
    ('cf_battery_discharge', 'Battery (discharge)', '#2a78d6'),
]
STORE_SHORT = {'Compressed H2 tanks': 'tanks', 'Salt cavern': 'cavern'}


def season_runs(levels):
    """Contiguous (start_day, end_day, season) runs along the calendar."""
    by_day = levels.drop_duplicates('day').sort_values('day')[['day', 'season']].to_numpy()
    runs, start = [], 0
    for i in range(1, len(by_day) + 1):
        if i == len(by_day) or by_day[i][1] != by_day[start][1]:
            runs.append((by_day[start][0], by_day[i - 1][0] + 1, by_day[start][1]))
            start = i
    return runs


def draw_levels(ax, levels, title):
    for s0, s1, season in season_runs(levels):
        if season in SEASON_FILL:
            ax.axvspan(s0, s1, color=SEASON_FILL[season], lw=0, zorder=0)
        if s1 - s0 > 30:
            ax.text((s0 + s1) / 2, 103, season[:3], ha='center', va='bottom', fontsize=7,
                    color=MUTED)

    eod = levels[levels['hour'] == 23].pivot(index='day', columns='scenario', values='level_pct')
    for w in eod.columns:
        ax.plot(eod.index, eod[w], color=SCENARIO_COLOR, lw=0.7, alpha=0.9, zorder=2)

    # probability-weighted level per hour, then daily mean and min-max band
    weighted = (levels.assign(x=levels['level_pct'] * levels['scenario_prob'])
                .groupby(['day', 'hour'])[['x', 'scenario_prob']].sum())
    weighted = (weighted['x'] / weighted['scenario_prob']).rename('level').reset_index()
    daily = weighted.groupby('day')['level'].agg(['mean', 'min', 'max'])
    ax.fill_between(daily.index, daily['min'], daily['max'], color=MEAN_COLOR, alpha=0.15,
                    lw=0, zorder=1)
    ax.plot(daily.index, daily['mean'], color=MEAN_COLOR, lw=1.8, zorder=3)

    for limit in (10, 90):
        ax.axhline(limit, color=MUTED, lw=0.7, ls=(0, (3, 2)), zorder=1)
    ax.set_xlim(0, levels['day'].max() + 1)
    ax.set_ylim(0, 112)
    ax.set_yticks([0, 25, 50, 75, 100])
    ax.set_title(title, loc='left', fontsize=9, color=INK, fontweight='bold', pad=12)
    for side in ('top', 'right'):
        ax.spines[side].set_visible(False)


def draw_utilisation(ax, summary):
    sites = [s for s in SITES if s in set(summary['area'])]
    width = 0.8 / len(UTILISATION)
    for j, (col, label, color) in enumerate(UTILISATION):
        vals = [100 * summary.loc[summary['area'] == s, col].iloc[0] for s in sites]
        x = np.arange(len(sites)) + (j - (len(UTILISATION) - 1) / 2) * width
        ax.bar(x, vals, width=width * 0.92, color=color, label=label, zorder=2)
        for xi, v in zip(x, vals):
            ax.text(xi, v + 0.6, f'{v:.0f}', ha='center', va='bottom', fontsize=7, color=INK)
    ax.set_xticks(range(len(sites)))
    ax.set_xticklabels(sites)
    ax.set_ylabel('Capacity factor [%]')
    ax.grid(True, axis='y', color=GRID, lw=0.6)
    ax.set_axisbelow(True)
    ax.set_ylim(0, max(100 * summary[[c for c, _, _ in UTILISATION]].max().max() * 1.2, 5))
    for side in ('top', 'right'):
        ax.spines[side].set_visible(False)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--year', type=int, default=2050)
    ap.add_argument('--data-dir', default=DATA_DIR)
    ap.add_argument('--version', default='v2')
    ap.add_argument('--out', default=None, help='output path without extension')
    args = ap.parse_args()

    summary_path = os.path.join(args.data_dir, f'summary_{args.version}.csv')
    if not os.path.exists(summary_path):
        raise SystemExit(f'{summary_path} missing -- run run_h2_dispatch.py first')
    summary = pd.read_csv(summary_path)
    summary = summary[summary['year'] == args.year]

    plt.rcParams.update({'font.size': 9, 'axes.edgecolor': MUTED, 'xtick.color': MUTED,
                         'ytick.color': MUTED, 'axes.labelcolor': INK})
    fig = plt.figure(figsize=(7.2, 7.6))
    gs = GridSpec(3, 2, figure=fig, height_ratios=[1, 1, 0.9], hspace=0.75, wspace=0.18)

    for i, site in enumerate(SITES):
        ax = fig.add_subplot(gs[i // 2, i % 2])
        path = os.path.join(args.data_dir, f'levels_{site}_{args.year}.csv')
        if not os.path.exists(path):
            ax.text(0.5, 0.5, 'not solved yet', transform=ax.transAxes, ha='center',
                    va='center', color=MUTED)
            ax.set_title(site, loc='left', fontsize=9, color=INK, fontweight='bold')
            ax.set_xticks([]); ax.set_yticks([])
            continue
        levels = pd.read_csv(path)
        row = summary[summary['area'] == site]
        title = site
        if not row.empty and 'design_h2_capacity_mwh' in row:
            r = row.iloc[0]
            hours = r['design_h2_capacity_mwh'] / r['plant_capacity_mw']
            title += (f" — {STORE_SHORT.get(r['design_Hydrogen'], r['design_Hydrogen'])} "
                      f"{r['design_h2_capacity_mwh']:,.0f} MWh ({hours:.1f} h of PV)")
        draw_levels(ax, levels, title)
        if i % 2 == 0:
            ax.set_ylabel('H$_2$ level [% of store]')
        if i // 2 == 1:
            ax.set_xlabel('Day of year')

    ax_u = fig.add_subplot(gs[2, :])
    draw_utilisation(ax_u, summary)

    level_handles = [
        Line2D([0], [0], color=SCENARIO_COLOR, lw=0.9, label='Scenario (end of day)'),
        Line2D([0], [0], color=MEAN_COLOR, lw=1.8, label='Weighted daily mean'),
        Patch(facecolor=MEAN_COLOR, alpha=0.15, label='Within-day range'),
        Line2D([0], [0], color=MUTED, lw=0.7, ls=(0, (3, 2)), label='10 / 90 % limits'),
    ]
    fig.subplots_adjust(left=0.09, right=0.98, top=0.87, bottom=0.06)
    # headers and legends placed from the final axes positions
    fig.text(0.01, 0.985, f'(a) Hydrogen storage level, {args.year}, max-profit design',
             fontsize=9, color=INK, va='top')
    fig.legend(handles=level_handles, loc='upper left', ncol=4, frameon=False, fontsize=7.5,
               bbox_to_anchor=(0.005, 0.965))
    top_u = ax_u.get_position().y1
    fig.text(0.01, top_u + 0.055, '(b) Utilisation', fontsize=9, color=INK, va='top')
    ax_u.legend(loc='lower right', bbox_to_anchor=(1.0, 1.0), frameon=False, fontsize=7.5,
                ncol=3)

    out = args.out or os.path.join(FIG_DIR, f'fig_h2_operation_{args.year}')
    os.makedirs(os.path.dirname(out), exist_ok=True)
    fig.savefig(out + '.pdf')
    fig.savefig(out + '.png', dpi=200)
    print(f'saved {out}.pdf / .png')


if __name__ == '__main__':
    main()
