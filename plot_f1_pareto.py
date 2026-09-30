"""
F1: Pareto fronts per site, one line per year, both axes per kW of PV.

y = expected net profit of the plant, or -- once run_pv_only.py has produced
data/pv_only/pv_only_v2.csv -- the value added by storage (net profit minus
the PV-only profit), drawn as a band between the curtailment / no-curtailment
references.

Markers: circle = compressed H2 tanks, square = salt cavern; hollow = battery
at its upper capacity bound (the front is truncated there).

Usage:
    python plot_f1_pareto.py
"""

import glob
import json
import os

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
import pandas as pd

HERE = os.path.dirname(os.path.abspath(__file__))
DATA = os.path.join(HERE, 'data')
OUT = os.path.join(HERE, 'paper', 'figures', 'fig_pareto_fronts')

SITES = ['50Hertz', 'TenneT', 'CAISO', 'NYISO']
YEARS = [2025, 2030, 2040, 2050]
# Ordinal blue ramp (steps 250/400/550/700): later year = darker
YEAR_COLOR = {2025: '#86b6ef', 2030: '#3987e5', 2040: '#1c5cab', 2050: '#0d366b'}
H2_MARKER = {'Compressed H2 tanks': 'o', 'Salt cavern': 's'}
BATTERY_MAX_RATIO = 10.0   # config_Vsa5*: battery_capacity_max_ratio
INK, MUTED, GRID = '#1f1f1d', '#6b6a66', '#e4e3df'

# Where each (site, year) front is read from, in order of preference
SOURCES = {
    2025: ['pareto_runs_2025_deterministic'],
    'default': ['pareto_runs_final_v2'],
}
# Provisional stand-in until the final campaign finishes (same commit and tech DB)
FALLBACK = {('CAISO', 2050): 'pareto_runs_Vsa5_v2_CAISO_forced'}


def load_front(site, year):
    for root in SOURCES.get(year, SOURCES['default']) + [FALLBACK.get((site, year))]:
        if root is None:
            continue
        folder = os.path.join(DATA, root, f'{site}_{year}')
        files = glob.glob(os.path.join(folder, 'pareto_*.csv'))
        if files:
            meta = json.load(open(os.path.join(folder, 'run_meta.json')))
            df = pd.read_csv(files[0]).sort_values('ccapex')
            incomplete = (f"{site} {year}: {meta['points_solved']}/{meta['epsilon_steps']}"
                          if meta['points_solved'] < meta['epsilon_steps'] else None)
            return df, meta['plant_capacity_mw'], root in FALLBACK.values(), incomplete
    return None, None, False, None


def load_pv_only():
    """PV-only profit per (area, year): columns no_curt (always) and curt (if run).

    no_curt comes from the run_pareto no-storage campaigns (same model as the
    Pareto runs, all storage fixed at zero); curt, the curtailment variant,
    only from run_pv_only.py (data/pv_only/pv_only_v2.csv) if it has been run.
    """
    frames = []
    for root in ['pareto_runs_pvonly_v2', 'pareto_runs_pvonly_2025_det']:
        path = os.path.join(DATA, root, 'pareto_all_runs.csv')
        if os.path.exists(path):
            df = pd.read_csv(path)
            frames.append(df[['area', 'year', 'net_profit']].rename(columns={'net_profit': 'no_curt'}))
    if not frames:
        return None
    ref = pd.concat(frames).set_index(['area', 'year'])
    ref['curt'] = float('nan')
    extra = os.path.join(DATA, 'pv_only', 'pv_only_v2.csv')
    if os.path.exists(extra):
        curt = pd.read_csv(extra).query("variant == 'curt'").set_index(['area', 'year'])['pi_pv']
        ref.loc[ref.index.intersection(curt.index), 'curt'] = curt
    return ref


def main():
    pv_only = load_pv_only()
    storage_value = pv_only is not None

    plt.rcParams.update({'font.size': 9, 'axes.edgecolor': MUTED, 'axes.labelcolor': INK,
                         'xtick.color': MUTED, 'ytick.color': MUTED, 'font.family': 'sans-serif'})
    fig, axes = plt.subplots(2, 2, figsize=(7.2, 6.0))
    notes, missing_points = [], []

    for ax, site in zip(axes.flat, SITES):
        drawn = False
        for year in YEARS:
            df, M, provisional, incomplete = load_front(site, year)
            if df is None:
                continue
            drawn = True
            if incomplete:
                missing_points.append(incomplete)
            kw = M * 1e3
            x = df['ccapex'] / kw
            y = df['net_profit'] / kw
            color = YEAR_COLOR[year]
            if storage_value and (site, year) in pv_only.index:
                ref = pv_only.loc[(site, year)]
                upper = y - ref['no_curt'] / kw
                if pd.notna(ref['curt']):   # curtailment bracket, if that variant was run
                    ax.fill_between(x, y - ref['curt'] / kw, upper, color=color, alpha=0.18, lw=0)
                y = upper
            ax.plot(x, y, color=color, lw=2, ls='--' if provisional else '-',
                    zorder=2, solid_capstyle='round')
            at_bound = df['battery_capacity_mwh'] >= BATTERY_MAX_RATIO * M * 0.999
            for h2, marker in H2_MARKER.items():
                sel = df['Hydrogen'] == h2
                for hollow in (False, True):
                    s = sel & (at_bound == hollow)
                    if s.any():
                        ax.scatter(x[s], y[s], marker=marker, s=26, zorder=3,
                                   facecolor='white' if hollow else color,
                                   edgecolor=color, linewidth=1.4)
            if provisional:
                notes.append(f'{site} {year}')

        ax.set_title(site, loc='left', fontsize=10, color=INK, fontweight='bold')
        ax.grid(True, color=GRID, lw=0.6)
        ax.set_axisbelow(True)
        for side in ('top', 'right'):
            ax.spines[side].set_visible(False)
        if storage_value:
            ax.axhline(0, color=MUTED, lw=0.8)
        elif drawn:
            # start at 0 so flat fronts (e.g. NYISO 2030) look flat; pad the top
            ax.set_ylim(0, ax.get_ylim()[1] * 1.08)
        if drawn:
            ax.set_xlim(0, ax.get_xlim()[1] * 1.05)
        if not drawn:
            ax.text(0.5, 0.5, 'runs pending', transform=ax.transAxes, ha='center',
                    va='center', color=MUTED)
            ax.set_xticks([]); ax.set_yticks([])

    ylabel = ('Value added by storage [€/kW$_{PV}$·yr]' if storage_value
              else 'Expected net profit [€/kW$_{PV}$·yr]')
    for ax in axes[:, 0]:
        ax.set_ylabel(ylabel)
    for ax in axes[1, :]:
        ax.set_xlabel('Annualised CAPEX [€/kW$_{PV}$·yr]')

    handles = [Line2D([0], [0], color=YEAR_COLOR[y], lw=2, label=str(y)) for y in YEARS]
    handles += [
        Line2D([0], [0], marker='o', color=MUTED, ls='None', markersize=5, label='H$_2$ tanks'),
        Line2D([0], [0], marker='s', color=MUTED, ls='None', markersize=5, label='Salt cavern'),
        Line2D([0], [0], marker='o', markerfacecolor='white', markeredgecolor=MUTED, ls='None',
               markersize=5, label='Battery at upper bound'),
    ]
    fig.legend(handles=handles, loc='lower center', ncol=7, frameon=False, fontsize=8,
               bbox_to_anchor=(0.5, 0.025), handlelength=1.6, columnspacing=1.0)
    fig.tight_layout(rect=(0, 0.08, 1, 1))
    footnote = []
    if notes:
        footnote.append('Dashed: provisional front (' + ', '.join(notes) + ')')
    if missing_points:
        footnote.append('Points solved: ' + '; '.join(missing_points))
    if footnote:
        fig.text(0.01, 0.005, '   '.join(footnote), fontsize=7, color=MUTED)

    os.makedirs(os.path.dirname(OUT), exist_ok=True)
    fig.savefig(OUT + '.pdf')
    fig.savefig(OUT + '.png', dpi=200)
    print(f'saved {OUT}.pdf / .png' + (' (storage value)' if storage_value else ' (net profit)'))


if __name__ == '__main__':
    main()
