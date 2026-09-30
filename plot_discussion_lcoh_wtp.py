"""
Discussion figure: cost of green hydrogen vs what buyers would pay.

Bars: levelised cost of hydrogen (LCOH, €2025/kg) of a PV-coupled electrolyser
at each site and year, split into
    electrolyser CAPEX + O&M      capex × CRF + fixed O&M (+ variable O&M)
    electricity                    PV output valued at the day-ahead price it
                                   could have been sold for (opportunity cost;
                                   negative-price hours reduce it)
    delivery to industry           Germany: hydrogen core-network ramp-up fee,
                                   €25/kWh/h/a at entry on peak H2 output + ≈0.10
                                   €/kg at exit (BNetzA GBK-24-02-2#4); US: an
                                   assumed short pipeline of 0.3 €/kg (register D4)
The electrolyser (cheaper of AEC/PEMEC in the year's tech data) is sized at
--el-ratio × PV capacity and runs on PV output only, so it meets the hourly
matching rule. Plant-gate LCOH = CAPEX/O&M + electricity; delivered = + delivery.

Ranges beside each bar: willingness to pay (WTP), €2025/kg, from
reports/Hydrogen economics parameter sources.md (register IDs in WTP below):
    grey H2 (industry, delivered)  low–high, dot = central
    grey H2 + transport-quota credit (Germany only)
    diesel parity at the plant gate (trucks; delivery and dispensing deducted)
Compare plant-gate LCOH with diesel parity, delivered LCOH with grey hydrogen.

Usage:
    python plot_discussion_lcoh_wtp.py                 # electrolyser = 0.5 × PV
    python plot_discussion_lcoh_wtp.py --el-ratio 1.0
"""

import argparse
import json
import os

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
from matplotlib.patches import Patch
import numpy as np
import pandas as pd

from plot_f1_pareto import GRID, INK, MUTED, SITES
from plot_f2_capex_split import crf
from plot_f6_waterfall import LHV, scenario_hours

HERE = os.path.dirname(os.path.abspath(__file__))
DATA = os.path.join(HERE, 'data')
FIG_DIR = os.path.join(HERE, 'paper', 'figures')
YEARS = [2025, 2030, 2040, 2050]

CORE_NETWORK_FEE = 25.0 * 1000   # €/MW_H2/yr at entry (€25/kWh/h/a, BNetzA 2025)
CORE_NETWORK_EXIT = 0.10         # €/kg at a baseload exit (register D5)
US_PIPELINE = 0.30               # €/kg, assumption within register D4

# Willingness to pay, €2025/kg: (low, central, high); None = not meaningful (<0).
# Register rows: grey G1-G8, C1-C11, S1-S10; quota R10-R12; diesel M1-M9, D6-D9.
WTP = {
    'DE': {
        'grey': {2025: (2.0, 2.8, 2.8), 2030: (1.5, 2.1, 3.4), 2040: (2.5, 2.8, 4.5), 2050: (2.7, 3.0, 4.6)},
        'quota': {2025: (3.5, 3.8), 2030: (2.5, 12.4), 2040: (0.4, 2.0), 2050: (0.4, 2.0)},
        'diesel': {2025: (1.6, 1.6, 1.6), 2030: (2.5, 2.5, 3.0), 2040: (3.4, 3.4, 4.8), 2050: (3.4, 3.4, 5.4)},
    },
    'CAISO': {
        'grey': {2025: (1.1, 1.1, 2.4), 2030: (1.3, 1.3, 1.3), 2040: (1.6, 1.6, 1.6), 2050: (1.1, 1.6, 1.6)},
        'diesel': {2025: None, 2030: (1.0, 1.5, 2.0), 2040: (2.5, 2.5, 2.5), 2050: (2.5, 2.5, 2.5)},
    },
    'NYISO': {
        'grey': {2025: (0.9, 0.9, 2.1), 2030: (1.0, 1.0, 1.0), 2040: (1.2, 1.2, 1.2), 2050: (1.1, 1.1, 1.1)},
        'diesel': {2025: None, 2030: (0.2, 0.7, 1.2), 2040: (1.7, 1.7, 1.7), 2050: (1.7, 1.7, 1.7)},
    },
}
WTP_REGION = {'50Hertz': 'DE', 'TenneT': 'DE', 'CAISO': 'CAISO', 'NYISO': 'NYISO'}

C_CAPEX, C_POWER, C_DELIVERY = '#eb6834', '#4a3aa7', '#9a9893'
C_GREY, C_QUOTA, C_DIESEL = INK, '#1baf7a', '#eda100'
Y_MAX = 7.5


def tech_data(site, year):
    root = 'pareto_runs_2025_deterministic' if year == 2025 else 'pareto_runs_final_v2'
    return json.load(open(os.path.join(DATA, root, f'{site}_{year}', 'run_meta.json')))


def lcoh(site, year, el_ratio):
    """LCOH components [€/kg] for the cheaper electrolyser technology."""
    meta = tech_data(site, year)
    M = meta['plant_capacity_mw']
    pv, price, w = scenario_hours(site, year)
    best = None
    for name, el in meta['tech_data']['Electrolyzer'].items():
        p_el = el_ratio * M
        e_in = np.minimum(pv, p_el)
        energy = (w * e_in).sum()                       # MWh/yr
        kg = energy * el['charge_efficiency'] / LHV
        fixed = (el['capex_meur'] * crf(el['lifetime_years']) + el['fixed_om_per_mw_annual']) * p_el
        vom = el.get('var_om_per_mwh', 0.0) * energy
        power = (w * e_in * price).sum()
        if WTP_REGION[site] == 'DE':
            delivery = CORE_NETWORK_FEE * p_el * el['charge_efficiency'] / kg + CORE_NETWORK_EXIT
        else:
            delivery = US_PIPELINE
        row = dict(area=site, year=year, electrolyser=name, el_mw=p_el,
                   full_load_h=energy / p_el, h2_kt=kg / 1e6,
                   capex_om=(fixed + vom) / kg, electricity=power / kg, delivery=delivery)
        row['plant_gate'] = row['capex_om'] + row['electricity']
        row['delivered'] = row['plant_gate'] + delivery
        if best is None or row['delivered'] < best['delivered']:
            best = row
    return best


def range_marker(ax, x, lo, hi, color, mid=None, label_top=None):
    ax.plot([x, x], [lo, min(hi, Y_MAX)], color=color, lw=2.2, solid_capstyle='butt', zorder=4)
    for v in (lo, min(hi, Y_MAX)):
        ax.plot([x - 0.035, x + 0.035], [v, v], color=color, lw=1.2, zorder=4)
    if mid is not None:
        ax.plot(x, mid, 'o', ms=4, color=color, zorder=5)
    if hi > Y_MAX:
        ax.annotate(f'↑{hi:.0f}', (x, Y_MAX), textcoords='offset points', xytext=(0, 2),
                    ha='center', fontsize=6.5, color=color)


def draw_site(ax, site, rows):
    region = WTP_REGION[site]
    wtp = WTP[region]
    for i, r in enumerate(rows):
        x = i - 0.2
        up, down = 0.0, 0.0
        for key, color, hatch in (('capex_om', C_CAPEX, None), ('electricity', C_POWER, None),
                                  ('delivery', C_DELIVERY, '////')):
            v = r[key]
            bottom = up if v >= 0 else down
            ax.bar(x, v, bottom=bottom, width=0.32, color=color if not hatch else 'white',
                   edgecolor=color, hatch=hatch, linewidth=1.0, zorder=3)
            if v >= 0:
                up += v
            else:
                down += v
        ax.plot([x - 0.19, x + 0.19], [r['plant_gate']] * 2, color=INK, lw=1.0, zorder=5)
        ax.text(x, up + 0.08, f"{r['delivered']:.1f}", ha='center', va='bottom', fontsize=6.5, color=INK)
        year = r['year']
        lo, mid, hi = wtp['grey'][year]
        range_marker(ax, i + 0.08, lo, hi, C_GREY, mid)
        if 'quota' in wtp:
            q_lo, q_hi = wtp['quota'][year]
            range_marker(ax, i + 0.2, mid + q_lo, mid + q_hi, C_QUOTA)
        d = wtp['diesel'][year]
        if d is None:
            ax.text(i + 0.32, 0.1, '<0', ha='center', fontsize=6.5, color=C_DIESEL)
        else:
            range_marker(ax, i + 0.32, d[0], d[2], C_DIESEL, d[1])
    ax.axhline(0, color=MUTED, lw=0.8)
    ax.set_xticks(range(len(rows)))
    ax.set_xticklabels([r['year'] for r in rows])
    ax.set_xlim(-0.55, len(rows) - 0.45)
    ax.set_ylim(min(-0.5, ax.get_ylim()[0]), Y_MAX + 0.5)
    ax.grid(True, axis='y', color=GRID, lw=0.6)
    ax.set_axisbelow(True)
    for side in ('top', 'right'):
        ax.spines[side].set_visible(False)
    flh = np.mean([r['full_load_h'] for r in rows])
    ax.set_title(f'{site} — {rows[-1]["electrolyser"]}, ≈{flh:,.0f} full-load h', loc='left',
                 fontsize=9, color=INK, fontweight='bold')


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--el-ratio', type=float, default=0.5, help='electrolyser MW per MW of PV')
    args = ap.parse_args()

    plt.rcParams.update({'font.size': 9, 'axes.edgecolor': MUTED, 'xtick.color': MUTED,
                         'ytick.color': MUTED, 'axes.labelcolor': INK})
    fig, axes = plt.subplots(2, 2, figsize=(7.2, 6.4), sharey=True)
    table = []
    for ax, site in zip(axes.flat, SITES):
        rows = [lcoh(site, y, args.el_ratio) for y in YEARS]
        table += rows
        draw_site(ax, site, rows)
    for ax in axes[:, 0]:
        ax.set_ylabel('€$_{2025}$ per kg H$_2$')

    handles = [Patch(facecolor=C_CAPEX, label='Electrolyser CAPEX + O&M'),
               Patch(facecolor=C_POWER, label='Electricity (opportunity cost)'),
               Patch(facecolor='white', edgecolor=C_DELIVERY, hatch='////', label='Delivery to industry'),
               Line2D([0], [0], color=INK, lw=1.0, label='Plant-gate LCOH'),
               Line2D([0], [0], color=C_GREY, lw=2.2, marker='o', ms=4, label='WTP: grey H$_2$ (industry)'),
               Line2D([0], [0], color=C_QUOTA, lw=2.2, label='WTP: grey + DE transport-quota credit'),
               Line2D([0], [0], color=C_DIESEL, lw=2.2, marker='o', ms=4, label='WTP: diesel parity at plant gate')]
    fig.legend(handles=handles, loc='lower center', ncol=3, frameon=False, fontsize=7.5,
               bbox_to_anchor=(0.5, 0.0))
    fig.suptitle(f'Green hydrogen cost vs willingness to pay (electrolyser = {args.el_ratio:g} × PV, '
                 'PV-coupled)', x=0.01, ha='left', fontsize=10, color=INK)
    fig.tight_layout(rect=(0, 0.1, 1, 0.97))

    suffix = '' if args.el_ratio == 0.5 else f'_el{args.el_ratio:g}'
    out = os.path.join(FIG_DIR, f'fig_lcoh_vs_wtp{suffix}')
    os.makedirs(FIG_DIR, exist_ok=True)
    fig.savefig(out + '.pdf')
    fig.savefig(out + '.png', dpi=200)
    csv_dir = os.path.join(DATA, 'discussion')
    os.makedirs(csv_dir, exist_ok=True)
    pd.DataFrame(table).round(3).to_csv(os.path.join(csv_dir, f'lcoh_vs_wtp{suffix}.csv'), index=False)
    print(f'saved {out}.pdf / .png and data/discussion/lcoh_vs_wtp{suffix}.csv')


if __name__ == '__main__':
    main()
