"""
Discussion figures: reconvert or sell?

D1  fig_h2_value_per_mwh_<year>: value of one MWh of electricity sent into the
    electrolyser, as a function of the hydrogen price.
      sell:      p_H2 * eta_el / LHV                             (rising line)
      reconvert: eta_el * eta_store * eta_fc * lambda            (flat band,
                 lambda between the P50 and P95 hourly price;
                 marker = value the dispatch run actually realised,
                 reconversion revenue / electrolyser input)
    The crossing is the H2 price above which selling beats reconverting.

D2  fig_price_duration: probability-weighted price-duration curves (2025 and
    the target year) with the reconversion threshold
      lambda* = p_H2 / (LHV * eta_fc) + VOM_fc
    at 2 / 3 / 5 €/kg: reconverting stored H2 only pays in hours above it.

Technologies and efficiencies are those of each site's max-profit design in
pareto_runs_final_v2; prices use the model's weighting (see plot_f6_waterfall).

Usage:
    python plot_discussion_h2_value.py              # 2050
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

from plot_f1_pareto import GRID, INK, MUTED, SITES, YEAR_COLOR
from plot_f6_waterfall import H2_P2P, H2_SALE, LHV, scenario_hours

HERE = os.path.dirname(os.path.abspath(__file__))
DATA = os.path.join(HERE, 'data')
FIG_DIR = os.path.join(HERE, 'paper', 'figures')
H2_PRICES = (2, 3, 5)   # €/kg for the lambda* lines


def design_efficiencies(site, year):
    meta = json.load(open(os.path.join(DATA, 'pareto_runs_final_v2', f'{site}_{year}', 'run_meta.json')))
    d, tech = meta['max_profit_point'], meta['tech_data']
    el = tech['Electrolyzer'][d['Electrolyzer']]
    st = tech['Hydrogen Storage'][d['Hydrogen']]
    fc = tech['Fuel Cell'][d['FuelCell']]
    return dict(eta_el=el['charge_efficiency'],
                eta_st=st['charge_efficiency'] * st['discharge_efficiency'],
                eta_fc=fc['discharge_efficiency'], vom_fc=fc.get('var_om_per_mwh', 0.0),
                el_name=d['Electrolyzer'], fc_name=d['FuelCell'])


def weighted_prices(site, year):
    """Hourly prices and their weights [hours/yr], flattened."""
    _, price, w = scenario_hours(site, year)
    return price.ravel(), np.repeat(w, 24, axis=1).ravel()


def weighted_percentile(values, weights, q):
    order = np.argsort(values)
    cum = np.cumsum(weights[order]) / weights.sum()
    return float(np.interp(q / 100, cum, values[order]))


def realised_reconversion_value(site, year):
    path = os.path.join(DATA, 'h2_dispatch', 'summary_v2.csv')
    if not os.path.exists(path):
        return None
    d = pd.read_csv(path)
    d = d[(d['area'] == site) & (d['year'] == year)]
    if d.empty or d['el_in_mwh'].iloc[0] <= 0:
        return None
    return d['fc_revenue_da'].iloc[0] / d['el_in_mwh'].iloc[0]


def style(ax, title):
    ax.set_title(title, loc='left', fontsize=9, color=INK, fontweight='bold')
    ax.grid(True, color=GRID, lw=0.6)
    ax.set_axisbelow(True)
    for side in ('top', 'right'):
        ax.spines[side].set_visible(False)


# ------------------------------------------------------------------------------
# D1: value per MWh into the electrolyser
# ------------------------------------------------------------------------------

def figure_value(year):
    fig, axes = plt.subplots(2, 2, figsize=(7.2, 6.0), sharex=True)
    p = np.linspace(0, 6, 61)
    for ax, site in zip(axes.flat, SITES):
        e = design_efficiencies(site, year)
        prices, w = weighted_prices(site, year)
        rte = e['eta_el'] * e['eta_st'] * e['eta_fc']
        p50, p95 = (weighted_percentile(prices, w, q) for q in (50, 95))
        band = (rte * p50, rte * p95)
        sell = p * e['eta_el'] / LHV

        ax.axhspan(*band, color=H2_P2P, alpha=0.35, lw=0, zorder=1)
        ax.plot(p, sell, color=H2_SALE, lw=2, zorder=3)
        realised = realised_reconversion_value(site, year)
        if realised is not None:
            ax.axhline(realised, color=H2_P2P, lw=1.4, ls=(0, (3, 2)), zorder=2)
        cross = band[1] * LHV / e['eta_el']   # sell line meets the P95 edge
        ax.plot(cross, band[1], 'o', ms=5, color=INK, zorder=4)
        ax.annotate(f'sell > reconvert\nabove {cross:.1f} €/kg', (cross, band[1]),
                    textcoords='offset points', xytext=(8, 10), fontsize=7, color=INK)
        ax.set_ylim(0, max(sell.max(), band[1]) * 1.05)
        ax.set_xlim(0, 6)
        style(ax, f"{site} — round trip {rte:.0%}")
        ax.text(0.98, 0.04, f"{e['el_name']} + {e['fc_name']}; price P50 {p50:.0f} / P95 {p95:.0f} €/MWh",
                transform=ax.transAxes, ha='right', fontsize=6.5, color=MUTED)
    for ax in axes[:, 0]:
        ax.set_ylabel('Value per MWh into electrolyser [€/MWh]')
    for ax in axes[1, :]:
        ax.set_xlabel('Hydrogen price [€/kg]')
    handles = [Line2D([0], [0], color=H2_SALE, lw=2, label='Sell H$_2$'),
               Patch(facecolor=H2_P2P, alpha=0.35, label='Reconvert, price P50–P95'),
               Line2D([0], [0], color=H2_P2P, lw=1.4, ls=(0, (3, 2)),
                      label='Reconvert, realised in dispatch')]
    fig.legend(handles=handles, loc='lower center', ncol=3, frameon=False, fontsize=8,
               bbox_to_anchor=(0.5, 0.0))
    fig.tight_layout(rect=(0, 0.06, 1, 1))
    return save(fig, f'fig_h2_value_per_mwh_{year}')


# ------------------------------------------------------------------------------
# D2: price-duration curves with the reconversion threshold
# ------------------------------------------------------------------------------

def figure_duration(year):
    fig, axes = plt.subplots(2, 2, figsize=(7.2, 6.0), sharex=True)
    for ax, site in zip(axes.flat, SITES):
        e = design_efficiencies(site, year)
        top = 0
        for y in (2025, year):
            prices, w = weighted_prices(site, y)
            order = np.argsort(prices)[::-1]
            hours = np.concatenate([[0], np.cumsum(w[order])])
            ax.step(hours, np.concatenate([[prices[order][0]], prices[order]]),
                    where='pre', color=YEAR_COLOR[y], lw=1.8, label=str(y))
            top = max(top, prices.max())
        prices, w = weighted_prices(site, year)
        for p in H2_PRICES:
            lam = p / (LHV * e['eta_fc']) + e['vom_fc']
            above = w[prices > lam].sum()
            ax.axhline(lam, color=INK, lw=0.8, ls=(0, (3, 2)))
            ax.text(8760, lam, f' {p} €/kg: λ*={lam:.0f}, {above:.0f} h',
                    va='center', ha='right', fontsize=6.5, color=INK,
                    bbox=dict(facecolor='white', edgecolor='none', pad=0.5))
            top = max(top, lam)
        ax.axhline(0, color=MUTED, lw=0.6)
        ax.set_xlim(0, 8760)
        ax.set_ylim(min(0, ax.get_ylim()[0]), top * 1.08)
        style(ax, f"{site} — {e['fc_name']}, η={e['eta_fc']:.0%}")
    for ax in axes[:, 0]:
        ax.set_ylabel('Day-ahead price [€/MWh]')
    for ax in axes[1, :]:
        ax.set_xlabel('Hours per year at or above price')
    handles = [Line2D([0], [0], color=YEAR_COLOR[y], lw=1.8, label=str(y)) for y in (2025, year)]
    handles.append(Line2D([0], [0], color=INK, lw=0.8, ls=(0, (3, 2)),
                          label='λ*: reconversion breaks even at H$_2$ price'))
    fig.legend(handles=handles, loc='lower center', ncol=3, frameon=False, fontsize=8,
               bbox_to_anchor=(0.5, 0.0))
    fig.tight_layout(rect=(0, 0.06, 1, 1))
    return save(fig, 'fig_price_duration')


def save(fig, name):
    out = os.path.join(FIG_DIR, name)
    os.makedirs(FIG_DIR, exist_ok=True)
    fig.savefig(out + '.pdf')
    fig.savefig(out + '.png', dpi=200)
    plt.close(fig)
    print(f'saved {out}.pdf / .png')


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--year', type=int, default=2050)
    year = ap.parse_args().year
    plt.rcParams.update({'font.size': 9, 'axes.edgecolor': MUTED, 'xtick.color': MUTED,
                         'ytick.color': MUTED, 'axes.labelcolor': INK})
    figure_value(year)
    figure_duration(year)


if __name__ == '__main__':
    main()
