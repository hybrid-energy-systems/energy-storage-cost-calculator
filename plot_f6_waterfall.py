"""
F6: profit bridge at the max-profit design, from the PV plant alone to a
plant that sells its hydrogen instead of reconverting it.

Bars per site (target year), all in €/kW_PV·yr:
    PV only                    Pi_PV (no-storage runs, no curtailment)
    + Battery                  residual, so the bridge closes on the model
    + Mandated H2 chain (P2P)  H2 market value (run_h2_dispatch.py) - fixed cost
    = Plant as modelled        max_profit of the Pareto run
    Swap to H2 sales           ex-post estimate: electrolyser at the same size
                               runs on PV whenever available, H2 sold at p_H2,
                               electricity valued at the day-ahead price;
                               the reconversion unit is not built
    = Plant selling H2

Inputs that are not available yet are replaced by provisional values and drawn
hatched:
    Pi_PV          -> perfect-foresight day-ahead revenue (only if the PV-only
                      runs, data/pareto_runs_pvonly_*, are missing)
    H2 market value -> 0, i.e. the H2 step is its full fixed cost (upper bound
                      on the loss); the battery step absorbs the difference

Usage:
    python plot_f6_waterfall.py                  # 2050, 3 €/kg
    python plot_f6_waterfall.py --h2-price 5
"""

import argparse
import glob
import json
import os

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.patches import Patch
import numpy as np
import pandas as pd

from plot_f1_pareto import GRID, INK, MUTED, SITES, load_pv_only
from plot_f2_capex_split import crf

HERE = os.path.dirname(os.path.abspath(__file__))
DATA = os.path.join(HERE, 'data')
FIG_DIR = os.path.join(HERE, 'paper', 'figures')

LHV = 0.033333   # MWh per kg H2
SEASONS = ['Spring', 'Summer', 'Fall', 'Winter']   # run_pareto.SEASON_NAMES order
SITE_FILES = {   # scenario / mapping stems, as in run_pareto.SITES
    '50Hertz': ('results_de_v2', 'DE_50HZ_weesow'),
    'TenneT': ('results_de_v2', 'DE_TTG_schornhof'),
    'CAISO': ('results_usa_v2', 'US_CAISO_solarstar'),
    'NYISO': ('results_usa_v2', 'US_NYISO_cider'),
}
TOTAL, BATTERY, H2_P2P, H2_SALE = '#9a9893', '#2a78d6', '#eda100', '#1baf7a'


# ------------------------------------------------------------------------------
# Inputs
# ------------------------------------------------------------------------------

def scenario_hours(site, year):
    """PV [MW], day-ahead price [€/MWh] and annual weight [days/yr] per row,
    weighted like run_pareto.corrected_pi (cluster shares from the day mapping)."""
    folder, stem = SITE_FILES[site]
    tag = '2025_deterministic' if year == 2025 else '2030-2050_actual'
    df = pd.read_csv(os.path.join(DATA, folder, f'dataset_{stem}_{tag}.csv'))
    mp = pd.read_csv(os.path.join(DATA, folder, f'day_to_cluster_mapping_{stem}_{tag}.csv'))
    area_col = 'Area' if 'Area' in df.columns else 'TSO'
    df = df[(df['Year'] == year) & (df[area_col] == site)]
    mp = mp[(mp['Year'] == year) & (mp['Area'] == site)] if 'Year' in mp.columns else mp
    share = mp.groupby(['Season', 'Cluster']).size() / mp.groupby('Season').size()
    w = [365 * r['Season_Prob'] * r['Scenario_Prob'] * share.get((r['Season'], r['Cluster']), 0)
         for _, r in df.iterrows()]
    pv = df[[f'PV_Hour_{h}' for h in range(24)]].to_numpy()
    price = df[[f'Price_Hour_{h}' for h in range(24)]].to_numpy()
    return pv, price, np.array(w)[:, None]


def fixed_costs(design, tech):
    """Annualised CAPEX + fixed O&M [€/yr] of electrolyser, H2 store, reconversion."""
    el = tech['Electrolyzer'][design['Electrolyzer']]
    st = tech['Hydrogen Storage'][design['Hydrogen']]
    fc = tech['Fuel Cell'][design['FuelCell']]
    return dict(
        el=(el['capex_meur'] * crf(el['lifetime_years']) + el['fixed_om_per_mw_annual'])
        * design['el_capacity_mw'],
        store=(st['c_cap_normalized'] * crf(st['lifetime_years']) + st['c_fom_normalized'])
        * design['h2_capacity_mwh'],
        fc=(fc['capex_meur'] * crf(fc['lifetime_years']) + fc['fixed_om_per_mw_annual'])
        * design['fc_capacity_mw'],
    )


def sale_business(site, year, design, tech, h2_price):
    """PV-coupled electrolyser selling H2: revenue - electricity opportunity cost - VOM."""
    pv, price, w = scenario_hours(site, year)
    el = tech['Electrolyzer'][design['Electrolyzer']]
    e_in = np.minimum(pv, design['el_capacity_mw'])
    kg = (w * e_in).sum() * el['charge_efficiency'] / LHV
    power_cost = (w * e_in * price).sum()
    vom = el.get('var_om_per_mwh', 0) * (w * e_in).sum()
    return h2_price * kg - power_cost - vom, kg


def load_site(site, year, h2_price):
    meta_path = os.path.join(DATA, 'pareto_runs_final_v2' if year != 2025
                             else 'pareto_runs_2025_deterministic', f'{site}_{year}', 'run_meta.json')
    if not os.path.exists(meta_path):
        return None
    meta = json.load(open(meta_path))
    design, tech = meta['max_profit_point'], meta['tech_data']
    kw = meta['plant_capacity_mw'] * 1e3
    fixed = fixed_costs(design, tech)
    c_h2 = sum(fixed.values())

    pv_ref = load_pv_only()   # model PV-only runs (no curtailment), as in F1
    if pv_ref is not None and (site, year) in pv_ref.index:
        pi_pv, pv_estimated = pv_ref.loc[(site, year), 'no_curt'], False
    else:
        pv_mw, price, w = scenario_hours(site, year)
        pi_pv, pv_estimated = (w * pv_mw * price).sum(), True

    disp_path = os.path.join(DATA, 'h2_dispatch', 'summary_v2.csv')
    r_h2, h2_estimated = 0.0, True
    if os.path.exists(disp_path):
        d = pd.read_csv(disp_path)
        d = d[(d['area'] == site) & (d['year'] == year)]
        if not d.empty and 'h2_market_value' in d:
            r_h2, h2_estimated = d['h2_market_value'].iloc[0], False

    sale_net, kg = sale_business(site, year, design, tech, h2_price)
    p2p_step = r_h2 - c_h2
    sale_step = (sale_net - fixed['el'] - fixed['store']) - p2p_step
    np_model = meta['max_profit']
    steps = dict(
        pv=pi_pv, battery=np_model - pi_pv - p2p_step, p2p=p2p_step, model=np_model,
        sale=sale_step, final=np_model + sale_step)
    sens = {p: np_model + (sale_business(site, year, design, tech, p)[0]
                           - fixed['el'] - fixed['store']) - p2p_step for p in (2, 5)}
    return dict(steps={k: v / kw for k, v in steps.items()}, sens={p: v / kw for p, v in sens.items()},
                pv_estimated=pv_estimated, h2_estimated=h2_estimated,
                missing_money_per_kw_fc=(c_h2 - r_h2) / (design['fc_capacity_mw'] * 1e3),
                kt_h2=kg / 1e6, design=design)


# ------------------------------------------------------------------------------
# Drawing
# ------------------------------------------------------------------------------

def draw(ax, s, h2_price):
    st = s['steps']
    bars = [  # (label, bottom, height, color, hatched)
        ('PV\nonly', 0, st['pv'], TOTAL, s['pv_estimated']),
        ('Battery', st['pv'], st['battery'], BATTERY, s['pv_estimated'] or s['h2_estimated']),
        ('H$_2$\nP2P', st['pv'] + st['battery'], st['p2p'], H2_P2P, s['h2_estimated']),
        ('As\nmodelled', 0, st['model'], TOTAL, False),
        (f'Sell H$_2$\n{h2_price:g} €/kg', st['model'], st['sale'], H2_SALE, s['h2_estimated']),
        ('Selling\nH$_2$', 0, st['final'], TOTAL, False),
    ]
    for i, (label, bottom, height, color, hatched) in enumerate(bars):
        ax.bar(i, height, bottom=bottom, width=0.62, color=color if not hatched else 'white',
               edgecolor=color, hatch='////' if hatched else None, linewidth=1.2, zorder=2)
        top = bottom + max(height, 0)
        text = f'{height:+.0f}' if i in (1, 2, 4) else f'{height:.0f}'
        ax.text(i, top + 0.012 * ax_span(st), text.replace('-', '−'),
                ha='center', va='bottom', fontsize=7.5, color=INK)
        if i < len(bars) - 1:   # connector to the next bar
            level = bottom + height
            ax.plot([i + 0.31, i + 0.69], [level, level], color=MUTED, lw=0.7, zorder=1)
    # H2-price sensitivity on the final bar
    for p, v in s['sens'].items():   # short ticks beside the final bar, clear of its label
        ax.plot([5.33, 5.5], [v, v], color=INK, lw=1.0, zorder=3)
        ax.text(5.54, v, f'{p} €/kg', va='center', fontsize=6.5, color=MUTED)
    ax.set_xticks(range(len(bars)))
    ax.set_xticklabels([b[0] for b in bars], fontsize=7)
    ax.axhline(0, color=MUTED, lw=0.8)


def ax_span(st):
    vals = [st['pv'], st['model'], st['final'], st['pv'] + st['battery']]
    return max(vals) - min(0, min(vals))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--year', type=int, default=2050)
    ap.add_argument('--h2-price', type=float, default=3.0, help='€/kg')
    args = ap.parse_args()

    plt.rcParams.update({'font.size': 9, 'axes.edgecolor': MUTED, 'xtick.color': MUTED,
                         'ytick.color': MUTED, 'axes.labelcolor': INK})
    fig, axes = plt.subplots(2, 2, figsize=(7.2, 6.6))
    provisional = set()
    for ax, site in zip(axes.flat, SITES):
        s = load_site(site, args.year, args.h2_price)
        ax.set_title(site, loc='left', fontsize=10, color=INK, fontweight='bold')
        for side in ('top', 'right'):
            ax.spines[side].set_visible(False)
        if s is None:
            ax.text(0.5, 0.5, 'runs pending', transform=ax.transAxes, ha='center', color=MUTED)
            ax.set_xticks([]); ax.set_yticks([])
            continue
        draw(ax, s, args.h2_price)
        ax.grid(True, axis='y', color=GRID, lw=0.6)
        ax.set_axisbelow(True)
        lo, hi = ax.get_ylim()
        ax.set_ylim(min(lo, 0), hi * 1.32)   # headroom for the panel note
        ax.set_xlim(-0.5, 6.25)
        mm = s['missing_money_per_kw_fc']
        ax.text(0.02, 0.97, f"P2P missing money {'≤ ' if s['h2_estimated'] else ''}{mm:,.0f} €/kW$_{{FC}}$·yr\n"
                f"H$_2$ sold: {s['kt_h2']:.1f} kt/yr",
                transform=ax.transAxes, va='top', fontsize=7, color=INK)
        if s['pv_estimated']:
            provisional.add('PV only = perfect-foresight day-ahead revenue (PV-only run missing)')
        if s['h2_estimated']:
            provisional.add('H$_2$ chain market revenue set to 0, i.e. full fixed cost '
                            '(run_h2_dispatch.py pending)')
    for ax in axes[:, 0]:
        ax.set_ylabel('€/kW$_{PV}$·yr')

    handles = [Patch(facecolor=TOTAL, label='Total'), Patch(facecolor=BATTERY, label='Battery'),
               Patch(facecolor=H2_P2P, label='H$_2$ chain, power-to-power'),
               Patch(facecolor=H2_SALE, label='Swap P2P for H$_2$ sales at plant gate (ex-post estimate)'),
               ]
    if provisional:
        handles.append(Patch(facecolor='white', edgecolor=MUTED, hatch='////', label='Provisional'))
    fig.legend(handles=handles, loc='lower center', ncol=3, frameon=False, fontsize=7.5,
               bbox_to_anchor=(0.5, 0.04))
    fig.suptitle(f'Profit bridge at the max-profit design, {args.year}', x=0.01, ha='left',
                 fontsize=10, color=INK)
    fig.tight_layout(rect=(0, 0.13, 1, 0.97))
    if provisional:
        fig.text(0.01, 0.008, 'Provisional: ' + '; '.join(sorted(provisional)) + '.',
                 fontsize=6.3, color=MUTED, wrap=True)

    suffix = '' if args.h2_price == 3 else f'_h2_{args.h2_price:g}'
    out = os.path.join(FIG_DIR, f'fig_profit_bridge_{args.year}{suffix}')
    os.makedirs(FIG_DIR, exist_ok=True)
    fig.savefig(out + '.pdf')
    fig.savefig(out + '.png', dpi=200)
    print(f'saved {out}.pdf / .png' + (' (provisional inputs)' if provisional else ''))


if __name__ == '__main__':
    main()
