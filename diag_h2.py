"""
Diagnostic: is the seasonal (inter-period) hydrogen machinery actually exercised?

Solves one case at its profit-maximising point (the epsilon-constraint left
non-binding, i.e. the same solve run_pareto.py uses for epsilon_max) and
reports what the hydrogen chain and the battery actually do:
  - annual energy through electrolyser / fuel cell, and their full-load hours
  - the H_inter trajectory across the 365 real calendar days (does the store
    carry energy between days and seasons, or sit flat?)
  - battery throughput in equivalent full cycles

Usage: python diag_h2.py 50Hertz:2050 --tech-data Vsa5 --config config_Vsa5.yaml
"""

import argparse
from collections import defaultdict

import numpy as np
import pandas as pd
from pyomo.environ import value

import run_pareto as R
import build_tech_db_vsa2
from src.loader import (load_combined_scenario_price_data,
                        load_day_to_cluster_mapping,
                        load_technology_data_from_db)
from src.model import build_model

SEASONS = ['Spring', 'Summer', 'Fall', 'Winter']


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('target')
    ap.add_argument('--tech-data', default='Vsa5')
    ap.add_argument('--config', dest='config_path', default='config_Vsa5.yaml')
    ap.add_argument('--data-version', dest='version', default='v2')
    args = ap.parse_args()

    site_key, year = args.target.split(':')
    year = int(year)

    config = R.load_config(args.config_path)
    site = R.site_paths(site_key, args.version)
    M, farm = R.plant_capacity(site['scenario'], site['area'], year)
    db = build_tech_db_vsa2.build(M, config,
                                  source_path=build_tech_db_vsa2.TECH_SOURCES[args.tech_data],
                                  label=f"M{M:g}_{args.tech_data}", verbose=False)

    (e, pi, scen, ld, lu, ldw, cap) = load_combined_scenario_price_data(
        site['scenario'], year=year, area=site['area'])
    tech = load_technology_data_from_db(db, R.retarget_tech_years(config, year))
    gp = config['model_params']['general']
    gp['producer_capacity'] = cap
    for t in ['battery', 'hydrogen', 'electrolyzer', 'fuel_cell']:
        gp[f'{t}_capacity_min'] = gp[f'{t}_capacity_min_ratio'] * cap
        gp[f'{t}_capacity_max'] = gp[f'{t}_capacity_max_ratio'] * cap

    seq, _ = load_day_to_cluster_mapping(site['mapping'], year=year, area=site['area'])
    pi, _ = R.corrected_pi(pi, site['scenario'], site['area'], year, seq)
    m = build_model(e, pi, scen, tech, config, ld, lu, ldw, seq)

    solver = R.make_solver('gurobi_ampl')
    res = solver.solve(m, tee=False)
    print(f"\nsolve: {res.solver.termination_condition}")

    snap = R.snapshot(m)
    net_profit = value(m.objective) - value(m.augmentation_weight) * value(m.s_slack)
    print(f"  net profit   : {net_profit/1e6:,.3f} M EUR/yr   (annualised CAPEX {value(m.Ccapex)/1e6:,.3f} M EUR/yr)")
    print(f"\n=== {site_key} {year} ({farm}, {M:g} MW), {args.tech_data} / {args.version} ===")
    print(f"  battery      : {snap['Battery']} {snap['battery_capacity_mwh']:,.0f} MWh "
          f"({snap['battery_power_mw']:,.0f} MW)")
    print(f"  H2 store     : {snap['Hydrogen']} {snap['h2_capacity_mwh']:,.0f} MWh")
    print(f"  electrolyser : {snap['Electrolyzer']} {snap['el_capacity_mw']:,.0f} MW")
    print(f"  fuel cell    : {snap['FuelCell']} {snap['fc_capacity_mw']:,.0f} MW")

    # -- annual energy flows (same annualisation the objective uses: pi-weighted x 365)
    def annual(var, index_sets):
        return sum(value(m.pi[t, w]) * sum(value(var[i, t, w]) for i in index_sets)
                   for t in m.t for w in m.w) * 365

    el_in = annual(m.z_el_in, list(m.electrolyzer_options))
    fc_out = annual(m.z_fc_out, list(m.fuel_cell_options))
    h2_prod = annual(m.z_produced, list(m.hydrogen_options))
    h2_used = annual(m.z_used, list(m.hydrogen_options))
    batt_dis = sum(value(m.pi[t, w]) * value(m.Edischarge[t, w])
                   for t in m.t for w in m.w) * 365

    print("\n=== annual energy flows ===")
    print(f"  electrolyser input : {el_in:12,.0f} MWh/yr", end='')
    print(f"   -> {el_in / snap['el_capacity_mw']:7,.0f} full-load hours"
          if snap['el_capacity_mw'] else "")
    print(f"  H2 produced        : {h2_prod:12,.0f} MWh/yr")
    print(f"  H2 withdrawn       : {h2_used:12,.0f} MWh/yr")
    print(f"  fuel cell output   : {fc_out:12,.0f} MWh/yr", end='')
    print(f"   -> {fc_out / snap['fc_capacity_mw']:7,.0f} full-load hours"
          if snap['fc_capacity_mw'] else "")
    print(f"  battery discharge  : {batt_dis:12,.0f} MWh/yr", end='')
    print(f"   -> {batt_dis / snap['battery_capacity_mwh']:7,.0f} equivalent full cycles"
          if snap['battery_capacity_mwh'] else "")

    # -- inter-period trajectory across the 365 real days
    H_bar = value(m.H_bar)
    print(f"\n=== inter-period H2 level across the 365 real calendar days (H_bar = {H_bar:,.1f} MWh) ===")
    season_of_day = [SEASONS[seq[d] // 3] for d in range(len(seq))]
    for w in list(m.w):
        levels = np.array([value(m.H_inter[d, w]) for d in m.real_days])
        rng = levels.max() - levels.min()
        print(f"  scenario {w}: min {levels.min():10,.2f} | max {levels.max():10,.2f} | "
              f"range {rng:10,.2f} MWh = {(rng / H_bar * 100 if H_bar else 0):5.2f}% of the store")
        if rng > 1e-6:
            by_season = defaultdict(list)
            for d, lv in enumerate(levels):
                by_season[season_of_day[d]].append(lv)
            print("             seasonal means: " + "  ".join(
                f"{s} {np.mean(by_season[s]):,.1f}" for s in SEASONS if s in by_season))
    # intra-day swing on the representative days
    intraday = max(abs(value(m.Hstored[t, w])) for t in m.t for w in m.w)
    print(f"\n  largest intra-day H2 swing on any representative day: {intraday:,.3f} MWh")


if __name__ == '__main__':
    main()
