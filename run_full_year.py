"""
Full-year check of the representative-day approximation.

The 2050 designs of the robustness batch (data/robustness/results.csv) are
fixed, and only their operation is re-optimised over a full year of 8,760
hours, deterministically and with perfect foresight. The same operation model
is solved on three input years, so differences come from the time
representation alone:

  A  rep_model   the model's own calendar (2023 weather days, day_to_cluster
                 mapping of the 2030-2050 dataset), each day replaced by the
                 probability-weighted mean of its cluster's scenarios
  B  rep_2025    the 2025 calendar (the same clustering's day map,
                 data/dataset_v2/<region>/mapping/day_cluster_map_<site>_2050.csv),
                 each day replaced by its cluster mean
  C  hourly_2025 the true 2025 hours: 2025 PV projected to 2050 with
                 generation.project_to_year and observed 2025 day-ahead prices
                 projected to 2050 with prices.project_prices (the dataset
                 builder's own functions and coefficients), converted to EUR

C versus B isolates the effect of representative days; B versus A the choice
of mapped weather year. The stochastic dataset's scenario means reproduce the
deterministic cluster table, so the cluster means are taken from it.

Operation model (rules of src/model.py): day-ahead market only (no forecast
errors under perfect foresight), grid limit 1.5 x PV in both directions, PV
curtailment allowed, battery returning to 10 % at the end of every day (as in
the main model; --battery-continuous carries it across days instead), hydrogen
store carried through the year within 10-90 % of capacity and back to its
50 % start at the end, store rate limits, conversion efficiencies, variable
O&M, and binaries that forbid simultaneous charging and discharging.

Results: data/full_year/results.csv (one row per site, design and input year).

Usage:
    python run_full_year.py all                          # 4 sites, designs ref_forced and h2_forced
    python run_full_year.py 50Hertz --inputs rep_model   # validation only
    python run_full_year.py all --check-inputs           # input diagnostics, no solve
"""

import argparse
import copy
import json
import os
import sys
import time

import numpy as np
import pandas as pd
from pyomo.environ import (Binary, ConcreteModel, Constraint, NonNegativeReals, Objective, RangeSet,
                           Suffix, Var, maximize, value)

import run_pv_only as P
from src.loader import load_technology_data_from_db
from dataset_builder import common as DBC, generation as DBG, prices as DBP, run_all as DBR

R = P.R
HERE = P.HERE
OUT_DIR = os.path.join(HERE, 'data', 'full_year')
ROBUSTNESS = os.path.join(HERE, 'data', 'robustness', 'results.csv')
YEAR, BASE_YEAR = 2050, 2025
INPUTS = ['rep_model', 'rep_2025', 'hourly_2025']
DESIGNS = ['ref_forced', 'h2_forced']
SITES = {   # area -> (dataset_builder region, site id, folder of the combined dataset)
    '50Hertz': ('DE', 'DE_50HZ_weesow', 'results_de_v2'),
    'TenneT': ('DE', 'DE_TTG_schornhof', 'results_de_v2'),
    'CAISO': ('US', 'US_CAISO_solarstar', 'results_usa_v2'),
    'NYISO': ('US', 'US_NYISO_cider', 'results_usa_v2'),
}
HOURS = [f'{{}}_Hour_{h}' for h in range(24)]
MIP_GAP, TIME_LIMIT = 1e-4, 900


# ------------------------------------------------------------------------------
# Inputs
# ------------------------------------------------------------------------------

def cluster_means(area):
    """Probability-weighted mean PV [MW] and day-ahead price [EUR/MWh] per (season, cluster)."""
    _, stem, folder = SITES[area]
    df = pd.read_csv(os.path.join(HERE, 'data', folder, f'dataset_{stem}_2030-2050_actual.csv'))
    df = df[(df['Year'] == YEAR) & (df['Area'] == area)]
    out = {}
    for (s, c), g in df.groupby(['Season', 'Cluster']):
        w = g['Scenario_Prob'].to_numpy()[:, None] / g['Scenario_Prob'].sum()
        out[(s, int(c))] = ((w * g[[h.format('PV') for h in HOURS]].to_numpy()).sum(axis=0),
                            (w * g[[h.format('Price') for h in HOURS]].to_numpy()).sum(axis=0))
    return out


def rep_year(area, calendar):
    """365 x 24 PV and price arrays, each calendar day replaced by its cluster mean."""
    region, stem, folder = SITES[area]
    if calendar == 'rep_model':
        m = pd.read_csv(os.path.join(HERE, 'data', folder,
                                     f'day_to_cluster_mapping_{stem}_2030-2050_actual.csv'))
        m = m[(m['Year'] == YEAR) & (m['Area'] == area)]
    else:
        m = pd.read_csv(os.path.join(HERE, 'data', 'dataset_v2', region, 'mapping',
                                     f'day_cluster_map_{stem}_{YEAR}.csv'))
        m = m[pd.to_datetime(m['Date']).dt.year == BASE_YEAR]
    m = m.assign(Date=pd.to_datetime(m['Date'])).set_index('Date').sort_index()
    days = pd.date_range(f'{m.index[0].year}-01-01', periods=365, freq='D')
    m = m.reindex(days)
    filled = int(m['Cluster'].isna().sum())
    m = m.ffill().bfill()   # a day lost to the local-standard shift takes its neighbour's cluster
    means = cluster_means(area)
    pv = np.vstack([means[(s, int(c))][0] for s, c in zip(m['Season'], m['Cluster'])])
    price = np.vstack([means[(s, int(c))][1] for s, c in zip(m['Season'], m['Cluster'])])
    return pv.ravel(), price.ravel(), m['Season'].repeat(24).to_numpy(), filled


def hourly_year(area, seasons):
    """True 2025 hours projected to 2050, with the dataset builder's own functions."""
    region_key, stem, _ = SITES[area]
    cfg = DBC.load_config()
    proj = cfg['projection']
    hit = [(rk, rg, st) for rk, rg, st in DBC.iter_sites(cfg) if st['id'] == stem]
    if not hit:
        raise KeyError(f'site {stem} not in dataset_builder/config/sites.yaml')
    rk, region, site = hit[0]
    sim = pd.read_csv(os.path.join(HERE, 'data', 'dataset_v2', region_key, 'hourly',
                                   f'{stem}_hourly_ac_mw_2015_2025.csv'), index_col='Time', parse_dates=True)
    projected = DBG.project_to_year(sim, site, rk, YEAR, proj['generation'])
    base = DBR.fetch_base_prices(rk, region, site, BASE_YEAR, use_cache=True)['da']
    mkey = DBR.market_key(site)
    pv_cf = projected['cf'].loc[str(BASE_YEAR)]
    da = DBP.project_prices(base, pv_cf, mkey, YEAR, BASE_YEAR, proj['prices'])
    fx_cfg = proj['prices'].get('currency', {})
    fx = fx_cfg['to_target'][mkey] if fx_cfg.get('enabled') else 1.0
    idx = pd.date_range(f'{BASE_YEAR}-01-01', periods=8760, freq='h')
    pv = projected['p_ac_mw'].reindex(idx)
    price = (da * fx).reindex(idx)
    gaps = int(pv.isna().sum() + price.isna().sum())
    pv, price = pv.interpolate().bfill().ffill(), price.interpolate().bfill().ffill()
    return pv.to_numpy(), price.to_numpy(), seasons, gaps


def load_inputs(area):
    out = {}
    for name in ('rep_model', 'rep_2025'):
        pv, price, seasons, filled = rep_year(area, name)
        out[name] = dict(pv=pv, price=price, season=seasons, filled=filled)
    pv, price, seasons, gaps = hourly_year(area, out['rep_2025']['season'])
    out['hourly_2025'] = dict(pv=pv, price=price, season=seasons, filled=gaps)
    return out


# ------------------------------------------------------------------------------
# Operation model
# ------------------------------------------------------------------------------

def technology(area, design):
    """2050 parameters of the design's technologies, from the same Vsa5 database."""
    M = design['plant_capacity_mw']
    config = R.load_config(os.path.join(P.CODE_ROOT, 'config_Vsa5_kin.yaml'))
    db = P.tech_db_path(M, 'Vsa5')
    tech = load_technology_data_from_db(db, R.retarget_tech_years(config, YEAR))
    def pick(comp, key):
        name = design.get(key)
        return tech[comp][name] if isinstance(name, str) and name != 'None' else None
    return dict(battery=pick('Battery', 'Battery'), store=pick('Hydrogen Storage', 'Hydrogen'),
                el=pick('Electrolyzer', 'Electrolyzer'), fc=pick('Fuel Cell', 'FuelCell'))


def build(pv, price, design, tech, battery_continuous=False):
    T = len(pv)
    G = 1.5 * design['plant_capacity_mw']
    E = design['battery_capacity_mwh'] if tech['battery'] else 0.0
    H = design['h2_capacity_mwh'] if tech['store'] else 0.0
    Pel = design['el_capacity_mw'] if tech['el'] else 0.0
    Pfc = design['fc_capacity_mw'] if tech['fc'] else 0.0
    b, s, el, fc = tech['battery'], tech['store'], tech['el'], tech['fc']

    m = ConcreteModel()
    m.t = RangeSet(0, T - 1)
    m.eD = Var(m.t, bounds=(-G, G))
    m.curt = Var(m.t, domain=NonNegativeReals, bounds=lambda m, t: (0, pv[t]))
    m.ch = Var(m.t, domain=NonNegativeReals)
    m.dis = Var(m.t, domain=NonNegativeReals)
    m.soc = Var(m.t, bounds=(0.1 * E, 0.9 * E))
    m.yb = Var(m.t, domain=Binary)
    m.el = Var(m.t, bounds=(0, Pel))
    m.fc = Var(m.t, bounds=(0, Pfc))
    m.lev = Var(m.t, bounds=(0.1 * H, 0.9 * H))
    m.yh = Var(m.t, domain=Binary)

    m.balance = Constraint(m.t, rule=lambda m, t: m.eD[t] == pv[t] - m.curt[t] - m.ch[t] + m.dis[t]
                           - m.el[t] + m.fc[t])
    if b:
        eta_c, eta_d = b['charge_efficiency'], b['discharge_efficiency']
        m.ch_max = Constraint(m.t, rule=lambda m, t: m.ch[t] <= b['gamma_ch'] * E * m.yb[t])
        m.dis_max = Constraint(m.t, rule=lambda m, t: m.dis[t] <= b['gamma_dis'] * E * (1 - m.yb[t]))

        def soc_rule(m, t):
            start = t % 24 == 0 if not battery_continuous else t == 0
            prev = 0.1 * E if start else m.soc[t - 1]
            return m.soc[t] == prev + eta_c * m.ch[t] - m.dis[t] / eta_d
        m.soc_dyn = Constraint(m.t, rule=soc_rule)
        last = [t for t in m.t if t % 24 == 23] if not battery_continuous else [T - 1]
        m.soc_close = Constraint(last, rule=lambda m, t: m.soc[t] == 0.1 * E)
    else:
        for v in (m.ch, m.dis, m.yb):
            for t in m.t:
                v[t].fix(0)
        for t in m.t:
            m.soc[t].fix(0)
    if s and el and fc:
        eta_el, eta_fc = el['charge_efficiency'], fc['discharge_efficiency']
        eta_hc, eta_hd = s['charge_efficiency'], s['discharge_efficiency']
        prod = lambda m, t: eta_el * m.el[t]          # H2 into the store [MWh/h, LHV]
        used = lambda m, t: m.fc[t] / eta_fc          # H2 out of the store
        m.lev_dyn = Constraint(m.t, rule=lambda m, t: m.lev[t] == (0.5 * H if t == 0 else m.lev[t - 1])
                               + eta_hc * prod(m, t) - used(m, t) / eta_hd)
        m.lev_close = Constraint(expr=m.lev[T - 1] == 0.5 * H)
        m.prod_rate = Constraint(m.t, rule=lambda m, t: prod(m, t) <= s['gamma_ch'] * H)
        m.used_rate = Constraint(m.t, rule=lambda m, t: used(m, t) <= s['gamma_dis'] * H)
        m.prod_excl = Constraint(m.t, rule=lambda m, t: prod(m, t) <= eta_el * Pel * m.yh[t])
        m.used_excl = Constraint(m.t, rule=lambda m, t: used(m, t) <= Pfc / eta_fc * (1 - m.yh[t]))
    else:
        for v in (m.el, m.fc, m.yh, m.lev):
            for t in m.t:
                v[t].fix(0)

    vom_b = b['var_om_per_mwh'] if b else 0.0
    vom_s = s['var_om_per_mwh'] if s else 0.0
    vom_el = el.get('var_om_per_mwh', 0.0) if el else 0.0
    vom_fc = fc.get('var_om_per_mwh', 0.0) if fc else 0.0
    eta_fc = fc['discharge_efficiency'] if fc else 1.0
    m.objective = Objective(sense=maximize, expr=sum(
        price[t] * m.eD[t] - vom_b * m.dis[t] - vom_s * m.fc[t] / eta_fc - vom_el * m.el[t] - vom_fc * m.fc[t]
        for t in m.t))
    m._vom = dict(battery=vom_b, store=vom_s, el=vom_el, fc=vom_fc, eta_fc=eta_fc)
    return m


def summarise(m, pv, price, seasons, design):
    T = len(pv)
    get = lambda v: np.array([value(v[t]) for t in range(T)])
    eD, curt, ch, dis, el, fc, lev = (get(m.eD), get(m.curt), get(m.ch), get(m.dis), get(m.el),
                                      get(m.fc), get(m.lev))
    vom = m._vom
    h2_vom = (vom['store'] / vom['eta_fc'] + vom['fc']) * fc.sum() + vom['el'] * el.sum()
    h2_value = float(price @ (fc - el)) - h2_vom
    c_fix = design.get('chain_fixed_cost', np.nan)
    cold = np.isin(seasons, ['Fall', 'Winter'])
    days = lev.reshape(-1, 24)
    return dict(
        operating_profit=value(m.objective),
        pv_mwh=float(pv.sum()), curtailed_mwh=float(curt.sum()), price_mean=float(price.mean()),
        hours_negative=int((price < 0).sum()), price_p95=float(np.percentile(price, 95)),
        pv_value=float(price @ (pv - curt)),
        battery_value=float(price @ (dis - ch)),   # day-ahead value, as the main model reports it
        battery_cycles=float(dis.sum() / design['battery_capacity_mwh']) if design['battery_capacity_mwh'] else 0.0,
        h2_value=h2_value, h2_recovery=h2_value / c_fix if c_fix and c_fix > 0 else None,
        el_flh=float(el.sum() / design['el_capacity_mw']) if design['el_capacity_mw'] else 0.0,
        fc_flh=float(fc.sum() / design['fc_capacity_mw']) if design['fc_capacity_mw'] else 0.0,
        fc_out_mwh=float(fc.sum()),
        fc_share_fall_winter=float(fc[cold].sum() / fc.sum()) if fc.sum() > 0 else None,
        h2_level_range_mwh=float(lev.max() - lev.min()),
        h2_daily_mean_range_mwh=float(days.mean(axis=1).max() - days.mean(axis=1).min()),
    )


# ------------------------------------------------------------------------------
# Sizing mode: the full-year model chooses the hydrogen sizes
# ------------------------------------------------------------------------------

STORES = {   # name -> (technology, rate limit removed, variable O&M override [EUR/MWh withdrawn])
    'tanks': ('Compressed H2 tanks', False, None),
    'cavern': ('Salt cavern', False, None),
    'cavern_fast': ('Salt cavern', True, None),
    'cavern_novom': ('Salt cavern', False, 0.0),        # checks the 1 %-of-capex withdrawal cost
    'cavern_fast_novom': ('Salt cavern', True, 0.0),
}
DEFAULT_STORES = ['tanks', 'cavern', 'cavern_fast']
BATTERY_MODES = ['none', 'fixed']
CAVERN_MIN, CAVERN_MAX = 3300.0, 150000.0          # config technology_capacity_bounds
SIZING_GAP, SIZING_TIME_LIMIT = 1e-3, 900


def crf(n, r):
    return r * (1 + r) ** n / ((1 + r) ** n - 1)


def scale_seasons(price, seasons, k):
    """Fig. 4 stretch: each season's mean moves (k - 1) times its distance from the annual
    mean; every hour keeps its deviation from its season mean, so daily shapes and spikes stay."""
    if k == 1:
        return price
    s = pd.Series(price)
    return (s + (k - 1) * (s.groupby(seasons).transform('mean') - s.mean())).to_numpy()


def all_technology(M):
    config = R.load_config(os.path.join(P.CODE_ROOT, 'config_Vsa5_kin.yaml'))
    db = P.tech_db_path(M, 'Vsa5')
    return load_technology_data_from_db(db, R.retarget_tech_years(config, YEAR)), config


def build_sizing(pv, price, M, gp, tech, el_name, fc_name, store_name, fast, E, batt_name,
                 with_h2=True, battery_continuous=False, store_vom=None, no_import=False):
    """Operation over the year plus the hydrogen sizes (store, electrolyser, reconversion) as
    decisions, paying their annualised capital and fixed O&M; technologies are fixed, there are
    no minimum sizes except the cavern's, and the battery is fixed (E MWh, or none).
    no_import: no grid electricity into the plant in any hour (sales eD >= 0), as
    run_pareto.forbid_import does in the main model (the EEG 2023 s. 39o configuration)."""
    T = len(pv)
    G = 1.5 * M
    r = gp['discount_rate']
    s = tech['Hydrogen Storage'][store_name]
    el, fc = tech['Electrolyzer'][el_name], tech['Fuel Cell'][fc_name]
    b = tech['Battery'][batt_name] if E > 0 else None
    cavern = store_name == STORES['cavern'][0]
    h_max = CAVERN_MAX if cavern else gp['hydrogen_capacity_max_ratio'] * M
    p_max = min(gp['electrolyzer_capacity_max_ratio'], gp['fuel_cell_capacity_max_ratio']) * M
    eta_el, eta_fc = el['charge_efficiency'], fc['discharge_efficiency']
    eta_hc, eta_hd = s['charge_efficiency'], s['discharge_efficiency']
    ann = dict(store=s['c_cap_normalized'] * crf(s['lifetime_years'], r) + s['c_fom_normalized'],
               el=el['capex_meur'] * crf(el['lifetime_years'], r) + el['fixed_om_per_mw_annual'],
               fc=fc['capex_meur'] * crf(fc['lifetime_years'], r) + fc['fixed_om_per_mw_annual'])
    vom = dict(battery=b['var_om_per_mwh'] if b else 0.0,
               store=s['var_om_per_mwh'] if store_vom is None else store_vom,
               el=el.get('var_om_per_mwh', 0.0), fc=fc.get('var_om_per_mwh', 0.0), eta_fc=eta_fc)

    m = ConcreteModel()
    m.t = RangeSet(0, T - 1)
    m.eD = Var(m.t, bounds=(0 if no_import else -G, G))
    m.curt = Var(m.t, domain=NonNegativeReals, bounds=lambda m, t: (0, pv[t]))
    m.ch = Var(m.t, domain=NonNegativeReals)
    m.dis = Var(m.t, domain=NonNegativeReals)
    m.soc = Var(m.t, bounds=(0.1 * E, 0.9 * E))
    m.yb = Var(m.t, domain=Binary)
    m.H = Var(bounds=(0, h_max))
    m.Pel = Var(bounds=(0, p_max))
    m.Pfc = Var(bounds=(0, p_max))
    m.el = Var(m.t, domain=NonNegativeReals)
    m.fc = Var(m.t, domain=NonNegativeReals)
    m.lev = Var(m.t, domain=NonNegativeReals)
    m.yh = Var(m.t, domain=Binary)
    m.xb = Var(domain=Binary)

    m.balance = Constraint(m.t, rule=lambda m, t: m.eD[t] == pv[t] - m.curt[t] - m.ch[t] + m.dis[t]
                           - m.el[t] + m.fc[t])
    if b:
        eta_c, eta_d = b['charge_efficiency'], b['discharge_efficiency']
        m.ch_max = Constraint(m.t, rule=lambda m, t: m.ch[t] <= b['gamma_ch'] * E * m.yb[t])
        m.dis_max = Constraint(m.t, rule=lambda m, t: m.dis[t] <= b['gamma_dis'] * E * (1 - m.yb[t]))

        def soc_rule(m, t):
            start = t % 24 == 0 if not battery_continuous else t == 0
            return m.soc[t] == (0.1 * E if start else m.soc[t - 1]) + eta_c * m.ch[t] - m.dis[t] / eta_d
        m.soc_dyn = Constraint(m.t, rule=soc_rule)
        last = [t for t in m.t if t % 24 == 23] if not battery_continuous else [T - 1]
        m.soc_close = Constraint(last, rule=lambda m, t: m.soc[t] == 0.1 * E)
    else:
        for v in (m.ch, m.dis, m.yb, m.soc):
            for t in m.t:
                v[t].fix(0)

    if with_h2:
        prod = lambda m, t: eta_el * m.el[t]
        used = lambda m, t: m.fc[t] / eta_fc
        m.el_cap = Constraint(m.t, rule=lambda m, t: m.el[t] <= m.Pel)
        m.fc_cap = Constraint(m.t, rule=lambda m, t: m.fc[t] <= m.Pfc)
        m.lev_dyn = Constraint(m.t, rule=lambda m, t: m.lev[t] == (0.5 * m.H if t == 0 else m.lev[t - 1])
                               + eta_hc * prod(m, t) - used(m, t) / eta_hd)
        m.lev_close = Constraint(expr=m.lev[T - 1] == 0.5 * m.H)
        m.lev_lo = Constraint(m.t, rule=lambda m, t: m.lev[t] >= 0.1 * m.H)
        m.lev_hi = Constraint(m.t, rule=lambda m, t: m.lev[t] <= 0.9 * m.H)
        if not fast:
            m.prod_rate = Constraint(m.t, rule=lambda m, t: prod(m, t) <= s['gamma_ch'] * m.H)
            m.used_rate = Constraint(m.t, rule=lambda m, t: used(m, t) <= s['gamma_dis'] * m.H)
        m.prod_excl = Constraint(m.t, rule=lambda m, t: prod(m, t) <= eta_el * p_max * m.yh[t])
        m.used_excl = Constraint(m.t, rule=lambda m, t: used(m, t) <= p_max / eta_fc * (1 - m.yh[t]))
        if cavern:
            m.cav_min = Constraint(expr=m.H >= CAVERN_MIN * m.xb)
            m.cav_max = Constraint(expr=m.H <= CAVERN_MAX * m.xb)
        else:
            m.xb.fix(0)
    else:
        for v in (m.H, m.Pel, m.Pfc, m.xb):
            v.fix(0)
        for v in (m.el, m.fc, m.lev, m.yh):
            for t in m.t:
                v[t].fix(0)

    m.objective = Objective(sense=maximize, expr=sum(
        price[t] * m.eD[t] - vom['battery'] * m.dis[t] - vom['store'] * m.fc[t] / eta_fc
        - vom['el'] * m.el[t] - vom['fc'] * m.fc[t] for t in m.t)
        - ann['store'] * m.H - ann['el'] * m.Pel - ann['fc'] * m.Pfc)
    m._ann, m._vom, m._bounds = ann, vom, dict(h_max=h_max, p_max=p_max)
    return m


def summarise_sizing(m, pv, price, seasons):
    T = len(pv)
    get = lambda v: np.array([value(v[t]) for t in range(T)])
    curt, el, fc, lev = get(m.curt), get(m.el), get(m.fc), get(m.lev)
    H, Pel, Pfc = value(m.H), value(m.Pel), value(m.Pfc)
    ann, vom, bd = m._ann, m._vom, m._bounds
    c_fix = ann['store'] * H + ann['el'] * Pel + ann['fc'] * Pfc
    h2_vom = (vom['store'] / vom['eta_fc'] + vom['fc']) * fc.sum() + vom['el'] * el.sum()
    h2_value = float(price @ (fc - el)) - h2_vom
    built = Pel > 1e-3 and Pfc > 1e-3 and H > 1e-3
    cold = np.isin(seasons, ['Fall', 'Winter'])
    days = lev.reshape(-1, 24)
    shift = float(days.mean(axis=1).max() - days.mean(axis=1).min()) if built else 0.0
    smean = pd.Series(price).groupby(seasons).mean()
    series = pd.DataFrame(dict(day=np.arange(1, T // 24 + 1), season=np.asarray(seasons)[::24],
                               level_mean=days.mean(axis=1), level_min=days.min(axis=1),
                               level_max=days.max(axis=1), el_in_mwh=el.reshape(-1, 24).sum(axis=1),
                               fc_out_mwh=fc.reshape(-1, 24).sum(axis=1),
                               price_mean=price.reshape(-1, 24).mean(axis=1)))
    return dict(
        h2_built=built, store_mwh=H, el_mw=Pel, fc_mw=Pfc,
        store_at_bound=H >= 0.999 * bd['h_max'], el_at_bound=Pel >= 0.999 * bd['p_max'],
        fc_at_bound=Pfc >= 0.999 * bd['p_max'],
        chain_fixed_cost=c_fix, h2_value=h2_value,
        h2_recovery=h2_value / c_fix if built and c_fix > 0 else None,
        el_flh=float(el.sum() / Pel) if Pel > 1e-3 else 0.0,
        fc_flh=float(fc.sum() / Pfc) if Pfc > 1e-3 else 0.0,
        fc_out_mwh=float(fc.sum()),
        fc_share_fall_winter=float(fc[cold].sum() / fc.sum()) if fc.sum() > 1e-6 else None,
        shift_mwh=shift, shift_pct_pv=100 * shift / float(pv.sum()),
        curtailed_mwh=float(curt.sum()), price_mean=float(price.mean()),
        spread_winter_spring=float(smean.get('Winter', np.nan) - smean.get('Spring', np.nan)),
    ), series


def run_sizing(args, areas, state):
    solver = R.make_solver(args.solver, mip_gap=SIZING_GAP, time_limit=SIZING_TIME_LIMIT)
    if args.solver == 'gurobi_ampl':
        solver.options.update({'bestbound': 1})
    series_dir = os.path.join(OUT_DIR, 'series')
    os.makedirs(series_dir, exist_ok=True)
    rows, path = [], None
    for area in areas:
        data = load_inputs(area)
        ref = designs_for(area).get('ref_forced')
        if ref is None:
            print(f'  ❌ {area}: ref_forced design missing in {ROBUSTNESS}', file=sys.stderr)
            continue
        M = ref['plant_capacity_mw']
        tech, config = all_technology(M)
        gp = config['model_params']['general']
        for bmode in args.battery:
            E = ref['battery_capacity_mwh'] if bmode == 'fixed' else 0.0
            for inp in args.inputs:
                d = data[inp]
                for k in args.k:
                    price = scale_seasons(d['price'], d['season'], k)
                    common = dict(pv=d['pv'], price=price, M=M, gp=gp, tech=tech, el_name=ref['Electrolyzer'],
                                  fc_name=ref['FuelCell'], E=E, batt_name=ref['Battery'],
                                  battery_continuous=args.battery_continuous)
                    base = build_sizing(store_name=STORES['tanks'][0], fast=False, with_h2=False, **common)
                    ok, result, _ = R.solve_once(solver, base, f'{bmode}/{inp}/k{k:g}/no H2')
                    if not ok:
                        print(f'  ❌ {area} {bmode} {inp} k={k:g} baseline: {result.solver.termination_condition}',
                              file=sys.stderr)
                        continue
                    obj0 = value(base.objective)
                    for store in args.stores:
                        t0 = time.time()
                        sname, fast, store_vom = STORES[store]
                        m = build_sizing(store_name=sname, fast=fast, store_vom=store_vom, **common)
                        m.bestbound = Suffix(direction=Suffix.IMPORT)
                        ok, result, seconds = R.solve_once(solver, m, f'{bmode}/{inp}/k{k:g}/{store}')
                        at_limit = not ok and 'with a feasible solution' in str(result.solver.message or '')
                        if not (ok or at_limit):
                            print(f'  ❌ {area} {bmode} {inp} k={k:g} {store}: {result.solver.termination_condition}',
                                  file=sys.stderr)
                            continue
                        summary, series = summarise_sizing(m, d['pv'], price, d['season'])
                        obj, bound = value(m.objective), m.bestbound.get(m.objective)
                        kw = M * 1e3
                        row = dict(area=area, year=YEAR, battery_mode=bmode, battery_mwh=E, input=inp, k=k,
                                   store=store, store_tech=sname, rate_limit=not fast,
                                   store_vom=m._vom['store'],
                                   battery_continuous=args.battery_continuous,
                                   objective=obj, objective_no_h2=obj0, h2_gain=obj - obj0,
                                   h2_gain_per_kw=(obj - obj0) / kw,
                                   status='time_limit' if at_limit else str(result.solver.termination_condition),
                                   mip_gap=abs(bound - obj) / abs(obj) if bound is not None else None,
                                   solve_seconds=seconds, **summary, **state)
                        rows.append(row)
                        path = save_sizing([row])
                        series.to_csv(os.path.join(series_dir, f'{area}_{bmode}_{inp}_k{k:g}_{store}'
                                                   + ('_bcont' if args.battery_continuous else '') + '.csv'),
                                      index=False)
                        rec = row['h2_recovery']
                        print(f"  {area} {bmode:5s} {inp:11s} k={k:g} {store:11s} | "
                              + (f"store {row['store_mwh']:8.0f} MWh, EL {row['el_mw']:6.1f} MW, FC {row['fc_mw']:6.1f} MW, "
                                 f"gain {row['h2_gain_per_kw']:6.2f} €/kW, recovery {rec:.0%}, "
                                 f"shift {row['shift_pct_pv']:.2f}% of PV, FC autumn+winter "
                                 f"{row['fc_share_fall_winter'] if row['fc_share_fall_winter'] is None else round(row['fc_share_fall_winter'], 2)}"
                                 if row['h2_built'] else 'no hydrogen built')
                              + (' | AT BOUND' if row['store_at_bound'] or row['el_at_bound'] or row['fc_at_bound'] else '')
                              + f" ({time.time() - t0:.0f}s)")
    if path:
        print(f'\n✅ {len(rows)} sizing solves -> {path}')


BE_RT = [0.27, 0.32, 0.38, 0.44, 0.50]      # round-trip targets; 0.27 = today's 26.6 %
BE_COST = [1.0, 0.75, 0.5, 0.35, 0.25]      # multipliers on the chain's capital and fixed O&M
EL_EFF_MAX, FC_EFF_MAX = 0.80, 0.70


def breakeven_tech(tech, el_name, fc_name, store_name, rt, cost):
    """Copy of tech with the chain's round trip raised to rt and its costs scaled by cost.
    Electrolyser and reconversion efficiencies are raised by the same factor, each capped
    (80 % and 70 %); once one is capped the other takes the rest."""
    t = copy.deepcopy(tech)
    el, fc, st = t['Electrolyzer'][el_name], t['Fuel Cell'][fc_name], t['Hydrogen Storage'][store_name]
    eta_store = st['charge_efficiency'] * st['discharge_efficiency']
    e0, f0 = el['charge_efficiency'], fc['discharge_efficiency']
    need = rt / (e0 * f0 * eta_store)
    if need > 1.02:   # targets within 2 % of today's round trip keep today's efficiencies
        g = need ** 0.5
        e1 = min(EL_EFF_MAX, e0 * g)
        f1 = min(FC_EFF_MAX, rt / (e1 * eta_store))
        e1 = min(EL_EFF_MAX, rt / (f1 * eta_store))
        if abs(e1 * f1 * eta_store - rt) > 1e-6:
            raise ValueError(f'round trip {rt} not reachable with caps {EL_EFF_MAX}/{FC_EFF_MAX}')
        el['charge_efficiency'], fc['discharge_efficiency'] = e1, f1
    P.scale_technology(t, {'Electrolyzer': {'cost': cost}, 'Fuel Cell': {'cost': cost},
                           'Hydrogen Storage': {'cost': cost}})
    return t, el['charge_efficiency'] * fc['discharge_efficiency'] * eta_store


def run_breakeven(args, areas, state):
    """Break-even map: hydrogen sized freely over the true hourly year (k = 1, tanks), for every
    round-trip efficiency x cost multiplier, with and without the paper's battery.
    With --no-import the plant may not buy grid electricity, the battery is that of the
    no-import design (ni_forced) and the rows go to breakeven_results_noimport.csv."""
    dname = 'ni_forced' if args.no_import else 'ref_forced'
    out_name = 'breakeven_results_noimport.csv' if args.no_import else 'breakeven_results.csv'
    tag = ' no import' if args.no_import else ''
    solver = R.make_solver(args.solver, mip_gap=SIZING_GAP, time_limit=SIZING_TIME_LIMIT)
    if args.solver == 'gurobi_ampl':
        solver.options.update({'bestbound': 1})
    rows, path = [], None
    for area in areas:
        data = load_inputs(area)
        ref = designs_for(area, [dname]).get(dname)
        if ref is None:
            print(f'  ❌ {area}: {dname} design missing in {ROBUSTNESS}', file=sys.stderr)
            continue
        M = ref['plant_capacity_mw']
        tech0, config = all_technology(M)
        gp = config['model_params']['general']
        sname = STORES['tanks'][0]
        for inp in args.inputs:
            d = data[inp]
            for bmode in args.battery:
                E = ref['battery_capacity_mwh'] if bmode == 'fixed' else 0.0
                common = dict(pv=d['pv'], price=d['price'], M=M, gp=gp, el_name=ref['Electrolyzer'],
                              fc_name=ref['FuelCell'], E=E, batt_name=ref['Battery'], store_name=sname,
                              fast=False, battery_continuous=args.battery_continuous,
                              no_import=args.no_import)
                base = build_sizing(tech=tech0, with_h2=False, **common)
                ok, result, _ = R.solve_once(solver, base, f'{bmode}/{inp}/no H2')
                if not ok:
                    print(f'  ❌ {area} {bmode} baseline: {result.solver.termination_condition}', file=sys.stderr)
                    continue
                obj0 = value(base.objective)
                for rt in args.be_rt:
                    for cost in args.be_cost:
                        t0 = time.time()
                        tech, rt_eff = breakeven_tech(tech0, ref['Electrolyzer'], ref['FuelCell'], sname, rt, cost)
                        m = build_sizing(tech=tech, **common)
                        m.bestbound = Suffix(direction=Suffix.IMPORT)
                        ok, result, seconds = R.solve_once(solver, m, f'{bmode}/{inp}/rt{rt:g}/c{cost:g}')
                        at_limit = not ok and 'with a feasible solution' in str(result.solver.message or '')
                        if not (ok or at_limit):
                            print(f'  ❌ {area} rt={rt} cost={cost}: {result.solver.termination_condition}',
                                  file=sys.stderr)
                            continue
                        summary, _ = summarise_sizing(m, d['pv'], d['price'], d['season'])
                        obj, bound = value(m.objective), m.bestbound.get(m.objective)
                        row = dict(area=area, year=YEAR, battery_mode=bmode, battery_mwh=E, input=inp,
                                   battery_continuous=args.battery_continuous,
                                   no_import=args.no_import, design=dname,
                                   rt_target=rt, rt_effective=rt_eff, cost_mult=cost,
                                   eta_el=tech['Electrolyzer'][ref['Electrolyzer']]['charge_efficiency'],
                                   eta_fc=tech['Fuel Cell'][ref['FuelCell']]['discharge_efficiency'],
                                   objective=obj, objective_no_h2=obj0, h2_gain=obj - obj0,
                                   h2_gain_per_kw=(obj - obj0) / (M * 1e3),
                                   status='time_limit' if at_limit else str(result.solver.termination_condition),
                                   mip_gap=abs(bound - obj) / abs(obj) if bound is not None else None,
                                   solve_seconds=seconds, **summary, **state)
                        rows.append(row)
                        path = save_table([row], out_name,
                                          ['area', 'battery_mode', 'battery_continuous', 'input',
                                           'rt_target', 'cost_mult'])
                        print(f"  {area}{tag} {bmode:5s} {inp:11s} RT {rt:.2f} cost x{cost:.2f} | "
                              + (f"store {row['store_mwh']:7.0f} MWh, EL {row['el_mw']:6.1f} MW, FC {row['fc_mw']:6.1f} MW, "
                                 f"gain {row['h2_gain_per_kw']:6.2f} €/kW, FC autumn+winter "
                                 f"{row['fc_share_fall_winter'] if row['fc_share_fall_winter'] is None else round(row['fc_share_fall_winter'], 2)}"
                                 if row['h2_built'] else 'no hydrogen built')
                              + (' | AT BOUND' if row['store_at_bound'] or row['el_at_bound'] or row['fc_at_bound'] else '')
                              + f" ({time.time() - t0:.0f}s)")
    if path:
        print(f'\n✅ {len(rows)} break-even solves -> {path}')


# ------------------------------------------------------------------------------
# Representative-day convergence (tier 1): k regimes per season against the true hours
# ------------------------------------------------------------------------------

RD_K = [3, 5, 8, 12]
RD_FEATURES = ['pv', 'pvprice']


def custom_rep_year(pv, price, seasons, k, features, extremes, seed=42):
    """365 x 24 arrays in which every day is replaced by the mean of its cluster.

    Days are clustered per season with k-means: on the peak-normalised, standardised PV profile
    ('pv', as the paper's dataset) or on PV and standardised price profiles together ('pvprice').
    With extremes, each season's highest-price, lowest-price and largest-spread days are kept
    as one-day clusters before the rest are clustered."""
    from sklearn.cluster import KMeans
    from sklearn.preprocessing import StandardScaler
    P_, L_ = pv.reshape(-1, 24), price.reshape(-1, 24)
    day_season = np.asarray(seasons)[::24]
    out_pv, out_price = np.empty_like(P_), np.empty_like(L_)
    n_clusters = 0
    for s in pd.unique(day_season):
        idx = np.where(day_season == s)[0]
        keep = []
        if extremes:
            for f in (L_[idx].max(axis=1), -L_[idx].min(axis=1), L_[idx].max(axis=1) - L_[idx].min(axis=1)):
                for j in np.argsort(-f):
                    if idx[j] not in keep:
                        keep.append(idx[j])
                        break
        for d in keep:
            out_pv[d], out_price[d] = P_[d], L_[d]
        rest = np.array([d for d in idx if d not in keep])
        peak = P_[rest].max(axis=1, keepdims=True)
        X = np.where(peak > 0, P_[rest] / np.where(peak > 0, peak, 1), 0.0)
        X = StandardScaler().fit_transform(X)
        if features == 'pvprice':
            X = np.hstack([X, StandardScaler().fit_transform(L_[rest])])
        kk = min(k, len(rest))
        labels = KMeans(n_clusters=kk, random_state=seed, n_init=10).fit_predict(X)
        for c in range(kk):
            members = rest[labels == c]
            out_pv[members], out_price[members] = P_[members].mean(axis=0), L_[members].mean(axis=0)
        n_clusters += kk + len(keep)
    return out_pv.ravel(), out_price.ravel(), n_clusters


def run_repdays(args, areas, state):
    """Convergence of representative days to the true hours (2050 prices on the 2025 year):
    operation of the fixed robustness designs, and hydrogen sizing (tanks, k = 1)."""
    op_solver = R.make_solver(args.solver, mip_gap=MIP_GAP, time_limit=TIME_LIMIT)
    sz_solver = R.make_solver(args.solver, mip_gap=SIZING_GAP, time_limit=SIZING_TIME_LIMIT)
    rows, path = [], None
    for area in areas:
        data = load_inputs(area)
        true = data['hourly_2025']
        designs = designs_for(area)
        ref = designs.get('ref_forced')
        if ref is None:
            print(f'  ❌ {area}: ref_forced design missing in {ROBUSTNESS}', file=sys.stderr)
            continue
        M = ref['plant_capacity_mw']
        tech_all, config = all_technology(M)
        gp = config['model_params']['general']
        variants = [('hourly_truth', None, None, False)] + [
            (f'k{k}_{f}' + ('_x' if x else ''), k, f, x)
            for f in args.rd_features for x in (False, True) for k in args.rd_k]
        for name, k, feat, ext in variants:
            if k is None:
                pv, price, nd = true['pv'], true['price'], 365
            else:
                pv, price, nd = custom_rep_year(true['pv'], true['price'], true['season'], k, feat, ext)
            base = dict(area=area, year=YEAR, variant=name, battery_continuous=args.battery_continuous,
                        k_per_season=k, features=feat,
                        extremes=ext, n_rep_days=nd, **state)
            for dname in ('ref_forced', 'h2_forced'):   # operation of fixed designs
                design = designs.get(dname)
                if design is None:
                    continue
                m = build(pv, price, design, technology(area, design), args.battery_continuous)
                ok, result, _ = R.solve_once(op_solver, m, f'{name}/{dname}')
                if not ok:
                    print(f'  ❌ {area} {name} {dname}: {result.solver.termination_condition}', file=sys.stderr)
                    continue
                sm = summarise(m, pv, price, true['season'], design)
                rows.append(dict(base, kind='operation', design=dname, battery_mode=None,
                                 **{c: sm[c] for c in ('operating_profit', 'battery_value', 'h2_value',
                                                       'h2_recovery', 'fc_share_fall_winter', 'el_flh')}))
            for bmode in args.battery:   # hydrogen sizing, tanks
                E = ref['battery_capacity_mwh'] if bmode == 'fixed' else 0.0
                common = dict(pv=pv, price=price, M=M, gp=gp, tech=tech_all, el_name=ref['Electrolyzer'],
                              fc_name=ref['FuelCell'], E=E, batt_name=ref['Battery'],
                              store_name=STORES['tanks'][0], fast=False,
                              battery_continuous=args.battery_continuous)
                b0 = build_sizing(with_h2=False, **common)
                ok0, _, _ = R.solve_once(sz_solver, b0, f'{name}/{bmode}/no H2')
                m = build_sizing(**common)
                ok, result, _ = R.solve_once(sz_solver, m, f'{name}/{bmode}/tanks')
                if not (ok0 and ok):
                    print(f'  ❌ {area} {name} sizing {bmode}: {result.solver.termination_condition}',
                          file=sys.stderr)
                    continue
                sm, _ = summarise_sizing(m, pv, price, true['season'])
                rows.append(dict(base, kind='sizing', design=None, battery_mode=bmode,
                                 h2_gain_per_kw=(value(m.objective) - value(b0.objective)) / (M * 1e3),
                                 **{c: sm[c] for c in ('h2_built', 'store_mwh', 'el_mw', 'fc_mw',
                                                       'h2_recovery', 'fc_share_fall_winter')}))
            done = [r for r in rows if r['area'] == area and r['variant'] == name]
            if not done:   # every solve of this variant failed
                print(f'  ❌ {area} {name}: no results', file=sys.stderr)
                continue
            path = save_table(done, 'repdays_results.csv',
                              ['area', 'variant', 'battery_continuous', 'kind', 'design', 'battery_mode'])
            op = {r['design']: r for r in rows if r['area'] == area and r['variant'] == name
                  and r['kind'] == 'operation'}
            sz = {r['battery_mode']: r for r in rows if r['area'] == area and r['variant'] == name
                  and r['kind'] == 'sizing'}
            print(f"  {area} {name:16s} {nd:3d} days | H2 value {op.get('ref_forced', {}).get('h2_value', float('nan')) / 1e6:6.2f} M€"
                  f" (no batt {op.get('h2_forced', {}).get('h2_value', float('nan')) / 1e6:6.2f}) | battery "
                  f"{op.get('ref_forced', {}).get('battery_value', float('nan')) / 1e6:6.2f} M€ | H2 built: "
                  + ', '.join(f"{b}={'yes' if r['h2_built'] else 'no'}" for b, r in sz.items()))
    if path:
        print(f'\n✅ {len(rows)} rows -> {path}')


def save_table(rows, name, key):
    """Append rows to OUT_DIR/name, replacing earlier rows with the same key. Keys are compared as
    strings, so values that do not round-trip through CSV (None, NaN, booleans) still match."""
    os.makedirs(OUT_DIR, exist_ok=True)
    path = os.path.join(OUT_DIR, name)
    new = pd.DataFrame(rows)
    if os.path.exists(path):
        old = pd.read_csv(path)
        as_key = lambda df: df.reindex(columns=key).astype(object).where(df.reindex(columns=key).notna(), '')\
            .astype(str).agg('|'.join, axis=1)
        old = old[~as_key(old).isin(set(as_key(new)))]
        new = pd.concat([old, new], ignore_index=True)
    new.to_csv(path, index=False)
    return path


def save_sizing(rows):
    os.makedirs(OUT_DIR, exist_ok=True)
    path = os.path.join(OUT_DIR, 'sizing_results.csv')
    new = pd.DataFrame(rows)
    key = ['area', 'battery_mode', 'input', 'k', 'store', 'battery_continuous']
    if os.path.exists(path):
        old = pd.read_csv(path)
        old = old[~old.set_index(key).index.isin(new.set_index(key).index)]
        new = pd.concat([old, new], ignore_index=True)
    new.to_csv(path, index=False)
    return path


# ------------------------------------------------------------------------------
# Driver
# ------------------------------------------------------------------------------

def designs_for(area, cases=DESIGNS):
    if not os.path.exists(ROBUSTNESS):
        sys.exit(f'{ROBUSTNESS} missing: run run_robustness.py first')
    df = pd.read_csv(ROBUSTNESS)
    df = df[(df['area'] == area) & (df['year'] == YEAR) & df['case'].isin(cases)]
    return {r['case']: r.to_dict() for _, r in df.iterrows()}


def save(rows):
    os.makedirs(OUT_DIR, exist_ok=True)
    path = os.path.join(OUT_DIR, 'results.csv')
    new = pd.DataFrame(rows)
    key = ['area', 'design', 'input', 'battery_continuous']
    if os.path.exists(path):
        old = pd.read_csv(path)
        old = old[~old.set_index(key).index.isin(new.set_index(key).index)]
        new = pd.concat([old, new], ignore_index=True)
    new.to_csv(path, index=False)
    return path


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('targets', nargs='+', help="areas (50Hertz TenneT CAISO NYISO) or 'all'")
    ap.add_argument('--inputs', nargs='+', default=None, choices=INPUTS,
                    help='default: all three (fixed designs) or rep_2025 hourly_2025 (--size)')
    ap.add_argument('--designs', nargs='+', default=DESIGNS, choices=DESIGNS)
    ap.add_argument('--size', action='store_true',
                    help='let the model choose the hydrogen sizes (results in sizing_results.csv)')
    ap.add_argument('--stores', nargs='+', default=DEFAULT_STORES, choices=list(STORES))
    ap.add_argument('--battery', nargs='+', default=BATTERY_MODES, choices=BATTERY_MODES,
                    help="sizing: no battery, or the ref_forced battery fixed")
    ap.add_argument('--repdays', action='store_true',
                    help='representative-day convergence against the true hours (tier 1)')
    ap.add_argument('--rd-k', type=int, nargs='+', default=RD_K, help='regimes per season')
    ap.add_argument('--rd-features', nargs='+', default=RD_FEATURES, choices=RD_FEATURES)
    ap.add_argument('--breakeven', action='store_true',
                    help='break-even map: hydrogen sized over the year for every --be-rt x --be-cost')
    ap.add_argument('--be-rt', type=float, nargs='+', default=BE_RT, help='round-trip efficiency targets')
    ap.add_argument('--be-cost', type=float, nargs='+', default=BE_COST, help='chain cost multipliers')
    ap.add_argument('--k', type=float, nargs='+', default=[1.0],
                    help='sizing: seasonal price amplitude factors (Fig. 4 stretch)')
    ap.add_argument('--battery-continuous', action='store_true',
                    help='carry the battery charge across days instead of closing it daily')
    ap.add_argument('--no-import', action='store_true',
                    help='break-even map only: no grid electricity into the plant, with the '
                         'no-import design\'s battery (ni_forced)')
    ap.add_argument('--solver', default='gurobi_ampl')
    ap.add_argument('--check-inputs', action='store_true', help='print input diagnostics only')
    args = ap.parse_args()
    if args.no_import and not args.breakeven:
        ap.error('--no-import is implemented for --breakeven only')
    areas = list(SITES) if args.targets == ['all'] else args.targets

    state = P.code_state()
    if args.check_inputs:
        for area in areas:
            data = load_inputs(area)
            for name in (args.inputs or INPUTS):
                d = data[name]
                print(f"{area:8s} {name:12s} PV {d['pv'].sum() / 1e3:7.1f} GWh | price mean "
                      f"{d['price'].mean():6.1f}, p95 {np.percentile(d['price'], 95):6.1f}, min "
                      f"{d['price'].min():7.1f} €/MWh, {int((d['price'] < 0).sum())} negative h | "
                      f"filled {d['filled']}")
        return
    if args.repdays:
        run_repdays(args, areas, state)
        return
    if args.breakeven:
        args.inputs = args.inputs or ['hourly_2025']
        run_breakeven(args, areas, state)
        return
    if args.size:
        args.inputs = args.inputs or ['rep_2025', 'hourly_2025']
        run_sizing(args, areas, state)
        return
    args.inputs = args.inputs or INPUTS
    solver = None if args.check_inputs else R.make_solver(args.solver, mip_gap=MIP_GAP, time_limit=TIME_LIMIT)
    rows, path = [], None
    for area in areas:
        data = load_inputs(area)
        for name in args.inputs:
            d = data[name]
            print(f"{area:8s} {name:12s} PV {d['pv'].sum() / 1e3:7.1f} GWh | price mean {d['price'].mean():6.1f}, "
                  f"p95 {np.percentile(d['price'], 95):6.1f}, min {d['price'].min():7.1f} €/MWh, "
                  f"{int((d['price'] < 0).sum())} negative h | filled {d['filled']}")
        if args.check_inputs:
            continue
        designs = designs_for(area)
        for dname in args.designs:
            if dname not in designs:
                print(f'  ❌ {area}: design {dname} not in {ROBUSTNESS}', file=sys.stderr)
                continue
            design = designs[dname]
            tech = technology(area, design)
            for name in args.inputs:
                d = data[name]
                t0 = time.time()
                m = build(d['pv'], d['price'], design, tech, args.battery_continuous)
                ok, result, seconds = R.solve_once(solver, m, f'{dname}/{name}')
                if not ok:
                    print(f'  ❌ {area} {dname} {name}: {result.solver.termination_condition}', file=sys.stderr)
                    continue
                row = dict(area=area, year=YEAR, design=dname, input=name,
                           battery_continuous=args.battery_continuous,
                           battery_mwh=design['battery_capacity_mwh'], store=design['Hydrogen'],
                           h2_capacity_mwh=design['h2_capacity_mwh'], el_mw=design['el_capacity_mw'],
                           fc_mw=design['fc_capacity_mw'], chain_fixed_cost=design.get('chain_fixed_cost'),
                           main_h2_value=design['h2_da_value'] - design['chain_vom'],
                           main_battery_value=design['battery_da_value'], solve_seconds=seconds,
                           status=str(result.solver.termination_condition),
                           **summarise(m, d['pv'], d['price'], d['season'], design), **state)
                rows.append(row)
                path = save([row])
                rec = row['h2_recovery']
                print(f"  {area} {dname:10s} {name:12s} H2 value {row['h2_value'] / 1e6:6.2f} M€ "
                      f"(main model {row['main_h2_value'] / 1e6:6.2f}) | recovery "
                      f"{'-' if rec is None else f'{rec:.0%}'} | battery value {row['battery_value'] / 1e6:6.2f} M€ "
                      f"| FC autumn+winter {row['fc_share_fall_winter'] if row['fc_share_fall_winter'] is None else round(row['fc_share_fall_winter'], 2)} "
                      f"({time.time() - t0:.0f}s)")
    if path:
        print(f'\n✅ {len(rows)} solves -> {path}')
        with open(os.path.join(OUT_DIR, 'run_meta.json'), 'w') as f:
            json.dump(dict(args=vars(args), **state), f, indent=2)


if __name__ == '__main__':
    main()
