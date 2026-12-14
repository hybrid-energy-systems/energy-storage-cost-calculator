"""
Hydrogen sale and subsidy studies: the sale case as a model result.

The Pareto model is built exactly as run_pareto.py does (worktree code, via
run_pv_only.build) and then extended in place, without touching src/model.py:

  S1  electrolyser output goes to the store or straight to an offtaker (q_dir)
  S2  store balance includes sales out of the store (q_st)
  S3  kinetic withdrawal limit covers FC use + sales
  S4  sales from the selected store only, and not while the store charges
  S5  offtake: 'spot' (free) or 'baseload' (q = Qbar in every hour, Qbar chosen)
  S6  optional green rule (add_green_rule): EU sites follow Delegated
      Regulation (EU) 2023/1184 -- monthly matching before 2030, hourly from
      2030 with grid power only when the day-ahead price <= max(20, 0.36 x EUA)
      and only up to the plant's own unused PV output (additionality); US
      sites follow 45V -- annual matching before 2030, hourly from 2030

Objective = base objective
          + 365 sum pi (p_H2 - c_del + phi * s_kg) q / LHV       sale + premium
          + s_cap * P_fc                                       capacity payment
          + grant * annualised electrolyser CAPEX                investment grant
with phi = CRF(r, L_el) / CRF(r, T_premium): a premium paid for T_premium years,
levelised over the electrolyser lifetime.

Optional reserve (capacity-payment study): the store must always hold enough
H2 for R hours of full reconversion output.

The H2 mandate can be kept (as in the Pareto runs), removed for all H2
components, or removed for the reconversion unit only. Removing it turns
"exactly one technology" into "at most one", keeping technology-specific
minimum sizes (e.g. the salt cavern's).

Each case is a max-profit solve (epsilon constraint slack), like
run_pareto's epsilon_max point. Studies:

  check  mandate kept, p_H2 = 0: must reproduce the Pareto run's max_profit
  S1     no mandate, spot sale at 2 / 3 / 5 €/kg
  S2     no mandate, baseload offtake at 3 €/kg
  S3     no mandate, spot at 3 €/kg, green rule, premium 0 / 0.5 / 1 / 2 €/kg
  free   paper's free mode: at most one technology per component, minimum sizes kept
  free0  free mode without minimum sizes (technology-specific minima only)
  S4     reconversion optional, 48 h reserve, capacity payment
         0 / 50 / 100 / 150 / 200 €/kW_FC·yr (no sale unless --h2-price given)

Results: data/h2_market/results_<version>.csv (one row per case).

Usage:
    python run_h2_market.py check CAISO:2050
    python run_h2_market.py S1 all                   # 4 sites, 2050
    python run_h2_market.py S3 50Hertz:2050 --dry-run
"""

import argparse
import hashlib
import json
import os
import sys
import time

import numpy as np
import pandas as pd
from pyomo.environ import (Binary, Constraint, Expression, NonNegativeReals, Objective, Param, Var,
                           maximize, value)

import run_pv_only as P   # worktree on sys.path; build() identical to run_pareto

R = P.R
HERE = P.HERE
OUT_DIR = os.path.join(HERE, 'data', 'h2_market')
LHV = 0.033333          # MWh per kg H2
DISCOUNT_RATE = 0.07    # config discount_rate, for the premium levelisation
MIP_GAP, TIME_LIMIT = 1e-3, 1200
DEFAULT_YEAR = 2050

STUDIES = {  # name -> list of case settings (sweeps expand into several cases)
    'check': [dict(mandate='keep', offtake='spot', h2_price=0.0)],
    'S1': [dict(mandate='none', offtake='spot', h2_price=p) for p in (2.0, 3.0, 5.0)],
    'S2': [dict(mandate='none', offtake='baseload', h2_price=3.0)],
    'S3': [dict(mandate='none', offtake='spot', h2_price=3.0, green=True, s_kg=s)
           for s in (0.0, 0.5, 1.0, 2.0)],
    'free': [dict(mandate='free', offtake='spot', h2_price=0.0)],    # paper's free mode, floors kept
    'free0': [dict(mandate='free0', offtake='spot', h2_price=0.0)],  # free mode without floors
    'S4': [dict(mandate='fc_optional', offtake='spot', h2_price=0.0, reserve_h=48.0, s_cap=s)
           for s in (0.0, 50.0, 100.0, 150.0, 200.0)],
    # C: hydrogen supply curves, no mandate, every price x matching rule x electrolyser cost case
    # (lists overridable with --h2-prices, --matching, --el-cost; a premium s_kg acts like a
    # price increase of phi * s_kg, so the curves also give the premium's effect)
    'C': [dict(mandate='none', offtake='spot', h2_price=p, matching=r, el_cost=c)
          for c in ('dea',) for r in ('none', 'annual', 'monthly', 'hourly')
          for p in (1.0, 1.5, 2.0, 2.5, 3.0, 4.0)],
}
CASE_DEFAULTS = dict(mandate='keep', offtake='spot', h2_price=0.0, delivery_cost=0.0,
                     s_kg=0.0, premium_years=10.0, s_cap=0.0, reserve_h=0.0, grant=0.0,
                     green=False, eua_path='uba', matching=None, el_cost='dea',
                     curt=False, no_import=False)
MATCHING = ('none', 'annual', 'monthly', 'hourly')
MONTH_DAYS = (31, 28, 31, 30, 31, 30, 31, 31, 30, 31, 30, 31)
PROFILE_DIR = os.path.join(OUT_DIR, 'profiles')

# EU ETS price paths [€2025/t] for the low-price threshold (register rows C1-C3 in
# reports/Hydrogen economics parameter sources.md): realised 2025 average
# (DEHSt), then UBA/Prognos 2026 (central) or Langfristszenarien 3 O45 (high)
EUA_PATHS = {
    'uba': {2025: 73.86, 2030: 86.5, 2040: 179.3, 2050: 205.0},
    'lfs3': {2025: 73.86, 2030: 193.2, 2040: 386.4, 2050: 386.4},
}
REGION = {'50Hertz': 'EU', 'TenneT': 'EU', 'CAISO': 'US', 'NYISO': 'US'}


def crf(n, r=DISCOUNT_RATE):
    return r * (1 + r) ** n / ((1 + r) ** n - 1)


# ------------------------------------------------------------------------------
# Model extension
# ------------------------------------------------------------------------------

def remove_mandate(m, config, components, keep_floor=False):
    """'Exactly one' -> 'at most one'. keep_floor=False keeps only technology-specific
    minimum sizes (e.g. the cavern's); keep_floor=True keeps every minimum size, which is
    the free mode of the paper."""
    bounds = config['model_params']['general'].get('technology_capacity_bounds', {}) or {}
    spec = {
        'Hydrogen Storage': ('hydrogen', m.select_hydrogen, m.z_cap_h2, m.one_hydrogen_constraint, m.z_cap_h2_min),
        'Electrolyzer': ('electrolyzer', m.select_electrolyzer, m.z_cap_el, m.one_electrolyzer_constraint, m.z_cap_el_min),
        'Fuel Cell': ('fuel_cell', m.select_fuel_cell, m.z_cap_fc, m.one_fuel_cell_constraint, m.z_cap_fc_min),
        'Battery': ('battery', m.select_battery, m.z_cap_battery, m.one_battery_constraint, m.z_cap_battery_min),
    }
    for comp in components:
        name, select, zcap, one, zmin = spec[comp]
        one.deactivate()
        if keep_floor:   # free mode of the paper: at most one, minimum size kept if built
            m.add_component(f'at_most_one_{name}', Constraint(expr=sum(select[o] for o in select) <= 1))
            continue
        zmin.deactivate()
        m.add_component(f'at_most_one_{name}', Constraint(expr=sum(select[o] for o in select) <= 1))
        mins = {o: bounds.get(comp, {}).get(o, {}).get('min', 0.0) for o in select}
        m.add_component(f'tech_min_{name}', Constraint(
            list(select.keys()), rule=lambda m, o, zc=zcap, s=select, mn=mins: zc[o] >= mn[o] * s[o]))


def green_threshold(year, eua_path):
    """EU low-price threshold [€/MWh]: max(20, 0.36 × EUA price of the year)."""
    return max(20.0, 0.36 * EUA_PATHS[eua_path][year])


def pv_available(m, t, w):
    """PV output the plant can use in an hour: output minus curtailment when curtailment is on."""
    return m.e[t, w] - m.e_curt[t, w] if hasattr(m, 'e_curt') else m.e[t, w]


def period_day_counts(m, matching):
    """{period: {representative day k: number of calendar days}} for annual or calendar-month
    matching, from the model's day-to-representative-day sequence."""
    bounds = np.cumsum(MONTH_DAYS)
    period = (lambda d: 0) if matching == 'annual' else \
        (lambda d: min(int(np.searchsorted(bounds, d, side='right')), 11))
    counts = {}
    for d in m.real_days:
        k = int(value(m.day_to_repday[d]))
        counts.setdefault(period(d), {}).setdefault(k, 0)
        counts[period(d)][k] += 1
    return counts


def add_green_rule(m, case):
    """Renewable-hydrogen eligibility, EU (DR 2023/1184) or US (45V, T.D. 10023).

    Electrolyser input is split into the plant's own PV (pv_el, at most its usable output in
    the same hour) and grid power (grid_el). With case['matching'] set, the rule is explicit:

      hourly   EU: grid power only in hours with a day-ahead price <= max(20, 0.36 x EUA)
               (Art. 6) and in total at most the plant's own unused PV output (additionality,
               Arts. 4(4)-5, interpreting the plant's exports as the qualifying renewable volume);
               US: no grid power (hourly matching with the plant's own PV)
      monthly  per calendar month (from the day sequence), electrolyser use <= usable PV output;
      annual   the same over the year. For EU sites, grid power in low-price hours is exempt
               (Art. 6) and additionality applies; for US sites there is no exemption.

    Without case['matching'] the original year-based rule applies: EU monthly matching
    approximated per season and US annual matching before 2030, hourly from 2030.
    """
    year, region, matching = case['year'], case['region'], case.get('matching')
    m.pv_el = Var(m.t, m.w, domain=NonNegativeReals, doc='PV power into the electrolyser [MW]')
    m.grid_el = Var(m.t, m.w, domain=NonNegativeReals, doc='Grid power into the electrolyser [MW]')
    m.el_split = Constraint(m.t, m.w, rule=lambda m, t, w:
        sum(m.z_el_in[e, t, w] for e in m.electrolyzer_options) == m.pv_el[t, w] + m.grid_el[t, w])
    m.pv_el_limit = Constraint(m.t, m.w, rule=lambda m, t, w: m.pv_el[t, w] <= pv_available(m, t, w))
    thr = green_threshold(year, case['eua_path']) if region == 'EU' else None

    def additionality(m):
        m.green_additionality = Constraint(m.w, rule=lambda m, w:
            sum(m.pi[t, w] * m.grid_el[t, w] for t in m.t)
            <= sum(m.pi[t, w] * (pv_available(m, t, w) - m.pv_el[t, w]) for t in m.t))

    if matching in ('annual', 'monthly'):
        counted = lambda t, w: 0.0 if thr is not None and value(m.lambdaD[t, w]) <= thr else 1.0
        exempt = [(t, w) for t in m.t for w in m.w if counted(t, w) == 0.0 and value(m.e[t, w]) > 0]
        if exempt:
            # In exempt hours grid power is not counted against the matching volume, so the solver
            # would label PV it uses on site as grid power and count that PV again as matching volume.
            # Netting at the connection point: the electrolyser uses the plant's PV first, i.e.
            # pv_el = min(electrolyser input, usable PV), enforced with one binary per exempt hour.
            big = max(m.P_el_bar.ub, max(value(m.e[t, w]) for t, w in exempt))
            el_in = lambda m, t, w: sum(m.z_el_in[e, t, w] for e in m.electrolyzer_options)
            m.pv_first_pick = Var(exempt, domain=Binary)
            m.pv_first_a = Constraint(exempt, rule=lambda m, t, w:
                m.pv_el[t, w] >= el_in(m, t, w) - big * m.pv_first_pick[t, w])
            m.pv_first_b = Constraint(exempt, rule=lambda m, t, w:
                m.pv_el[t, w] >= pv_available(m, t, w) - big * (1 - m.pv_first_pick[t, w]))
        counts = period_day_counts(m, matching)
        m.green_period = Constraint(sorted(counts), m.w, rule=lambda m, p, w:
            sum(n * sum(m.pv_el[24 * k + h, w] + counted(24 * k + h, w) * m.grid_el[24 * k + h, w]
                        for h in range(24)) for k, n in counts[p].items())
            <= sum(n * sum(pv_available(m, 24 * k + h, w) for h in range(24))
                   for k, n in counts[p].items()))
        if region == 'EU':
            additionality(m)
        return
    hourly = matching == 'hourly' or (matching is None and year >= 2030)

    if not hourly:
        # original rule: monthly (EU, per season) or annual (US) matching of total electrolyser use
        n = R.clusters_per_season_of(m)   # representative days per season
        season = (lambda t: (t // 24) // n) if region == 'EU' else (lambda t: 0)
        periods = sorted({season(t) for t in m.t})
        m.green_period = Constraint(periods, m.w, rule=lambda m, s, w:
            sum(m.pi[t, w] * (m.pv_el[t, w] + m.grid_el[t, w]) for t in m.t if season(t) == s)
            <= sum(m.pi[t, w] * pv_available(m, t, w) for t in m.t if season(t) == s))
        return

    if region == 'EU':
        m.green_low_price = Constraint(m.t, m.w, rule=lambda m, t, w:
            m.grid_el[t, w] <= (m.P_el_bar if value(m.lambdaD[t, w]) <= thr else 0))
        additionality(m)
    else:
        m.green_hourly_us = Constraint(m.t, m.w, rule=lambda m, t, w: m.grid_el[t, w] == 0)


def extend(m, config, plant_mw, case):
    """Add H2 sales, offtake, green rule, reserve and subsidy terms (S1-S6)."""
    gp = config['model_params']['general']
    U = gp['hydrogen_capacity_max_ratio'] * plant_mw   # = U_used in model.py
    kinetic = gp.get('kinetic_limited_h2_techs', [])

    m.p_h2 = Param(initialize=case['h2_price'], mutable=True)          # €/kg
    m.c_del = Param(initialize=case['delivery_cost'], mutable=True)    # €/kg
    m.s_kg = Param(initialize=case['s_kg'], mutable=True)              # €/kg
    m.s_cap = Param(initialize=case['s_cap'] * 1e3, mutable=True)      # €/MW·yr
    m.grant = Param(initialize=case['grant'], mutable=True)            # share of EL CAPEX
    el_life = max(value(m.el_lifetime[e]) for e in m.electrolyzer_options)
    m.phi = Param(initialize=crf(el_life) / crf(case['premium_years']), mutable=True)

    m.q_dir = Var(m.t, m.w, domain=NonNegativeReals, doc='H2 sold straight from the electrolyser [MW H2]')
    m.q_st = Var(m.hydrogen_options, m.t, m.w, domain=NonNegativeReals, doc='H2 sold from the store [MW H2]')

    # S1 electrolyser output: to the store or straight to the offtaker
    m.h2_conversion_prod.deactivate()
    m.h2_prod_split = Constraint(m.t, m.w, rule=lambda m, t, w:
        sum(m.z_produced[h, t, w] for h in m.hydrogen_options) + m.q_dir[t, w]
        == sum(m.el_efficiency[e] * m.z_el_in[e, t, w] for e in m.electrolyzer_options))

    # S2 intra-day store balance with sales (same form as hydrogen_dynamics_rule)
    def dynamics(m, t, w):
        produced = sum(m.h2_charge_efficiency[h] * m.z_produced[h, t, w] for h in m.hydrogen_options)
        used = sum((1 / m.h2_discharge_efficiency[h]) * (m.z_used[h, t, w] + m.q_st[h, t, w])
                   for h in m.hydrogen_options)
        if t % 24 == 0:
            return m.Hstored[t, w] == produced - used
        return m.Hstored[t, w] == m.Hstored[t - 1, w] + produced - used
    m.hydrogen_dynamics.deactivate()
    m.hydrogen_dynamics_sale = Constraint(m.t, m.w, rule=dynamics)

    # S3 kinetic withdrawal limit covers reconversion and sales
    def kinetic_used(m, h, t, w):
        if h in kinetic:
            return m.z_used[h, t, w] + m.q_st[h, t, w] <= m.h2_gamma_dis[h] * m.z_cap_h2[h]
        return Constraint.Skip
    m.h2_kinetic_used.deactivate()
    m.h2_kinetic_used_sale = Constraint(m.hydrogen_options, m.t, m.w, rule=kinetic_used)

    # S4 only from the selected store, and not while it charges
    m.q_st_selected = Constraint(m.hydrogen_options, m.t, m.w, rule=lambda m, h, t, w:
        m.q_st[h, t, w] <= U * m.select_hydrogen[h])
    m.q_st_not_charging = Constraint(m.t, m.w, rule=lambda m, t, w:
        sum(m.q_st[h, t, w] for h in m.hydrogen_options) <= U * (1 - m.y_h2_ch[t, w]))

    m.q = Expression(m.t, m.w, rule=lambda m, t, w:
        m.q_dir[t, w] + sum(m.q_st[h, t, w] for h in m.hydrogen_options))

    # S5 offtake
    if case['offtake'] == 'baseload':
        m.Q_bar = Var(domain=NonNegativeReals, doc='Constant offtake [MW H2]')
        m.baseload = Constraint(m.t, m.w, rule=lambda m, t, w: m.q[t, w] == m.Q_bar)

    # S6 green rule (see add_green_rule)
    if case.get('matching') != 'none' and (case['green']
                                          or case.get('matching') in ('annual', 'monthly', 'hourly')):
        add_green_rule(m, case)

    # Reserve: always hold H2 for reserve_h hours of full reconversion output
    if case['reserve_h'] > 0:
        need = lambda m: case['reserve_h'] * sum(m.z_cap_fc[fc] / m.fc_efficiency[fc]
                                                 for fc in m.fuel_cell_options)
        m.reserve = Constraint(m.real_days, m.hours_in_day, m.w, rule=lambda m, d, g, w:
            m.H_inter[d, w] + m.Hstored[m.day_to_repday[d] * 24 + g, w] >= need(m))

    # Objective
    m.h2_sold_kg = Expression(expr=365 * sum(m.pi[t, w] * m.q[t, w] for t in m.t for w in m.w) / LHV)
    m.el_capex_annual = Expression(expr=sum(m.el_capex[e] * m.CRF_el[e] * m.z_cap_el[e]
                                            for e in m.electrolyzer_options))
    m.fc_capacity = Expression(expr=sum(m.z_cap_fc[fc] for fc in m.fuel_cell_options))
    m.sale_revenue = Expression(expr=(m.p_h2 - m.c_del) * m.h2_sold_kg)
    m.subsidy = Expression(expr=m.phi * m.s_kg * m.h2_sold_kg + m.s_cap * m.fc_capacity
                           + m.grant * m.el_capex_annual)
    base = m.objective.expr
    m.objective.deactivate()
    m.objective_market = Objective(expr=base + m.sale_revenue + m.subsidy, sense=maximize)


# ------------------------------------------------------------------------------
# Cases
# ------------------------------------------------------------------------------

def pareto_meta(site_key, year, case=None):
    """run_meta of the Pareto run with the same operating rules (curtailment, no import) and the
    same technology costs; None when no comparable run exists (e.g. the IEA electrolyser case)."""
    case = case or {}
    if case.get('el_cost', 'dea') != 'dea':
        return None
    root = 'pareto_runs_2025_deterministic' if year == 2025 else 'pareto_runs_final_v2'
    root += ('_curt' if case.get('curt') else '') + ('_noimport' if case.get('no_import') else '')
    path = os.path.join(HERE, 'data', root, f'{site_key}_{year}', 'run_meta.json')
    return json.load(open(path)) if os.path.exists(path) else None


def run_case(site_key, year, study, case, args, solver, state):
    tag = P.dataset_tag_for(year)
    model, meta = P.build(site_key, year, args.config_path, args.version, args.tech_data, tag,
                          tech_scale=P.tech_scale_for(year, case['el_cost']))
    config = R.load_config(args.config_path)
    # operating rules first: the green rule refers to the curtailed PV output
    R.apply_operating_rules(model, curtail=case['curt'], no_import=case['no_import'])
    if case['mandate'] == 'none':
        remove_mandate(model, config, ['Hydrogen Storage', 'Electrolyzer', 'Fuel Cell'])
    elif case['mandate'] == 'fc_optional':
        remove_mandate(model, config, ['Fuel Cell'])
    elif case['mandate'] in ('free', 'free0'):
        remove_mandate(model, config, ['Battery', 'Hydrogen Storage', 'Electrolyzer', 'Fuel Cell'],
                       keep_floor=case['mandate'] == 'free')
    case = dict(case, year=year, region=REGION[site_key])
    extend(model, config, meta['plant_capacity_mw'], case)
    model.epsilon_capex.set_value(1e9)   # epsilon constraint slack: max-profit solve
    label = ', '.join(f'{k}={v}' for k, v in case.items()
                      if k in CASE_DEFAULTS and v != CASE_DEFAULTS[k])
    if args.dry_run:
        print(f'  [{label or "defaults"}] built, not solved')
        return None

    ok, result, seconds = R.solve_once(solver, model, study)
    if not ok:
        raise RuntimeError(f'no solution: {result.solver.termination_condition}')
    m = model
    net_profit = value(m.objective_market) - value(m.augmentation_weight) * value(m.s_slack)
    kw = meta['plant_capacity_mw'] * 1e3
    row = dict(area=site_key, year=year, study=study,
               **{k: v for k, v in case.items() if k != 'year'}, dataset_tag=tag,
               plant_capacity_mw=meta['plant_capacity_mw'], net_profit=net_profit,
               net_profit_per_kw=net_profit / kw, ccapex=value(m.Ccapex),
               h2_sold_kt=value(m.h2_sold_kg) / 1e6, sale_revenue=value(m.sale_revenue),
               subsidy_paid=value(m.subsidy), phi=value(m.phi),
               offtake_mw=value(m.Q_bar) if case['offtake'] == 'baseload' else None,
               solve_seconds=seconds, **R.snapshot(m), **state)
    el_in = 365 * sum(value(m.pi[t, w]) * sum(value(m.z_el_in[e, t, w]) for e in m.electrolyzer_options)
                      for t in m.t for w in m.w)
    fc_out = 365 * sum(value(m.pi[t, w]) * sum(value(m.z_fc_out[f, t, w]) for f in m.fuel_cell_options)
                       for t in m.t for w in m.w)
    row.update(el_full_load_h=el_in / row['el_capacity_mw'] if row['el_capacity_mw'] else 0.0,
               fc_out_mwh=fc_out, el_in_mwh=el_in,
               **energy_accounting(m, site_key, year, study, case,
                                   run=dict(version=args.version, tech_data=args.tech_data,
                                            config=os.path.basename(args.config_path))),
               data_version=args.version, tech_data=args.tech_data, config=os.path.basename(args.config_path))
    ref = pareto_meta(site_key, year, case)
    if ref:
        row['pareto_max_profit'] = ref['max_profit']
        row['gain_vs_pareto'] = net_profit - ref['max_profit']
        if study == 'check':
            rel = (net_profit - ref['max_profit']) / abs(ref['max_profit'])
            flag = '' if abs(rel) <= 2e-3 else '  <-- CHECK: does not reproduce the Pareto run'
            print(f'    reproduction: {net_profit / 1e6:.3f} vs {ref["max_profit"] / 1e6:.3f} M€/yr ({rel:+.2%}){flag}')
    print(f"    [{label}] profit {net_profit / 1e6:.2f} M€/yr | {row['Electrolyzer']} "
          f"{row['el_capacity_mw']:.1f} MW, {row['Hydrogen']} {row['h2_capacity_mwh']:.0f} MWh, "
          f"{row['FuelCell']} {row['fc_capacity_mw']:.1f} MW | H2 sold {row['h2_sold_kt']:.2f} kt/yr")
    return row


def case_id(site_key, year, study, case, run=None):
    """Readable file stem plus a short hash of every case setting and the run settings."""
    parts = [site_key, str(year), study, f"m-{case.get('matching') or ('green' if case['green'] else 'none')}",
             f"p{case['h2_price']:g}", f"s{case['s_kg']:g}", case['el_cost']]
    parts += ['curt'] if case['curt'] else []
    parts += ['noimport'] if case['no_import'] else []
    keyed = {k: case[k] for k in sorted(case) if k not in ('year', 'region')}
    digest = hashlib.sha1(json.dumps([keyed, run or {}], sort_keys=True, default=str).encode()).hexdigest()[:8]
    return '_'.join(parts + [digest])


def energy_accounting(m, site_key, year, study, case, run=None):
    """Annual electricity flows behind the hydrogen [MWh/yr], and an hourly profile (expected
    over scenarios, per representative-day hour) saved for the CO2 accounting: electrolyser
    input, its PV and grid parts, grid import and the day-ahead price."""
    T = sorted(m.t)
    pw = lambda t, w: value(m.pi[t, w]) * 365
    el = {(t, w): sum(value(m.z_el_in[e, t, w]) for e in m.electrolyzer_options) for t in T for w in m.w}
    pv_av = {(t, w): value(m.e[t, w]) - (value(m.e_curt[t, w]) if hasattr(m, 'e_curt') else 0.0)
             for t in T for w in m.w}
    # physical split at the connection point: the electrolyser uses the plant's PV first; the rest
    # is grid power (battery discharge counts as grid here, which is conservative for CO2)
    grid_el = {(t, w): max(0.0, el[t, w] - pv_av[t, w]) for t in T for w in m.w}
    flow = {(t, w): value(m.eD[t]) + value(m.eUP[t, w]) + value(m.eDW[t, w]) for t in T for w in m.w}
    rows = []
    for t in T:
        wsum = sum(pw(t, w) for w in m.w)   # days per year represented by this hour
        rows.append(dict(t=t, rep_day=t // 24, hour=t % 24, days_per_year=wsum,
                         el_in_mw=sum(pw(t, w) * el[t, w] for w in m.w) / wsum,
                         grid_el_mw=sum(pw(t, w) * grid_el[t, w] for w in m.w) / wsum,
                         import_mw=sum(pw(t, w) * max(0.0, -flow[t, w]) for w in m.w) / wsum,
                         price=sum(pw(t, w) * value(m.lambdaD[t, w]) for w in m.w) / wsum))
    prof = pd.DataFrame(rows)
    os.makedirs(PROFILE_DIR, exist_ok=True)
    cid = case_id(site_key, year, study, case, run)
    prof.to_csv(os.path.join(PROFILE_DIR, cid + '.csv'), index=False)
    annual = lambda col: float((prof[col] * prof['days_per_year']).sum())
    grid = annual('grid_el_mw')
    return dict(case_id=cid, grid_el_mwh=grid, pv_el_mwh=annual('el_in_mw') - grid,
                grid_import_mwh=annual('import_mw'),
                curtailed_mwh=(365 * sum(value(m.pi[t, w]) * value(m.e_curt[t, w]) for t in T for w in m.w)
                               if hasattr(m, 'e_curt') else 0.0))


def save(rows, version):
    os.makedirs(OUT_DIR, exist_ok=True)
    path = os.path.join(OUT_DIR, f'results_{version}.csv')
    new = pd.DataFrame(rows)
    if os.path.exists(path):
        new = pd.concat([pd.read_csv(path), new], ignore_index=True)
    new.to_csv(path, index=False)
    return path


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('study', choices=sorted(STUDIES))
    ap.add_argument('targets', nargs='+', help=f"'Area:Year' pairs, or 'all' (4 sites, {DEFAULT_YEAR})")
    ap.add_argument('--h2-price', type=float, default=None, help='override the study H2 price [€/kg]')
    ap.add_argument('--delivery-cost', type=float, default=None, help='€/kg deducted from the H2 price')
    ap.add_argument('--s-kg', type=float, default=None, help='override the premium sweep [€/kg]')
    ap.add_argument('--eua-path', choices=sorted(EUA_PATHS), default=None,
                    help='EU ETS path for the EU green-rule threshold (default uba)')
    ap.add_argument('--s-cap', type=float, default=None, help='override the capacity-payment sweep [€/kW·yr]')
    ap.add_argument('--h2-prices', type=float, nargs='+', default=None,
                    help='override the price sweep [€/kg] (study C)')
    ap.add_argument('--matching', nargs='+', default=None, choices=MATCHING,
                    help='override the matching rules (study C)')
    ap.add_argument('--el-cost', nargs='+', default=None, choices=['dea', 'iea'],
                    help='electrolyser cost case(s): Vsa5/DEA or IEA GHR 2026')
    ap.add_argument('--curtail', action='store_true', help='PV may be curtailed at no cost')
    ap.add_argument('--no-import', action='store_true',
                    help='no grid electricity into the hybrid plant (day-ahead and balancing)')
    ap.add_argument('--data-version', dest='version', default='v2', choices=sorted(R.DATA_VERSIONS))
    ap.add_argument('--tech-data', default='Vsa5')
    ap.add_argument('--config', dest='config_path',
                    default=os.path.join(P.DEFAULT_CODE_ROOT, 'config_Vsa5_kin.yaml'))
    ap.add_argument('--solver', default='gurobi_ampl')
    ap.add_argument('--code-root', default=P.DEFAULT_CODE_ROOT)
    ap.add_argument('--dry-run', action='store_true', help='build the extended models only')
    args = ap.parse_args()

    targets = ([(s, DEFAULT_YEAR) for s in R.SITES] if args.targets == ['all'] else
               [(t.split(':')[0], int(t.split(':')[1])) for t in args.targets])
    base_cases = STUDIES[args.study]
    if args.h2_prices or args.matching or args.el_cost:   # rebuild the sweep from the lists given
        prices = args.h2_prices or sorted({c['h2_price'] for c in base_cases})
        rules = args.matching or list(dict.fromkeys(c.get('matching') for c in base_cases))
        costs = args.el_cost or list(dict.fromkeys(c.get('el_cost', 'dea') for c in base_cases))
        protos = []
        for c in base_cases:
            proto = {k: v for k, v in c.items() if k not in ('h2_price', 'matching', 'el_cost')}
            if proto not in protos:
                protos.append(proto)
        base_cases = [dict(proto, h2_price=p, matching=r, el_cost=c)
                      for proto in protos for c in costs for r in rules for p in prices]
    cases = []
    for c in base_cases:
        case = dict(CASE_DEFAULTS, **c, curt=args.curtail, no_import=args.no_import)
        if args.h2_price is not None:
            case['h2_price'] = args.h2_price
        if args.delivery_cost is not None:
            case['delivery_cost'] = args.delivery_cost
        if args.s_kg is not None:
            case['s_kg'] = args.s_kg
        if args.s_cap is not None:
            case['s_cap'] = args.s_cap
        if args.eua_path is not None:
            case['eua_path'] = args.eua_path
        if case not in cases:   # an override collapses a sweep to one case
            cases.append(case)

    state = P.code_state()
    print(f"model code: {P.CODE_ROOT} @ {state['commit'][:7]}"
          f"{' (src/ has uncommitted changes)' if state['src_dirty'] else ''}")
    solver = None if args.dry_run else R.make_solver(args.solver, mip_gap=MIP_GAP, time_limit=TIME_LIMIT)
    rows, path = [], None
    for site_key, year in targets:
        print(f'\n{site_key} {year} — study {args.study}')
        for case in cases:
            t0 = time.time()
            try:
                row = run_case(site_key, year, args.study, case, args, solver, state)
            except Exception as exc:
                print(f'  ❌ {site_key} {year} {case}: {exc}', file=sys.stderr)
                continue
            if row:
                path = save([row], args.version)   # append each case as it finishes
                rows.append(row)
            print(f'    ({time.time() - t0:.0f}s)')
    if path:
        print(f'\n✅ {len(rows)} cases -> {path}')


if __name__ == '__main__':
    main()
