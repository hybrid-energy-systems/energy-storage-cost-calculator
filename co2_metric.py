"""
CO2 metrics for case C (hydrogen sold at a fixed price, no mandate): post-processing, no solves.

Method agreed with the user step by step on 5 December 2026; every assumption below is stated in
the paper's Methods. Case C rows with grid import are used for every year present (2030, 2050);
the no-import runs are replaced by a reference line for completely clean hydrogen.

Measures [EUR/t CO2]
  (i)  break-even CO2 price of the plant's hydrogen, at each point of a supply curve:
           (hydrogen price - grey hydrogen cost without a carbon price) / CO2 avoided per kg
       i.e. the CO2 price at which grey hydrogen would cost as much as the plant's hydrogen
       (main figure). The price paid is used, not the plant's own cost.
  (ii) public cost per additional tonne of a premium that raises the price from one point of the
       supply curve to the next:
           price step x hydrogen sold at the higher price / additional CO2 avoided
       (text and Extended Data). A premium of s EUR/kg paid for T years acts like a price increase
       of phi x s over the electrolyser's life (run_h2_market.py); cost and abatement are both per
       year, so phi cancels.
  clean reference  (i) for hydrogen made without any grid power: (price - grey cost) / 8.9 kg
Comparison lines: the local carbon price (EU ETS, UBA/Prognos 2026; California cap-and-invest floor
path, the 2050 value assuming the programme continues past its 1 January 2046 sunset; New York
none) and the IEA benchmark USD 250/t (Global Hydrogen Review 2026, pp. 118 and 138: about 45 % of
low-emissions hydrogen demand below it by 2035, Net Zero scenario).

The plant's hydrogen's own CO2 [kg CO2/kg H2] = grid electricity into the electrolyser x grid
emission factor / hydrogen sold.
  - Grid electricity per representative-day hour comes from the case's hourly profile
    (data/h2_market/profiles): the electrolyser input not covered by the plant's own PV in the
    same hour. Battery discharge into the electrolyser therefore counts as grid power, even when
    the battery was charged from the plant's own PV; this can only overstate the emissions.
  - Emission factors [g CO2/kWh]: average (not marginal) intensity, direct CO2 only.
      grid_avg     main case: the projected yearly mean of the year, every hour alike (UBA
                   Treibhausgas-Projektionen 2026, with-measures scenario, for Germany; EIA AEO2026
                   reference case for California and New York)
      today_avg    pessimistic check: the measured 2025 yearly mean of consumed electricity, every
                   hour alike (EIA-930 for CAISO and NYISO: total CO2 / total consumption, 181 and
                   263; CO2Map.de for Germany: time average of the hourly values, 288, as the file
                   has no consumption volumes)
      grid_hourly  timing check (Supplementary Information): the 2025 hourly intensity in local
                   standard time, averaged over the 2025 calendar days of each representative day
                   (the dataset's day-to-regime map of the year), scaled to the projected mean
      legal        "on paper": grid power that the case's matching rule accepts counts as zero,
                   other grid power at the legal value (EU, Delegated Regulation 2023/1185 Part C:
                   Germany 357.5 g/kWh; US, 45VH2-GREET regional averages: California 230, New York
                   280), the same treatment in both regions. Flag: whether the hydrogen meets the
                   EU limit of a 70 % saving, at most 3.384 kg CO2e/kg, used as a common yardstick
                   for the US plants too. Under current EU and US law only hourly matching is
                   accepted from 2030; the annual and monthly runs show what a looser rule would
                   certify. The model's EU rule assumes new, unsubsidised PV built with the
                   electrolyser in the same bidding zone.
CO2 avoided per kg = 8.9 kg CO2/kg (steam methane reforming without capture, direct; IEA) - own CO2.
Grey hydrogen cost without a carbon price [EUR2025/kg] = gas use x gas price + 0.37 non-fuel cost
(new build, IEA capital and O&M at 8 %); gas use 43.9 kWh/kg on the net calorific basis of the UBA
prices (Germany) and 48.65 kWh/kg on the gross basis of the AEO2026 Henry Hub prices (US), i.e. a
reformer of 76 % LHV efficiency.

Parameters and sources: reports/Hydrogen economics parameter sources.md (rows G1, G5, S2, S4, S6,
S9, C2, C9, C10) and data/emissions/README.md. All values in EUR2025 at 1.13 USD/EUR.

Results:
  data/h2_market/co2_cases.csv   one row per case: grid electricity, own CO2 per kg on each basis,
                                 CO2 avoided, break-even CO2 price (i), clean reference, legal
                                 emissions and the EU-limit flag, comparison lines
  data/h2_market/co2_steps.csv   one row per price step and basis: public cost, additional hydrogen
                                 and CO2, cost per additional tonne (ii)

Usage:
    python co2_metric.py                 # all case C rows with import in the current results file
    python co2_metric.py --check         # emission-factor diagnostics only
"""

import argparse
import os
import sys

import numpy as np
import pandas as pd

HERE = os.path.dirname(os.path.abspath(__file__))
H2_DIR = os.path.join(HERE, 'data', 'h2_market')
EM_DIR = os.path.join(HERE, 'data', 'emissions')
RESULTS = os.path.join(H2_DIR, 'results_v2.csv')
PROFILES = os.path.join(H2_DIR, 'profiles')

LB_TO_G = 453.59237
USD_PER_EUR = 1.13                       # ECB 2025 average (register)
IEA_BENCHMARK = 250 / USD_PER_EUR        # EUR/t

SITES = {   # area -> (region, dataset stem, combined-dataset folder, UTC offset of local standard time)
    '50Hertz': ('DE', 'DE_50HZ_weesow', 'results_de_v2', 1),
    'TenneT': ('DE', 'DE_TTG_schornhof', 'results_de_v2', 1),
    'CAISO': ('US', 'US_CAISO_solarstar', 'results_usa_v2', -8),
    'NYISO': ('US', 'US_NYISO_cider', 'results_usa_v2', -5),
}
# projected yearly mean grid intensity [g CO2/kWh], data/emissions/README.md
GRID_PROJECTION = {
    'DE': {2030: 121.1, 2040: 47.6, 2050: 43.3},     # UBA, with-measures scenario
    'CAISO': {2030: 137, 2040: 63, 2050: 73},       # EIA AEO2026 reference case
    'NYISO': {2030: 159, 2040: 92, 2050: 112},      # EIA AEO2026 reference case
}
LEGAL_GRID = {'DE': 357.5, 'CAISO': 230.0, 'NYISO': 280.0}   # g CO2(e)/kWh, see module doc
LEGAL_ACCEPTED = ('annual', 'monthly', 'hourly')             # rules whose grid power counts as zero
EU_LIMIT = 3.384                     # kg CO2e/kg H2: 30 % of 94 g CO2e/MJ x 120 MJ/kg (register S9)
GREY_EMISSIONS = 8.9                 # kg CO2/kg H2, unabated reforming, direct (register S6)
NON_FUEL = 0.37                      # EUR2025/kg H2, new-build reformer (register S4)
GAS = {   # region -> (kWh of gas per kg H2 on the price's calorific basis, {year: EUR2025/MWh})
    'DE': (43.9, {2030: 21.6, 2050: 18.5}),     # UBA/Prognos 2026, net calorific (G1, S2)
    'US': (48.65, {2030: 13.5, 2050: 14.0}),    # EIA AEO2026 Henry Hub, gross calorific (G5, S2)
}
CARBON_PRICE = {   # EUR2025/t CO2, comparison line only (register C2, C9, C10)
    'DE': {2030: 86.5, 2050: 205.0},           # EU ETS, UBA/Prognos 2026
    'CAISO': {2030: 29.2, 2050: 59.6},          # floor path; 2050 = 2045 value, programme assumed to continue
    'NYISO': {2030: 0.0, 2050: 0.0},            # no carbon price on reformer hydrogen
}
BASES = ('grid_avg', 'today_avg', 'grid_hourly')


def grid_key(area):
    return 'DE' if SITES[area][0] == 'DE' else area


def grey_cost(area, year):
    """Grey hydrogen cost without a carbon price [EUR2025/kg]: gas plus non-fuel cost."""
    kwh, price = GAS[SITES[area][0]]
    return kwh * price[year] / 1e3 + NON_FUEL


# ------------------------------------------------------------------------------
# Grid emission factors
# ------------------------------------------------------------------------------

def hourly_2025(area):
    """2025 hourly intensity of consumed electricity [g/kWh], indexed by local standard time."""
    _, _, _, offset = SITES[area]
    if grid_key(area) == 'DE':
        d = pd.read_csv(os.path.join(EM_DIR, 'DE_co2map_hourly_2025.csv'))
        utc = pd.to_datetime(d['utc'], utc=True).dt.tz_localize(None)
        g = d['consumption_g_per_kwh'].astype(float)
    else:
        ba = 'CISO' if area == 'CAISO' else 'NYIS'
        d = pd.read_csv(os.path.join(EM_DIR, f'{ba}_eia930_hourly_co2_2025.csv'))
        utc = pd.to_datetime(d['UTC time'])
        g = d['CO2 Emissions Intensity for Consumed Electricity'].astype(float) * LB_TO_G
    s = pd.Series(g.to_numpy(), index=utc + pd.Timedelta(hours=offset)).sort_index()
    s = s[~s.index.duplicated()]
    full = pd.date_range('2025-01-01 00:00', '2025-12-31 23:00', freq='h')
    s = s.reindex(s.index.union(full)).interpolate(limit_direction='both').reindex(full)
    return s


def measured_2025_mean(area):
    """Measured 2025 yearly mean of consumed electricity [g/kWh] (pessimistic check): total CO2
    divided by total consumption for CAISO and NYISO (EIA-930); for Germany the time average of
    CO2Map.de's hourly values, which come without consumption volumes."""
    if grid_key(area) == 'DE':
        d = pd.read_csv(os.path.join(EM_DIR, 'DE_co2map_hourly_2025.csv'))
        return float(d['consumption_g_per_kwh'].astype(float).mean())
    ba = 'CISO' if area == 'CAISO' else 'NYIS'
    d = pd.read_csv(os.path.join(EM_DIR, f'{ba}_eia930_hourly_co2_2025.csv'))
    t = d['CO2 Emissions Consumed'].astype(float)                                # t CO2 per hour
    g = d['CO2 Emissions Intensity for Consumed Electricity'].astype(float) * LB_TO_G   # g/kWh
    ok = t.notna() & g.notna() & (g > 0)
    return float(t[ok].sum() / (t[ok] / g[ok]).sum())


def rep_day_order(area, year):
    """(season, regime) of each representative day, in the order of the combined dataset."""
    _, stem, folder, _ = SITES[area]
    df = pd.read_csv(os.path.join(HERE, 'data', folder, f'dataset_{stem}_2030-2050_actual.csv'))
    df = df[(df['Year'] == year) & (df['Area'] == area)]
    hours = [f'Price_Hour_{h}' for h in range(24)]
    order, prices = [], []
    for (s, c), g in df.groupby(['Season', 'Cluster'], sort=False):
        w = g['Scenario_Prob'].to_numpy()[:, None] / g['Scenario_Prob'].sum()
        order.append((s, int(c)))
        prices.append((w * g[hours].to_numpy()).sum(axis=0))
    return order, np.array(prices)


def rep_day_factors(area, year):
    """The measured 2025 yearly mean [g/kWh] and, for the timing check, factors per representative
    day x hour: the 2025 shape averaged over each regime's 2025 calendar days, scaled so that its
    time average equals the year's projected mean (a flat grid use would then give the main case,
    so the check isolates when the grid power is used)."""
    region, stem, _, _ = SITES[area]
    order, prices = rep_day_order(area, year)
    m = pd.read_csv(os.path.join(HERE, 'data', 'dataset_v2', region, 'mapping',
                                 f'day_cluster_map_{stem}_{year}.csv'))
    m = m[pd.to_datetime(m['Date']).dt.year == 2025]
    day_regime = {pd.Timestamp(d).date(): (s, int(c)) for d, s, c in zip(m['Date'], m['Season'], m['Cluster'])}
    s = hourly_2025(area)
    frame = pd.DataFrame({'g': s.to_numpy(), 'date': s.index.date, 'hour': s.index.hour})
    frame['regime'] = frame['date'].map(day_regime)
    frame = frame.dropna(subset=['regime'])
    by = frame.groupby(['regime', 'hour'])['g'].mean()
    f2025 = np.array([[by.loc[(k, h)] for h in range(24)] for k in order])
    scale = GRID_PROJECTION[grid_key(area)][year] / s.mean()
    return dict(order=order, prices=prices, grid_hourly=f2025 * scale,
                annual_2025=measured_2025_mean(area), scale=scale)


# ------------------------------------------------------------------------------
# Cases
# ------------------------------------------------------------------------------

def case_rows():
    """Case C supply-curve rows with grid import (the no-import runs are replaced by the clean
    reference line). Runs with a premium or other support (e.g. Table 1's premium row, also study C)
    are excluded: in the supply curves a premium is represented by the step between two prices."""
    r = pd.read_csv(RESULTS)
    r = r[(r['study'] == 'C') & (r['curt'] == True)].copy()
    r['no_import'] = r['no_import'].fillna(False).astype(bool)
    r = r[~r['no_import']]
    for col in ('s_kg', 's_cap', 'grant', 'delivery_cost'):
        r = r[r[col].fillna(0) == 0]
    key = ['area', 'year', 'matching', 'el_cost', 'h2_price']
    return r.drop_duplicates(key, keep='last').reset_index(drop=True)


def green_emissions(row, fac):
    """Electrolyser input and grid electricity [MWh/yr] and grid emissions [t/yr] of one case."""
    prof = pd.read_csv(os.path.join(PROFILES, row['case_id'] + '.csv'))
    prof = prof.sort_values(['rep_day', 'hour'])
    price = prof['price'].to_numpy().reshape(-1, 24)
    if price.shape != fac['prices'].shape or np.abs(price - fac['prices']).max() > 1e-6:
        raise ValueError(f"{row['case_id']}: representative days do not match the dataset order")
    weight = prof['days_per_year'].to_numpy().reshape(-1, 24)
    grid = prof['grid_el_mw'].to_numpy().reshape(-1, 24) * weight          # MWh/yr per day-hour
    gk, year = grid_key(row['area']), int(row['year'])
    grid_mwh = float(grid.sum())
    return dict(el_in_mwh=float((prof['el_in_mw'] * prof['days_per_year']).sum()),
                grid_mwh=grid_mwh,
                t_grid_avg=grid_mwh * GRID_PROJECTION[gk][year] / 1e3,      # g/kWh = kg/MWh
                t_today_avg=grid_mwh * fac['annual_2025'] / 1e3,
                t_grid_hourly=float((grid * fac['grid_hourly']).sum()) / 1e3,
                t_legal=0.0 if row['matching'] in LEGAL_ACCEPTED else grid_mwh * LEGAL_GRID[gk] / 1e3)


def evaluate(rows, factors):
    recs, mismatch = [], 0
    for _, row in rows.iterrows():
        area, year = row['area'], int(row['year'])
        q_kg = row['h2_sold_kt'] * 1e6
        e = green_emissions(row, factors[(area, year)])
        ref = row.get('grid_el_mwh')
        if pd.notna(ref) and abs(e['grid_mwh'] - ref) > 1e-6 * max(1.0, abs(ref)):
            mismatch += 1
        grey = grey_cost(area, year)
        rec = dict(area=area, year=year, matching=row['matching'], el_cost=row['el_cost'],
                   h2_price=row['h2_price'], h2_kt=row['h2_sold_kt'], el_mw=row['el_capacity_mw'],
                   el_in_mwh=e['el_in_mwh'], grid_mwh=e['grid_mwh'],
                   grid_share=e['grid_mwh'] / e['el_in_mwh'] if e['el_in_mwh'] > 0 else np.nan,
                   grey_cost=grey, case_id=row['case_id'])
        for basis in BASES + ('legal',):
            eg = e[f't_{basis}'] * 1e3 / q_kg if q_kg > 0 else np.nan          # kg CO2 per kg H2
            rec[f'e_own_{basis}'] = eg
            if basis == 'legal':
                rec['legal_meets_eu_limit'] = (eg <= EU_LIMIT) if q_kg > 0 else np.nan
                continue
            avoided = GREY_EMISSIONS - eg
            rec[f'avoided_{basis}'] = avoided
            rec[f'breakeven_{basis}'] = ((row['h2_price'] - grey) * 1e3 / avoided
                                         if q_kg > 0 and avoided > 0 else np.nan)
        rec['breakeven_clean'] = (row['h2_price'] - grey) * 1e3 / GREY_EMISSIONS
        rec['carbon_price'] = CARBON_PRICE[grid_key(area)][year]
        rec['iea_benchmark'] = IEA_BENCHMARK
        recs.append(rec)
    return pd.DataFrame(recs), mismatch


def premium_steps(cases, basis):
    """Measure (ii) between neighbouring prices of each supply curve."""
    col = f'avoided_{basis}'
    recs = []
    for key, g in cases.groupby(['area', 'year', 'matching', 'el_cost']):
        g = g.sort_values('h2_price')
        for lo, hi in zip(g.iloc[:-1].itertuples(), g.iloc[1:].itertuples()):
            if hi.h2_kt <= 0:
                continue
            a_lo = getattr(lo, col) if lo.h2_kt > 0 else 0.0
            a_hi = getattr(hi, col)
            step = hi.h2_price - lo.h2_price
            cost = step * hi.h2_kt * 1e6                                        # EUR/yr
            add_t = (hi.h2_kt * a_hi - lo.h2_kt * a_lo) * 1e3                    # t CO2/yr
            recs.append(dict(zip(['area', 'year', 'matching', 'el_cost'], key),
                             price_from=lo.h2_price, price_to=hi.h2_price, premium=step,
                             h2_from_kt=lo.h2_kt, h2_to_kt=hi.h2_kt,
                             windfall_share=lo.h2_kt / hi.h2_kt,
                             public_cost_meur=cost / 1e6, additional_co2_kt=add_t / 1e3,
                             cost_per_additional_t=cost / add_t if add_t > 0 else np.nan,
                             cost_per_t_all=step * 1e3 / a_hi if a_hi > 0 else np.nan,
                             carbon_price=hi.carbon_price, iea_benchmark=hi.iea_benchmark,
                             basis=basis))
    return pd.DataFrame(recs)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('--check', action='store_true', help='emission-factor diagnostics only')
    args = ap.parse_args()

    rows = case_rows()
    factors = {}
    for area, year in sorted({(a, int(y)) for a, y in zip(rows['area'], rows['year'])}):
        f = rep_day_factors(area, year)
        factors[(area, year)] = f
        gk = grid_key(area)
        print(f"{area} {year}: grid {GRID_PROJECTION[gk][year]} g/kWh projected, {f['annual_2025']:.0f} measured "
              f"in 2025; timing check {f['grid_hourly'].min():.0f}-{f['grid_hourly'].max():.0f} g/kWh; "
              f"grey hydrogen {grey_cost(area, year):.2f} EUR/kg without a carbon price; "
              f"carbon price {CARBON_PRICE[gk][year]:.1f} EUR/t")
    if args.check:
        return

    cases, mismatch = evaluate(rows, factors)
    if mismatch:
        print(f'WARNING: {mismatch} cases whose profile grid electricity differs from results_v2.csv')
    steps = pd.concat([premium_steps(cases, b) for b in BASES], ignore_index=True)
    cases.to_csv(os.path.join(H2_DIR, 'co2_cases.csv'), index=False)
    steps.to_csv(os.path.join(H2_DIR, 'co2_steps.csv'), index=False)
    print(f'\n{len(cases)} cases -> data/h2_market/co2_cases.csv; {len(steps)} price steps -> '
          f'data/h2_market/co2_steps.csv (IEA benchmark {IEA_BENCHMARK:.0f} EUR/t)')


if __name__ == '__main__':
    sys.exit(main())
