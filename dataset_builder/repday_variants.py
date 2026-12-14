"""
Representative-day variants of the 2050 dataset for the tier-2 robustness check (main model).

    A  k5    5 regimes per season (20 representative days) instead of 3. The dataset builder's own
             pipeline (run_all + combine_stochastic) with n_clusters_per_season = 5, from the
             cached weather and price data; the builder tree goes to data/dataset_v2_k5.
    A' k5s   variant A with PV output scaled uniformly so that its annual energy equals the paper's
             12-day dataset. Each regime's five PV scenarios are random draws whose mean can differ
             from the regime's member days by tens of per cent; over the year these errors largely
             cancel in the 12-day dataset (-2 % against the 11-year mean at Weesow-Willmersdorf)
             but not in A (+5 %). A' isolates the effect of more regimes from that sampling noise.
    B  k3x   the paper's 12 days plus, per season, three extreme days of the 2025 base year as
             one-day regimes: the day with the highest price, the lowest price and the largest
             daily spread (day-ahead prices projected to 2050 exactly as in the dataset). Each
             extreme day replaces the same calendar date of the mapping year, so it enters the
             calendar at its real time of year and takes one day's weight from its old regime.

Both are written next to the dataset the paper uses, under their own tags, so nothing existing
is overwritten:
    data/results_<region>_v2/dataset_<site>_2050_<tag>.csv
    data/results_<region>_v2/day_to_cluster_mapping_<site>_2050_<tag>.csv
and read by the model with --data-version v2 --dataset-tag 2050_<tag>. The model needs the
number of regimes per season to be read from the data (tier-2 code change) before it can use them.

    python -m dataset_builder.repday_variants k5 k3x
    python -m dataset_builder.repday_variants k3x --site DE_50HZ_weesow
"""

import argparse
import copy
import sys
from pathlib import Path

import numpy as np
import pandas as pd

from . import combine_stochastic as CS
from . import common as DBC
from . import generation as DBG
from . import prices as DBP
from . import run_all as DBR
from .combine_to_usa_format import DOWN_COLS, PRICE_COLS, PV_COLS, REPO, SITES, UP_COLS

YEAR, BASE_YEAR = 2050, 2025
TREE_K5 = REPO / 'data' / 'dataset_v2_k5'
SEASONS = ['Spring', 'Summer', 'Fall', 'Winter']
HOURS = range(24)


def tagged_paths(site_id, tag):
    out_dir = CS.out_dir_for(site_id)
    return (out_dir / f'dataset_{site_id}_{YEAR}_{tag}.csv',
            out_dir / f'day_to_cluster_mapping_{site_id}_{YEAR}_{tag}.csv')


def save(site_id, tag, wide, d2c):
    ds_path, map_path = tagged_paths(site_id, tag)
    for p in (ds_path, map_path):
        if p.exists():
            raise SystemExit(f'{p} exists; delete it first if it should be rebuilt')
    rounding = {**{c: 2 for c in PV_COLS + PRICE_COLS + UP_COLS + DOWN_COLS},
                'Cluster_Prob': 6, 'Scenario_Prob': 6, 'Season_Prob': 6}
    wide.round(rounding).to_csv(ds_path, index=False)
    d2c.assign(Date=pd.to_datetime(d2c['Date']).dt.date).to_csv(map_path, index=False)
    print(f'  saved {ds_path.relative_to(REPO)} ({len(wide)} rows) and {map_path.name}')


# ---------------------------------------------------------------------------
# Variant A: five regimes per season, through the builder's own pipeline
# ---------------------------------------------------------------------------
def build_k5(site_ids, k=5):
    cfg = DBC.load_config()
    cfg = copy.deepcopy(cfg)
    cfg['projection']['clustering']['n_clusters_per_season'] = k
    cfg['sites']['target_years']['generation'] = [YEAR]
    cfg['sites']['target_years']['prices'] = [YEAR]
    regions = sorted({SITES[s]['region'] for s in site_ids})
    original = DBR.load_config
    DBR.load_config = lambda: cfg           # run_all reads its configuration through this name
    try:
        DBR.run(regions=regions, use_cache=True, out_dir=TREE_K5, price_scenarios=True)
    finally:
        DBR.load_config = original
    for site_id in site_ids:
        wide, d2c = CS.build(site_id, [YEAR], 'actual', dataset_dir=TREE_K5, verbose=True)
        print(CS.check(wide, d2c).to_string(index=False))
        save(site_id, f'k{k}', wide, d2c)


# ---------------------------------------------------------------------------
# Variant B: the paper's 12 days plus three extreme days per season
# ---------------------------------------------------------------------------
def projected_base_year(site_id):
    """2025 hours projected to 2050 as in the dataset: PV [MW] and the three price legs
    (day-ahead, up, down) in the objective's currency, as 365 x 24 arrays, plus the dates."""
    cfg = DBC.load_config()
    proj = cfg['projection']
    rk, region, site = next((rk, rg, s) for rk, rg, s in DBC.iter_sites(cfg) if s['id'] == site_id)
    hourly = REPO / 'data' / 'dataset_v2' / rk / 'hourly' / f'{site_id}_hourly_ac_mw_2015_2025.csv'
    sim = pd.read_csv(hourly, index_col='Time', parse_dates=True)
    projected = DBG.project_to_year(sim, site, rk, YEAR, proj['generation'])
    base = DBR.fetch_base_prices(rk, region, site, BASE_YEAR, use_cache=True)
    mkey = DBR.market_key(site)
    pcfg = proj['prices']
    da = DBP.project_prices(base['da'], projected['cf'].loc[str(BASE_YEAR)], mkey, YEAR, BASE_YEAR, pcfg)
    reg = {c: base[c] for c in ('reg_up', 'reg_dn', 'reg_cap') if c in base.columns}
    _, up, dw = DBC.form_balancing_legs(da, pcfg['balancing'][mkey], pcfg['spread_scaling'][YEAR],
                                         pcfg['floor'][mkey], **reg)
    fx = pcfg['currency']['to_target'][mkey] if pcfg.get('currency', {}).get('enabled') else 1.0
    idx = pd.date_range(f'{BASE_YEAR}-01-01', periods=365 * 24, freq='h')
    out = {}
    for name, s, f in (('pv', projected['p_ac_mw'], 1.0), ('da', da, fx), ('up', up, fx), ('dw', dw, fx)):
        s = pd.Series(s).reindex(idx)
        out[name] = (s.interpolate().bfill().ffill() * f).to_numpy().reshape(365, 24)
    out['dates'] = idx[::24]
    return out


def build_k3x(site_ids, n_extreme=3):
    for site_id in site_ids:
        area = SITES[site_id]['area']
        stem_tag = f'{site_id}_2030-2050_actual'
        out_dir = CS.out_dir_for(site_id)
        wide = pd.read_csv(out_dir / f'dataset_{stem_tag}.csv')
        wide = wide[(wide['Year'] == YEAR) & (wide['Area'] == area)].reset_index(drop=True)
        d2c = pd.read_csv(out_dir / f'day_to_cluster_mapping_{stem_tag}.csv')
        d2c = d2c[(d2c['Year'] == YEAR) & (d2c['Area'] == area)].copy()
        d2c['Date'] = pd.to_datetime(d2c['Date'])
        d2c = d2c.sort_values('Date').reset_index(drop=True)
        k0 = int(wide['Cluster'].max()) + 1
        scen_ids = sorted(wide['Scenario_ID'].unique())

        base = projected_base_year(site_id)
        base_season = d2c.set_index(d2c['Date'].dt.strftime('%m-%d'))['Season']
        new_rows, picked = [], []
        for season in SEASONS:
            days = [i for i, d in enumerate(base['dates'])
                    if base_season.get(d.strftime('%m-%d')) == season]
            da = base['da'][days]
            chosen = []
            for crit in (da.max(axis=1), -da.min(axis=1), da.max(axis=1) - da.min(axis=1)):
                for j in np.argsort(-crit):
                    if days[j] not in chosen:
                        chosen.append(days[j])
                        break
            for n, i in enumerate(chosen[:n_extreme]):
                cluster = k0 + n
                date = base['dates'][i]
                # the mapping-year day with the same calendar date becomes this one-day regime
                hit = d2c.index[d2c['Date'].dt.strftime('%m-%d') == date.strftime('%m-%d')]
                assert len(hit) == 1 and d2c.loc[hit[0], 'Season'] == season, (site_id, date)
                old = int(d2c.loc[hit[0], 'Cluster'])
                d2c.loc[hit[0], 'Cluster'] = cluster
                picked.append(dict(season=season, cluster=cluster, base_date=date.date(),
                                   mapping_date=d2c.loc[hit[0], 'Date'].date(), replaced_cluster=old,
                                   da_max=round(float(base['da'][i].max()), 1),
                                   da_min=round(float(base['da'][i].min()), 1),
                                   pv_mwh=round(float(base['pv'][i].sum()), 1)))
                proto = wide[wide['Season'] == season].iloc[0]
                for sid in scen_ids:
                    row = proto.copy()
                    row['Cluster'], row['Scenario_ID'] = cluster, sid
                    row['Scenario_Prob'] = 1.0 / len(scen_ids)
                    for h in HOURS:
                        row[f'PV_Hour_{h}'] = base['pv'][i][h]
                        row[f'Price_Hour_{h}'] = base['da'][i][h]
                        row[f'Price_Up_Hour_{h}'] = base['up'][i][h]
                        row[f'Price_Down_Hour_{h}'] = base['dw'][i][h]
                    new_rows.append(row)
        wide = pd.concat([wide, pd.DataFrame(new_rows)], ignore_index=True)
        # cluster weights from the calendar the model links over (the model's corrected_pi
        # recomputes them the same way)
        counts = d2c.groupby(['Season', 'Cluster']).size()
        season_days = d2c.groupby('Season').size()
        wide['Cluster_Prob'] = [counts.get((s, c), 0) / season_days[s]
                                for s, c in zip(wide['Season'], wide['Cluster'])]
        assert (wide['Cluster_Prob'] > 0).all(), 'a regime lost all its calendar days'
        wide = wide.sort_values(['Season', 'Cluster', 'Scenario_ID'],
                                key=lambda s: s.map({x: i for i, x in enumerate(SEASONS)})
                                if s.name == 'Season' else s).reset_index(drop=True)
        print(f'{site_id}: extreme days')
        print(pd.DataFrame(picked).to_string(index=False))
        print(CS.check(wide, d2c[['Date', 'Area', 'Year', 'Season', 'Cluster']]).to_string(index=False))
        save(site_id, f'k{k0}x', wide, d2c[['Date', 'Area', 'Year', 'Season', 'Cluster']])


def annual_pv(wide):
    w = wide['Season_Prob'] * wide['Cluster_Prob'] * wide['Scenario_Prob']
    return float((w * wide[PV_COLS].sum(axis=1)).sum() * 365)


def build_k5s(site_ids):
    for site_id in site_ids:
        area = SITES[site_id]['area']
        out_dir = CS.out_dir_for(site_id)
        base = pd.read_csv(out_dir / f'dataset_{site_id}_2030-2050_actual.csv')
        base = base[(base['Year'] == YEAR) & (base['Area'] == area)]
        a_path, a_map = tagged_paths(site_id, 'k5')
        wide = pd.read_csv(a_path)
        d2c = pd.read_csv(a_map)
        factor = annual_pv(base) / annual_pv(wide)
        wide[PV_COLS] = wide[PV_COLS] * factor
        print(f'{site_id}: PV scaled by {factor:.4f} to the 12-day annual energy '
              f'({annual_pv(base) / 1e3:.1f} GWh)')
        d2c['Date'] = pd.to_datetime(d2c['Date'])
        print(CS.check(wide, d2c).to_string(index=False))
        save(site_id, 'k5s', wide, d2c)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('variants', nargs='+', choices=['k5', 'k5s', 'k3x'])
    ap.add_argument('--site', action='append', choices=list(SITES),
                    help='repeatable; default: DE_50HZ_weesow and US_CAISO_solarstar')
    args = ap.parse_args()
    sites = args.site or ['DE_50HZ_weesow', 'US_CAISO_solarstar']
    if 'k5' in args.variants:
        build_k5(sites)
    if 'k5s' in args.variants:
        build_k5s(sites)
    if 'k3x' in args.variants:
        build_k3x(sites)
    return 0


if __name__ == '__main__':
    sys.exit(main())
