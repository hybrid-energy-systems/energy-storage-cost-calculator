"""
Build the deterministic (single-scenario) 2025 base case from the stochastic
2025 vintage.

2025 is an observed year, so there is nothing to be uncertain about: the run
should be a deterministic MILP, not a two-stage stochastic programme. The five
scenarios are collapsed to their probability-weighted mean, giving one scenario
per (season, cluster) with Scenario_Prob = 1.

Because the v2 price draws are mean-preserving by construction, averaging them
returns the deterministic cluster price vector exactly -- so this reproduces
what a v1-style deterministic price file would contain, without needing the v1
pipeline (which has no 2025 vintage).

Note for interpretation: with one scenario the plant has perfect foresight, so
it will schedule eD equal to its own output and drive the balancing variables
eUP/eDW to zero. Imbalance cost disappears and storage loses its hedging role;
the run measures arbitrage value under perfect foresight.
"""

import pandas as pd

import os
MAIN = os.path.join(os.environ.get('ESC_MAIN_TREE',
                    os.path.dirname(os.path.abspath(__file__))), 'data')

SITES = {
    'DE_50HZ_weesow':     f'{MAIN}/results_de_v2',
    'DE_TTG_schornhof':   f'{MAIN}/results_de_v2',
    'US_CAISO_solarstar': f'{MAIN}/results_usa_v2',
    'US_NYISO_cider':     f'{MAIN}/results_usa_v2',
}
KEYS = ['Area', 'Farm', 'Farm_MW', 'Season', 'Cluster', 'Cluster_Prob', 'Season_Prob']
YEAR = 2025


def collapse(site, folder):
    src = f'{folder}/dataset_{site}_2025-2050_actual.csv'
    d = pd.read_csv(src)
    d = d[d.Year == YEAR].copy()

    hourly = [c for c in d.columns if 'Hour_' in c]
    w = d['Scenario_Prob']
    out = []
    for keys, g in d.groupby(['Season', 'Cluster'], sort=False):
        gw = g['Scenario_Prob'] / g['Scenario_Prob'].sum()
        row = {k: g[k].iloc[0] for k in KEYS}
        row['Year'] = YEAR
        row['Scenario_ID'] = 1
        row['Scenario_Prob'] = 1.0
        for c in hourly:
            row[c] = float((g[c] * gw).sum())
        out.append(row)

    wide = pd.DataFrame(out)[['Area', 'Farm', 'Farm_MW', 'Year', 'Season', 'Cluster',
                              'Scenario_ID', 'Cluster_Prob', 'Scenario_Prob',
                              'Season_Prob'] + hourly]
    dst = f'{folder}/dataset_{site}_2025_deterministic.csv'
    wide.round({**{c: 2 for c in hourly}, 'Cluster_Prob': 6,
                'Scenario_Prob': 6, 'Season_Prob': 6}).to_csv(dst, index=False)

    # the mapping is the 2025 slice of the stochastic mapping, unchanged
    m = pd.read_csv(f'{folder}/day_to_cluster_mapping_{site}_2025-2050_actual.csv')
    m = m[m.Year == YEAR]
    mdst = f'{folder}/day_to_cluster_mapping_{site}_2025_deterministic.csv'
    m.to_csv(mdst, index=False)
    return wide, m, dst, mdst


if __name__ == '__main__':
    for site, folder in SITES.items():
        wide, m, dst, mdst = collapse(site, folder)
        chk = wide.groupby('Season').Cluster.count().to_dict()
        print(f'{site:22s} -> {len(wide):3d} rows ({chk}), mapping {len(m)} days')
        print(f'{"":22s}    {dst.split("/data/")[-1]}')
