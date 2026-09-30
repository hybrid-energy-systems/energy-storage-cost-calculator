"""
Assemble ONE site across SEVERAL vintages into the wide row format of
01_generate_datasets_usa.ipynb, with one representative calendar year of
chronological days per vintage.

    python -m dataset_builder.build_usa_multiyear

Design decisions this implements (see DATASET_README.md):

  * CLUSTER FITTING IS UNCHANGED. Clusters, scenarios and prices are read
    straight out of data/dataset_v1/, which fits on the full 2015-2025 weather
    record. Nothing is refitted here.

  * THE MAPPING IS A CHRONOLOGICAL INDEX, NOT A RESAMPLE. Each vintage gets one
    ordered calendar year of real dates, so a seasonal-storage model can carry
    an inter-period state across 365 days in sequence:

        2030 <- the 365 days of 2021
        2040 <- the 365 days of 2022
        2050 <- the 365 days of 2023

    2021-2023 are used because none is a leap year, so every vintage has
    exactly 365 days and the inter-period loop has no off-by-one.

  * PROBABILITIES STAY 11-YEAR BASED (option a). Cluster_Prob and Season_Prob
    describe the scenario set, which is fitted on the full record; the mapping
    is an ordering device and is not a weighting source. A consequence worth
    knowing: the observed cluster frequencies within any single representative
    year will NOT exactly equal Cluster_Prob. If a downstream model derives
    weights by counting the mapping rather than reading them from the dataset,
    this choice is wrong for it and the probabilities must be recomputed from
    the representative year instead.

  * Because 2021, 2022 and 2023 had different weather, the ORDER in which day
    types occur through the year differs between vintages. Any difference in
    seasonal-storage cycling between 2030 and 2050 is therefore partly
    weather-of-that-year rather than vintage. The scenario VALUES are
    unaffected -- they come from the same 11-year fit.
"""

import argparse

import numpy as np
import pandas as pd

from .combine_to_usa_format import (
    DOWN_COLS, KEYS, PRICE_COLS, PV_COLS, REPO, SITES, UP_COLS, combine,
)
from .combine_to_usa_format import OUT_DIR as USA_OUT_DIR

# Which historical calendar year stands in for which vintage.
# One complete NON-LEAP calendar year per vintage, so every vintage has exactly
# 365 days and the inter-period state equation needs no special case.
# 2025 is the observed base year: it is mapped to its own weather, so the base
# case pairs the observed 2025 prices with the weather that actually occurred
# alongside them, rather than with a borrowed year.
REPRESENTATIVE_YEAR = {2025: 2025, 2030: 2021, 2040: 2022, 2050: 2023}

# German output is kept out of results_usa/ (wrong label) and out of
# results_germany/ (owned by 01_generate_datasets.ipynb, different schema).
DE_OUT_DIR = REPO / "data" / "results_de"


def out_dir_for(site_id):
    return DE_OUT_DIR if SITES[site_id]["region"] == "DE" else USA_OUT_DIR


def build(site_id, years, variant):
    wides, maps = [], []

    for year in years:
        wide, d2c_full = combine(site_id, year, variant)
        wides.append(wide)

        rep = REPRESENTATIVE_YEAR[year]
        sel = d2c_full[d2c_full["Date"].dt.year == rep].copy()
        if sel.empty:
            raise SystemExit(f"no days found for representative year {rep}")
        # Keep the real historical Date; Year names the vintage it represents.
        sel["Year"] = year
        maps.append(sel.sort_values("Date"))
        print(f"  {year}: {len(wide)} scenario rows | mapping <- {rep} "
              f"({len(sel)} days, {sel.Date.min().date()} .. {sel.Date.max().date()})")

    wide = pd.concat(wides, ignore_index=True)
    d2c = pd.concat(maps, ignore_index=True)[["Date", "Area", "Year", "Season", "Cluster"]]
    return wide, d2c


def check(wide, d2c):
    assert not wide.duplicated(["Area", "Year", "Season", "Cluster", "Scenario_ID"]).any()
    assert wide.notna().all().all() and (wide[PV_COLS] >= 0).all().all()

    cl = wide.drop_duplicates(["Area", "Year", "Season", "Cluster"])
    assert np.allclose(cl.groupby(["Area", "Year", "Season"])["Cluster_Prob"].sum(), 1.0)
    assert np.allclose(
        wide.groupby(["Area", "Year", "Season", "Cluster"])["Scenario_Prob"].sum(), 1.0)
    assert np.allclose(
        cl.drop_duplicates(["Year", "Season"]).groupby("Year")["Season_Prob"].sum(), 1.0)

    # Row probabilities sum to 1 PER VINTAGE, not across the stacked file.
    w = wide["Season_Prob"] * wide["Cluster_Prob"] * wide["Scenario_Prob"]
    per_year = w.groupby(wide["Year"]).sum()
    assert np.allclose(per_year, 1.0), per_year.to_dict()

    assert (wide[UP_COLS].to_numpy() >= wide[PRICE_COLS].to_numpy() - 1e-9).all()
    assert (wide[DOWN_COLS].to_numpy() <= wide[PRICE_COLS].to_numpy() + 1e-9).all()

    # Every vintage must carry a complete, gap-free, strictly ordered year.
    for year, g in d2c.groupby("Year"):
        d = pd.DatetimeIndex(g["Date"])
        assert d.is_monotonic_increasing and d.is_unique, f"{year}: dates not ordered/unique"
        assert len(d) == 365, f"{year}: {len(d)} days, expected 365"
        assert (d.to_series().diff().dropna() == pd.Timedelta(days=1)).all(), \
            f"{year}: gaps in the calendar"
        assert set(g["Cluster"].unique()) <= set(wide["Cluster"].unique())

    rows = []
    for year, g in wide.groupby("Year"):
        gw = g["Season_Prob"] * g["Cluster_Prob"] * g["Scenario_Prob"]
        pv = (gw * g[PV_COLS].sum(axis=1)).sum() * 365
        mean_p = (gw * g[PRICE_COLS].mean(axis=1)).sum()
        cap = ((gw * (g[PV_COLS].to_numpy() * g[PRICE_COLS].to_numpy()).sum(axis=1)).sum()
               / (gw * g[PV_COLS].sum(axis=1)).sum())
        m = d2c[d2c["Year"] == year]
        rows.append({
            "Year": year, "rows": len(g), "prob_sum": round(gw.sum(), 10),
            "map_days": len(m), "map_from": m["Date"].dt.year.iloc[0],
            "PV_GWh": round(pv / 1e3, 1),
            "CF_%": round(100 * pv * 1e0 / (g.Farm_MW.iloc[0] * 8760), 2),
            "mean_price": round(mean_p, 2),
            "capture_price": round(cap, 2),
            "capture_%": round(100 * cap / mean_p, 1),
        })
    return pd.DataFrame(rows)


def cluster_frequency_table(wide, d2c):
    """Cluster_Prob (11-year fit) vs the share of days in the representative year."""
    rows = []
    for year, g in d2c.groupby("Year"):
        counts = g.groupby(["Season", "Cluster"]).size() / len(g)
        cl = (wide[wide["Year"] == year]
              .drop_duplicates(["Season", "Cluster"])
              .set_index(["Season", "Cluster"]))
        for (season, cluster), share in counts.items():
            # Cluster_Prob is within-season; convert the observed share the same way.
            season_days = (g["Season"] == season).sum() / len(g)
            rows.append({
                "Year": year, "Season": season, "Cluster": cluster,
                "Cluster_Prob (11yr)": round(float(cl.loc[(season, cluster), "Cluster_Prob"]), 4),
                "observed share": round(float(share / season_days), 4),
            })
    t = pd.DataFrame(rows)
    t["diff"] = (t["observed share"] - t["Cluster_Prob (11yr)"]).round(4)
    return t


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--site", default="US_NYISO_cider", choices=list(SITES))
    ap.add_argument("--years", type=int, nargs="+", default=[2030, 2040, 2050])
    ap.add_argument("--variant", default="actual", choices=["actual", "scaled"])
    args = ap.parse_args()

    print(f"{args.site}  vintages={args.years}  variant={args.variant}")
    wide, d2c = build(args.site, args.years, args.variant)

    OUT_DIR = out_dir_for(args.site)
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    tag = f"{args.site}_{min(args.years)}-{max(args.years)}_{args.variant}"
    ds_path = OUT_DIR / f"dataset_{tag}.csv"
    map_path = OUT_DIR / f"day_to_cluster_mapping_{tag}.csv"

    rounding = {**{c: 2 for c in PV_COLS + PRICE_COLS + UP_COLS + DOWN_COLS},
                "Cluster_Prob": 6, "Scenario_Prob": 6, "Season_Prob": 6}
    wide.round(rounding).to_csv(ds_path, index=False)
    d2c.assign(Date=d2c["Date"].dt.date).to_csv(map_path, index=False)

    print("\nper-vintage checks")
    print(check(wide, d2c).to_string(index=False))

    print("\nCluster_Prob (11-year fit) vs observed share in the representative year")
    print(cluster_frequency_table(wide, d2c).to_string(index=False))

    print(f"\nsaved {ds_path.relative_to(REPO)}  ({len(wide)} rows)")
    print(f"saved {map_path.relative_to(REPO)}  ({len(d2c)} rows)")


if __name__ == "__main__":
    main()
