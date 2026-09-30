"""
Combine a dataset_v1 scenario file + price file into the wide row format used by
01_generate_datasets_usa.ipynb, and emit the matching day-to-cluster mapping.

    python -m dataset_builder.combine_to_usa_format

Target schema (one row per Area x Year x Season x Cluster x Scenario_ID):

    Area, Farm, Farm_MW, Year, Season, Cluster, Scenario_ID,
    Cluster_Prob, Scenario_Prob, Season_Prob,
    PV_Hour_0..23, Price_Hour_0..23, Price_Up_Hour_0..23, Price_Down_Hour_0..23

Season boundaries in dataset_v1 and in the notebook are identical (astronomical:
Winter from 21 Dec, Spring from 21 Mar, Summer from 21 Jun, Fall from 23 Sep),
so seasons carry across without re-derivation.

Two differences from the notebook are deliberate and are NOT silently smoothed
over; both are printed at the end of a run:

  1. PRICES ARE NOT SCENARIO-DEPENDENT. dataset_v1 prices are per
     (Season, Cluster), so the five scenarios of a cluster share one price
     vector. That makes this equivalent to the notebook's `dataset_2`
     (generation scenarios, hour-of-day price), not `dataset_3` (joint PV+price
     draws). src/model.py indexes its price parameters by t only, so it cannot
     consume scenario-dependent prices as it stands anyway.

  2. BALANCING PRICES COME FROM MARKET DATA, not the +/- 0.5 * mean-price rule.
     For NYISO they are built from the observed NYCA Regulation Capacity price
     (UP = DA + k_up*RegCap, DW = DA - k_dw*RegCap); for CAISO from native
     Reg Up / Reg Down clearing prices. The notebook's flat spread is a
     placeholder; these are measured. See METHODS.md Step 5.
"""

import argparse
from pathlib import Path

import pandas as pd

from .common import iter_sites, load_config

REPO = Path(__file__).resolve().parent.parent
DATASET = REPO / "data" / "dataset_v1"
OUT_DIR = REPO / "data" / "results_usa"

HOURS = range(24)
SRC_HOURS = [f"Hour_{h}" for h in HOURS]
PV_COLS = [f"PV_Hour_{h}" for h in HOURS]
PRICE_COLS = [f"Price_Hour_{h}" for h in HOURS]
UP_COLS = [f"Price_Up_Hour_{h}" for h in HOURS]
DOWN_COLS = [f"Price_Down_Hour_{h}" for h in HOURS]
SEASONS = ["Spring", "Summer", "Fall", "Winter"]

KEYS = ["Area", "Farm", "Farm_MW", "Year", "Season", "Cluster", "Scenario_ID",
        "Cluster_Prob", "Scenario_Prob", "Season_Prob"]

# Which dataset_v1 site maps onto which notebook-style Area label.
SITES = {
    "US_NYISO_cider": {"region": "US", "area": "NYISO", "farm": "Cider Solar Farm"},
    "US_CAISO_solarstar": {"region": "US", "area": "CAISO", "farm": "Solar Star (I + II)"},
    "DE_50HZ_weesow": {"region": "DE", "area": "50Hertz", "farm": "Solarpark Weesow-Willmersdorf"},
    "DE_TTG_schornhof": {"region": "DE", "area": "TenneT", "farm": "Solarpark Schornhof"},
}


def combine(site_id, year, variant="scaled"):
    """Returns (wide_dataset, day_to_cluster) for one site and target year."""
    meta = SITES[site_id]
    region = meta["region"]

    scen_path = DATASET / region / "scenarios" / f"scenarios_{site_id}_{year}_{variant}.csv"
    price_path = DATASET / region / "prices" / f"prices_{site_id}_{year}.csv"
    map_path = DATASET / region / "mapping" / f"day_cluster_map_{site_id}_{year}.csv"

    scen = pd.read_csv(scen_path)
    price = pd.read_csv(price_path)
    day_map = pd.read_csv(map_path)

    # Farm_MW is the plant's AC NAMEPLATE, taken from configuration.
    #
    # It must NOT be inferred from the data (e.g. the maximum sampled PV
    # value). Sampled peaks fall with degradation and only coincide with the
    # nameplate when a PCA draw happens to hit the clip, so inferring it made
    # Farm_MW drift between vintages (Solar Star: 555 / 549 / 504 MW against a
    # 579 MW plant) and produced a non-monotonic capacity factor.
    cfg = load_config()
    site = next(s for _r, _reg, s in iter_sites(cfg) if s["id"] == site_id)
    if variant == "scaled":
        ref = cfg["projection"]["output"].get("reference_plant_mw")
        if not ref:
            raise ValueError("variant='scaled' needs projection.output.reference_plant_mw")
        farm_mw = float(ref)
    else:
        farm_mw = float(site["ac_capacity_mw"])

    # Season_Prob from the real calendar-day record, not an assumed 1/4: the
    # astronomical seasons are not equal length, and the mapping spans 11
    # weather years.
    season_prob = (
        day_map.groupby("Season").size() / len(day_map)
    ).reindex(SEASONS)

    n_scen = scen["Scenario_ID"].nunique()

    # Price legs, indexed by (Season, Cluster) -> 24 values each.
    legs = {}
    for src_type, dst_cols in (("D", PRICE_COLS), ("UP", UP_COLS), ("DW", DOWN_COLS)):
        block = price[price["Price_Type"] == src_type].set_index(["Season", "Cluster"])
        legs[src_type] = (block[SRC_HOURS], dst_cols)

    rows = []
    for _, s in scen.iterrows():
        key = (s["Season"], int(s["Cluster"]))
        row = {
            "Area": meta["area"],
            "Farm": meta["farm"],
            "Farm_MW": round(farm_mw, 3),
            "Year": year,
            "Season": s["Season"],
            "Cluster": int(s["Cluster"]),
            "Scenario_ID": int(s["Scenario_ID"]),
            "Cluster_Prob": float(s["Cluster_Prob"]),
            "Scenario_Prob": 1.0 / n_scen,
            "Season_Prob": float(season_prob[s["Season"]]),
        }
        for h in HOURS:
            row[f"PV_Hour_{h}"] = float(s[f"Hour_{h}"])
        for _src, (block, dst_cols) in legs.items():
            vals = block.loc[key]
            for h, col in enumerate(dst_cols):
                row[col] = float(vals[f"Hour_{h}"])
        rows.append(row)

    wide = pd.DataFrame(rows)[KEYS + PV_COLS + PRICE_COLS + UP_COLS + DOWN_COLS]

    d2c = pd.DataFrame({
        "Date": pd.to_datetime(day_map["Date"]),
        "Area": meta["area"],
        "Year": year,
        "Season": day_map["Season"],
        "Cluster": day_map["Cluster"].astype(int),
    }).sort_values(["Area", "Year", "Date"])

    return wide, d2c


def check(wide, d2c, site_id, year):
    """Structural checks mirroring the notebook's assertions."""
    import numpy as np

    assert not wide.duplicated(["Area", "Year", "Season", "Cluster", "Scenario_ID"]).any()
    assert wide.notna().all().all()
    assert (wide[PV_COLS] >= 0).all().all()

    cl = wide.drop_duplicates(["Area", "Year", "Season", "Cluster"])
    assert np.allclose(cl.groupby(["Area", "Year", "Season"])["Cluster_Prob"].sum(), 1.0)
    assert np.allclose(
        wide.groupby(["Area", "Year", "Season", "Cluster"])["Scenario_Prob"].sum(), 1.0)
    assert np.isclose(cl.drop_duplicates(["Season"])["Season_Prob"].sum(), 1.0)

    w = wide["Season_Prob"] * wide["Cluster_Prob"] * wide["Scenario_Prob"]
    assert np.isclose(w.sum(), 1.0), f"row probabilities sum to {w.sum()}"

    # UP >= D >= DOWN must survive the reshape.
    assert (wide[UP_COLS].to_numpy() >= wide[PRICE_COLS].to_numpy() - 1e-9).all()
    assert (wide[DOWN_COLS].to_numpy() <= wide[PRICE_COLS].to_numpy() + 1e-9).all()

    pv_annual = (w * wide[PV_COLS].sum(axis=1)).sum() * 365
    capture = ((w * (wide[PV_COLS].to_numpy() * wide[PRICE_COLS].to_numpy()).sum(axis=1)).sum()
               / (w * wide[PV_COLS].sum(axis=1)).sum())
    mean_price = (w * wide[PRICE_COLS].mean(axis=1)).sum()

    print(f"  rows                : {len(wide)}")
    print(f"  row probabilities   : sum = {w.sum():.10f}")
    print(f"  day->cluster rows   : {len(d2c)}  ({d2c.Date.min().date()} .. {d2c.Date.max().date()})")
    print(f"  expected PV         : {pv_annual/1e3:,.1f} GWh/yr at {wide.Farm_MW.iloc[0]:.0f} MW")
    print(f"  mean price          : {mean_price:,.2f} EUR/MWh")
    print(f"  PV capture price    : {capture:,.2f} EUR/MWh  "
          f"({100*capture/mean_price:.1f}% of mean)")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--site", default="US_NYISO_cider", choices=list(SITES))
    ap.add_argument("--year", type=int, default=2050)
    ap.add_argument("--variant", default="scaled", choices=["scaled", "actual"])
    args = ap.parse_args()

    wide, d2c = combine(args.site, args.year, args.variant)

    OUT_DIR.mkdir(parents=True, exist_ok=True)
    tag = f"{args.site}_{args.year}_{args.variant}"
    ds_path = OUT_DIR / f"dataset_{tag}.csv"
    map_path = OUT_DIR / f"day_to_cluster_mapping_{tag}.csv"

    rounding = {**{c: 2 for c in PV_COLS + PRICE_COLS + UP_COLS + DOWN_COLS},
                "Cluster_Prob": 6, "Scenario_Prob": 6, "Season_Prob": 6}
    wide.round(rounding).to_csv(ds_path, index=False)
    d2c.to_csv(map_path, index=False)

    print(f"\n{args.site} {args.year} ({args.variant})")
    check(wide, d2c, args.site, args.year)
    print(f"\n  saved {ds_path.relative_to(REPO)}")
    print(f"  saved {map_path.relative_to(REPO)}")
    print("\n  NOTE: prices are per (Season, Cluster), NOT per scenario -> this is the")
    print("        notebook's `dataset_2` shape, not `dataset_3`. Balancing legs come")
    print("        from observed regulation prices, not the +/- 0.5 x mean rule.")


if __name__ == "__main__":
    main()
