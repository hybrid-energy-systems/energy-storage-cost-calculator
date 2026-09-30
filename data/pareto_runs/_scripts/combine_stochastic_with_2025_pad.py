"""
Assemble dataset_v2 (stochastic within-cluster prices) into the same wide row
format as data/results_de/ and data/results_usa/, writing to a separate tree.

    python -m dataset_builder.combine_stochastic --all

RELATIONSHIP TO THE DETERMINISTIC CASE STUDY
--------------------------------------------
This module is additive. combine_to_usa_format.py and build_usa_multiyear.py
are imported for their column definitions and site labels but are NOT modified,
and data/results_de/ and data/results_usa/ are never written to. The
deterministic-price files remain a standalone case study, reproducible by
exactly the code that produced them; this produces the stochastic-price
counterpart beside it.

WHAT ACTUALLY DIFFERS IN THE OUTPUT
------------------------------------
Identical schema (106 columns), identical row count (180 = 3 vintages x 4
seasons x 3 clusters x 5 scenarios), identical probability columns, identical
day-to-cluster mapping. One difference, and it is the whole point:

    results_de/       the 5 scenarios of a cluster SHARE one price vector
                      -> Price_Hour_* is constant within (Year, Season, Cluster)
                      -> the notebook's `dataset_2` shape

    results_de_v2/    each scenario carries its OWN price vector, drawn
                      conditional on that scenario's generation profile
                      -> the notebook's `dataset_3` shape (joint PV+price)

The economic consequence shows up in the capture price. With one price per
cluster, the probability-weighted capture price is E[g]E[p] within a cluster.
With paired draws it is E[g p] = E[g]E[p] + Cov(g, p), and that covariance is
negative by construction -- a high-output draw depresses its own midday price
through the merit-order channel. So the v2 capture price is LOWER, and the gap
is a direct readout of how much unstored solar revenue the deterministic tables
were overstating. `compare_to_deterministic` prints it per vintage.

A NOTE ON WHAT IS NOT NEW
--------------------------
The day-to-cluster mapping files are byte-identical to the deterministic ones.
Clusters are fitted on generation alone, and dataset_v2 leaves the generation
draws untouched, so the mapping cannot differ. They are emitted anyway so each
results tree stands on its own.

src/model.py indexes lambdaD/UP/DW by t only and therefore cannot consume the
scenario-dependent price columns as it stands; see DATASET_README.md.
"""

import argparse

import numpy as np
import pandas as pd

from .build_usa_multiyear import REPRESENTATIVE_YEAR
from .combine_to_usa_format import (
    DOWN_COLS,
    HOURS,
    KEYS,
    PRICE_COLS,
    PV_COLS,
    REPO,
    SEASONS,
    SITES,
    SRC_HOURS,
    UP_COLS,
)
from .common import iter_sites, load_config

DATASET = REPO / "data" / "dataset_v2"
DE_OUT_DIR = REPO / "data" / "results_de_v2"
USA_OUT_DIR = REPO / "data" / "results_usa_v2"

PRICE_KEY = ["Season", "Cluster", "Scenario_ID"]
LEGS = (("D", PRICE_COLS), ("UP", UP_COLS), ("DW", DOWN_COLS))


def out_dir_for(site_id):
    return DE_OUT_DIR if SITES[site_id]["region"] == "DE" else USA_OUT_DIR


# ---------------------------------------------------------------------------
# One site, one vintage
# ---------------------------------------------------------------------------
def combine(site_id, year, variant="actual", dataset_dir=DATASET):
    """Returns (wide_dataset, day_to_cluster) for one site and target year."""
    meta = SITES[site_id]
    region = meta["region"]

    scen = pd.read_csv(
        dataset_dir / region / "scenarios" / f"scenarios_{site_id}_{year}_{variant}.csv"
    )
    price = pd.read_csv(dataset_dir / region / "prices" / f"prices_{site_id}_{year}.csv")
    day_map = pd.read_csv(
        dataset_dir / region / "mapping" / f"day_cluster_map_{site_id}_{year}.csv"
    )

    if "Scenario_ID" not in price.columns:
        raise ValueError(
            f"{site_id} {year}: price table has no Scenario_ID, so it is a "
            f"deterministic dataset_v1 table. Use build_usa_multiyear for that "
            f"tree; this module requires dataset_v2."
        )

    # Farm_MW is the plant's AC NAMEPLATE, taken from configuration rather than
    # inferred from the data, for the reason documented in combine_to_usa_format:
    # sampled peaks fall with degradation, so inferring it makes Farm_MW drift
    # between vintages and the capacity factor non-monotonic.
    cfg = load_config()
    site = next(s for _r, _reg, s in iter_sites(cfg) if s["id"] == site_id)
    if variant == "scaled":
        ref = cfg["projection"]["output"].get("reference_plant_mw")
        if not ref:
            raise ValueError("variant='scaled' needs projection.output.reference_plant_mw")
        farm_mw = float(ref)
    else:
        farm_mw = float(site["ac_capacity_mw"])

    # Season_Prob from the real calendar-day record over the full 11-year
    # mapping, not an assumed 1/4: astronomical seasons are unequal in length.
    season_prob = (day_map.groupby("Season").size() / len(day_map)).reindex(SEASONS)

    n_scen = scen["Scenario_ID"].nunique()

    wide = scen.rename(columns={f"Hour_{h}": f"PV_Hour_{h}" for h in HOURS})

    # Join each price leg on (Season, Cluster, Scenario_ID). `validate` is the
    # load-bearing part: a one-to-one join is the guarantee that scenario j of
    # the price table lines up with scenario j of the generation table. If the
    # two files ever came from different runs the merge raises here rather than
    # silently pairing the wrong price with the wrong profile, which is the one
    # failure mode that would quietly invalidate the whole construction.
    for src_type, dst_cols in LEGS:
        block = price[price["Price_Type"] == src_type].rename(
            columns={f"Hour_{h}": dst_cols[h] for h in HOURS}
        )
        wide = wide.merge(
            block[PRICE_KEY + list(dst_cols)],
            on=PRICE_KEY,
            how="left",
            validate="one_to_one",
        )

    missing = wide[PRICE_COLS + UP_COLS + DOWN_COLS].isna().any(axis=1)
    if missing.any():
        raise ValueError(
            f"{site_id} {year}: {int(missing.sum())} scenario rows have no "
            f"matching price row"
        )

    # Attached in one concat rather than eight assignments: the frame already
    # carries 96 hour columns, and inserting into it column by column makes
    # pandas reallocate each time and emit a fragmentation warning.
    labels = pd.DataFrame({
        "Area": meta["area"],
        "Farm": meta["farm"],
        "Farm_MW": round(farm_mw, 3),
        "Year": year,
        "Scenario_Prob": 1.0 / n_scen,
        "Season_Prob": wide["Season"].map(season_prob).astype(float),
    }, index=wide.index)

    wide = pd.concat([labels, wide.drop(columns=["Season_Prob"], errors="ignore")], axis=1)
    wide["Cluster"] = wide["Cluster"].astype(int)
    wide["Scenario_ID"] = wide["Scenario_ID"].astype(int)

    wide = wide[KEYS + PV_COLS + PRICE_COLS + UP_COLS + DOWN_COLS].copy()

    d2c = pd.DataFrame({
        "Date": pd.to_datetime(day_map["Date"]),
        "Area": meta["area"],
        "Year": year,
        "Season": day_map["Season"],
        "Cluster": day_map["Cluster"].astype(int),
    }).sort_values(["Area", "Year", "Date"])

    return wide, d2c


MAX_PADDED_DAYS = 3


def _pad_representative_year(sel, rep, site_id, year, verbose=True):
    """
    Fill any day missing from a representative calendar year by repeating the
    nearest preceding day's regime.

    The inter-period state equation requires a complete, non-leap year. The US
    observation record ends on 30 December 2025, so the 2025 base-year vintage
    is one day short at CAISO and NYISO (the German sites are complete). Rather
    than importing another year's weather for the whole vintage, the missing
    trailing day inherits the cluster of the day before it. Only a handful of
    days may be filled this way -- anything more means the wrong year was
    chosen, and is refused.
    """
    full = pd.date_range(f"{rep}-01-01", f"{rep}-12-31", freq="D")
    missing = full.difference(sel["Date"])
    if len(missing) == 0:
        return sel
    if len(missing) > MAX_PADDED_DAYS:
        raise SystemExit(
            f"{site_id} {year}: representative year {rep} is missing "
            f"{len(missing)} days; pick a complete year instead of padding.")

    sel = sel.sort_values("Date")
    filled = []
    for date in missing:
        earlier = sel[sel["Date"] < date]
        source = (earlier.iloc[-1] if len(earlier) else sel.iloc[0]).copy()
        source["Date"] = date
        filled.append(source)
    out = pd.concat([sel, pd.DataFrame(filled)], ignore_index=True).sort_values("Date")
    if verbose:
        dates = ", ".join(d.date().isoformat() for d in missing)
        print(f"    note: {site_id} {year}: padded {len(missing)} missing day(s) "
              f"in representative year {rep} ({dates}) by repeating the preceding day")
    return out


# ---------------------------------------------------------------------------
# One site, several vintages
# ---------------------------------------------------------------------------
def build(site_id, years, variant="actual", dataset_dir=DATASET, verbose=True):
    """Stacks vintages and attaches one representative calendar year to each."""
    wides, maps = [], []

    for year in years:
        wide, d2c_full = combine(site_id, year, variant, dataset_dir)
        wides.append(wide)

        rep = REPRESENTATIVE_YEAR[year]
        sel = d2c_full[d2c_full["Date"].dt.year == rep].copy()
        if sel.empty:
            raise SystemExit(f"no days found for representative year {rep}")
        sel = _pad_representative_year(sel, rep, site_id, year, verbose)
        # Keep the real historical Date; Year names the vintage it represents.
        sel["Year"] = year
        maps.append(sel.sort_values("Date"))
        if verbose:
            print(f"  {year}: {len(wide)} scenario rows | mapping <- {rep} "
                  f"({len(sel)} days, {sel.Date.min().date()} .. {sel.Date.max().date()})")

    wide = pd.concat(wides, ignore_index=True)
    d2c = pd.concat(maps, ignore_index=True)[["Date", "Area", "Year", "Season", "Cluster"]]
    return wide, d2c


# ---------------------------------------------------------------------------
# Checks
# ---------------------------------------------------------------------------
def check(wide, d2c):
    """Structural invariants, mirroring build_usa_multiyear plus two new ones."""
    assert not wide.duplicated(["Area", "Year", "Season", "Cluster", "Scenario_ID"]).any()
    assert wide.notna().all().all() and (wide[PV_COLS] >= 0).all().all()

    cl = wide.drop_duplicates(["Area", "Year", "Season", "Cluster"])
    assert np.allclose(cl.groupby(["Area", "Year", "Season"])["Cluster_Prob"].sum(), 1.0)
    assert np.allclose(
        wide.groupby(["Area", "Year", "Season", "Cluster"])["Scenario_Prob"].sum(), 1.0)
    assert np.allclose(
        cl.drop_duplicates(["Year", "Season"]).groupby("Year")["Season_Prob"].sum(), 1.0)

    w = wide["Season_Prob"] * wide["Cluster_Prob"] * wide["Scenario_Prob"]
    per_year = w.groupby(wide["Year"]).sum()
    assert np.allclose(per_year, 1.0), per_year.to_dict()

    # Leg ordering must hold in EVERY row now, not just on the cluster mean.
    assert (wide[UP_COLS].to_numpy() >= wide[PRICE_COLS].to_numpy() - 1e-9).all()
    assert (wide[DOWN_COLS].to_numpy() <= wide[PRICE_COLS].to_numpy() + 1e-9).all()

    # The point of the exercise: prices must actually vary across the scenarios
    # of a cluster. If this fails the file is a relabelled deterministic set.
    spread = (wide.groupby(["Year", "Season", "Cluster"])[PRICE_COLS]
              .std().to_numpy())
    assert np.nanmax(spread) > 1e-6, "prices do not vary across scenarios"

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
            "CF_%": round(100 * pv / (g.Farm_MW.iloc[0] * 8760), 2),
            "mean_price": round(mean_p, 2),
            "capture_price": round(cap, 2),
            "capture_%": round(100 * cap / mean_p, 1),
        })
    return pd.DataFrame(rows)


def compare_to_deterministic(wide, site_id, years, variant="actual"):
    """
    Sets the stochastic file against its deterministic twin in results_de/
    results_usa, if that twin exists.

    `mean_price` should agree to rounding -- the price draws are mean-preserving
    by construction, so averaging them back over scenarios returns the
    deterministic vector. `capture_price` should NOT agree: it is the
    generation-weighted mean, and pairing each price with its own generation
    profile adds the Cov(g, p) term that a single price per cluster cannot
    carry. A negative delta is the merit-order effect becoming visible at the
    scenario level.
    """
    from .build_usa_multiyear import DE_OUT_DIR as DET_DE
    from .combine_to_usa_format import OUT_DIR as DET_USA

    det_dir = DET_DE if SITES[site_id]["region"] == "DE" else DET_USA
    tag = f"{site_id}_{min(years)}-{max(years)}_{variant}"
    path = det_dir / f"dataset_{tag}.csv"
    if not path.exists():
        return None

    det = pd.read_csv(path)
    rows = []
    for year in years:
        out = {"Year": year}
        for label, frame in (("v1", det), ("v2", wide)):
            g = frame[frame["Year"] == year]
            gw = g["Season_Prob"] * g["Cluster_Prob"] * g["Scenario_Prob"]
            out[f"mean_{label}"] = (gw * g[PRICE_COLS].mean(axis=1)).sum()
            out[f"capture_{label}"] = (
                (gw * (g[PV_COLS].to_numpy() * g[PRICE_COLS].to_numpy()).sum(axis=1)).sum()
                / (gw * g[PV_COLS].sum(axis=1)).sum()
            )
        out["d_mean"] = out["mean_v2"] - out["mean_v1"]
        out["d_capture"] = out["capture_v2"] - out["capture_v1"]
        rows.append(out)
    return pd.DataFrame(rows).round(3)


# ---------------------------------------------------------------------------
# Emit
# ---------------------------------------------------------------------------
def write(site_id, years=(2030, 2040, 2050), variant="actual", dataset_dir=DATASET,
          verbose=True):
    """Builds, validates and writes one site. Returns (paths, checks, comparison)."""
    if verbose:
        print(f"{site_id}  vintages={list(years)}  variant={variant}")
    wide, d2c = build(site_id, list(years), variant, dataset_dir, verbose)

    out_dir = out_dir_for(site_id)
    out_dir.mkdir(parents=True, exist_ok=True)
    tag = f"{site_id}_{min(years)}-{max(years)}_{variant}"
    ds_path = out_dir / f"dataset_{tag}.csv"
    map_path = out_dir / f"day_to_cluster_mapping_{tag}.csv"

    rounding = {**{c: 2 for c in PV_COLS + PRICE_COLS + UP_COLS + DOWN_COLS},
                "Cluster_Prob": 6, "Scenario_Prob": 6, "Season_Prob": 6}
    wide.round(rounding).to_csv(ds_path, index=False)
    d2c.assign(Date=d2c["Date"].dt.date).to_csv(map_path, index=False)

    summary = check(wide, d2c)
    comparison = compare_to_deterministic(wide, site_id, list(years), variant)

    if verbose:
        print(summary.to_string(index=False))
        if comparison is not None:
            print("\nagainst the deterministic twin "
                  "(mean should match, capture should fall)")
            print(comparison.to_string(index=False))
        print(f"\nsaved {ds_path.relative_to(REPO)}  ({len(wide)} rows)")
        print(f"saved {map_path.relative_to(REPO)}  ({len(d2c)} rows)\n")

    return (ds_path, map_path), summary, comparison


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--site", action="append", choices=list(SITES),
                    help="repeatable; default is every configured site")
    ap.add_argument("--years", type=int, nargs="+", default=[2030, 2040, 2050])
    ap.add_argument("--variant", default="actual", choices=["actual", "scaled"])
    ap.add_argument("--all", action="store_true", help="every configured site")
    args = ap.parse_args()

    sites = list(SITES) if (args.all or not args.site) else args.site
    for site_id in sites:
        write(site_id, tuple(args.years), args.variant)

    print("results_de/ and results_usa/ were not touched; the deterministic "
          "case study is unchanged.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
