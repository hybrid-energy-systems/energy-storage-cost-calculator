"""
Orchestrator - runs the whole dataset build end to end.

    python -m dataset_builder.run_all                 # everything
    python -m dataset_builder.run_all --region DE     # one region only
    python -m dataset_builder.run_all --no-cache      # force re-download

Outputs land in data/dataset_v1/ with DE and US kept in separate trees, each
carrying its own scenario files, price files, day->cluster maps and a
provenance report.
"""

import argparse
import json
import sys
from datetime import date
from pathlib import Path

import pandas as pd

from .common import OUT_DIR, SEASONS, ensure_dirs, iter_sites, load_config, site_tz_offset
from .generation import annual_summary, project_to_year, simulate_plant
from .price_scenarios import build_price_scenario_table
from .prices import (
    fetch_caiso_prices,
    fetch_de_day_ahead,
    fetch_nyiso_prices,
    project_prices,
)
from .scenarios import (
    assign_days_to_clusters,
    build_day_cluster_map,
    build_price_table,
    fit_season_clusters,
    generate_scenarios,
    to_daily_profiles,
)
from .weather import fetch_site_weather


def market_key(site):
    """Maps a site to its price-market key in projection.yaml."""
    if "iso" in site:
        return site["iso"]
    return "DE"


def fetch_base_prices(region_key, region, site, base_year, use_cache):
    """Returns the observed base-year price frame for this site's market."""
    if region_key == "DE":
        da = fetch_de_day_ahead(base_year, site_tz_offset(region, site), use_cache)
        return pd.DataFrame({"da": da})
    if site["iso"] == "CAISO":
        return fetch_caiso_prices(site, base_year, use_cache)
    if site["iso"] == "NYISO":
        return fetch_nyiso_prices(site, base_year, use_cache)
    raise ValueError(f"no price fetcher for site {site['id']}")


def run(regions=None, use_cache=True, out_dir=None, price_scenarios=None):
    """
    Builds the dataset.

    `out_dir` overrides the default data/dataset_v1 target, and
    `price_scenarios` overrides projection.yaml's clustering.price_scenarios
    .enabled switch. Together they are how dataset_v2 is produced: the same
    pipeline, the same clusters, the same generation draws, writing to a
    separate tree with the price tables replaced by their stochastic
    counterparts. Called with neither, behaviour is exactly as before.
    """
    cfg = load_config()
    sites_cfg = cfg["sites"]
    proj = cfg["projection"]
    gen_cfg = proj["generation"]
    price_cfg = proj["prices"]
    clu_cfg = proj["clustering"]
    out_cfg = proj["output"]

    base_year = sites_cfg["price_base_year"]
    gen_years = sites_cfg["target_years"]["generation"]
    price_years = sites_cfg["target_years"]["prices"]
    w = sites_cfg["weather"]
    ref_mw = out_cfg.get("reference_plant_mw")

    out_dir = Path(out_dir) if out_dir else OUT_DIR

    ps_cfg = dict(clu_cfg.get("price_scenarios", {}) or {})
    if price_scenarios is not None:
        ps_cfg["enabled"] = price_scenarios
    ps_on = bool(ps_cfg.get("enabled"))
    if ps_on:
        print(f"Stochastic within-cluster prices ENABLED -> {out_dir}")

    # With stochastic prices every price file must have a generation file to
    # pair its Scenario_IDs against, including the price-only base year, so the
    # emitted set is a superset of the deterministic one.
    emit_gen_years = sorted(set(gen_years) | set(price_years)) if ps_on else gen_years

    # Merge into any existing provenance, so running one region at a time does
    # not wipe the record of the other.
    provenance = {"sites": {}}
    prov_path = out_dir / "provenance.json"
    if prov_path.exists():
        try:
            with open(prov_path) as f:
                provenance = json.load(f)
            provenance.setdefault("sites", {})
        except json.JSONDecodeError:
            provenance = {"sites": {}}

    provenance.update(
        {
            "built_on": str(date.today()),
            "weather_window": [w["start_year"], w["end_year"]],
            "price_base_year": base_year,
            "generation_target_years": gen_years,
            "price_target_years": price_years,
            "price_treatment": (
                "stochastic_conditional_within_cluster" if ps_on else "deterministic_cluster_mean"
            ),
            "price_scenario_config": ps_cfg if ps_on else None,
        }
    )

    for region_key, region, site in iter_sites(cfg):
        if regions and region_key not in regions:
            continue

        sid = site["id"]
        print(f"\n=== {region_key} / {sid} : {site['name']} ===")
        region_dir = out_dir / region_key
        ensure_dirs(region_dir / "scenarios", region_dir / "prices",
                    region_dir / "mapping", region_dir / "hourly")

        tz = site_tz_offset(region, site)

        # -- Step 1: weather ------------------------------------------------
        print("  [1] weather")
        weather = fetch_site_weather(site, tz, w["start_year"], w["end_year"], use_cache)

        # -- Step 2: plant simulation ---------------------------------------
        print("  [2] pvlib plant simulation")
        sim = simulate_plant(site, weather, gen_cfg["system_losses_fraction"], tz)
        # The local-standard shift pushes a few hours of the last fetched year
        # into the next calendar year; trim so annual statistics are clean.
        sim = sim[
            (sim.index.year >= w["start_year"]) & (sim.index.year <= w["end_year"])
        ]
        summary = annual_summary(sim, site)
        print(summary.round(3).to_string())

        sim[["p_ac_mw", "cf"]].round(5).to_csv(
            region_dir / "hourly" / f"{sid}_hourly_ac_mw_{w['start_year']}_{w['end_year']}.csv"
        )

        # -- Step 5: observed base-year prices -------------------------------
        print(f"  [5] observed {base_year} prices")
        base_prices = fetch_base_prices(region_key, region, site, base_year, use_cache)

        mkey = market_key(site)

        # Currency conversion into the objective function's currency. Applied
        # to the emitted price tables only; the cached hourly series stay in
        # the market's native currency.
        fx_cfg = price_cfg.get("currency", {})
        fx_rate = 1.0
        out_currency = region["currency"]
        if fx_cfg.get("enabled"):
            fx_rate = fx_cfg["to_target"][mkey]
            out_currency = fx_cfg["target"]

        site_prov = {
            "name": site["name"],
            "tso_or_iso": site.get("tso") or site.get("iso"),
            "market_key": mkey,
            "ac_capacity_mw": site["ac_capacity_mw"],
            "coordinates": [site["latitude"], site["longitude"]],
            "weather_years": summary.index.tolist(),
            "mean_capacity_factor": round(float(sim["cf"].mean()), 4),
            "native_currency": region["currency"],
            "price_file_currency": out_currency,
            "fx_rate_applied": fx_rate,
            "fx_rate_source": fx_cfg.get("rate_source") if fx_cfg.get("enabled") else None,
            "annual_yield_gwh": summary["energy_gwh"].round(1).to_dict(),
            "observed_price_stats": {},
            "projection_factors": {},
            "files": [],
        }

        for col in base_prices.columns:
            s = base_prices[col].dropna()
            if len(s):
                site_prov["observed_price_stats"][col] = {
                    "mean": round(float(s.mean()), 3),
                    "min": round(float(s.min()), 3),
                    "max": round(float(s.max()), 3),
                    "hours_negative": int((s < 0).sum()),
                    "n_hours": int(len(s)),
                }

        # -------------------------------------------------------------------
        # Per target year
        # -------------------------------------------------------------------
        for target_year in sorted(set(gen_years) | set(price_years)):

            # -- Step 3: project generation ---------------------------------
            if target_year in gen_years:
                projected = project_to_year(sim, site, region_key, target_year, gen_cfg)
            else:
                # Price-only year (2025): use the plant as-is, no projection.
                projected = sim[["p_ac_mw", "cf"]].copy()
                projected.attrs.update(
                    projection_factor=1.0, degradation=1.0, climate=1.0,
                    repowering=1.0, years_of_service=0,
                )

            site_prov["projection_factors"][target_year] = {
                k: round(float(projected.attrs[k]), 6)
                for k in ("projection_factor", "degradation", "climate", "repowering")
            }

            # -- Step 4: cluster ---------------------------------------------
            daily = to_daily_profiles(
                projected["p_ac_mw"], clu_cfg["use_astronomical"], "p_ac_mw"
            )
            clusters = fit_season_clusters(daily, clu_cfg)

            day_map = build_day_cluster_map(daily, clusters, sid, region_key, target_year)
            map_path = region_dir / "mapping" / f"day_cluster_map_{sid}_{target_year}.csv"
            day_map.to_csv(map_path, index=False)
            site_prov["files"].append(str(map_path.relative_to(out_dir)))

            # -- Step 6: scenarios -------------------------------------------
            internals = {}
            if target_year in emit_gen_years:
                for label, scale in (("actual", None), ("scaled", ref_mw)):
                    if label == "scaled" and not ref_mw:
                        continue
                    # The RNG is re-seeded inside generate_scenarios, so both
                    # variants draw the same profiles and either one yields the
                    # internals the price sampler needs.
                    scen, internals = generate_scenarios(
                        clusters, clu_cfg, site["ac_capacity_mw"], scale_to_mw=scale,
                        return_internals=True,
                    )
                    p = region_dir / "scenarios" / f"scenarios_{sid}_{target_year}_{label}.csv"
                    scen.to_csv(p, index=False)
                    site_prov["files"].append(str(p.relative_to(out_dir)))

            # -- Step 7: prices on the same clusters -------------------------
            if target_year in price_years:
                # Assign the base-year price days to this year's clusters,
                # using the base year's own PV profile.
                base_daily = to_daily_profiles(
                    projected["p_ac_mw"].loc[str(base_year)],
                    clu_cfg["use_astronomical"],
                    "p_ac_mw",
                )
                assignments = assign_days_to_clusters(base_daily, clusters)

                pv_norm = projected["cf"].loc[str(base_year)]
                frame = base_prices.copy()
                frame["da"] = project_prices(
                    frame["da"], pv_norm, mkey, target_year, base_year, price_cfg
                )

                if ps_on:
                    table, diag = build_price_scenario_table(
                        frame,
                        clusters,
                        internals,
                        price_cfg["balancing"][mkey],
                        price_cfg["spread_scaling"][target_year],
                        price_cfg["floor"][mkey],
                        ps_cfg,
                        clu_cfg,
                        base_year,
                        fx_rate=fx_rate,
                    )
                    dp = (region_dir / "prices"
                          / f"price_scenario_diagnostics_{sid}_{target_year}.csv")
                    diag.to_csv(dp, index=False)
                    site_prov["files"].append(str(dp.relative_to(out_dir)))
                else:
                    table = build_price_table(
                        frame,
                        assignments,
                        clusters,
                        price_cfg["balancing"][mkey],
                        price_cfg["spread_scaling"][target_year],
                        mkey,
                        price_cfg["floor"][mkey],
                        fx_rate=fx_rate,
                    )
                p = region_dir / "prices" / f"prices_{sid}_{target_year}.csv"
                table.to_csv(p, index=False)
                site_prov["files"].append(str(p.relative_to(out_dir)))

            print(f"  [ok] {target_year}")

        provenance["sites"][sid] = site_prov

    ensure_dirs(out_dir)
    with open(out_dir / "provenance.json", "w") as f:
        json.dump(provenance, f, indent=2)
    print(f"\nWrote provenance to {out_dir / 'provenance.json'}")
    return provenance


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--region", action="append", choices=["DE", "US"])
    ap.add_argument("--no-cache", action="store_true")
    ap.add_argument("--out-dir", default=None,
                    help="target tree (default data/dataset_v1)")
    ap.add_argument("--price-scenarios", action="store_true",
                    help="emit stochastic within-cluster prices instead of "
                         "one deterministic vector per cluster")
    args = ap.parse_args()
    run(
        regions=args.region,
        use_cache=not args.no_cache,
        out_dir=args.out_dir,
        price_scenarios=True if args.price_scenarios else None,
    )
    return 0


if __name__ == "__main__":
    sys.exit(main())
