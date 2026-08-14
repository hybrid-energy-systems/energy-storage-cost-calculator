"""Keyable electrolyzer cost/performance surfaces, interpolated over (year, capacity).

The counterpart to `src/technology_surface_keying/battery_surface.py`, for the technology that actually has a genuine
capacity axis in the database: `aec`, `pemec` and `soec` each ship as three size variants
(`-10mw` / `-100mw` / `-1gw`, `soec` as 1/10/100 MW), every variant priced in every year. That is a
real 2D grid, so no regression is needed -- the surface is a `RegularGridInterpolator` over
(year, ln capacity), which is what `src/loader.py` already does per call. This module gives that
surface an explicit *key*:

    key = ElectrolyzerKey("aec", year=2030, charge_mw=12.4)
    params = surface.key(key)

so the same evaluation serves the heatmaps in `interpolation_el.ipynb`, the parameters handed to
`src/model.py`, and a sizing loop that re-keys as the capacity changes (`key_iteratively`).

**What gets interpolated.** Capacity enters cost non-linearly, so the choice matters: this surface
interpolates **capex per MW** and multiplies by the keyed capacity, which puts a 12.4 MW plant
between the 10 MW and 100 MW units as it should. Interpolating absolute `capex_meur` instead would
overshoot everywhere between the grid nodes -- absolute capex is convex in ln(capacity) while the
interpolation is linear -- and at 12.4 MW would price aec at 1.054 MEUR/MW, above the 10 MW unit's
own 0.875, inverting the economies of scale the data plainly shows.

This is the *only* source of Electrolyzer parameters in `experiment_runner.ipynb` (wired up by
`src/technology_surface_keying/surface_keying.py`).

CLI (see `--help`):
    python -m src.technology_surface_keying.electrolyzer_surface --tech aec --year 2030 --capacity 12.4
    python -m src.technology_surface_keying.electrolyzer_surface --config config.yaml --tech aec --max-solar 20.64
    python -m src.technology_surface_keying.electrolyzer_surface --tech aec --year 2030 --capacity 12.4 \
        --heatmap capex_per_mw --out capex.png
"""

from __future__ import annotations

import re
from dataclasses import dataclass, replace

import numpy as np
import pandas as pd
from scipy.interpolate import RegularGridInterpolator

from src.loader import _build_variant_grid
from src.technology_surface_keying.surface_keying import (  # noqa: F401  (KeyingResult re-exported)
    KeyingResult, capacity_percentage, iterate_key, key_block,
)
from src.technology_surface_keying.surface_sources import DATA_DIR, SourceSpec, map_variables, read_ensdk_sheet

DB_PATH = "data/energy_storage_components_data_melted_long.csv"
TECHS = ["aec", "pemec", "soec"]
EST = "ctrl"      # the only estimate band read; see src/technology_surface_keying/surface_sources.py

# ----------------------------------------------------------------------------------
# Sources
# ----------------------------------------------------------------------------------
# Two ways in, same surface. `from_datasheets` reads ENS.DK's renewable-fuels workbook directly and
# is what everything uses; `from_database` reads the melted-long CSV `database_management.ipynb`
# derives from that same workbook. The two are asserted to agree in
# `surface_notebooks/electrolyzer_surface.ipynb`, which also makes that check a regression test on
# the CSV's own ETL.
ENSDK_RENEWABLE_FUELS_PATH = f"{DATA_DIR}/data_sheets_for_renewable_fuels_14.xlsx"

# sheet -> variant name. The variant names match the melted-long database's, so a surface built
# either way keys identically.
ENSDK_ELECTROLYSER_SHEETS = {
    "1.1 AEC 10 MW": "aec-10mw",
    "1.1 AEC 100 MW": "aec-100mw",
    "1.1 AEC 1 GW ": "aec-1gw",          # the trailing space is the workbook's own
    "1.1 PEMEC 10 MW": "pemec-10mw",
    "1.1 PEMEC 100 MW": "pemec-100mw",
    "1.1 PEMEC 1 GW": "pemec-1gw",
    "1.1 SOEC 1 MW": "soec-1mw",
    "1.1 SOEC 10 MW": "soec-10mw",
    "1.1 SOEC 100 MW": "soec-100mw",
}

# ENS.DK labels -> the canonical names used here. The SOEC sheets write "total input" where the
# AEC/PEMEC sheets write "total input_e", and the AEC 10 MW sheet alone says "Technical lifetime
# of plant"; both spellings are listed so the mismatch is data, not a silent gap.
ENSDK_LABELS = {
    "charge_mw": ["Typical total plant size [MW input_e]",
                  "Typical total plant size [MW input]"],
    "specific_investment_eur_per_kw": ["Specific investment [€/kW of total input_e]",
                                       "Specific investment [€/kW of total input]"],
    "hydrogen_output_pct": ["Hydrogen Output (% total input_e [MWh/MWh])",
                            "Hydrogen Output (% total input [MWh/MWh])"],
    "fixed_om_pct_of_capex": ["Fixed O&M [% of specific investment/year]"],
    "lifetime_years": ["Technical lifetime [years]", "Technical lifetime of plant [years]"],
}


def datasheet_source(path=ENSDK_RENEWABLE_FUELS_PATH, sheets=None):
    """The `SourceSpec` for ENS.DK's renewable-fuels electrolyser datasheets."""
    return SourceSpec(
        name="ENS.DK renewable fuels", path=path, component="Electrolyzer",
        reader=read_ensdk_sheet,
        options={"sheets": sheets or ENSDK_ELECTROLYSER_SHEETS},
        citation="https://ens.dk/en/analyses-and-statistics/technology-data-renewable-fuels",
    )


def load_datasheet_points(source=None):
    """Read the raw datasheets into the melted-long shape `ElectrolyzerSurface` consumes.

    Emitting the same `(tech_name, year, est, variable, value)` long frame the melted-long CSV
    uses is what lets both entry points share every line of grid-building and evaluation below --
    the source layer is swapped, the surface is not. The unit conversions here are the same ones
    `database_management.ipynb` applies when it builds that CSV:

    - `capex_meur`             = specific investment [EUR/kW] x plant size [MW] / 1000
    - `charge_efficiency`      = hydrogen output [% of electricity in], as a fraction
    - `fixed_om_per_mw_annual` = the published %-of-investment per year, on a per-MW basis
    """
    spec = source or datasheet_source()
    tidy = map_variables(spec.load(), ENSDK_LABELS, strict=True)
    wide = (tidy.dropna(subset=["variable"])
            .pivot_table(index=["tech_name", "year", "est"], columns="variable", values="value")
            .reset_index())
    wide.columns.name = None

    charge_mw = wide["charge_mw"].astype(float)
    capex_meur = wide["specific_investment_eur_per_kw"].astype(float) * charge_mw / 1000.0
    efficiency = wide["hydrogen_output_pct"].astype(float)
    out = pd.DataFrame({
        "tech_name": wide["tech_name"], "year": wide["year"].astype(int), "est": wide["est"],
        "charge_mw": charge_mw,
        "capex_meur": capex_meur,
        # Published as a percent by every sheet, but guarded the same way the rest of the project
        # guards efficiencies, since the catalogues are not consistent about it across editions.
        "charge_efficiency": np.where(efficiency > 1.0, efficiency / 100.0, efficiency),
        "fixed_om_per_mw_annual": (wide["fixed_om_pct_of_capex"].astype(float) / 100.0
                                   * capex_meur / charge_mw * 1e6),
        "lifetime_years": wide["lifetime_years"].astype(float),
    })
    long = out.melt(id_vars=["tech_name", "year", "est"], var_name="variable", value_name="value")
    return long.dropna(subset=["value"]).sort_values(["tech_name", "variable", "year"]).reset_index(drop=True)

# Interpolated per MW; absolute capex is reconstituted as capex_per_mw x the keyed capacity.
VARIABLES = ["capex_per_mw", "fixed_om_per_mw_annual", "charge_efficiency", "lifetime_years"]

VARIABLE_UNITS = {
    "capex_per_mw": "MEUR/MW",
    "capex_meur": "MEUR",
    "fixed_om_per_mw_annual": "EUR/MW/yr",
    "charge_efficiency": "fraction",
    "lifetime_years": "years",
}


# ----------------------------------------------------------------------------------
# The key
# ----------------------------------------------------------------------------------
@dataclass(frozen=True)
class ElectrolyzerKey:
    """A point to evaluate the surface at: which technology, when, how big.

    The electrolyzer has no duration axis -- its size is simply its power rating, `charge_mw`,
    which is also the `el_power` parameter `src/model.py` reads.
    """

    tech_name: str
    year: float
    charge_mw: float

    def at(self, **changes):
        """A copy of this key with some fields replaced -- e.g. `key.at(charge_mw=cap)`."""
        return replace(self, **changes)

    def label(self):
        return f"{self.tech_name} | {self.year:g} | {self.charge_mw:.4g} MW"


# ----------------------------------------------------------------------------------
# The surface
# ----------------------------------------------------------------------------------
class ElectrolyzerSurface:
    """Every (technology, variable) grid interpolator, plus the methods that key them.

    >>> surface = ElectrolyzerSurface.from_database()
    >>> surface.key("aec", 2030, 12.4)["capex_meur"]
    """

    def __init__(self, db, techs=TECHS):
        self.techs = list(techs)
        self.variables = list(VARIABLES)

        self.points = self._tidy_points(db)
        self.variants = {}       # tech -> {variant name: charge_mw}
        self.grids = {}          # (tech, variable) -> dict(values, years, caps, log_caps, cols)
        self._interp = {}        # (tech, variable) -> RegularGridInterpolator
        for tech in self.techs:
            self._build_tech(tech)

    @classmethod
    def from_database(cls, db_path=DB_PATH, techs=TECHS):
        """Read the melted-long technology database and build every interpolator.

        Kept for comparison against runs made before the surfaces existed, and for any caller that
        already has that CSV in hand. Production keys `from_datasheets` instead."""
        return cls(pd.read_csv(db_path), techs=techs)

    @classmethod
    def from_datasheets(cls, path=ENSDK_RENEWABLE_FUELS_PATH, techs=TECHS, source=None):
        """Read ENS.DK's renewable-fuels datasheets directly and build every interpolator.

        **This is what production uses** (`src/technology_surface_keying/surface_keying.py`). The same surface as
        `from_database`, one step closer to the source: no dependency on the melted-long CSV having
        been rebuilt, which is what lets the whole surface path run without that CSV at all.
        `surface_notebooks/electrolyzer_surface.ipynb` cross-checks the two against each other and
        asserts they agree (they match to ~1e-16).
        """
        return cls(load_datasheet_points(source=source), techs=techs)

    # -- construction ---------------------------------------------------------------
    def _tidy_points(self, db):
        """The source data points, long format, with the derived `capex_per_mw` rows added.

        `capex_per_mw` is computed per (variant, year) from that variant's own published
        `charge_mw`, i.e. from the size the datasheet actually describes -- never from a keyed size.
        """
        pattern = "|".join(re.escape(t) for t in self.techs)
        rows = db[db["tech_name"].str.contains(pattern, case=False, regex=True, na=False)
                  & (db["est"] == EST)].copy()
        if rows.empty:
            raise ValueError(f"no electrolyzer rows for est={EST!r} in the database")
        rows["tech"] = rows["tech_name"].str.extract(rf"^({pattern})", flags=re.IGNORECASE)[0].str.lower()

        wide = rows.pivot_table(index=["tech", "tech_name", "year"], columns="variable", values="value")
        if "capex_meur" in wide.columns and "charge_mw" in wide.columns:
            derived = (wide["capex_meur"] / wide["charge_mw"]).rename("value").reset_index()
            derived["variable"] = "capex_per_mw"
            derived["est"] = EST
            rows = pd.concat([rows, derived], ignore_index=True)
        return rows.sort_values(["tech", "tech_name", "variable", "year"]).reset_index(drop=True)

    def _build_tech(self, tech):
        tech_all = self.points[self.points["tech"] == tech]
        if tech_all.empty:
            raise ValueError(f"no rows for technology {tech!r}")
        cap_by_variant = tech_all[tech_all["variable"] == "charge_mw"].groupby("tech_name")["value"].mean()
        cap_map = {v: float(c) for v, c in cap_by_variant.items()}
        if not cap_map:
            raise ValueError(f"no charge_mw rows for {tech!r} -- cannot place variants on a capacity axis")
        self.variants[tech] = dict(sorted(cap_map.items(), key=lambda kv: kv[1]))

        for var in self.variables:
            # Same grid construction src/loader.py uses, so the two cannot drift apart.
            values, years, log_caps, cols, _ = _build_variant_grid(tech_all, var, cap_map)
            if values is None or years.size == 0 or log_caps.size == 0 or np.isnan(values).any():
                raise ValueError(f"incomplete grid for {tech!r} / {var!r} -- "
                                 f"{'no rows' if values is None else 'gaps remain after filling'}")
            self.grids[(tech, var)] = {"values": values, "years": years, "log_caps": log_caps,
                                       "caps": np.exp(log_caps), "variants": cols}
            self._interp[(tech, var)] = RegularGridInterpolator(
                (years, log_caps), values, bounds_error=False, fill_value=None)  # fill_value=None -> extrapolates

    # -- evaluation -----------------------------------------------------------------
    def resolve_tech(self, tech_name):
        """Accept 'aec' or a variant name like 'aec-10mw'."""
        name = str(tech_name).lower()
        if name in self.variants:
            return name
        for t in self.techs:
            if name.startswith(t):
                return t
        raise KeyError(f"unknown electrolyzer technology {tech_name!r}; known: {self.techs}")

    def grid_range(self, tech, variable=None):
        """((year_min, year_max), (cap_min, cap_max)) of the evidence -- outside is extrapolation."""
        tech = self.resolve_tech(tech)
        g = self.grids[(tech, variable or self.variables[0])]
        return ((float(g["years"].min()), float(g["years"].max())),
                (float(g["caps"].min()), float(g["caps"].max())))

    def eval_surface(self, tech, variable, year, charge_mw):
        """Returns (value, extrapolated, kind).

        `extrapolated` is True when the key sits outside the database's own year or capacity range,
        where `RegularGridInterpolator(fill_value=None)` continues the edge gradient linearly rather
        than refusing -- useful, but not evidence.
        """
        tech = self.resolve_tech(tech)
        if (tech, variable) not in self._interp:
            raise KeyError(f"{variable!r} is not interpolated; available: {self.variables}")
        (y_lo, y_hi), (c_lo, c_hi) = self.grid_range(tech, variable)
        extrapolated = not (y_lo <= year <= y_hi and c_lo <= charge_mw <= c_hi)
        value = float(self._interp[(tech, variable)]([[float(year), np.log(float(charge_mw))]])[0])
        n_variants = len(self.grids[(tech, variable)]["variants"])
        kind = (f"{n_variants} variants {c_lo:g}-{c_hi:g} MW, {y_lo:g}-{y_hi:g}"
                + (" (extrapolated)" if extrapolated else ""))
        return value, extrapolated, kind

    # -- keying ---------------------------------------------------------------------
    @staticmethod
    def _as_key(key, year=None, charge_mw=None):
        if isinstance(key, ElectrolyzerKey):
            return key
        if year is None or charge_mw is None:
            raise TypeError("pass an ElectrolyzerKey, or tech_name + year + charge_mw")
        return ElectrolyzerKey(key, float(year), float(charge_mw))

    def params(self, key, year=None, charge_mw=None):
        """Key the surface and return the parameter shape `src/loader.py` produces for
        `tech_data['Electrolyzer'][tech_name]` -- what `src/model.py` reads directly."""
        k = self._as_key(key, year, charge_mw)
        tech = self.resolve_tech(k.tech_name)
        cap = k.charge_mw

        def at(var):
            return self.eval_surface(tech, var, k.year, cap)[0]

        capex_per_mw = at("capex_per_mw")
        return {
            "capex_meur": capex_per_mw * cap,
            "capex_per_mw": capex_per_mw,
            "fixed_om_per_mw_annual": at("fixed_om_per_mw_annual"),
            "charge_efficiency": at("charge_efficiency"),
            "lifetime_years": at("lifetime_years"),
            "charge_mw": cap,
        }

    def key(self, key, year=None, charge_mw=None):
        """The keying entry point: a point in, a full parameter record out (parameters + the key
        itself + whether the point is extrapolated)."""
        k = self._as_key(key, year, charge_mw)
        tech = self.resolve_tech(k.tech_name)
        params = self.params(k)
        probe = self.variables[0]
        params.update({
            "tech_name": tech,
            "year": k.year,
            "extrapolated": self.eval_surface(tech, probe, k.year, k.charge_mw)[1],
            "key": k,
        })
        return params

    def key_frame(self, keys):
        """Key many points at once -> one row per key."""
        df = pd.DataFrame([self.key(k) for k in keys]).drop(columns=["key"])
        return df.set_index(["tech_name", "year", "charge_mw"]).sort_index()

    def tech_data(self, keys, component="Electrolyzer"):
        """`{'Electrolyzer': {tech_name: params}}` -- the nested shape `src/model.py` expects, so a
        set of keys can stand in for `load_technology_data_from_db`'s output."""
        out = {}
        for k in keys:
            rec = self.key(k)
            rec.pop("key", None)
            out[rec["tech_name"]] = rec
        return {component: out}

    def point_frame(self):
        """The source data points in wide form: one row per (technology, variant, year), one column
        per variable, including the derived `capex_per_mw`. This is the evidence the surface
        interpolates between -- plot it directly to see the grid the heatmaps smooth over."""
        wide = self.points.pivot_table(index=["tech", "tech_name", "year"], columns="variable",
                                       values="value")
        wide.columns.name = None
        return wide.sort_values(["tech", "charge_mw", "year"])

    def variant_frame(self):
        """The source grid nodes: one row per (technology, variant), with its capacity and years."""
        rows = []
        for tech, variants in self.variants.items():
            (y_lo, y_hi), _ = self.grid_range(tech)
            for name, cap in variants.items():
                rows.append({"tech_name": tech, "variant": name, "charge_mw": cap,
                             "year_min": y_lo, "year_max": y_hi})
        return pd.DataFrame(rows)


# ----------------------------------------------------------------------------------
# Where keys come from
# ----------------------------------------------------------------------------------
def key_from_config(config, tech_name, max_solar_mw=None, scenario_year=None,
                    charge_mw=None, year=None):
    """Build a key from `config.yaml`: year and capacity from its `keys: Electrolyzer:` entry --
    `year`, and either an explicit `charge_mw` or `capacity_pct * max_solar_mw`.

    Explicit `charge_mw` / `year` win over the config -- the seam a dynamic caller uses to override
    the config's capacity with whatever the model actually needs.
    """
    keys = key_block(config)
    per_tech = keys.get(tech_name) or keys.get("Electrolyzer") or {}

    if year is None:
        year = per_tech.get("year", scenario_year)
    if year is None:
        raise ValueError("no year in config['keys']['Electrolyzer'] and no scenario_year given")

    if charge_mw is None:
        charge_mw = per_tech.get("charge_mw")
    if charge_mw is None and max_solar_mw is not None:
        charge_mw = float(max_solar_mw) * capacity_percentage(config, "Electrolyzer")[0]
    if charge_mw is None:
        raise ValueError("no electrolyzer capacity available from config (need max_solar_mw, "
                         "keys.Electrolyzer.capacity_pct, or keys.Electrolyzer.charge_mw)")
    return ElectrolyzerKey(tech_name, float(year), float(charge_mw))


def key_iteratively(surface, tech_name, year, solve_fn, initial_charge_mw,
                    tol_rel=0.01, max_iter=12, damping=0.0, verbose=True):
    """Dynamic keying: let the model choose the capacity the surface is keyed at.

    `src/model.py` currently takes the electrolyzer's `charge_mw` as a fixed Param (config sets it
    to `keys.Electrolyzer.capacity_pct` x max solar) and only *selects* between technologies, so
    there is no `Cap_batt`-style sizing variable to iterate against yet. Two things this loop is for:

    1. **Sizing to realized use today.** Have `solve_fn` return the peak electrolyzer input the
       solve actually used -- `max(value(m.z_el_in[e, t, w]))`, or `Hproduced / efficiency` -- and
       the loop converges on a nameplate consistent with what the model does with it, instead of a
       flat percentage of peak solar.
    2. **A sizing variable later.** If the electrolyzer gains a continuous capacity variable, the
       same loop applies unchanged.

    `solve_fn(params, key) -> chosen_charge_mw` (or `-> (chosen_charge_mw, anything)`). See
    `src/technology_surface_keying/surface_keying.iterate_key` for `damping` / `tol_rel` semantics and the fixed-point caveat.
    """
    key = ElectrolyzerKey(tech_name, float(year), float(initial_charge_mw))
    return iterate_key(key, surface.key, solve_fn, "charge_mw", unit="MW",
                       tol_rel=tol_rel, max_iter=max_iter, damping=damping, verbose=verbose)


# ----------------------------------------------------------------------------------
# Heatmaps -- the same keying, one key per pixel
# ----------------------------------------------------------------------------------
def surface_grid(surface, variable, keys=None, techs=None, cap_range=None, year_range=None,
                 n_year=120, n_cap=120, cmap="viridis", unit=None, show_variants=True, show=True):
    """One (year, charge_mw) heatmap per technology, each pixel a key into `surface`.

    `keys` -- an ElectrolyzerKey or a list of them -- is what makes the plot keyed: each key is
    marked with a red x and its value on its own technology's panel, and (unless overridden) sets
    the capacity range. `show_variants` draws the database's own size variants as dashed lines, so
    interpolation between real data and extrapolation beyond it stay visually distinct.
    """
    import matplotlib.pyplot as plt

    techs = techs or surface.techs
    unit = unit or VARIABLE_UNITS.get(variable, "")

    if isinstance(keys, ElectrolyzerKey):
        keys = [keys]
    keys = list(keys or [])
    keys_by_tech = {}
    for k in keys:
        keys_by_tech.setdefault(surface.resolve_tech(k.tech_name), []).append(k)

    n_cols = min(3, len(techs))
    n_rows = int(np.ceil(len(techs) / n_cols))
    fig, axes = plt.subplots(n_rows, n_cols, figsize=(6.2 * n_cols, 5.0 * n_rows), squeeze=False)

    for ax, tech in zip(axes.flat, techs):
        tech = surface.resolve_tech(tech)
        (y_lo, y_hi), (c_lo, c_hi) = surface.grid_range(tech, variable)

        panel_keys = keys_by_tech.get(tech, [])
        if cap_range is None:
            caps_of_interest = [c_lo, c_hi] + [k.charge_mw for k in panel_keys]
            lo, hi = min(caps_of_interest), max(caps_of_interest)
            panel_cap_range = (lo / 1.5, hi * 1.5)
        else:
            panel_cap_range = cap_range
        panel_year_range = year_range or (y_lo, y_hi)

        years = np.linspace(panel_year_range[0], panel_year_range[1], n_year)
        caps = np.geomspace(panel_cap_range[0], panel_cap_range[1], n_cap)
        Y, C = np.meshgrid(years, caps)
        Z = np.array([[surface.eval_surface(tech, variable, y, c)[0] for y in years] for c in caps])

        hm = ax.contourf(Y, C, Z, levels=30, cmap=cmap)
        fig.colorbar(hm, ax=ax, label=f"{variable} ({unit})" if unit else variable)
        ax.set_yscale("log")

        if show_variants:
            for name, cap in surface.variants[tech].items():
                if panel_cap_range[0] <= cap <= panel_cap_range[1]:
                    ax.axhline(cap, color="white", linestyle="--", linewidth=1.0, alpha=0.7, zorder=3)
                    ax.annotate(name, (years[0], cap), xytext=(4, 3), textcoords="offset points",
                                fontsize=7.5, color="white", zorder=4)

        for k in panel_keys:
            value, extrapolated, _ = surface.eval_surface(tech, variable, k.year, k.charge_mw)
            ax.plot(k.year, k.charge_mw, marker="x", markersize=11, markeredgewidth=2.5,
                    color="crimson", zorder=5)
            ax.annotate(f"{value:.3g}" + (" (extrap.)" if extrapolated else ""),
                        (k.year, k.charge_mw), xytext=(6, 6), textcoords="offset points",
                        fontsize=8, color="crimson", zorder=5,
                        bbox=dict(facecolor="white", alpha=0.75, edgecolor="none", pad=1))

        ax.set_title(f"{tech.upper()}\n(variants {c_lo:g}-{c_hi:g} MW)", fontsize=10)
        ax.set_xlabel("Year")
        ax.set_ylabel("Capacity (MW)")

    for ax in axes.flat[len(techs):]:
        ax.axis("off")

    marked = f", {len(keys)} key(s) marked" if keys else ""
    fig.suptitle(f"{variable}: (year, charge_mw) interpolation surface{marked}", fontsize=13)
    fig.tight_layout(rect=[0, 0, 1, 0.95])
    if show:
        plt.show()
    return fig


# ----------------------------------------------------------------------------------
# Script entry point
# ----------------------------------------------------------------------------------
def _main(argv=None):
    import argparse

    p = argparse.ArgumentParser(description="Key the electrolyzer interpolation surfaces at a point.")
    p.add_argument("--tech", default="aec", choices=TECHS + [t.upper() for t in TECHS])
    p.add_argument("--year", type=float, default=None)
    p.add_argument("--capacity", type=float, default=None, help="charge_mw [MW]")
    p.add_argument("--db", default=DB_PATH)
    p.add_argument("--config", default=None, help="key from a config.yaml instead of --year/--capacity")
    p.add_argument("--max-solar", type=float, default=None, help="max hourly solar [MW], for the config key")
    p.add_argument("--heatmap", default=None, help="also plot this variable's surface, keyed at the point")
    p.add_argument("--out", default=None, help="save the heatmap here instead of showing it")
    args = p.parse_args(argv)

    surface = ElectrolyzerSurface.from_datasheets()
    tech = args.tech.lower()

    if args.config:
        import yaml
        with open(args.config, "r", encoding="utf-8") as f:
            config = yaml.safe_load(f)
        key = key_from_config(config, tech, max_solar_mw=args.max_solar,
                              charge_mw=args.capacity, year=args.year)
    else:
        if args.year is None or args.capacity is None:
            p.error("--year and --capacity are required unless --config is given")
        key = ElectrolyzerKey(tech, args.year, args.capacity)

    print(f"\nkey: {key.label()}")
    params = surface.key(key)
    params.pop("key")
    width = max(len(k) for k in params)
    for name, value in params.items():
        print(f"  {name:<{width}}  {value:.6g}" if isinstance(value, float) else f"  {name:<{width}}  {value}")

    if args.heatmap:
        fig = surface_grid(surface, args.heatmap, keys=[key], show=args.out is None)
        if args.out:
            fig.savefig(args.out, dpi=130)
            print(f"\nheatmap written to {args.out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(_main())
