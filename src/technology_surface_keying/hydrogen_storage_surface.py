"""Keyable hydrogen-storage surfaces, interpolated over year.

    key = H2StorageKey("Compressed H2 tanks", year=2030, storage_capacity_mwh=743)
    params = surface.key(key)

**The capacity axis is flat, and that is a statement about the evidence.** ENS.DK publishes
exactly one reference system per technology, unchanged across every year it covers:

    Compressed H2 tanks  16.7 MWh      LOHC  7 MWh      Caverns  150,000 MWh

With one size there is nothing to regress a size effect against, so the surface interpolates over
year only, on the specific (per-MWh, per-MW) basis the catalogue itself publishes, and rescales
linearly to whatever capacity the key asks for. The heatmaps render as vertical bands, which is
the honest picture: cost per MWh depends on when you build, not on how big you build.

**Year interpolation, not a fitted trend.** This is one catalogue publishing a deliberate
trajectory at 5 chosen years; linear interpolation between them is what it means. Outside them the
edge value is held flat and the key is flagged `extrapolated`.
"""

from __future__ import annotations

from dataclasses import dataclass, replace

import numpy as np
import pandas as pd

from src.technology_surface_keying.surface_keying import capacity_percentage, key_block
from src.technology_surface_keying.surface_sources import read_observations

COMPONENT = "Hydrogen Storage"
TECHS = ["Compressed H2 tanks", "LOHC", "Caverns"]

# The LOHC sheet is not self-consistent about scale: note A takes the technical data from a 12 tpd
# Hydrogenious plant, note E costs the investment "on the lines of 5500 tpd" -- a 458x mismatch
# inside one datasheet, which leaves the published specific investment carrying mega-plant
# economies of scale. `surface_keying._scale_lohc_capex` corrects it against the plant's own
# hydrogen throughput; this is the basis it corrects from.
LOHC_INVESTMENT_BASIS_MW = 5500 * 1000 * 33.3 / 1000 / 24   # 5500 t/day H2 at 33.3 kWh/kg -> MW

# What the surface interpolates. Costs are held on a specific basis (per MWh of storage, per MW of
# power) so that rescaling to the keyed capacity is a multiplication and nothing else; the
# power-to-energy ratio is interpolated rather than the power itself, so each technology keeps its
# own duration instead of being forced onto a shared one.
SPECIFIC_VARIABLES = ["capex_per_mwh", "fixed_om_per_mwh_annual", "var_om_per_mwh_annual",
                      "charge_efficiency", "discharge_efficiency", "roundtrip_efficiency",
                      "lifetime_years", "c_rate_charge"]
# `c_rate_discharge` is deliberately not interpolated: two of the three sheets publish no output
# capacity at all, and the one that does describes a 7 MWh reference unit. `params` returns
# `discharge_mw` as NaN and the plant's own converters settle it in
# `surface_keying._resolve_h2_store_power`.

VARIABLE_UNITS = {
    "capex_per_mwh": "EUR/MWh", "capex_meur": "MEUR", "fixed_om_per_mwh_annual": "EUR/MWh/yr",
    "var_om_per_mwh_annual": "EUR/MWh/yr", "charge_efficiency": "fraction",
    "discharge_efficiency": "fraction", "roundtrip_efficiency": "fraction",
    "lifetime_years": "years", "c_rate_charge": "1/h",
}

# Physical bounds the performance variables are clipped to. Costs are not clipped: the year axis
# is held flat outside the catalogue's range, so there is no extrapolation to run away with.
VARIABLE_BOUNDS = {
    "charge_efficiency": (0.05, 1.0), "discharge_efficiency": (0.05, 1.0),
    "roundtrip_efficiency": (0.05, 1.0), "lifetime_years": (1.0, 150.0),
}


# ----------------------------------------------------------------------------------
# The key
# ----------------------------------------------------------------------------------
@dataclass(frozen=True)
class H2StorageKey:
    """A point to evaluate the surface at.

    `storage_capacity_mwh` sets the size the absolute quantities are reconstituted at. It changes
    no per-MWh cost -- the capacity axis carries no evidence -- so two keys differing only in
    capacity return the same specific costs and proportional absolute ones.
    """

    tech_name: str
    year: float
    storage_capacity_mwh: float

    def at(self, **changes):
        return replace(self, **changes)

    def label(self):
        return f"{self.tech_name} | {self.year:g} | {self.storage_capacity_mwh:.4g} MWh"


# ----------------------------------------------------------------------------------
# The surface
# ----------------------------------------------------------------------------------
class H2StorageSurface:
    """Every (technology, variable) year interpolator, plus the methods that key them.

    >>> surface = H2StorageSurface.fit()
    >>> surface.key("LOHC", 2030, 743)["capex_per_mwh"]
    """

    def __init__(self, obs, techs=None):
        self.obs = _to_specific_basis(obs)
        self.techs = list(techs) if techs is not None else [t for t in TECHS
                                                            if t in set(self.obs["technology"])]
        self.curves = {t: self._build_tech(t) for t in self.techs}

    @classmethod
    def fit(cls, techs=None):
        """Read the observation table and build every year curve."""
        return cls(read_observations(COMPONENT), techs=techs)

    def _build_tech(self, tech):
        sub = self.obs[self.obs["technology"] == tech].sort_values("year")
        curve = {"years": sub["year"].to_numpy(dtype=float)}
        for variable in SPECIFIC_VARIABLES:
            values = sub[variable].to_numpy(dtype=float)
            if np.isnan(values).any():
                raise ValueError(f"{tech!r} / {variable!r} has gaps at years "
                                 f"{curve['years'][np.isnan(values)].tolist()}")
            curve[variable] = values
        curve["reference_capacity_mwh"] = sub["storage_capacity_mwh"].to_numpy(dtype=float)
        return curve

    # -- evaluation -----------------------------------------------------------------
    def resolve_tech(self, tech_name):
        """Accept the catalogue's naming, case-insensitively."""
        for tech in self.techs:
            if str(tech_name).strip().lower() == tech.lower():
                return tech
        raise KeyError(f"unknown hydrogen-storage technology {tech_name!r}; known: {self.techs}")

    def year_range(self, tech):
        """(year_min, year_max) of the catalogue's own trajectory -- outside is held flat."""
        years = self.curves[self.resolve_tech(tech)]["years"]
        return float(years.min()), float(years.max())

    def reference_capacity(self, tech):
        """The single system size the catalogue publishes this technology for."""
        return float(self.curves[self.resolve_tech(tech)]["reference_capacity_mwh"][0])

    def eval_surface(self, tech, variable, year, storage_capacity_mwh=None):
        """(value, extrapolated, kind) for one specific (per-MWh / per-MW) variable.

        `storage_capacity_mwh` is accepted so the signature matches the other surfaces and the
        heatmap code can stay shared, but it genuinely does not enter the result, and `kind` says
        so. Beyond the catalogue's own years the edge value is held flat: a straight-line extension
        of a published policy trajectory would drive several of these costs negative before 2100.
        """
        tech = self.resolve_tech(tech)
        curve = self.curves[tech]
        y_lo, y_hi = self.year_range(tech)
        extrapolated = not (y_lo <= year <= y_hi)
        value = float(np.interp(float(year), curve["years"], curve[variable]))  # flat outside
        if (bounds := VARIABLE_BOUNDS.get(variable)) is not None:
            value = float(np.clip(value, *bounds))

        kind = (f"year interpolation {y_lo:g}-{y_hi:g}, beta_P 0 "
                f"(flat -- no capacity evidence in ENS.DK)"
                + (" (extrapolated: edge value held flat)" if extrapolated else ""))
        return value, extrapolated, kind

    # -- keying ---------------------------------------------------------------------
    @staticmethod
    def _as_key(key, year=None, storage_capacity_mwh=None):
        if isinstance(key, H2StorageKey):
            return key
        return H2StorageKey(key, float(year), float(storage_capacity_mwh))

    def params(self, key, year=None, storage_capacity_mwh=None):
        """The parameter shape `src/model.py` reads for `tech_data['Hydrogen Storage'][tech]`.

        `charge_mw` comes from this technology's own interpolated power-to-energy ratio applied to
        the keyed capacity, so a cavern stays a cavern rather than being handed a tank's duration.
        """
        k = self._as_key(key, year, storage_capacity_mwh)
        tech, cap = self.resolve_tech(k.tech_name), k.storage_capacity_mwh
        at = lambda variable: self.eval_surface(tech, variable, k.year)[0]

        return {
            "capex_meur": at("capex_per_mwh") * cap / 1e6,
            "fixed_om_per_mwh_annual": at("fixed_om_per_mwh_annual"),
            "var_om_per_mwh_annual": at("var_om_per_mwh_annual"),
            "charge_efficiency": at("charge_efficiency"),
            "discharge_efficiency": at("discharge_efficiency"),
            "roundtrip_efficiency": at("roundtrip_efficiency"),
            "lifetime_years": at("lifetime_years"),
            "storage_capacity_mwh": cap,
            "charge_mw": cap * at("c_rate_charge"),
            # NaN, not a number: filled from the fuel cell by surface_keying.build_tech_data. A NaN
            # reaching a model is a loud failure; a 0 would read as "cannot discharge".
            "discharge_mw": float("nan"),
        }

    def key(self, key, year=None, storage_capacity_mwh=None):
        """A point in, a full parameter record out."""
        k = self._as_key(key, year, storage_capacity_mwh)
        tech = self.resolve_tech(k.tech_name)
        capex_per_mwh, extrapolated, _ = self.eval_surface(tech, "capex_per_mwh", k.year)
        params = self.params(k)
        params.update({"tech_name": tech, "year": k.year, "capex_per_mwh": capex_per_mwh,
                       "extrapolated": extrapolated, "key": k})
        return params

    def key_frame(self, keys):
        """Key many points at once -> one row per key."""
        frame = pd.DataFrame([self.key(k) for k in keys]).drop(columns=["key"])
        return frame.set_index(["tech_name", "year", "storage_capacity_mwh"]).sort_index()

    # -- display / diagnostics -------------------------------------------------------
    def point_frame(self):
        """The catalogue's own published points, on the specific basis the surface interpolates."""
        columns = ["technology", "year", "storage_capacity_mwh", "charge_mw", "discharge_mw"]
        return self.obs[columns + SPECIFIC_VARIABLES].copy()

    def coverage_frame(self):
        """One row per technology: its reference system, year range, and the durations that
        reference implies -- the context a key should be read against."""
        rows = []
        for tech in self.techs:
            sub = self.obs[self.obs["technology"] == tech]
            y_lo, y_hi = self.year_range(tech)
            durations = 1.0 / sub["c_rate_charge"].astype(float)
            rows.append({
                "tech_name": tech, "reference_capacity_mwh": self.reference_capacity(tech),
                "reference_sizes_distinct": int(sub["storage_capacity_mwh"].nunique()),
                "year_min": y_lo, "year_max": y_hi, "n_years": len(sub),
                "charge_mw_min": float(sub["charge_mw"].min()),
                "charge_mw_max": float(sub["charge_mw"].max()),
                "duration_hr_min": float(durations.min()), "duration_hr_max": float(durations.max()),
                "discharge_published": bool(sub["discharge_mw"].notna().any()),
                "var_om_published": bool((sub["var_om_per_mwh_annual"] > 0).any()),
            })
        return pd.DataFrame(rows)

    def power_sanity_frame(self, max_plausible_c_rate=1.0):
        """The power-to-energy ratio `charge_mw` is derived from, per technology and year.

        **Read this before using a keyed `charge_mw`.** The catalogue holds each technology's
        `Energy storage capacity for one unit` fixed across all years while letting `Input capacity
        for one unit` vary, and for LOHC the two plainly describe different things: input power
        grows 0.3 -> 300 MW between 2015 and 2050 while the stated capacity stays at 7 MWh, taking
        the implied C-rate from 0.04/h to 42.9/h. Keyed at a realistic store size, that produces a
        charging power larger than most power stations. It is a defect in the published data, and
        it is flagged here rather than absorbed.
        """
        rows = []
        for tech in self.techs:
            for _, r in self.obs[self.obs["technology"] == tech].iterrows():
                c_rate = float(r["c_rate_charge"])
                rows.append({
                    "tech_name": tech, "year": int(r["year"]),
                    "storage_capacity_mwh": float(r["storage_capacity_mwh"]),
                    "charge_mw": float(r["charge_mw"]), "c_rate_charge": c_rate,
                    "duration_hr": 1.0 / c_rate,
                    "implausible": c_rate > max_plausible_c_rate,
                })
        return pd.DataFrame(rows)

    def om_sanity_frame(self):
        """Fixed and variable O&M as a share of capex per year, per technology and year.

        This is the check on `surface_sources.ENSDK_H2_OM_SCALE`: the three sheets state O&M on
        units a factor 1e6 apart under one shared label, and read as published two of them land at
        ~1e-7 % of capex against a planning assumption of 1-4 %/yr. If a change to the loading path
        pushes a row back outside that band, this frame is where it shows.
        """
        rows = []
        for tech in self.techs:
            for _, r in self.obs[self.obs["technology"] == tech].iterrows():
                pct = 100 * r["fixed_om_per_mwh_annual"] / r["capex_per_mwh"]
                rows.append({
                    "tech_name": tech, "year": int(r["year"]),
                    "capex_per_mwh": r["capex_per_mwh"],
                    "fixed_om_per_mwh_annual": r["fixed_om_per_mwh_annual"],
                    "fixed_om_pct_of_capex": pct, "in_planning_band": bool(1.0 <= pct <= 4.5),
                    "var_om_per_mwh_annual": r["var_om_per_mwh_annual"],
                })
        return pd.DataFrame(rows)


def _to_specific_basis(obs):
    """Add the power-to-energy ratio the surface interpolates in place of the raw power."""
    obs = obs.sort_values(["technology", "year"]).reset_index(drop=True)
    obs["c_rate_charge"] = obs["charge_mw"] / obs["storage_capacity_mwh"]
    return obs


# ----------------------------------------------------------------------------------
# Where keys come from
# ----------------------------------------------------------------------------------
def key_from_config(config, tech_name, max_solar_mw=None, scenario_year=None,
                    storage_capacity_mwh=None, year=None):
    """Build a key from `config.yaml`'s `keys:` block. Explicit `storage_capacity_mwh` / `year`
    win over it."""
    per_tech = key_block(config).get(COMPONENT) or {}
    year = year if year is not None else per_tech.get("year", scenario_year)
    if storage_capacity_mwh is None:
        storage_capacity_mwh = float(max_solar_mw) * capacity_percentage(config, COMPONENT)
    return H2StorageKey(tech_name, float(year), float(storage_capacity_mwh))


# ----------------------------------------------------------------------------------
# Heatmaps -- the same keying, one key per pixel
# ----------------------------------------------------------------------------------
def surface_grid(surface, variable, keys=None, techs=None, cap_range=None, year_range=None,
                 n_year=100, n_cap=60, cmap="viridis", unit=None, show_points=True, show=True):
    """One (year, storage_capacity_mwh) heatmap per technology, each pixel a key into `surface`.

    Drawn on the same axes as the battery and electrolyzer heatmaps even though the capacity axis
    carries no information here -- the resulting vertical banding *is* the finding. `show_points`
    marks the catalogue's own published years and its single reference capacity.
    """
    import matplotlib.pyplot as plt

    techs = techs or surface.techs
    unit = unit or VARIABLE_UNITS.get(variable, "")

    keys = [keys] if isinstance(keys, H2StorageKey) else list(keys or [])
    keys_by_tech = {}
    for k in keys:
        keys_by_tech.setdefault(surface.resolve_tech(k.tech_name), []).append(k)

    n_cols = min(3, len(techs))
    n_rows = int(np.ceil(len(techs) / n_cols))
    fig, axes = plt.subplots(n_rows, n_cols, figsize=(6.0 * n_cols, 4.8 * n_rows), squeeze=False)

    for ax, tech in zip(axes.flat, techs):
        tech = surface.resolve_tech(tech)
        y_lo, y_hi = surface.year_range(tech)
        ref_cap = surface.reference_capacity(tech)

        panel_keys = keys_by_tech.get(tech, [])
        if cap_range is None:
            of_interest = [ref_cap] + [k.storage_capacity_mwh for k in panel_keys]
            panel_cap_range = (min(of_interest) / 10.0, max(of_interest) * 10.0)
        else:
            panel_cap_range = cap_range
        panel_year_range = year_range or (y_lo, y_hi)

        years = np.linspace(panel_year_range[0], panel_year_range[1], n_year)
        caps = np.geomspace(panel_cap_range[0], panel_cap_range[1], n_cap)
        Y, C = np.meshgrid(years, caps)
        Z = np.array([[_panel_value(surface, tech, variable, y, c) for y in years] for c in caps])

        hm = ax.contourf(Y, C, Z, levels=25, cmap=cmap)
        fig.colorbar(hm, ax=ax, label=f"{variable} ({unit})" if unit else variable)
        ax.set_yscale("log")

        if show_points:
            ax.axhline(ref_cap, color="white", linestyle="--", linewidth=1.2, alpha=0.8, zorder=3)
            ax.annotate(f"ENS.DK reference {ref_cap:g} MWh", (years[0], ref_cap), xytext=(4, 4),
                        textcoords="offset points", fontsize=7.5, color="white", zorder=4)
            for y in surface.curves[tech]["years"]:
                if panel_year_range[0] <= y <= panel_year_range[1]:
                    ax.axvline(y, color="white", linestyle=":", linewidth=0.8, alpha=0.5, zorder=3)

        for k in panel_keys:
            value = _panel_value(surface, tech, variable, k.year, k.storage_capacity_mwh)
            extrapolated = surface.eval_surface(tech, "capex_per_mwh", k.year)[1]
            ax.plot(k.year, k.storage_capacity_mwh, marker="x", markersize=11, markeredgewidth=2.5,
                    color="crimson", zorder=5)
            ax.annotate(f"{value:.3g}" + (" (extrap.)" if extrapolated else ""),
                        (k.year, k.storage_capacity_mwh), xytext=(6, 6), textcoords="offset points",
                        fontsize=8, color="crimson", zorder=5,
                        bbox=dict(facecolor="white", alpha=0.75, edgecolor="none", pad=1))

        ax.set_title(f"{tech}\n(year interpolation; capacity axis flat -- no evidence)", fontsize=10)
        ax.set_xlabel("Year")
        ax.set_ylabel("Storage capacity (MWh)")

    for ax in axes.flat[len(techs):]:
        ax.axis("off")

    marked = f", {len(keys)} key(s) marked" if keys else ""
    fig.suptitle(f"{variable}: (year, storage_capacity_mwh) interpolation surface{marked}", fontsize=13)
    fig.tight_layout(rect=[0, 0, 1, 0.95])
    if show:
        plt.show()
    return fig


def _panel_value(surface, tech, variable, year, cap):
    """One pixel. `capex_meur` is the one absolute quantity worth plotting -- it is the only place
    the capacity axis does anything, and seeing it slope while `capex_per_mwh` stays banded is the
    clearest statement of what this surface does and does not know."""
    if variable == "capex_meur":
        return surface.params(H2StorageKey(tech, year, cap))["capex_meur"]
    return surface.eval_surface(tech, variable, year, cap)[0]
