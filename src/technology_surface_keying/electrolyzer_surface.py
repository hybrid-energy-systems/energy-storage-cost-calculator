"""Keyable electrolyzer surfaces, interpolated over (year, capacity).

    key = ElectrolyzerKey("aec", year=2030, charge_mw=12.4)
    params = surface.key(key)

ENS.DK publishes `aec`, `pemec` and `soec` at three sizes each (10 / 100 / 1000 MW, `soec` as
1/10/100 MW) in every year, so this is a real 2D grid and no regression is needed: the surface is
a `RegularGridInterpolator` over (year, ln capacity).

**Capex per MW is what is interpolated**, and the keyed capacity multiplies it back up. Absolute
capex is convex in ln(capacity) while the interpolation is linear, so interpolating it directly
would overshoot between the grid nodes -- at 12.4 MW it prices aec above the 10 MW unit's own
specific cost, inverting the economies of scale the data plainly shows.
"""

from __future__ import annotations

from dataclasses import dataclass, replace

import numpy as np
import pandas as pd
from scipy.interpolate import RegularGridInterpolator

from src.technology_surface_keying.surface_keying import capacity_percentage, key_block
from src.technology_surface_keying.surface_sources import read_observations

COMPONENT = "Electrolyzer"
TECHS = ["aec", "pemec", "soec"]

# Interpolated per MW; absolute capex is reconstituted as capex_per_mw x the keyed capacity.
VARIABLES = ["capex_per_mw", "fixed_om_per_mw_annual", "charge_efficiency", "lifetime_years"]

VARIABLE_UNITS = {"capex_per_mw": "EUR/MW", "capex_meur": "MEUR",
                  "fixed_om_per_mw_annual": "EUR/MW/yr", "charge_efficiency": "fraction",
                  "lifetime_years": "years"}


# ----------------------------------------------------------------------------------
# The key
# ----------------------------------------------------------------------------------
@dataclass(frozen=True)
class ElectrolyzerKey:
    """A point to evaluate the surface at. An electrolyzer's size is its power rating,
    `charge_mw`, which is also the `el_power` parameter `src/model.py` reads."""

    tech_name: str
    year: float
    charge_mw: float

    def at(self, **changes):
        return replace(self, **changes)

    def label(self):
        return f"{self.tech_name} | {self.year:g} | {self.charge_mw:.4g} MW"


# ----------------------------------------------------------------------------------
# The surface
# ----------------------------------------------------------------------------------
class ElectrolyzerSurface:
    """Every (technology, variable) grid interpolator, plus the methods that key them.

    >>> surface = ElectrolyzerSurface.fit()
    >>> surface.key("aec", 2030, 12.4)["capex_meur"]
    """

    def __init__(self, obs, techs=TECHS):
        self.obs = obs.reset_index(drop=True)
        self.techs = list(techs)
        self.variables = list(VARIABLES)
        self.sizes = {}          # tech -> the published plant sizes, ascending
        self.grids = {}          # (tech, variable) -> dict(values, years, caps)
        self._interp = {}        # (tech, variable) -> RegularGridInterpolator
        for tech in self.techs:
            self._build_tech(tech)

    @classmethod
    def fit(cls, techs=TECHS):
        """Read the observation table and build every interpolator."""
        return cls(read_observations(COMPONENT), techs=techs)

    def _build_tech(self, tech):
        rows = self.obs[self.obs["technology"] == tech]
        if rows.empty:
            raise ValueError(f"no rows for technology {tech!r}")
        caps = np.sort(rows["charge_mw"].unique())
        self.sizes[tech] = [float(c) for c in caps]

        log_caps = np.log(caps)
        for variable in self.variables:
            grid = (rows.pivot_table(index="year", columns="charge_mw", values=variable)
                    .reindex(columns=caps).astype(float))
            if grid.isna().to_numpy().any():
                raise ValueError(f"incomplete grid for {tech!r} / {variable!r}")
            years = grid.index.to_numpy(dtype=float)
            self.grids[(tech, variable)] = {"values": grid.to_numpy(), "years": years,
                                            "caps": caps}
            # fill_value=None continues the edge gradient rather than refusing, outside the grid.
            self._interp[(tech, variable)] = RegularGridInterpolator(
                (years, log_caps), grid.to_numpy(), bounds_error=False, fill_value=None)

    # -- evaluation -----------------------------------------------------------------
    def resolve_tech(self, tech_name):
        """Accept the catalogue's naming, case-insensitively."""
        name = str(tech_name).strip().lower()
        if name in self.techs:
            return name
        raise KeyError(f"unknown electrolyzer technology {tech_name!r}; known: {self.techs}")

    def grid_range(self, tech, variable=None):
        """((year_min, year_max), (cap_min, cap_max)) of the evidence -- outside is extrapolation."""
        grid = self.grids[(self.resolve_tech(tech), variable or self.variables[0])]
        return ((float(grid["years"].min()), float(grid["years"].max())),
                (float(grid["caps"].min()), float(grid["caps"].max())))

    def eval_surface(self, tech, variable, year, charge_mw):
        """(value, extrapolated, kind). `extrapolated` is True where the key sits outside the
        catalogue's own year or capacity range."""
        tech = self.resolve_tech(tech)
        (y_lo, y_hi), (c_lo, c_hi) = self.grid_range(tech, variable)
        extrapolated = not (y_lo <= year <= y_hi and c_lo <= charge_mw <= c_hi)
        value = float(self._interp[(tech, variable)]([[float(year), np.log(float(charge_mw))]])[0])
        n_sizes = len(self.grids[(tech, variable)]["caps"])
        kind = (f"{n_sizes} sizes {c_lo:g}-{c_hi:g} MW, {y_lo:g}-{y_hi:g}"
                + (" (extrapolated)" if extrapolated else ""))
        return value, extrapolated, kind

    # -- keying ---------------------------------------------------------------------
    @staticmethod
    def _as_key(key, year=None, charge_mw=None):
        if isinstance(key, ElectrolyzerKey):
            return key
        return ElectrolyzerKey(key, float(year), float(charge_mw))

    def params(self, key, year=None, charge_mw=None):
        """The parameter shape `src/model.py` reads for `tech_data['Electrolyzer'][tech_name]`."""
        k = self._as_key(key, year, charge_mw)
        tech, cap = self.resolve_tech(k.tech_name), k.charge_mw
        at = lambda variable: self.eval_surface(tech, variable, k.year, cap)[0]

        capex_per_mw = at("capex_per_mw")
        return {
            "capex_meur": capex_per_mw * cap / 1e6,
            "capex_per_mw": capex_per_mw,
            "fixed_om_per_mw_annual": at("fixed_om_per_mw_annual"),
            "charge_efficiency": at("charge_efficiency"),
            "lifetime_years": at("lifetime_years"),
            "charge_mw": cap,
        }

    def key(self, key, year=None, charge_mw=None):
        """A point in, a full parameter record out: the parameters, the key, and whether the
        point is extrapolated."""
        k = self._as_key(key, year, charge_mw)
        tech = self.resolve_tech(k.tech_name)
        params = self.params(k)
        params.update({
            "tech_name": tech,
            "year": k.year,
            "extrapolated": self.eval_surface(tech, self.variables[0], k.year, k.charge_mw)[1],
            "key": k,
        })
        return params

    def key_frame(self, keys):
        """Key many points at once -> one row per key."""
        frame = pd.DataFrame([self.key(k) for k in keys]).drop(columns=["key"])
        return frame.set_index(["tech_name", "year", "charge_mw"]).sort_index()

    def point_frame(self):
        """The grid nodes the surface interpolates between: one row per (size, year)."""
        columns = ["technology", "charge_mw", "year"] + self.variables
        return (self.obs[columns].sort_values(["technology", "charge_mw", "year"])
                .set_index(["technology", "charge_mw", "year"]))

    def size_frame(self):
        """One row per (technology, published size), with the years it covers."""
        rows = []
        for tech, caps in self.sizes.items():
            (y_lo, y_hi), _ = self.grid_range(tech)
            rows.extend({"tech_name": tech, "charge_mw": cap, "year_min": y_lo, "year_max": y_hi}
                        for cap in caps)
        return pd.DataFrame(rows)


# ----------------------------------------------------------------------------------
# Where keys come from
# ----------------------------------------------------------------------------------
def key_from_config(config, tech_name, max_solar_mw=None, scenario_year=None,
                    charge_mw=None, year=None):
    """Build a key from `config.yaml`'s `keys:` block. Explicit `charge_mw` / `year` win over it,
    which is the seam a caller uses to key at whatever capacity the model actually needs."""
    per_tech = key_block(config).get(COMPONENT) or {}
    year = year if year is not None else per_tech.get("year", scenario_year)
    if charge_mw is None:
        charge_mw = float(max_solar_mw) * capacity_percentage(config, COMPONENT)
    return ElectrolyzerKey(tech_name, float(year), float(charge_mw))


# ----------------------------------------------------------------------------------
# Heatmaps -- the same keying, one key per pixel
# ----------------------------------------------------------------------------------
def surface_grid(surface, variable, keys=None, techs=None, cap_range=None, year_range=None,
                 n_year=120, n_cap=120, cmap="viridis", unit=None, show_sizes=True, show=True):
    """One (year, charge_mw) heatmap per technology, each pixel a key into `surface`.

    `keys` is what makes the plot keyed: each key is marked with a red x and its value, and sets
    the capacity range unless one is given. `show_sizes` draws the catalogue's own published plant
    sizes, so interpolation and extrapolation stay visually distinct.
    """
    import matplotlib.pyplot as plt

    techs = techs or surface.techs
    unit = unit or VARIABLE_UNITS.get(variable, "")

    keys = [keys] if isinstance(keys, ElectrolyzerKey) else list(keys or [])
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
            panel_cap_range = (min(caps_of_interest) / 1.5, max(caps_of_interest) * 1.5)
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

        if show_sizes:
            for cap in surface.sizes[tech]:
                if panel_cap_range[0] <= cap <= panel_cap_range[1]:
                    ax.axhline(cap, color="white", linestyle="--", linewidth=1.0, alpha=0.7, zorder=3)
                    ax.annotate(f"{cap:g} MW", (years[0], cap), xytext=(4, 3),
                                textcoords="offset points", fontsize=7.5, color="white", zorder=4)

        for k in panel_keys:
            value, extrapolated, _ = surface.eval_surface(tech, variable, k.year, k.charge_mw)
            ax.plot(k.year, k.charge_mw, marker="x", markersize=11, markeredgewidth=2.5,
                    color="crimson", zorder=5)
            ax.annotate(f"{value:.3g}" + (" (extrap.)" if extrapolated else ""),
                        (k.year, k.charge_mw), xytext=(6, 6), textcoords="offset points",
                        fontsize=8, color="crimson", zorder=5,
                        bbox=dict(facecolor="white", alpha=0.75, edgecolor="none", pad=1))

        ax.set_title(f"{tech.upper()}\n(published sizes {c_lo:g}-{c_hi:g} MW)", fontsize=10)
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
