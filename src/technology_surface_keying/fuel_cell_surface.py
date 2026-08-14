"""Keyable fuel-cell cost/performance surfaces, fitted over (year, discharge power).

The counterpart to `src/technology_surface_keying/battery_surface.py` for fuel cells. Everything that needs a fuel-cell
parameter does so by *keying* the surface at a point --

    key = FuelCellKey("pemfc", year=2030, discharge_mw=12.4)
    params = surface.key(key)

-- whether that point comes from `config.yaml` (`key_from_config`), from a heatmap grid
(`surface_grid`, one key per pixel), or from an optimisation that re-sizes the fuel cell and
therefore has to re-key as it goes (`key_iteratively`).

The surface is
    cost:        ln(value) = a + b_year*year + beta_P*ln(P / P_ref)
    performance: the same form on a linear scale, clipped to physical bounds
with `P` the fuel cell's discharge rating in MW. There is no duration axis -- unlike a battery, a
fuel cell's size *is* its power rating.

**Why two sources, and why they are fitted jointly.** Neither source can produce this surface
alone, and the reason is structural rather than a matter of sample size:

- The **Zenodo hydrogen-microgrid database** surveys published systems, so it carries a genuine
  size axis (PEMFC: 1 kW to 100 MW, and 9 of its 12 publications report more than one size
  themselves) -- but it stops at 2023 and cannot project forward.
- **ENS.DK's LT-PEMFC CHP datasheet** runs 2015-2050 and is the forward projection -- but its own
  reference unit *grows with the year it describes* (0.05 MW in 2015, 0.1 in 2020, 1 in 2030,
  2 in 2050). Read on its own, its cost decline is part learning and part economies of scale, with
  no way to tell how much of each.

Fitting year and size in one regression is what separates them: `beta_P` is identified by the
microgrid database's within-publication size series, and what is left over in ENS.DK's trajectory
after removing that scale effect is the genuine time trend. Fitting sequentially -- a year trend
first, a size exponent afterwards -- would bake ENS.DK's confound into the year term instead.

**Gaps are explicit, never silent.** A technology with too little evidence to identify a slope
borrows one from its peers and says so; every fit carries `n`, `R^2` and a confidence label.
`pemfc` is the only technology either source projects past 2023, so every other technology's
forward trend is borrowed from it and labelled accordingly.

CLI (see `--help`):
    python -m src.technology_surface_keying.fuel_cell_surface --tech pemfc --year 2030 --capacity 12.4
    python -m src.technology_surface_keying.fuel_cell_surface --config config.yaml --tech pemfc --max-solar 20.64
    python -m src.technology_surface_keying.fuel_cell_surface --tech pemfc --year 2030 --capacity 12.4 \
        --heatmap "Capital Cost" --out capex.png
"""

from __future__ import annotations

from dataclasses import dataclass, replace

import numpy as np
import pandas as pd

from src.technology_surface_keying.surface_keying import (  # noqa: F401  (KeyingResult re-exported)
    KeyingResult, capacity_percentage, iterate_key, key_block,
)
from src.technology_surface_keying.surface_sources import DATA_DIR, SourceSpec, load_sources, read_ensdk_sheet, read_microgrid_sheets

# ----------------------------------------------------------------------------------
# Sources
# ----------------------------------------------------------------------------------
MICROGRID_PATH = f"{DATA_DIR}/techno_economic_data_mictogrids.xlsx"
ENSDK_ELDH_PATH = f"{DATA_DIR}/technology_data_for_el_and_dh.xlsx"

# Only the LT-PEMFC sheet is read from the electricity & district-heating catalogue. Its other
# fuel-cell sheet, "11 SOFC-CHP", describes a biogas-fired plant -- a different fuel, a different
# cost structure, and not the hydrogen fuel cell this project models.
ENSDK_FUEL_CELL_SHEETS = {"12 LT-PEMFC CHP": "pemfc"}

# The Zenodo survey's sheet groups. `other_FC` holds one row per miscellaneous chemistry and names
# it in its own `technology` column, which `read_microgrid_sheets` picks up when the mapping is
# None -- this is where mcfc / pafc / afc come from.
MICROGRID_FUEL_CELL_GROUPS = {"PEMFC": "pemfc", "SOFC": "sofc", "other_FC": None}

SOURCES = (
    SourceSpec(
        name="Zenodo hydrogen-microgrid database",
        path=MICROGRID_PATH, component="Fuel Cell", reader=read_microgrid_sheets,
        options={"groups": MICROGRID_FUEL_CELL_GROUPS},
        citation="https://zenodo.org/records/12784516",
    ),
    SourceSpec(
        name="ENS.DK electricity & district heating",
        path=ENSDK_ELDH_PATH, component="Fuel Cell", reader=read_ensdk_sheet,
        options={"sheets": ENSDK_FUEL_CELL_SHEETS,
                 "capacity_label": "Generating capacity for one unit [MW_e]"},
        citation="https://ens.dk/en/analyses-and-statistics/technology-data-generation-electricity-and-district-heating",
    ),
)

# ENS.DK datasheet labels -> this module's canonical variables. Aliases absorb the catalogue's own
# renaming between editions; `map_variables(strict=True)` in `load_observations` fails loudly if
# one of these ever stops matching.
ENSDK_LABELS = {
    "capex_meur_per_mw": ["Nominal investment (*total) [MEUR/MW_e]"],
    "discharge_mw": ["Generating capacity for one unit [MW_e]"],
    "fixed_om_per_mw_annual": ["Fixed O&M (*total) [EUR/MW_e/y]"],
    "discharge_efficiency": ["Electrical efficiency (net, annual average) []"],
    "lifetime_years": ["Technical lifetime [years]"],
}

# ----------------------------------------------------------------------------------
# Fitting constants
# ----------------------------------------------------------------------------------
DEFAULT_CAPACITY_FACTOR = 0.25  # converts a stack life in operating hours to calendar years
DEFAULT_OPEX_FRACTION = 0.03    # fixed O&M as a share of capex where the survey states none
COST_FLOOR_FRACTION = 0.20      # costs floor at 20% of the minimum ever observed
MIN_N_SLOPE = 5                 # fewer points than this identifies no slope
MIN_SOURCES_CROSS = 3           # a cross-source size effect needs at least this many publications

TECHS = ["pemfc", "sofc", "mcfc", "pafc", "afc"]

# `trend_sign` is the direction a fitted year trend is allowed to take. Costs are expected to fall
# with time and performance to improve or hold; a fit that runs the other way has no statistical
# support in evidence this thin and is treated as noise, exactly as `src/technology_surface_keying/battery_surface.py` treats
# a rising cost trend. The same convention governs the size exponent's expected sign.
VARIABLE_SPECS = {
    "Capital Cost": {"transform": "log", "column": "capex_per_mw", "bounds": None,
                     "trend_sign": -1, "unit": "EUR/MW"},
    "Fixed O&M": {"transform": "log", "column": "fixed_om_per_mw_annual", "bounds": None,
                  "trend_sign": -1, "unit": "EUR/MW/yr"},
    "Efficiency": {"transform": "linear", "column": "discharge_efficiency", "bounds": (0.20, 0.75),
                   "trend_sign": +1, "unit": "fraction (electrical, LHV)"},
    "Lifetime": {"transform": "linear", "column": "lifetime_years", "bounds": (1.0, 40.0),
                 "trend_sign": +1, "unit": "years"},
}
ALL_VARS = list(VARIABLE_SPECS)
COST_VARS = [v for v, s in VARIABLE_SPECS.items() if s["transform"] == "log"]

# The name `config.yaml` and `src/loader.py` use, where it differs from the source's own.
TECH_NAME_MAP = {}

DEFAULT_DISCHARGE_MW = 10.0  # this module's reference system, used when a caller states no size


# ----------------------------------------------------------------------------------
# The key
# ----------------------------------------------------------------------------------
@dataclass(frozen=True)
class FuelCellKey:
    """A single point to evaluate the surface at: which technology, when, how big.

    A fuel cell has no duration axis -- its size is simply its discharge rating, `discharge_mw`,
    which is also the `fc_power` parameter `src/model.py` reads.
    """

    tech_name: str
    year: float
    discharge_mw: float

    def at(self, **changes):
        """A copy of this key with some fields replaced -- e.g. `key.at(discharge_mw=cap)`."""
        return replace(self, **changes)

    def label(self):
        return f"{self.tech_name} | {self.year:g} | {self.discharge_mw:.4g} MW"


# ----------------------------------------------------------------------------------
# Loading: sources -> one observation per (technology, source, year, size)
# ----------------------------------------------------------------------------------
def load_observations(sources=SOURCES, capacity_factor=DEFAULT_CAPACITY_FACTOR,
                      opex_fraction=DEFAULT_OPEX_FRACTION, verbose=False):
    """Every source, reduced to the common observation schema the fits consume.

    One row per (tech_name, source, year, discharge_mw), with columns `capex_per_mw`,
    `fixed_om_per_mw_annual`, `discharge_efficiency` and `lifetime_years` -- whichever of them
    that observation states. Both sources are put on these same units here and nowhere else, so a
    third source only has to be reduced to this schema to join the fit.
    """
    frames = []
    for spec in sources:
        tidy = spec.load()
        reduce_fn = _ENSDK_READERS.get(spec.reader, _observations_from_microgrid)
        obs = reduce_fn(tidy, spec, capacity_factor=capacity_factor, opex_fraction=opex_fraction)
        obs["source"] = obs["source"].where(obs["source"].astype(bool), spec.name)
        obs["source_dataset"] = spec.name
        frames.append(obs)
        if verbose:
            print(f"  {spec.name:<42} {len(obs):4d} observations, "
                  f"{obs['tech_name'].nunique()} technolog{'y' if obs['tech_name'].nunique() == 1 else 'ies'}, "
                  f"{obs['year'].min():.0f}-{obs['year'].max():.0f}, "
                  f"{obs['discharge_mw'].min():g}-{obs['discharge_mw'].max():g} MW")

    obs = pd.concat(frames, ignore_index=True)
    obs = obs[obs["discharge_mw"] > 0].sort_values(["tech_name", "source", "year", "discharge_mw"])
    if verbose:
        print(f"  {'total':<42} {len(obs):4d} observations across {obs['tech_name'].nunique()} technologies")
    return obs.reset_index(drop=True)


def _observations_from_microgrid(tidy, spec, capacity_factor, opex_fraction):
    """The Zenodo survey: one surveyed system per row, costs already in EUR/kW.

    Fixed O&M is published as a share of capex per year; where a row omits it, the same 3% default
    `database_management.ipynb` uses is applied and the row is flagged `assumed_opex`. Where a row
    states only a stack life in operating hours, calendar years are derived at a 25% capacity
    factor and flagged `derived_lifetime` -- both assumptions travel with the data instead of
    disappearing into it.
    """
    wide = (tidy.pivot_table(index=["tech_name", "source", "year", "capacity_mw"],
                             columns="variable", values="value")
            .reset_index().rename(columns={"capacity_mw": "discharge_mw"}))
    wide.columns.name = None
    for col in ("capex_eur_per_kw", "efficiency", "opex_frac_of_capex", "lifetime_years",
                "lifetime_hours"):
        if col not in wide.columns:
            wide[col] = np.nan

    out = pd.DataFrame({
        "tech_name": wide["tech_name"], "source": wide["source"], "year": wide["year"].astype(float),
        "discharge_mw": wide["discharge_mw"].astype(float),
        "capex_per_mw": wide["capex_eur_per_kw"] * 1000.0,   # EUR/kW -> EUR/MW
    })

    # Efficiency is published as a fraction by some publications and as a percent by others.
    eff = wide["efficiency"].astype(float)
    out["discharge_efficiency"] = np.where(eff > 1.0, eff / 100.0, eff)

    opex = wide["opex_frac_of_capex"].astype(float)
    opex = np.where(opex > 1.0, opex / 100.0, opex)          # likewise stated either way
    out["assumed_opex"] = ~np.isfinite(opex) | (opex <= 0)
    out["fixed_om_per_mw_annual"] = np.where(out["assumed_opex"], opex_fraction, opex) * out["capex_per_mw"]

    life_y, life_h = wide["lifetime_years"].astype(float), wide["lifetime_hours"].astype(float)
    derived = ~np.isfinite(life_y) & np.isfinite(life_h)
    out["derived_lifetime"] = derived
    out["lifetime_years"] = np.where(derived, life_h / 8760.0 / capacity_factor, life_y)
    return out


def _observations_from_ensdk(tidy, spec, capacity_factor, opex_fraction):
    """An ENS.DK datasheet: one published reference system per year, costs in MEUR/MW."""
    from src.technology_surface_keying.surface_sources import map_variables

    tidy = map_variables(tidy, ENSDK_LABELS, strict=True)
    wide = (tidy.dropna(subset=["variable"])
            .pivot_table(index=["tech_name", "year"], columns="variable", values="value")
            .reset_index())
    wide.columns.name = None

    out = pd.DataFrame({
        "tech_name": wide["tech_name"], "source": spec.name, "year": wide["year"].astype(float),
        "discharge_mw": wide["discharge_mw"].astype(float),
        "capex_per_mw": wide["capex_meur_per_mw"].astype(float) * 1e6,   # MEUR/MW -> EUR/MW
        "fixed_om_per_mw_annual": wide["fixed_om_per_mw_annual"].astype(float),
        "discharge_efficiency": wide["discharge_efficiency"].astype(float),
        "lifetime_years": wide["lifetime_years"].astype(float),
        "assumed_opex": False, "derived_lifetime": False,
    })
    # The catalogue writes an unpublished figure as 0 rather than leaving the cell empty; a
    # zero-cost fuel cell is a gap, not a free one.
    for col in ("capex_per_mw", "fixed_om_per_mw_annual"):
        out.loc[out[col] <= 0, col] = np.nan
    return out


_ENSDK_READERS = {read_ensdk_sheet: _observations_from_ensdk}


def _r2(y, pred):
    """Coefficient of determination of `pred` against `y`. Negative where the prediction is worse
    than `y`'s own mean, which is a real outcome for a single surface drawn through publications
    that disagree, not a computation error."""
    ss_res = float(np.sum((y - pred) ** 2))
    ss_tot = float(np.sum((y - np.mean(y)) ** 2))
    return 1.0 if ss_tot <= 0 else float(1 - ss_res / ss_tot)


def confidence_label(n, r2, n_sources):
    if r2 is None:
        return "single point (flat, no trend)"
    if n >= 8 and n_sources >= 4 and r2 >= 0.5:
        return "higher"
    if n >= 5 and r2 >= 0.2:
        return "medium"
    return "low (noisy / few points)"


# ----------------------------------------------------------------------------------
# The fitted surface
# ----------------------------------------------------------------------------------
class FuelCellSurface:
    """Every fit behind the (year, discharge_mw) surfaces, plus the methods that key them.

    Construct once (fitting reads two workbooks) and reuse -- `eval_surface` is called thousands
    of times per heatmap.

    >>> surface = FuelCellSurface.fit()
    >>> surface.key("pemfc", 2030, 12.4)["capex_meur"]
    """

    def __init__(self, obs, cost_floor_fraction=COST_FLOOR_FRACTION, techs=None):
        required = {"tech_name", "source", "year", "discharge_mw"}
        if not required.issubset(obs.columns):
            raise ValueError(f"`obs` is missing {sorted(required - set(obs.columns))}; it must come "
                             f"from load_observations()")
        self.obs = obs.reset_index(drop=True)
        self.cost_floor_fraction = cost_floor_fraction
        self.techs = list(techs) if techs is not None else [t for t in TECHS if t in set(obs["tech_name"])]

        # Two passes, in this order and for the reason in the module docstring: the size exponent
        # is identified first (from the publications that vary size themselves), then the year
        # trend is fitted to what is left once that scale effect has been removed.
        self._fit_exponents()
        self._fit_year_trends()

    @classmethod
    def fit(cls, sources=SOURCES, cost_floor_fraction=COST_FLOOR_FRACTION,
            capacity_factor=DEFAULT_CAPACITY_FACTOR, opex_fraction=DEFAULT_OPEX_FRACTION,
            techs=None, verbose=False):
        """Load, reduce and fit in one call -- the usual entry point."""
        obs = load_observations(sources, capacity_factor=capacity_factor,
                                opex_fraction=opex_fraction, verbose=verbose)
        return cls(obs, cost_floor_fraction=cost_floor_fraction, techs=techs)

    # -- points ----------------------------------------------------------------------
    def points(self, tech, variable):
        """The evidence for one (technology, variable): one row per (source, year, size).

        Pooling to one point per (source, year, size) is what stops a publication that happens to
        list many near-identical systems from dominating the fit.
        """
        col = VARIABLE_SPECS[variable]["column"]
        sub = self.obs[(self.obs["tech_name"] == tech) & self.obs[col].notna()
                       & (self.obs[col] > 0 if VARIABLE_SPECS[variable]["transform"] == "log" else True)]
        if sub.empty:
            return sub.assign(value=[]).iloc[0:0]
        pts = (sub.groupby(["source", "year", "discharge_mw"], as_index=False)[col]
               .mean().rename(columns={col: "value"}))
        return pts

    def p_ref(self, tech, variable):
        """The reference size a surface is anchored at: the geometric mean of the sizes actually
        observed, since fuel-cell sizes span five orders of magnitude and the arithmetic mean of
        such a set is simply the largest system."""
        pts = self.points(tech, variable)
        if pts.empty:
            return DEFAULT_DISCHARGE_MW
        return float(np.exp(np.mean(np.log(pts["discharge_mw"].to_numpy(dtype=float)))))

    # -- pass 1: the size exponent ---------------------------------------------------
    def fit_exponent(self, tech, variable):
        """Regress the transformed value on year + ln(size), in whichever of two ways the evidence
        supports -- the same rule `src/technology_surface_keying/battery_surface.py` applies to its power axis:

        - **Own (source fixed effects)**: if at least one publication reports the size axis at 2+
          distinct values, every publication gets its own intercept, so a publication's
          characteristic price level (different scope, different vintage) cannot leak into the
          shared slope. A single-size publication can then set its own intercept but cannot inform
          the slope. This is what makes the exponent trustworthy.
        - **Cross-source (no fixed effects)**: if no publication varies size on its own, a real
          size effect cannot be told apart from cross-publication disagreement using this data.
          The pooled fit is kept only if it draws on several publications *and* its sign matches
          what economics predicts (cost falls with size) -- otherwise it is exactly that confound,
          and is treated as noise.

        Returns a fit record, or `{'insufficient': True}` when neither route is available.
        """
        pts = self.points(tech, variable)
        if pts.empty or pts["discharge_mw"].nunique() < 2:
            return {"n": len(pts), "insufficient": True}
        n = len(pts)
        if n < MIN_N_SLOPE:
            return {"n": n, "insufficient": True}

        spec = VARIABLE_SPECS[variable]
        y = pts["value"].to_numpy(dtype=float)
        y = np.log(y) if spec["transform"] == "log" else y
        ln_p = np.log(pts["discharge_mw"].to_numpy(dtype=float))
        years = pts["year"].to_numpy(dtype=float)

        n_sources = pts["source"].nunique()
        within_source = (pts.groupby("source")["discharge_mw"].nunique() >= 2).any()
        # A year column is only meaningful where the evidence spans more than one year.
        design = [ln_p] + ([years] if pts["year"].nunique() >= 2 else [])
        use_fixed_effects = within_source and n >= n_sources + len(design) + 1

        if use_fixed_effects:
            base = pd.get_dummies(pts["source"]).to_numpy(dtype=float)
        else:
            if n_sources < MIN_SOURCES_CROSS:
                return {"n": n, "insufficient": True}
            base = np.ones((n, 1))

        X = np.column_stack([base] + design)
        coef, *_ = np.linalg.lstsq(X, y, rcond=None)
        beta = float(coef[base.shape[1]])

        # A pooled fit with no fixed effects is only believable if it points the way economics
        # predicts -- cost falling with size, performance holding or improving with it. Pointing
        # the other way is precisely the cross-publication confound this branch cannot rule out.
        if not use_fixed_effects and beta * spec["trend_sign"] < 0:
            return {"n": n, "insufficient": True}

        pred = X @ coef
        ss_res, ss_tot = np.sum((y - pred) ** 2), np.sum((y - y.mean()) ** 2)
        return {"n": n, "beta": beta, "r2": float(1 - ss_res / ss_tot if ss_tot > 0 else 1.0),
                "n_sources": n_sources, "cross_source": not use_fixed_effects,
                "axis_min": float(pts["discharge_mw"].min()), "axis_max": float(pts["discharge_mw"].max())}

    def _fit_exponents(self):
        self.exponent_fits = {(t, v): self.fit_exponent(t, v) for t in self.techs for v in ALL_VARS}
        self.p_refs = {(t, v): self.p_ref(t, v) for t in self.techs for v in ALL_VARS}

    def pooled_beta(self, variable):
        """The n-weighted mean exponent across technologies that have one -- what a technology
        without its own size evidence borrows."""
        cands = [f for (t, v), f in self.exponent_fits.items()
                 if v == variable and not f.get("insufficient")]
        if not cands:
            return None
        return float(np.average([c["beta"] for c in cands], weights=[c["n"] for c in cands]))

    def resolve_exponent(self, tech, variable):
        """(beta, kind) -- this technology's own fit, else a borrowed peer exponent, else flat."""
        f = self.exponent_fits.get((tech, variable), {"insufficient": True})
        if not f.get("insufficient"):
            kind = "cross-source" if f.get("cross_source") else "own"
            return f["beta"], (f"{kind} (n={f['n']}, {f['n_sources']} sources, R2={f['r2']:.2f}, "
                               f"range {f['axis_min']:.3g}-{f['axis_max']:.3g} MW)")
        pooled = self.pooled_beta(variable)
        if pooled is None:
            return 0.0, "flat (no size evidence anywhere)"
        return pooled, "borrowed"

    # -- pass 2: the year trend, net of size -----------------------------------------
    def fit_year_trend(self, tech, variable):
        """Fit level + year trend to the evidence *after* the resolved size effect is removed.

        Removing `beta_P * ln(P / P_ref)` first is what keeps a source whose reference system grows
        over time -- ENS.DK's PEMFC datasheet does exactly that -- from being read as a slower cost
        decline than it is. Source fixed effects again absorb each publication's own price level.

        Three degenerate cases are marked `trend_uninformative` and handed a borrowed peer trend by
        `_fit_year_trends`, rather than being projected to 2050 on evidence that cannot carry it:

        - **too few points** (`n < MIN_N_SLOPE`) or **a single year**: a real level, no trend.
        - **a wrong-signed trend**: a cost that rises with time, or a performance variable that
          decays with it. Both are what noise looks like in a sample this small -- SOFC's raw
          lifetime fit falls by 5.8 years per calendar year, which would put it below one year
          within three years of the last observation.

        `r2` is deliberately measured against the surface as it is actually *evaluated* -- one
        level, one slope, one exponent -- not against the fixed-effects model used to estimate the
        slope. A negative `r2` is therefore meaningful rather than a bug: it says the disagreement
        between publications is larger than anything a single surface through them explains.
        `r2_within` keeps the fixed-effects figure alongside it for diagnostics.
        """
        spec = VARIABLE_SPECS[variable]
        pts = self.points(tech, variable)
        if pts.empty:
            return None

        beta, beta_kind = self.resolve_exponent(tech, variable)
        p_ref = self.p_refs[(tech, variable)]
        raw = pts["value"].to_numpy(dtype=float)
        y = np.log(raw) if spec["transform"] == "log" else raw
        y = y - beta * np.log(pts["discharge_mw"].to_numpy(dtype=float) / p_ref)
        years = pts["year"].to_numpy(dtype=float)
        n, n_sources = len(pts), pts["source"].nunique()

        record = {"tech_name": tech, "variable": variable, "n": n, "n_sources": n_sources,
                  "beta_P": beta, "beta_P_source": beta_kind, "p_ref": p_ref,
                  "value_min": float(raw.min()), "x_mean": float(years.mean()),
                  "year_min": float(years.min()), "year_max": float(years.max())}

        if n < MIN_N_SLOPE or pts["year"].nunique() < 2:
            reason = "single point" if n == 1 else (f"only {n} point(s)" if n < MIN_N_SLOPE
                                                    else "a single year")
            return {**record, "slope": 0.0, "intercept": float(np.mean(y)), "r2": None,
                    "r2_within": None, "fixed_effects": False, "trend_uninformative": True,
                    "annual_rate_pct": None,
                    "confidence": f"level only ({reason}, no trend of its own)"}

        within_source = (pts.groupby("source")["year"].nunique() >= 2).any()
        use_fixed_effects = within_source and n >= n_sources + 2
        if use_fixed_effects:
            # Fixed effects give each publication its own level; the surface then needs a single
            # level, taken as the mean of the residual level across all points, which is the level
            # the pooled evidence actually supports.
            base = pd.get_dummies(pts["source"]).to_numpy(dtype=float)
            X = np.column_stack([base, years])
            coef, *_ = np.linalg.lstsq(X, y, rcond=None)
            slope = float(coef[-1])
            r2_within = _r2(y, X @ coef)
        else:
            slope = float(np.polyfit(years, y, 1)[0])
            r2_within = None
        intercept = float(np.mean(y - slope * years))

        wrong_sign = slope * spec["trend_sign"] < 0
        if wrong_sign:
            slope, intercept = 0.0, float(np.mean(y))

        r2 = _r2(y, slope * years + intercept)
        return {**record, "slope": slope, "intercept": intercept, "r2": r2, "r2_within": r2_within,
                "fixed_effects": use_fixed_effects, "trend_uninformative": wrong_sign,
                "annual_rate_pct": (np.exp(slope) - 1) * 100 if spec["transform"] == "log" else None,
                "confidence": confidence_label(n, r2, n_sources)}

    def _fit_year_trends(self):
        # A plain dict, never round-tripped through a DataFrame: pandas would upcast None to NaN
        # and break the `is None` checks downstream.
        self.year_fits = {(t, v): self.fit_year_trend(t, v) for t in self.techs for v in ALL_VARS}

        # Post-process. A fit marked `trend_uninformative` -- too few points, one year, or a
        # wrong-signed slope -- has no trend of its own: it keeps its own level (at its own mean
        # year) and borrows the n-weighted pooled trend of same-variable peers that do have one,
        # clamped to the direction the variable is allowed to move. In practice `pemfc` dominates
        # every donor pool, because the Zenodo survey stops at 2023 and ENS.DK's projection to
        # 2050 covers PEMFC alone -- so a borrowed trend here means "assumed to improve like a
        # PEM fuel cell", which is exactly the sort of assumption that should be labelled.
        for (tech, variable), fit in self.year_fits.items():
            if not fit or not fit.get("trend_uninformative"):
                continue
            sign = VARIABLE_SPECS[variable]["trend_sign"]
            donors = [g for g in self.year_fits.values()
                      if g and g["variable"] == variable and g.get("n", 0) >= MIN_N_SLOPE
                      and not g.get("trend_uninformative") and g["slope"] != 0.0]
            if not donors:
                fit["confidence"] += " -- no peer trend available, kept flat"
                continue
            pooled = float(np.average([g["slope"] for g in donors], weights=[g["n"] for g in donors]))
            slope = min(0.0, pooled) if sign < 0 else max(0.0, pooled)
            # Re-anchor so the fit still passes through its own level at its own mean year.
            fit["intercept"] += (fit["slope"] - slope) * fit["x_mean"]
            fit["slope"] = slope
            fit["annual_rate_pct"] = (np.exp(slope) - 1) * 100 if sign < 0 else None
            rate = (f"{(np.exp(slope) - 1) * 100:+.1f}%/yr" if sign < 0 else f"{slope:+.3g}/yr")
            names = ", ".join(sorted({g["tech_name"] for g in donors}))
            fit["confidence"] = (f"borrowed year trend ({rate} pooled from {names}; "
                                 f"own level, n={fit['n']})")

    # -- display ---------------------------------------------------------------------
    def year_fit_frame(self):
        """The year fits as a DataFrame, for display."""
        rows = [r for r in self.year_fits.values() if r is not None]
        return pd.DataFrame(rows)

    def exponent_frame(self):
        """The resolved size exponent for every (variable, technology), for display."""
        rows = []
        for variable in ALL_VARS:
            for tech in self.techs:
                beta, kind = self.resolve_exponent(tech, variable)
                rows.append({"variable": variable, "tech_name": tech, "beta_P": beta,
                             "P_ref_mw": self.p_refs[(tech, variable)], "beta_P_source": kind})
        return pd.DataFrame(rows)

    def missing_fits(self):
        """(technology, variable) combinations with no evidence at all."""
        return [k for k, r in self.year_fits.items() if r is None]

    def evidence_table(self, variable):
        """One row per technology: its own size-evidence range, the borrowed pool's range, or
        nothing where the axis is flat everywhere. Mirrors `BatterySurface.evidence_table`, and is
        what the notebook plots to show where a key sits relative to real evidence."""
        donors = [self.exponent_fits[(t, variable)] for t in self.techs
                  if not self.exponent_fits[(t, variable)].get("insufficient")]
        pool_lo = min(d["axis_min"] for d in donors) if donors else None
        pool_hi = max(d["axis_max"] for d in donors) if donors else None

        rows = []
        for tech in self.techs:
            f = self.exponent_fits[(tech, variable)]
            if not f.get("insufficient"):
                rows.append({"tech_name": tech, "kind": "cross-source" if f["cross_source"] else "own",
                             "lo": f["axis_min"], "hi": f["axis_max"], "n": f["n"], "r2": f["r2"],
                             "beta": f["beta"]})
            elif (pooled := self.pooled_beta(variable)) is not None:
                rows.append({"tech_name": tech, "kind": "borrowed", "lo": pool_lo, "hi": pool_hi,
                             "n": None, "r2": None, "beta": pooled})
            else:
                rows.append({"tech_name": tech, "kind": "flat", "lo": None, "hi": None,
                             "n": None, "r2": None, "beta": 0.0})
        return pd.DataFrame(rows)

    # -- evaluating the surface ------------------------------------------------------
    def resolve_tech(self, tech_name):
        """Accept either source's naming, case-insensitively."""
        name = str(tech_name).strip().lower()
        if name in self.techs:
            return name
        raise KeyError(f"unknown fuel-cell technology {tech_name!r}; known: {self.techs}")

    def eval_surface(self, tech, variable, year, discharge_mw):
        """Returns (value, floored, kind), or (None, False, None) where no evidence exists.

        `floored` marks a cost the 20%-of-minimum-observed floor caught -- a steep fitted decline
        would otherwise decay towards zero well before 2050. Efficiency and lifetime clip to
        physical bounds instead.
        """
        tech = self.resolve_tech(tech)
        spec = VARIABLE_SPECS[variable]
        fit = self.year_fits.get((tech, variable))
        if fit is None:
            return None, False, None

        base = fit["slope"] * float(year) + fit["intercept"]
        ln_ratio = np.log(float(discharge_mw) / fit["p_ref"])
        kind = f"beta_P {fit['beta_P_source'].split(' ')[0]}, {fit['confidence'].split(' ')[0]} year trend"

        if spec["transform"] == "log":
            raw = float(np.exp(base + fit["beta_P"] * ln_ratio))
            floor = self.cost_floor_fraction * fit["value_min"]
            return max(raw, floor), raw < floor, kind
        raw = base + fit["beta_P"] * ln_ratio
        lo, hi = spec["bounds"]
        return float(np.clip(raw, lo, hi)), False, kind

    # -- keying ----------------------------------------------------------------------
    @staticmethod
    def _as_key(key, year=None, discharge_mw=None):
        if isinstance(key, FuelCellKey):
            return key
        if year is None or discharge_mw is None:
            raise TypeError("pass a FuelCellKey, or tech_name + year + discharge_mw")
        return FuelCellKey(key, float(year), float(discharge_mw))

    def params(self, key, year=None, discharge_mw=None):
        """Key the surface and return exactly the parameter shape `src/loader.py` produces for
        `tech_data['Fuel Cell'][tech_name]` -- what `src/model.py` reads directly."""
        k = self._as_key(key, year, discharge_mw)
        tech = self.resolve_tech(k.tech_name)
        capex_per_mw = self.eval_surface(tech, "Capital Cost", k.year, k.discharge_mw)[0]
        return {
            "capex_meur": (capex_per_mw * k.discharge_mw / 1e6) if capex_per_mw is not None else None,
            "fixed_om_per_mw_annual": self.eval_surface(tech, "Fixed O&M", k.year, k.discharge_mw)[0],
            "discharge_efficiency": self.eval_surface(tech, "Efficiency", k.year, k.discharge_mw)[0],
            "lifetime_years": self.eval_surface(tech, "Lifetime", k.year, k.discharge_mw)[0],
            "discharge_mw": k.discharge_mw,
        }

    def key(self, key, year=None, discharge_mw=None):
        """The keying entry point: a point in, a full parameter record out."""
        k = self._as_key(key, year, discharge_mw)
        tech = self.resolve_tech(k.tech_name)
        params = self.params(k)
        params.update({
            "tech_name": TECH_NAME_MAP.get(tech, tech),
            "year": k.year,
            "capex_per_mw": self.eval_surface(tech, "Capital Cost", k.year, k.discharge_mw)[0],
            "extrapolated": self.is_extrapolated(tech, k.year, k.discharge_mw),
            "key": k,
        })
        return params

    def is_extrapolated(self, tech, year, discharge_mw):
        """True when the key sits outside the years or sizes any source actually reports for this
        technology. The surface still answers there -- it is a fitted form, not a lookup -- but the
        answer is extrapolation and says so."""
        tech = self.resolve_tech(tech)
        sub = self.obs[self.obs["tech_name"] == tech]
        if sub.empty:
            return True
        return not (sub["year"].min() <= year <= sub["year"].max()
                    and sub["discharge_mw"].min() <= discharge_mw <= sub["discharge_mw"].max())

    def key_frame(self, keys):
        """Key many points at once -> one row per key. Handy for tables and sweeps."""
        df = pd.DataFrame([self.key(k) for k in keys]).drop(columns=["key"])
        return df.set_index(["tech_name", "year", "discharge_mw"]).sort_index()

    def tech_data(self, keys, component="Fuel Cell"):
        """`{'Fuel Cell': {tech_name: params}}` -- the nested shape `src/model.py` expects, so a set
        of keys can stand in for `load_technology_data_from_db`'s output."""
        out = {}
        for k in keys:
            rec = self.key(k)
            rec.pop("key", None)
            out[rec["tech_name"]] = rec
        return {component: out}


# ----------------------------------------------------------------------------------
# Where keys come from
# ----------------------------------------------------------------------------------
def key_from_config(config, tech_name, max_solar_mw=None, scenario_year=None,
                    discharge_mw=None, year=None):
    """Build a key from `config.yaml`: year and capacity from its `keys: Fuel Cell:` entry --
    `year`, and either an explicit `discharge_mw` or `capacity_pct * max_solar_mw`.

    Explicit `discharge_mw` / `year` win over the config -- the seam a dynamic caller uses to
    override the config's capacity with whatever the model actually chose.
    """
    keys = key_block(config)
    per_tech = keys.get(tech_name) or keys.get("Fuel Cell") or {}

    if year is None:
        year = per_tech.get("year", scenario_year)
    if year is None:
        raise ValueError("no year in config['keys']['Fuel Cell'] and no scenario_year given")

    if discharge_mw is None:
        discharge_mw = per_tech.get("discharge_mw")
    if discharge_mw is None and max_solar_mw is not None:
        discharge_mw = float(max_solar_mw) * capacity_percentage(config, "Fuel Cell")[0]
    if discharge_mw is None:
        raise ValueError("no fuel-cell capacity available from config (need max_solar_mw, "
                         "keys['Fuel Cell'].capacity_pct, or keys['Fuel Cell'].discharge_mw)")
    return FuelCellKey(tech_name, float(year), float(discharge_mw))


def key_iteratively(surface, tech_name, year, solve_fn, initial_discharge_mw,
                    tol_rel=0.01, max_iter=12, damping=0.0, verbose=True):
    """Dynamic keying: let the model choose the capacity the surface is keyed at.

    The surface's size exponent (`beta_P < 0`) means the specific cost depends on how big the fuel
    cell is -- but the optimiser only knows how big it wants one once it has been given a cost. So:
    key at a guess, solve, re-key at the capacity the solver picked, repeat until it stops moving.

    `solve_fn(params, key) -> chosen_discharge_mw` (or `-> (chosen_discharge_mw, anything)`). See
    `src/technology_surface_keying/surface_keying.iterate_key` for `damping` / `tol_rel` semantics and the fixed-point caveat.
    """
    key = FuelCellKey(tech_name, float(year), float(initial_discharge_mw))
    return iterate_key(key, surface.key, solve_fn, "discharge_mw", unit="MW",
                       tol_rel=tol_rel, max_iter=max_iter, damping=damping, verbose=verbose)


# ----------------------------------------------------------------------------------
# Heatmaps -- the same keying, one key per pixel
# ----------------------------------------------------------------------------------
def surface_grid(surface, display_name, keys=None, techs=None, cap_range=None,
                 year_range=(2020.0, 2050.0), n_year=80, n_cap=80, cmap="viridis", unit=None,
                 show_evidence=True, show=True):
    """One (year, discharge_mw) heatmap per technology, each pixel a key into `surface`.

    `keys` -- a `FuelCellKey` or a list of them -- is what makes the plot *keyed*: each key is
    marked on its own technology's panel with its value, and (unless overridden) sets the capacity
    range. `show_evidence` outlines the year x size box the sources actually cover, so
    interpolation inside real evidence and extrapolation beyond it stay visually distinct.
    """
    import matplotlib.pyplot as plt

    techs = techs or surface.techs
    unit = unit or VARIABLE_SPECS[display_name]["unit"]

    if isinstance(keys, FuelCellKey):
        keys = [keys]
    keys = list(keys or [])
    keys_by_tech = {}
    for k in keys:
        keys_by_tech.setdefault(surface.resolve_tech(k.tech_name), []).append(k)

    n_cols = min(3, len(techs))
    n_rows = int(np.ceil(len(techs) / n_cols))
    fig, axes = plt.subplots(n_rows, n_cols, figsize=(5.8 * n_cols, 4.7 * n_rows), squeeze=False)

    for ax, tech in zip(axes.flat, techs):
        tech = surface.resolve_tech(tech)
        fit = surface.year_fits.get((tech, display_name))
        if fit is None:
            ax.text(0.5, 0.5, "no evidence\nin any source", ha="center", va="center", fontsize=11,
                    color="gray", transform=ax.transAxes)
            ax.set_title(f"{tech.upper()}\n(no data)", fontsize=10)
            ax.set_xticks([]); ax.set_yticks([])
            continue

        panel_keys = keys_by_tech.get(tech, [])
        evidence = surface.obs[surface.obs["tech_name"] == tech]["discharge_mw"]
        if cap_range is None:
            of_interest = list(evidence) + [k.discharge_mw for k in panel_keys]
            panel_cap_range = (min(of_interest) / 2.0, max(of_interest) * 2.0)
        else:
            panel_cap_range = cap_range

        years = np.linspace(year_range[0], year_range[1], n_year)
        caps = np.geomspace(panel_cap_range[0], panel_cap_range[1], n_cap)
        Y, C = np.meshgrid(years, caps)
        Z = np.array([[surface.eval_surface(tech, display_name, y, c)[0] for y in years] for c in caps])

        ax.set_yscale("log")
        if Z.max() - Z.min() <= 1e-9 * max(1.0, abs(Z.max())):
            # A constant surface: one flat colour with the value printed on it beats a colorbar
            # whose whole range is floating-point noise.
            const = float(Z[0, 0])
            ax.set_xlim(years[0], years[-1]); ax.set_ylim(caps[0], caps[-1])
            ax.axhspan(caps[0], caps[-1], color=plt.get_cmap(cmap)(0.5))
            ax.text(0.5, 0.5, f"constant\n{const:.3g} {unit}", ha="center", va="center", fontsize=11,
                    transform=ax.transAxes,
                    bbox=dict(facecolor="white", alpha=0.85, edgecolor="none"))
        else:
            hm = ax.contourf(Y, C, Z, levels=25, cmap=cmap)
            fig.colorbar(hm, ax=ax, label=f"{display_name} ({unit})")

        if show_evidence and not evidence.empty:
            obs_years = surface.obs[surface.obs["tech_name"] == tech]["year"]
            ax.add_patch(plt.Rectangle(
                (obs_years.min(), evidence.min()),
                obs_years.max() - obs_years.min(), evidence.max() - evidence.min(),
                fill=False, edgecolor="white", linestyle="--", linewidth=1.2, alpha=0.8, zorder=3))

        for k in panel_keys:
            value, floored, _ = surface.eval_surface(tech, display_name, k.year, k.discharge_mw)
            ax.plot(k.year, k.discharge_mw, marker="x", markersize=11, markeredgewidth=2.5,
                    color="crimson", zorder=5)
            ax.annotate(f"{value:.3g}" + (" (floored)" if floored else ""),
                        (k.year, k.discharge_mw), xytext=(6, 6), textcoords="offset points",
                        fontsize=8, color="crimson", zorder=5,
                        bbox=dict(facecolor="white", alpha=0.75, edgecolor="none", pad=1))

        beta, beta_kind = surface.resolve_exponent(tech, display_name)
        ax.set_title(f"{tech.upper()}\n(beta_P {beta:+.2f}, {beta_kind.split(' ')[0]})", fontsize=10)
        ax.set_xlabel("Year")
        ax.set_ylabel("Discharge capacity (MW)")

    for ax in axes.flat[len(techs):]:
        ax.axis("off")

    marked = f", {len(keys)} key(s) marked" if keys else ""
    fig.suptitle(f"{display_name}: (year, discharge_mw) projection surface{marked}", fontsize=13)
    fig.tight_layout(rect=[0, 0, 1, 0.95])
    if show:
        plt.show()
    return fig


# ----------------------------------------------------------------------------------
# Script entry point
# ----------------------------------------------------------------------------------
def _main(argv=None):
    import argparse

    p = argparse.ArgumentParser(description="Key the fuel-cell surfaces at a point.")
    p.add_argument("--tech", default="pemfc")
    p.add_argument("--year", type=float, default=None)
    p.add_argument("--capacity", type=float, default=None, help="discharge_mw [MW]")
    p.add_argument("--config", default=None, help="key from a config.yaml instead of --year/--capacity")
    p.add_argument("--max-solar", type=float, default=None, help="max hourly solar [MW], for the config key")
    p.add_argument("--heatmap", default=None, help="also plot this variable's surface, keyed at the point")
    p.add_argument("--out", default=None, help="save the heatmap here instead of showing it")
    args = p.parse_args(argv)

    surface = FuelCellSurface.fit(verbose=True)

    if args.config:
        import yaml
        with open(args.config, "r", encoding="utf-8") as f:
            config = yaml.safe_load(f)
        key = key_from_config(config, args.tech, max_solar_mw=args.max_solar,
                              discharge_mw=args.capacity, year=args.year)
    else:
        if args.year is None or args.capacity is None:
            p.error("--year and --capacity are required unless --config is given")
        key = FuelCellKey(args.tech, args.year, args.capacity)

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
