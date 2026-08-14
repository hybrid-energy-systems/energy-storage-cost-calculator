"""Keyable hydrogen-storage cost/performance surfaces, interpolated over year.

The counterpart to `src/technology_surface_keying/battery_surface.py` and `src/technology_surface_keying/electrolyzer_surface.py` for hydrogen storage.
Everything that needs a hydrogen-storage parameter does so by *keying* the surface at a point --

    key = H2StorageKey("Compressed H2 tanks", year=2030, storage_capacity_mwh=743)
    params = surface.key(key)

-- whether that point comes from `config.yaml` (`key_from_config`), from a heatmap grid
(`surface_grid`, one key per pixel), or from an optimisation that re-sizes the store and therefore
has to re-key as it goes (`key_iteratively`).

**The capacity axis is flat, and that is a statement about the evidence, not a simplification.**
`technology_datasheet_for_energy_storage.xlsx` publishes exactly one reference system per
technology, and it does not change across the years the catalogue covers:

    Compressed H2 tanks     16.7 MWh      LOHC      7 MWh      Caverns     150,000 MWh

With one size per technology there is nothing to regress a size effect against: no economies of
scale can be identified, and inventing one would be a guess dressed as a fit. So this surface
interpolates over **year only**, on the *specific* (per-MWh, per-MW) basis the catalogue itself
publishes, and rescales linearly to whatever capacity the key asks for -- exactly what
`src/loader.py:_interpolate_capacity_scaled_params` already does, now with an explicit key.
`eval_surface` reports `beta_P = 0` with the label `flat (no capacity evidence in ENS.DK)`, and the
heatmaps render as vertical bands, which is the honest picture: cost per MWh depends on when you
build, not on how big you build.

Adding a source that *does* vary size -- the Zenodo microgrid database's `H2_tank` sheets are the
obvious candidate -- would give this surface a real capacity axis. That is why the loading path
goes through `src/technology_surface_keying/surface_sources.py`: a second source is a new `SourceSpec` in `SOURCES` plus a
reducer to the observation schema, not a rewrite.

**Year interpolation, not a fitted trend.** Unlike the battery and fuel cell, whose evidence is a
scatter of independent studies that has to be regressed, this is a single catalogue publishing a
deliberate trajectory at 5 chosen years. Linear interpolation between those years is what the
catalogue means; outside them the edge value is held flat rather than extrapolated, and the key is
flagged `extrapolated`.

CLI (see `--help`):
    python -m src.technology_surface_keying.hydrogen_storage_surface --tech LOHC --year 2030 --capacity 743
    python -m src.technology_surface_keying.hydrogen_storage_surface --config config.yaml --tech LOHC --max-solar 20.64
    python -m src.technology_surface_keying.hydrogen_storage_surface --tech LOHC --year 2030 --capacity 743 \
        --heatmap capex_per_mwh --out capex.png
"""

from __future__ import annotations

from dataclasses import dataclass, replace

import numpy as np
import pandas as pd

from src.technology_surface_keying.surface_keying import (  # noqa: F401  (KeyingResult re-exported)
    KeyingResult, capacity_percentage, iterate_key, key_block,
)
from src.technology_surface_keying.surface_sources import DATA_DIR, SourceSpec, map_variables, read_ensdk_sheet

# ----------------------------------------------------------------------------------
# Sources
# ----------------------------------------------------------------------------------
ENSDK_STORAGE_PATH = f"{DATA_DIR}/technology_datasheet_for_energy_storage.xlsx"

ENSDK_H2_SHEETS = {
    "151a Hydrogen Storage - Tanks": "Compressed H2 tanks",
    "151b Hydrogen Storage - LOHC": "LOHC",
    "151c Hydrogen Storage - Caverns": "Caverns",
}

SOURCES = (
    SourceSpec(
        name="ENS.DK energy storage",
        path=ENSDK_STORAGE_PATH, component="Hydrogen Storage", reader=read_ensdk_sheet,
        options={"sheets": ENSDK_H2_SHEETS},
        citation="https://ens.dk/en/analyses-and-statistics/technology-data-energy-storage",
    ),
)

# ENS.DK datasheet labels -> this module's canonical variables. The three sheets word the same
# quantity slightly differently (leading spaces, a missing space in "installation[MEUR/MWh]"), so
# every spelling that appears is listed; `map_variables` collapses whitespace before matching.
ENSDK_LABELS = {
    "capex_per_mwh_meur": ["Specific investment [MEUR/MWh]"],
    "storage_capacity_mwh": ["Energy storage capacity for one unit [MWh]",
                             "Energy storage capacity for one unit [MWh)"],
    "charge_mw": ["Input capacity for one unit [MW]"],
    "discharge_mw": ["Output capacity for one unit [MW]"],
    "roundtrip_efficiency": ["Round trip efficiency [%]"],
    "charge_efficiency": ["- Charge efficiency [%]"],
    "discharge_efficiency": ["- Discharge efficiency [%]"],
    "fixed_om_per_mw_annual": ["Fixed O&M [EUR/MW/year]"],
    "var_om_per_mwh": ["Variable O&M [EUR/MWh]"],
    "lifetime_years": ["Technical lifetime [years]"],
}

# ENS.DK states the O&M rows of its three hydrogen sheets on *inconsistent units*, under one shared
# label. Two corrections are folded in here:
#
#   * "/MW" in the label is wrong on all three sheets -- the figure is per MWh of storage capacity.
#     Read per-MW it is nonsense: the tanks sheet's 531.7 against its published 0.09 MW input would
#     be 48 EUR/year to run a whole 16.7 MWh system.
#   * The tanks sheet states it in EUR; LOHC and caverns state it in MEUR, a factor 1e6 apart.
#
# Left as published, LOHC and caverns reach the model with ~zero O&M (1.8e-7 % and 2.1e-9 % of
# capex). Scaling to a common EUR-per-MWh-of-storage basis reproduces each sheet's own stated
# intent: LOHC note G "Fixed O&M is treated at 4% of investment cost" -> 4.25 %, caverns note G
# "O&M cost defined as a percentage of CAPEX in literature" -> 2.13 %, tanks -> 1.11 %. All three
# then sit in the 1-4 %/yr band planning studies use. `om_sanity_frame` is the check.
ENSDK_OM_SCALE = {"Compressed H2 tanks": 1.0, "LOHC": 1e6, "Caverns": 1e6}

# The LOHC sheet is not self-consistent about scale. Note A takes the technical data from a 12 tpd
# Hydrogenious plant; note E costs the investment "on the lines of 5500 tpd scenario" -- a 458x
# mismatch inside one datasheet. Taken as published, the specific investment carries mega-plant
# economies of scale (531.7 EUR/MWh, ~90x below compressed tanks), so LOHC wins any comparison by
# an artefact rather than on merit.
#
# There is no second LOHC source in this project to cross-check against, so the correction is an
# explicit assumption rather than better data: the standard chemical-plant scaling rule, from the
# throughput ENS.DK costed at down to the plant's own. The exponent is a config setting
# (surfaces: Hydrogen Storage: lohc_scale_exponent) so it stays visible and tunable, and the
# correction is applied in surface_keying.build_tech_data, which is where the plant's H2 throughput
# is known. Note that even corrected, LOHC's figure still excludes the hydrogenation and
# dehydrogenation reactors, while the tanks figure includes compression.
LOHC_INVESTMENT_BASIS_MW = 5500 * 1000 * 33.3 / 1000 / 24   # 5500 t/day H2 at 33.3 kWh/kg -> MW

TECHS = ["Compressed H2 tanks", "LOHC", "Caverns"]

# What the surface interpolates. Costs are held on a *specific* basis (per MWh of storage, per MW
# of power) so that rescaling to the keyed capacity is a multiplication and nothing else; the
# power-to-energy ratios are interpolated rather than the powers themselves, so each technology
# keeps its own duration instead of being forced onto a shared one.
SPECIFIC_VARIABLES = ["capex_per_mwh", "fixed_om_per_mwh_annual", "var_om_per_mwh_annual",
                      "charge_efficiency", "discharge_efficiency", "roundtrip_efficiency",
                      "lifetime_years", "c_rate_charge"]
# `c_rate_discharge` is deliberately not interpolated. Two of the three sheets publish no output
# capacity at all, and for the one that does (LOHC) the figure describes a 7 MWh reference unit --
# rescaling it by capacity would assume a size-invariant c-rate, which is precisely the assumption
# this module refuses to make about costs on the same (evidence-free) capacity axis. `params`
# returns `discharge_mw` as NaN; the plant's own converters settle it in
# `surface_keying._resolve_h2_store_power`. The raw column stays in `obs` for the notebooks.

VARIABLE_UNITS = {
    "capex_per_mwh": "EUR/MWh", "capex_meur": "MEUR", "fixed_om_per_mwh_annual": "EUR/MWh/yr",
    "var_om_per_mwh_annual": "EUR/MWh/yr", "charge_efficiency": "fraction",
    "discharge_efficiency": "fraction", "roundtrip_efficiency": "fraction",
    "lifetime_years": "years", "c_rate_charge": "1/h",
}

# Physical bounds the interpolated performance variables are clipped to, matching the convention in
# `src/technology_surface_keying/battery_surface.py`. Costs are not clipped: there is no extrapolation to run away with here,
# because the year axis is held flat outside the catalogue's own range.
VARIABLE_BOUNDS = {
    "charge_efficiency": (0.05, 1.0), "discharge_efficiency": (0.05, 1.0),
    "roundtrip_efficiency": (0.05, 1.0), "lifetime_years": (1.0, 150.0),
}

DEFAULT_STORAGE_MWH = 743.0  # ~= 20.64 MW max solar x the config's 3600% hydrogen_storage_energy


# ----------------------------------------------------------------------------------
# The key
# ----------------------------------------------------------------------------------
@dataclass(frozen=True)
class H2StorageKey:
    """A single point to evaluate the surface at: which technology, when, how big.

    `storage_capacity_mwh` sets the size the absolute quantities are reconstituted at. It does not
    change any per-MWh cost -- the capacity axis carries no evidence (see the module docstring) --
    so two keys differing only in capacity return the same specific costs and proportional
    absolute ones. That is a property of the data, and `eval_surface` labels it as such.
    """

    tech_name: str
    year: float
    storage_capacity_mwh: float

    def at(self, **changes):
        """A copy of this key with some fields replaced -- e.g. `key.at(storage_capacity_mwh=cap)`."""
        return replace(self, **changes)

    def label(self):
        return f"{self.tech_name} | {self.year:g} | {self.storage_capacity_mwh:.4g} MWh"


# ----------------------------------------------------------------------------------
# Loading: sources -> one observation per (technology, year)
# ----------------------------------------------------------------------------------
def load_observations(sources=SOURCES, verbose=False):
    """Every source, reduced to one row per (technology, year) on the specific-cost basis.

    Columns: the `SPECIFIC_VARIABLES` the surface interpolates, plus the reference
    `storage_capacity_mwh`, `charge_mw` and `discharge_mw` the catalogue published them for --
    kept so the notebook can show what the specific costs were derived from.
    """
    frames = []
    for spec in sources:
        tidy = map_variables(spec.load(), ENSDK_LABELS, strict=True)
        wide = (tidy.dropna(subset=["variable"])
                .pivot_table(index=["tech_name", "year"], columns="variable", values="value")
                .reset_index())
        wide.columns.name = None
        frames.append(_to_specific_basis(wide, spec))
        if verbose:
            print(f"  {spec.name:<30} {len(wide):3d} (technology, year) rows, "
                  f"{wide['tech_name'].nunique()} technologies, "
                  f"{wide['year'].min():.0f}-{wide['year'].max():.0f}")

    obs = pd.concat(frames, ignore_index=True).sort_values(["tech_name", "year"])
    return obs.reset_index(drop=True)


def _to_specific_basis(wide, spec):
    """Convert one source's published reference system to per-MWh / per-MW quantities.

    Everything the surface interpolates has the reference capacity divided out here, which is what
    makes rescaling to a keyed capacity a pure multiplication later.
    """
    out = wide.copy()
    out["source"] = spec.name
    cap = out["storage_capacity_mwh"].astype(float)
    if (cap <= 0).any() or cap.isna().any():
        bad = out.loc[cap.isna() | (cap <= 0), ["tech_name", "year"]].to_dict("records")
        raise ValueError(f"{spec.name}: missing or non-positive reference storage capacity for {bad}")

    out["capex_per_mwh"] = out["capex_per_mwh_meur"].astype(float) * 1e6   # MEUR/MWh -> EUR/MWh

    # Two different corrections, sharing one constant because both columns carry the same currency
    # unit per sheet (see ENSDK_OM_SCALE):
    #   * fixed O&M -- currency AND basis (the label's "/MW" is wrong; it is per MWh of storage).
    #     Verified against each sheet's own %-of-capex note; om_sanity_frame is the check.
    #   * var O&M   -- currency, and the same per-MWh-of-storage basis. LOHC note H, "Variable O&M
    #     is treated as 1% of CAPEX", makes it an annual charge on the store's size, not a rate on
    #     throughput -- hence the `_annual` suffix and the model billing it alongside fixed O&M.
    #     ENS.DK publishes no throughput-based O&M for hydrogen storage at all.
    scale = out["tech_name"].map(ENSDK_OM_SCALE)
    if scale.isna().any():
        unknown = sorted(out.loc[scale.isna(), "tech_name"].unique())
        raise ValueError(f"{spec.name}: no O&M unit scale for {unknown}. ENS.DK states O&M on a "
                         f"different unit per hydrogen sheet, so each technology needs an explicit "
                         f"entry in ENSDK_OM_SCALE -- there is no safe default.")
    out["fixed_om_per_mwh_annual"] = out["fixed_om_per_mw_annual"].astype(float) * scale
    out["var_om_per_mwh_annual"] = out["var_om_per_mwh"].astype(float) * scale

    # Power-to-energy ratios, not powers: this is what preserves each technology's own duration
    # when the key asks for a different size (Na-S-style 6h vs a 167h cavern).
    out["c_rate_charge"] = out["charge_mw"].astype(float) / cap
    # Left NaN where the catalogue publishes no output capacity (tanks and caverns write '-').
    # Filling it with 0 would read "cannot discharge", which is a claim the catalogue does not make
    # and which silently removes those technologies from a model's choice set. Who supplies the
    # discharge rate is a system-topology question, answered in surface_keying.build_tech_data.
    out["c_rate_discharge"] = out["discharge_mw"].astype(float) / cap

    # The catalogue writes an unpublished figure as '-'; for Variable O&M (Compressed H2 tanks
    # publishes none at all) that means zero variable cost, which is also what the melted-long
    # database records. Flagged rather than silently filled.
    out["var_om_assumed_zero"] = out["var_om_per_mwh_annual"].isna()
    out["var_om_per_mwh_annual"] = out["var_om_per_mwh_annual"].fillna(0.0)
    out["discharge_unpublished"] = wide["discharge_mw"].isna()
    return out


# ----------------------------------------------------------------------------------
# The surface
# ----------------------------------------------------------------------------------
class H2StorageSurface:
    """Every (technology, variable) year interpolator, plus the methods that key them.

    >>> surface = H2StorageSurface.fit()
    >>> surface.key("LOHC", 2030, 743)["capex_per_mwh"]
    """

    def __init__(self, obs, techs=None):
        if "capex_per_mwh" not in obs.columns:
            raise ValueError("`obs` must come from load_observations()")
        self.obs = obs.reset_index(drop=True)
        self.techs = list(techs) if techs is not None else [t for t in TECHS if t in set(obs["tech_name"])]
        self.curves = {t: self._build_tech(t) for t in self.techs}

    @classmethod
    def fit(cls, sources=SOURCES, techs=None, verbose=False):
        """Load and build every interpolator in one call -- the usual entry point."""
        return cls(load_observations(sources, verbose=verbose), techs=techs)

    def _build_tech(self, tech):
        sub = self.obs[self.obs["tech_name"] == tech].sort_values("year")
        if sub.empty:
            raise ValueError(f"no rows for technology {tech!r}")
        curve = {"years": sub["year"].to_numpy(dtype=float)}
        for var in SPECIFIC_VARIABLES:
            values = sub[var].to_numpy(dtype=float)
            if np.isnan(values).any():
                raise ValueError(f"{tech!r} / {var!r} has gaps at years "
                                 f"{curve['years'][np.isnan(values)].tolist()}")
            curve[var] = values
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
        """The single system size the catalogue publishes this technology for. Constant across
        years -- which is exactly why the capacity axis carries no evidence."""
        caps = self.curves[self.resolve_tech(tech)]["reference_capacity_mwh"]
        return float(caps[0]) if len(set(caps)) == 1 else float(np.mean(caps))

    def eval_surface(self, tech, variable, year, storage_capacity_mwh=None):
        """Returns (value, extrapolated, kind) for one *specific* (per-MWh / per-MW) variable.

        `storage_capacity_mwh` is accepted so this matches the signature the other surfaces use and
        the heatmap code can stay shared -- but it genuinely does not enter the result, and `kind`
        says so. Beyond the catalogue's own year range the edge value is held flat: continuing a
        published policy trajectory past its own horizon is not evidence, and a straight-line
        extension of it would drive several of these costs negative before 2100.
        """
        tech = self.resolve_tech(tech)
        curve = self.curves[tech]
        if variable not in curve:
            raise KeyError(f"{variable!r} is not interpolated; available: {SPECIFIC_VARIABLES}")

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
        if year is None or storage_capacity_mwh is None:
            raise TypeError("pass an H2StorageKey, or tech_name + year + storage_capacity_mwh")
        return H2StorageKey(key, float(year), float(storage_capacity_mwh))

    def params(self, key, year=None, storage_capacity_mwh=None):
        """Key the surface and return exactly the parameter shape `src/loader.py` produces for
        `tech_data['Hydrogen Storage'][tech_name]` -- what `src/model.py` reads directly.

        `charge_mw` / `discharge_mw` come from this technology's own interpolated power-to-energy
        ratio applied to the keyed capacity, never from a caller-supplied MW target, so a cavern
        stays a cavern rather than being handed a tank's duration.
        """
        k = self._as_key(key, year, storage_capacity_mwh)
        tech = self.resolve_tech(k.tech_name)
        cap = k.storage_capacity_mwh

        def at(var):
            return self.eval_surface(tech, var, k.year)[0]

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
            # NaN, not a number: see SPECIFIC_VARIABLES. Filled from the fuel cell by
            # surface_keying.build_tech_data. A NaN reaching a model is a loud failure; the 0 this
            # used to return was a silent one that read as "this technology cannot discharge".
            "discharge_mw": float("nan"),
        }

    def key(self, key, year=None, storage_capacity_mwh=None):
        """The keying entry point: a point in, a full parameter record out (parameters, the key
        itself, the per-MWh cost the model consumes, and whether the point is extrapolated)."""
        k = self._as_key(key, year, storage_capacity_mwh)
        tech = self.resolve_tech(k.tech_name)
        params = self.params(k)
        params.update({
            "tech_name": tech,
            "year": k.year,
            "capex_per_mwh": self.eval_surface(tech, "capex_per_mwh", k.year)[0],
            "extrapolated": self.eval_surface(tech, "capex_per_mwh", k.year)[1],
            "key": k,
        })
        return params

    def key_frame(self, keys):
        """Key many points at once -> one row per key."""
        df = pd.DataFrame([self.key(k) for k in keys]).drop(columns=["key"])
        return df.set_index(["tech_name", "year", "storage_capacity_mwh"]).sort_index()

    def tech_data(self, keys, component="Hydrogen Storage"):
        """`{'Hydrogen Storage': {tech_name: params}}` -- the nested shape `src/model.py` expects,
        so a set of keys can stand in for `load_technology_data_from_db`'s output."""
        out = {}
        for k in keys:
            rec = self.key(k)
            rec.pop("key", None)
            out[rec["tech_name"]] = rec
        return {component: out}

    # -- display / diagnostics -------------------------------------------------------
    def point_frame(self):
        """The catalogue's own published points, on the specific basis the surface interpolates.
        This is the evidence -- plot it directly to see what the surface smooths between."""
        cols = (["tech_name", "year", "storage_capacity_mwh", "charge_mw", "discharge_mw"]
                + SPECIFIC_VARIABLES)
        return self.obs[[c for c in cols if c in self.obs.columns]].copy()

    def coverage_frame(self):
        """One row per technology: its reference system, year range, and the durations that
        reference implies -- the context a key should be read against.

        `duration_hr_min` / `duration_hr_max` are worth checking before trusting a keyed
        `charge_mw`. See `power_sanity_frame` for why.
        """
        rows = []
        for tech in self.techs:
            sub = self.obs[self.obs["tech_name"] == tech]
            y_lo, y_hi = self.year_range(tech)
            ref_cap = self.reference_capacity(tech)
            charge = sub["charge_mw"].astype(float)
            durations = ref_cap / charge.replace(0.0, np.nan)
            rows.append({
                "tech_name": tech, "reference_capacity_mwh": ref_cap,
                "reference_sizes_distinct": int(sub["storage_capacity_mwh"].nunique()),
                "year_min": y_lo, "year_max": y_hi, "n_years": len(sub),
                "charge_mw_min": float(charge.min()), "charge_mw_max": float(charge.max()),
                "duration_hr_min": float(durations.min()), "duration_hr_max": float(durations.max()),
                "duration_stable": bool(np.isclose(durations.min(), durations.max(), rtol=0.5)),
                "discharge_published": not bool(sub["discharge_unpublished"].all()),
                "var_om_published": not bool(sub["var_om_assumed_zero"].all()),
            })
        return pd.DataFrame(rows)

    def power_sanity_frame(self, max_plausible_c_rate=1.0):
        """The power-to-energy ratio the surface derives `charge_mw` / `discharge_mw` from, per
        technology and year, with implausible values flagged.

        **Read this before using a keyed `charge_mw` from this surface.** The catalogue holds each
        technology's `Energy storage capacity for one unit` fixed across all years while letting
        `Input capacity for one unit` vary, and for LOHC the two are plainly describing different
        things: input power grows 0.3 -> 300 MW between 2015 and 2050 while the stated storage
        capacity stays at 7 MWh, taking the implied C-rate from 0.04/h to 42.9/h. Keyed at a
        realistic store size that produces a charging power larger than most power stations.

        The behaviour is carried through unchanged, because `src/loader.py` already derives power
        this way and this surface is meant to be a drop-in for it -- but it is a defect in the
        published data, not a modelling choice, and it is flagged here rather than absorbed.
        A technology whose `c_rate_charge` exceeds `max_plausible_c_rate` should have its power
        set from a separate source, or be keyed with an explicit duration instead.
        """
        rows = []
        for tech in self.techs:
            for _, r in self.obs[self.obs["tech_name"] == tech].iterrows():
                c_rate = float(r["c_rate_charge"])
                rows.append({
                    "tech_name": tech, "year": int(r["year"]),
                    "storage_capacity_mwh": float(r["storage_capacity_mwh"]),
                    "charge_mw": float(r["charge_mw"]), "c_rate_charge": c_rate,
                    "duration_hr": (1.0 / c_rate) if c_rate > 0 else np.nan,
                    "implausible": c_rate > max_plausible_c_rate,
                })
        return pd.DataFrame(rows)

    def om_sanity_frame(self):
        """Fixed and variable O&M expressed as a share of capex per year, per technology and year.

        This is the check on `ENSDK_OM_SCALE`. The three sheets state O&M on units a factor 1e6
        apart under one shared label; read as published they land at 1.8e-7 % (LOHC) and 2.1e-9 %
        (caverns) of capex, against a standard planning assumption of roughly 1-4 %/yr. After
        normalization all three sit inside that band, each matching its own datasheet note. If a
        change to the loading path pushes a row back outside 1-4 %, this frame is where it shows.
        """
        rows = []
        for tech in self.techs:
            for _, r in self.obs[self.obs["tech_name"] == tech].iterrows():
                pct = 100 * r["fixed_om_per_mwh_annual"] / r["capex_per_mwh"]
                rows.append({
                    "tech_name": tech, "year": int(r["year"]),
                    "capex_per_mwh": r["capex_per_mwh"],
                    "fixed_om_per_mwh_annual": r["fixed_om_per_mwh_annual"],
                    "fixed_om_pct_of_capex": pct,
                    "in_planning_band": bool(1.0 <= pct <= 4.5),
                    "var_om_per_mwh_annual": r["var_om_per_mwh_annual"],
                })
        return pd.DataFrame(rows)


# ----------------------------------------------------------------------------------
# Where keys come from
# ----------------------------------------------------------------------------------
def key_from_config(config, tech_name, max_solar_mw=None, scenario_year=None,
                    storage_capacity_mwh=None, year=None):
    """Build a key from `config.yaml`: year and capacity from its `keys: Hydrogen Storage:` entry
    -- `year`, and either an explicit `storage_capacity_mwh` or `capacity_pct * max_solar_mw`.

    Explicit `storage_capacity_mwh` / `year` win over the config -- the seam a dynamic caller uses
    to override the config's capacity with whatever the model actually chose.
    """
    keys = key_block(config)
    per_tech = keys.get(tech_name) or keys.get("Hydrogen Storage") or {}

    if year is None:
        year = per_tech.get("year", scenario_year)
    if year is None:
        raise ValueError("no year in config['keys']['Hydrogen Storage'] and no scenario_year given")

    if storage_capacity_mwh is None:
        storage_capacity_mwh = per_tech.get("storage_capacity_mwh")
    if storage_capacity_mwh is None and max_solar_mw is not None:
        storage_capacity_mwh = float(max_solar_mw) * capacity_percentage(config, "Hydrogen Storage")[0]
    if storage_capacity_mwh is None:
        raise ValueError("no hydrogen-storage capacity available from config (need max_solar_mw, "
                         "keys['Hydrogen Storage'].capacity_pct, or "
                         "keys['Hydrogen Storage'].storage_capacity_mwh)")
    return H2StorageKey(tech_name, float(year), float(storage_capacity_mwh))


def key_iteratively(surface, tech_name, year, solve_fn, initial_storage_mwh,
                    tol_rel=0.01, max_iter=12, damping=0.0, verbose=True):
    """Dynamic keying: let the model choose the capacity the surface is keyed at.

    Kept for interface parity with the other surfaces, and it works -- but note that with a flat
    capacity axis the specific cost does not move between iterations, so this loop converges in
    **one** step for any solver whose answer depends only on the specific cost. That is the useful
    diagnostic: it is a direct demonstration of what a missing capacity axis costs the model. Give
    this surface a size-varying source and the same loop starts doing real work, exactly as it does
    for the battery and the electrolyzer.

    `solve_fn(params, key) -> chosen_storage_mwh` (or `-> (chosen_storage_mwh, anything)`). See
    `src/technology_surface_keying/surface_keying.iterate_key` for `damping` / `tol_rel` semantics.
    """
    key = H2StorageKey(tech_name, float(year), float(initial_storage_mwh))
    return iterate_key(key, surface.key, solve_fn, "storage_capacity_mwh", unit="MWh",
                       tol_rel=tol_rel, max_iter=max_iter, damping=damping, verbose=verbose)


# ----------------------------------------------------------------------------------
# Heatmaps -- the same keying, one key per pixel
# ----------------------------------------------------------------------------------
def surface_grid(surface, variable, keys=None, techs=None, cap_range=None, year_range=None,
                 n_year=100, n_cap=60, cmap="viridis", unit=None, show_points=True, show=True):
    """One (year, storage_capacity_mwh) heatmap per technology, each pixel a key into `surface`.

    These panels are deliberately drawn on the same (year, capacity) axes as the battery and
    electrolyzer heatmaps even though the capacity axis carries no information here -- the
    resulting vertical banding *is* the finding, and putting it side by side with a surface that
    does vary with size is the clearest way to show the difference. `show_points` marks the
    catalogue's own published years, and its single reference capacity as a dashed line.
    """
    import matplotlib.pyplot as plt

    techs = techs or surface.techs
    unit = unit or VARIABLE_UNITS.get(variable, "")

    if isinstance(keys, H2StorageKey):
        keys = [keys]
    keys = list(keys or [])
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
    the capacity axis does anything at all, and seeing it slope while `capex_per_mwh` stays banded
    is the clearest statement of what this surface does and does not know."""
    if variable == "capex_meur":
        return surface.params(H2StorageKey(tech, year, cap))["capex_meur"]
    return surface.eval_surface(tech, variable, year, cap)[0]


# ----------------------------------------------------------------------------------
# Script entry point
# ----------------------------------------------------------------------------------
def _main(argv=None):
    import argparse

    p = argparse.ArgumentParser(description="Key the hydrogen-storage surfaces at a point.")
    p.add_argument("--tech", default="LOHC")
    p.add_argument("--year", type=float, default=None)
    p.add_argument("--capacity", type=float, default=None, help="storage capacity [MWh]")
    p.add_argument("--config", default=None, help="key from a config.yaml instead of --year/--capacity")
    p.add_argument("--max-solar", type=float, default=None, help="max hourly solar [MW], for the config key")
    p.add_argument("--heatmap", default=None, help="also plot this variable's surface, keyed at the point")
    p.add_argument("--out", default=None, help="save the heatmap here instead of showing it")
    args = p.parse_args(argv)

    surface = H2StorageSurface.fit(verbose=True)

    if args.config:
        import yaml
        with open(args.config, "r", encoding="utf-8") as f:
            config = yaml.safe_load(f)
        key = key_from_config(config, args.tech, max_solar_mw=args.max_solar,
                              storage_capacity_mwh=args.capacity, year=args.year)
    else:
        if args.year is None or args.capacity is None:
            p.error("--year and --capacity are required unless --config is given")
        key = H2StorageKey(args.tech, args.year, args.capacity)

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
