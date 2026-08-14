"""Keyable battery cost/performance surfaces fitted from GNESTE (+ the ENS.DK datasheet).

This is the single definition of the surfaces that
`battery_learning_curve_gneste_and_danish.ipynb` describes and plots. Everything that
needs a battery parameter does so by *keying* the surface at a point --

    key = SurfaceKey("Lithium-ion", year=2030, storage_capacity_mwh=240, duration_hr=4)
    params = surface.key(key)

-- whether that point comes from `config.yaml` (`key_from_config`, what the project does
today), from a heatmap grid (`surface_grid`, one key per pixel), or from an optimisation
that re-sizes the battery and therefore has to re-key as it goes (`key_iteratively`).

The surface itself is
    cost:        ln(value) = a + b_year*year + beta_P*ln(P) + beta_D*ln(D)
                 (Capital Cost's duration term is additive: A + B*duration_hr)
    performance: the same form on a linear scale, clipped to physical bounds
with `P = storage_capacity_mwh / D_ref` -- see the notebook's Sections 5 and 6 for why `P`
is evaluated at the reference duration rather than the query's.

This is the *only* source of Battery parameters in `experiment_runner.ipynb` (wired up by
`src/technology_surface_keying/surface_keying.py`); a chemistry the fit does not cover cannot be part of an experiment.
`src/loader.py`'s own ENS.DK battery path is untouched and still serves any other caller. Nothing
here reads or writes the ENS.DK melted-long database.

CLI (see `--help`):
    python -m src.technology_surface_keying.battery_surface --tech "Lithium-ion" --year 2030 --capacity 240
    python -m src.technology_surface_keying.battery_surface --config config.yaml --tech "Lithium-ion"
    python -m src.technology_surface_keying.battery_surface --tech Lithium-ion --year 2030 --capacity 240 \
        --heatmap "Capital Cost" --out capex.png
"""

from __future__ import annotations

import re
from dataclasses import dataclass, replace

import numpy as np
import pandas as pd

from src.technology_surface_keying.surface_keying import (  # noqa: F401  (KeyingResult re-exported)
    KeyingResult, capacity_percentage, iterate_key, key_block,
)
from src.technology_surface_keying.surface_sources import DATA_DIR

# ----------------------------------------------------------------------------------
# Data sources and fitting constants (Sections 1-5 of the notebook)
# ----------------------------------------------------------------------------------
# The two workbooks this surface is fitted from, kept alongside every other surface's sources in
# `data/technology_datasheets/`. Byte-identical to the copies in `data/`, so this is a tidying of where the
# surfaces look, not a change of data.
GNESTE_PATH = f"{DATA_DIR}/GNESTE_Battery_Storage.xlsx"
ENSDK_DATASHEET_PATH = f"{DATA_DIR}/technology_datasheet_for_energy_storage.xlsx"
YEAR_COLS = [2014, 2015, 2016, 2017, 2018, 2019, 2020, 2021, 2022, 2023, 2024, 2025, 2030, 2040, 2050]
USD_TO_EUR = 0.925  # approx. 2023 average ECB rate -- GNESTE reports everything in USD

DEFAULT_DURATION_HR = 4.0
DEFAULT_STORAGE_MWH = 240.0   # = 60 MW x 4 h -- the notebook's reference system
COST_FLOOR_FRACTION = 0.20    # costs floor at 20% of the minimum ever observed
MIN_N_2D = 5
DEFAULT_P_REF, DEFAULT_D_REF = 10.0, 4.0  # reference points when an exponent is borrowed / absent

TECHS = ["Lithium-ion", "Lithium-ion LFP", "Lithium-ion NMC", "Lead-acid", "Vanadium Redox-flow", "Sodium-sulphur"]

VARIABLE_SPECS = {
    "Capital Cost":  {"transform": "log",    "value_col": "value_per_mw", "bounds": None,        "unit": "EUR/MW"},
    "Fixed O&M":     {"transform": "log",    "value_col": "value_per_mw", "bounds": None,        "unit": "EUR/MW/yr"},
    "Variable O&M":  {"transform": "log",    "value_col": "value_per_mw", "bounds": None,        "unit": "EUR/MWh"},
    "Efficiency":    {"transform": "linear", "value_col": "value",        "bounds": (0.4, 0.99), "unit": "fraction (round-trip)"},
    "Lifetime":      {"transform": "linear", "value_col": "value",        "bounds": (1.0, 40.0), "unit": "years"},
}
ALL_VARS = list(VARIABLE_SPECS)
COST_VARS = [v for v, s in VARIABLE_SPECS.items() if s["transform"] == "log"]

PROXIES = {
    ("Lithium-ion NMC", "Variable O&M"): {
        "from": "Lithium-ion LFP",
        "reason": ("zero observations anywhere in GNESTE; PNNL, the family's only Variable O&M source, "
                   "assigns the identical value to generic Lithium-ion and LFP, so NMC inherits LFP's fit"),
    },
}

# GNESTE technology name -> the name config.yaml / the loader use
TECH_NAME_MAP = {"Vanadium Redox-flow": "Vanadium RFB", "Sodium-sulphur": "Na-S"}
CONFIG_TO_GNESTE = {v: k for k, v in TECH_NAME_MAP.items()}

ENSDK_DATASHEET_SHEETS = {
    # ENS.DK's "Lithium-ion" reference is specifically a Samsung SDI E3-R135 NMC product (the sheet's own
    # header says so), not generic Lithium-ion or LFP -- attributed to the matching GNESTE chemistry.
    "Lithium-ion NMC": "180 Lithium Ion Battery",
    "Vanadium Redox-flow": "181 Vanadium Redox Flow Battery",
    "Sodium-sulphur": "182 Na-S Battery",
}


# What this surface is fitted from, for display and for parity with the other surface modules'
# `SOURCES`. Descriptive only: unlike the fuel-cell and hydrogen-storage surfaces, neither of these
# goes through `src/technology_surface_keying/surface_sources.py`'s generic readers, and for good reasons in both cases --
# GNESTE ships already melted and needs no layout reader (`load_gneste_long`), while the ENS.DK
# datasheet is read for one specific thing, its per-year PCS/energy cost split, which the tidy
# label-per-row schema would flatten (`_load_ensdk_components`). Adding a *third* source is still
# the same shape of change: a reader plus an entry here plus a place in the fit.
SOURCES = (
    {"name": "GNESTE battery storage", "path": GNESTE_PATH, "role": "the fit -- every year trend and capacity exponent",
     "reader": "load_gneste_long", "coverage": "~15 pooled studies, 2014-2050, 6 chemistries",
     "citation": "Imperial College GNESTE meta-database, CC-BY-4.0"},
    {"name": "ENS.DK energy storage", "path": ENSDK_DATASHEET_PATH,
     "role": "Capital Cost's duration shape -- the published PCS/energy cost split",
     "reader": "BatterySurface._load_ensdk_components",
     "coverage": f"{len(ENSDK_DATASHEET_SHEETS)} chemistries, ctrl years only",
     "citation": "https://ens.dk/en/analyses-and-statistics/technology-data-energy-storage"},
)


# ----------------------------------------------------------------------------------
# The key
# ----------------------------------------------------------------------------------
@dataclass(frozen=True)
class SurfaceKey:
    """A single point to evaluate the surface at: which technology, when, how big.

    This is the whole "keying" contract. A key can come from config.yaml
    (`key_from_config`), from a heatmap axis, or from whatever capacity an optimiser
    just chose (`key_iteratively`) -- the surface neither knows nor cares which.
    """

    tech_name: str
    year: float
    storage_capacity_mwh: float
    duration_hr: float = DEFAULT_DURATION_HR

    @property
    def power_mw(self):
        """Symmetric charge/discharge rating implied by the key's energy and duration."""
        return self.storage_capacity_mwh / self.duration_hr

    def at(self, **changes):
        """A copy of this key with some fields replaced -- e.g. `key.at(storage_capacity_mwh=cap)`."""
        return replace(self, **changes)

    def label(self):
        return (f"{self.tech_name} | {self.year:g} | {self.storage_capacity_mwh:.4g} MWh "
                f"({self.power_mw:.4g} MW x {self.duration_hr:g} h)")


# ----------------------------------------------------------------------------------
# Loading and cleaning (notebook Sections 1 and 2)
# ----------------------------------------------------------------------------------
def load_gneste_long(path=GNESTE_PATH, usd_to_eur=USD_TO_EUR, verbose=False):
    """Melt GNESTE's `Data` sheet to long format and fix three data issues: zero-cost cells
    are gaps rather than free batteries, Efficiency is reported both as % and as a fraction,
    and every value carries its own inflation factor inside the `Currency` string."""
    raw = pd.read_excel(path, sheet_name="Data", header=0)
    id_vars = [c for c in raw.columns if c not in YEAR_COLS]
    long = raw.melt(id_vars=id_vars, value_vars=YEAR_COLS, var_name="year", value_name="value").dropna(subset=["value"])
    long["year"] = long["year"].astype(int)

    long = long[~(long["Variable"].isin({"Capital Cost", "Fixed O&M", "Variable O&M"}) & (long["value"] == 0))]

    mask_pct = (long["Variable"] == "Efficiency") & (long["value"] > 1)
    long.loc[mask_pct, "value"] = long.loc[mask_pct, "value"] / 100.0

    def parse_inflation_factor(s):
        m = re.search(r"=\s*([\d.]+)", str(s)) if pd.notna(s) else None
        return float(m.group(1)) if m else 1.0

    long["value_eur"] = long["value"] * long["Currency"].apply(parse_inflation_factor) * usd_to_eur

    long = long.rename(columns={"Category": "tech_name", "Variable": "variable"})
    long = long.sort_values(["tech_name", "variable", "Source", "year"]).reset_index(drop=True)
    if verbose:
        print(f"{len(long)} cleaned observations across {long['tech_name'].nunique()} technologies")
    return long


def add_capacity_and_units(long, default_duration_hr=DEFAULT_DURATION_HR, verbose=False, self_check=True):
    """Add `power_mw` (parsed from free-text `Notes`), `duration_hr` (the `Energy/Power Ratio`
    column) and `value_per_mw`, normalising every cost to a per-MW(-yr) basis. Per-energy rows
    convert using their own duration; rows with no stated duration assume `default_duration_hr`.

    Returns a new DataFrame; the input is not modified."""
    long = long.copy()
    power_pattern = re.compile(r"(\d+(?:\.\d+)?)\s*MW(?!h)", re.IGNORECASE)
    long["power_mw"] = long["Notes"].apply(
        lambda n: float(power_pattern.search(str(n)).group(1)) if pd.notna(n) and power_pattern.search(str(n)) else np.nan
    )
    long["duration_hr"] = long["Energy/Power Ratio"]
    long["duration_hr_filled"] = long["duration_hr"].fillna(default_duration_hr)

    def to_per_mw_basis(row):
        if row["variable"] == "Capital Cost":
            if row["Unit"] == "USD/kW":
                return row["value_eur"] * 1000
            if row["Unit"] == "USD/kWh":
                return row["value_eur"] * 1000 * row["duration_hr_filled"]
        if row["variable"] == "Fixed O&M":
            if row["Unit"] == "USD/kW/yr":
                return row["value_eur"] * 1000
            if row["Unit"] == "USD/kWh/yr":
                return row["value_eur"] * 1000 * row["duration_hr_filled"]
        if row["variable"] == "Variable O&M" and row["Unit"] == "USD/MWh":
            return row["value_eur"]
        return np.nan

    long["value_per_mw"] = long.apply(to_per_mw_basis, axis=1)

    if verbose:
        print(f"{long['value_per_mw'].notna().sum()} / {len(long)} rows normalized to a per-MW(-yr) cost basis")
        n_fallback = (long["Unit"].isin(["USD/kWh", "USD/kWh/yr"]) & long["duration_hr"].isna()).sum()
        print(f"{n_fallback} per-energy rows used the assumed {default_duration_hr:.0f}h duration for unit conversion")

    if self_check:
        # PNNL reports the same NMC systems in both USD/kW and USD/kWh -- the converted per-MW
        # values must agree, or the unit handling is broken.
        dual = long[(long["tech_name"] == "Lithium-ion NMC") & (long["variable"] == "Capital Cost")
                    & (long["Source"] == "PNNL, 2020a")]
        dual_ratios = [
            grp.loc[grp["Unit"] == "USD/kWh", "value_per_mw"].iloc[0] / grp.loc[grp["Unit"] == "USD/kW", "value_per_mw"].iloc[0]
            for _, grp in dual.groupby(["Notes", "year"]) if grp["Unit"].nunique() == 2
        ]
        assert dual_ratios and max(abs(r - 1) for r in dual_ratios) < 0.01, dual_ratios
        if verbose:
            print(f"unit-conversion self-check: {len(dual_ratios)} systems reported in both USD/kW and USD/kWh "
                  f"agree after conversion (max deviation {max(abs(r - 1) for r in dual_ratios) * 100:.2f}%)")
    return long


def confidence_label(n, r2):
    if r2 is None:
        return "single point (flat, no trend)"
    if n >= 4 and r2 >= 0.5:
        return "higher"
    if n >= 3 and r2 >= 0.2:
        return "medium"
    return "low (noisy / few points)"


# ----------------------------------------------------------------------------------
# The fitted surface
# ----------------------------------------------------------------------------------
class BatterySurface:
    """Every fit behind the (year, storage_capacity_mwh, duration_hr) surfaces, plus the
    methods that key them. Construct once (the fits read three spreadsheets) and reuse --
    `eval_surface` is called thousands of times per heatmap.

    >>> surface = BatterySurface.fit()
    >>> surface.key("Lithium-ion", 2030, 240)["capex_per_mwh"]
    """

    def __init__(self, long, ensdk_datasheet_path=ENSDK_DATASHEET_PATH, cost_floor_fraction=COST_FLOOR_FRACTION):
        if "value_per_mw" not in long.columns:
            raise ValueError("`long` must have been through add_capacity_and_units() first")
        self.long = long
        self.ensdk_datasheet_path = ensdk_datasheet_path
        self.cost_floor_fraction = cost_floor_fraction

        self._fit_year_trends()
        self.duration_shape_fits = {t: self.fit_duration_shape(t, "Capital Cost") for t in TECHS}
        # Computed once and cached -- resolve_duration_shape is called from eval_surface, which the
        # heatmaps alone invoke thousands of times, and pd.read_excel is far too slow to repeat per call.
        self.ensdk_components = {t: self._load_ensdk_components(t) for t in ENSDK_DATASHEET_SHEETS}
        self._fit_exponents()

    @classmethod
    def fit(cls, gneste_path=GNESTE_PATH, ensdk_datasheet_path=ENSDK_DATASHEET_PATH, usd_to_eur=USD_TO_EUR,
            default_duration_hr=DEFAULT_DURATION_HR, cost_floor_fraction=COST_FLOOR_FRACTION, verbose=False):
        """Load, clean and fit in one call -- the usual entry point."""
        long = add_capacity_and_units(
            load_gneste_long(gneste_path, usd_to_eur, verbose=verbose),
            default_duration_hr=default_duration_hr, verbose=verbose,
        )
        return cls(long, ensdk_datasheet_path=ensdk_datasheet_path, cost_floor_fraction=cost_floor_fraction)

    # -- Section 4: year trend, per (technology, variable) ---------------------------
    def fit_1d(self, tech, variable):
        """Year-only trend. Returns None (no data) or a regression record. Trend-uninformative cost
        fits (single point / rising slope) are marked and get a borrowed peer slope in the
        post-processing step below; zero-data combinations are filled by PROXIES afterwards."""
        spec = VARIABLE_SPECS[variable]
        col = spec["value_col"]
        pts = (self.long[(self.long["tech_name"] == tech) & (self.long["variable"] == variable) & self.long[col].notna()]
               .groupby(["Source", "year"])[col].mean().reset_index())
        n = len(pts)
        if n == 0:
            return None

        x = pts["year"].to_numpy(dtype=float)
        y_raw = pts[col].to_numpy(dtype=float)
        y = np.log(y_raw) if spec["transform"] == "log" else y_raw

        if n == 1:
            return {"tech_name": tech, "variable": variable, "n": n, "slope": 0.0, "intercept": float(y[0]),
                    "x_mean": float(x[0]), "r2": None, "value_min": float(y_raw.min()),
                    "trend_uninformative": spec["transform"] == "log", "confidence": confidence_label(n, None)}

        slope, intercept = np.polyfit(x, y, 1)
        rising = spec["transform"] == "log" and slope > 0
        if rising:
            slope, intercept = 0.0, float(y.mean())
        pred = slope * x + intercept
        ss_res, ss_tot = np.sum((y - pred) ** 2), np.sum((y - y.mean()) ** 2)
        r2 = 1 - ss_res / ss_tot if ss_tot > 0 else 1.0
        return {"tech_name": tech, "variable": variable, "n": n, "slope": float(slope), "intercept": float(intercept),
                "x_mean": float(x.mean()), "r2": float(r2), "value_min": float(y_raw.min()),
                "trend_uninformative": rising,
                "annual_rate_pct": (np.exp(slope) - 1) * 100 if spec["transform"] == "log" else None,
                "confidence": confidence_label(n, r2)}

    def _fit_year_trends(self):
        # Plain dict lookup (never round-tripped through a DataFrame -- pandas would upcast None to
        # NaN and break the `is None` checks downstream).
        self.fit1d_lookup = {(t, v): self.fit_1d(t, v) for t in TECHS for v in ALL_VARS}

        # Post-process: trend-uninformative cost fits keep their own level (at their own mean year)
        # and borrow the n-weighted pooled slope of same-variable peers with a real fitted trend.
        for (t, v), f in self.fit1d_lookup.items():
            if not f or not f.get("trend_uninformative"):
                continue
            donors = [g for g in self.fit1d_lookup.values()
                      if g and g["variable"] == v and "slope" in g and g.get("n", 0) >= 2 and not g.get("trend_uninformative")]
            if not donors:
                f["confidence"] = f["confidence"] + " -- no peer trend available, kept flat"
                continue
            s = min(0.0, float(np.average([g["slope"] for g in donors], weights=[g["n"] for g in donors])))
            f["intercept"] = f["intercept"] + (f["slope"] - s) * f["x_mean"]  # re-anchor: same value at x_mean
            f["slope"] = s
            f["annual_rate_pct"] = (np.exp(s) - 1) * 100
            f["confidence"] = (f"borrowed year trend ({(np.exp(s) - 1) * 100:+.1f}%/yr pooled from {len(donors)} peer fit(s); "
                               f"own level, n={f['n']})")

        # Proxies: a zero-data combination inherits its sibling technology's full year fit (level + trend).
        for (t, v), p in PROXIES.items():
            donor = self.fit1d_lookup[(p["from"], v)]
            assert donor is not None, (t, v, p)
            self.fit1d_lookup[(t, v)] = {**donor, "tech_name": t, "proxy_from": p["from"],
                                         "confidence": f"proxy from {p['from']} -- {p['reason']}"}

    def fit1d_frame(self):
        """The year fits as a DataFrame, for display."""
        return pd.DataFrame([r for r in self.fit1d_lookup.values() if r is not None])

    def missing_fits(self):
        """(tech, variable) combinations with zero data and no proxy."""
        return [k for k, r in self.fit1d_lookup.items() if r is None]

    # -- Section 5: capacity effects ------------------------------------------------
    def fit_exponent(self, tech, variable, axis_col, beta_d_correction=None, duration_shape=None):
        """Regress transformed value on year + ln(axis_col) over every row where axis_col is known, in
        whichever of two ways the evidence supports:

        - **Own (source fixed effects)**: if at least one source reports axis_col at 2+ distinct values,
          every source gets its own intercept so a source's characteristic price level (different scope,
          report vintage, whatever) can't leak into the shared slope -- a single-point source can only set
          its own intercept, it cannot inform the slope. This is what catches genuine confounds (e.g.
          Fixed O&M, where PNNL's own 1/10/100 MW series shows a real -0.03 slope while EIA's absolute
          level, 5-10x higher for scope reasons unrelated to size, would otherwise drag the pooled slope
          positive).
        - **Cross-source (no fixed effects)**: if no single source varies axis_col on its own, there is no
          way to separate a real size effect from cross-source disagreement using this data alone. The pooled
          fit serves as a fallback, trusted only if the sign matches what economics predicts (cost falls with
          power, rises with duration) -- otherwise it is exactly the confound pattern above and gets treated
          as noise, the same "a rising fit has no statistical support" rule the year trends already apply.

        For the power axis, the already-fitted duration effect is removed first -- via the additive
        duration_shape (below) where one exists for this technology, else the plain beta_d_correction."""
        spec = VARIABLE_SPECS[variable]
        col = spec["value_col"]
        sub = self.long[(self.long["tech_name"] == tech) & (self.long["variable"] == variable)
                        & self.long[col].notna() & self.long[axis_col].notna()]
        if sub.empty or sub[axis_col].nunique() < 2:
            return {"n": 0, "insufficient": True}
        pts = sub.groupby(["Source", "year", axis_col]).agg(v=(col, "mean"), dur=("duration_hr_filled", "mean")).reset_index()
        n = len(pts)
        if n < MIN_N_2D:
            return {"n": n, "insufficient": True}
        y_raw = pts["v"].to_numpy(dtype=float)
        y = np.log(y_raw) if spec["transform"] == "log" else y_raw
        if axis_col == "power_mw":
            if duration_shape is not None and not duration_shape.get("insufficient"):
                correction = np.log(duration_shape["A"] + duration_shape["B"] * pts["dur"].to_numpy(dtype=float))
                y = y - correction
            elif beta_d_correction is not None:
                correction = beta_d_correction * np.log(pts["dur"].to_numpy(dtype=float))
                y = y - correction

        n_sources = pts["Source"].nunique()
        has_within_source_evidence = (pts.groupby("Source")[axis_col].nunique() >= 2).any()
        use_fixed_effects = has_within_source_evidence and n >= n_sources + 2

        if use_fixed_effects:
            source_fx = pd.get_dummies(pts["Source"]).to_numpy(dtype=float)
            X = np.column_stack([source_fx, pts["year"].to_numpy(dtype=float), np.log(pts[axis_col].to_numpy(dtype=float))])
        else:
            X = np.column_stack([np.ones(n), pts["year"].to_numpy(dtype=float), np.log(pts[axis_col].to_numpy(dtype=float))])
        coef, *_ = np.linalg.lstsq(X, y, rcond=None)
        beta = float(coef[-1])

        expected_sign_ok = (beta <= 0) if axis_col == "power_mw" else (beta >= 0)
        if spec["transform"] == "log" and not use_fixed_effects and not expected_sign_ok:
            return {"n": n, "insufficient": True}

        pred = X @ coef
        ss_res, ss_tot = np.sum((y - pred) ** 2), np.sum((y - y.mean()) ** 2)
        return {"n": n, "beta": beta, "r2": float(1 - ss_res / ss_tot if ss_tot > 0 else 1.0),
                "ref": float(np.exp(np.log(pts[axis_col]).mean())), "cross_source": not use_fixed_effects,
                "axis_min": float(pts[axis_col].min()), "axis_max": float(pts[axis_col].max())}

    def fit_duration_shape(self, tech, variable):
        """Capital Cost only: an additive fixed(PCS, per MW)+variable(energy, per MWh) decomposition of the
        duration axis, `cost_per_MW = A + B*duration_hr`, in place of the power law used everywhere else.
        This is the structural form ENS.DK's own datasheet uses (the notebook's Lithium-ion reconciliation --
        splitting into an energy + PCS x C-rate component reconciles the model far better than a power law
        extrapolates). Fit purely from GNESTE's own duration-tagged rows -- ENS.DK's datasheet evidence is
        combined in separately, at the fraction level, in `resolve_duration_shape` below."""
        spec = VARIABLE_SPECS[variable]
        col = spec["value_col"]
        sub = self.long[(self.long["tech_name"] == tech) & (self.long["variable"] == variable)
                        & self.long[col].notna() & self.long["duration_hr"].notna()]
        if sub.empty or sub["duration_hr"].nunique() < 2:
            return {"n": 0, "insufficient": True}
        pts = sub.groupby(["Source", "year", "duration_hr"]).agg(v=(col, "mean")).reset_index()
        n = len(pts)
        if n < MIN_N_2D:
            return {"n": n, "insufficient": True}

        yf = self.fit1d_lookup[(tech, variable)]
        year_factor = np.exp(yf["slope"] * pts["year"].to_numpy(dtype=float) + yf["intercept"])
        y = pts["v"].to_numpy(dtype=float) / year_factor  # year-detrended, still raw EUR/MW (not log)
        D = pts["duration_hr"].to_numpy(dtype=float)

        n_sources = pts["Source"].nunique()
        has_within_source_evidence = (pts.groupby("Source")["duration_hr"].nunique() >= 2).any()
        use_fixed_effects = has_within_source_evidence and n >= n_sources + 2

        if use_fixed_effects:
            source_fx = pd.get_dummies(pts["Source"]).to_numpy(dtype=float)
            X = np.column_stack([source_fx, D])
        else:
            X = np.column_stack([np.ones(n), D])
        coef, *_ = np.linalg.lstsq(X, y, rcond=None)
        A, B = float(np.mean(y - coef[-1] * D)), float(coef[-1])  # A: PCS/MW component, B: energy EUR/MWh component

        if A <= 0 or B <= 0:  # wrong-sign shape -- no better-grounded than the power law here
            return {"n": n, "insufficient": True}

        pred = X @ coef
        ss_res, ss_tot = np.sum((y - pred) ** 2), np.sum((y - y.mean()) ** 2)
        return {"n": n, "A": A, "B": B, "r2": float(1 - ss_res / ss_tot if ss_tot > 0 else 1.0),
                "cross_source": not use_fixed_effects, "axis_min": float(D.min()), "axis_max": float(D.max())}

    def _fit_exponents(self):
        self.exponent_fits = {}
        for v in ALL_VARS:
            for t in TECHS:
                fD = self.fit_exponent(t, v, "duration_hr")
                dshape = self.duration_shape_fits.get(t) if v == "Capital Cost" else None
                fP = self.fit_exponent(t, v, "power_mw", beta_d_correction=fD.get("beta"), duration_shape=dshape)
                self.exponent_fits[(t, v)] = {"D": fD, "P": fP}

    def _load_ensdk_components(self, tech):
        """Loads ENS.DK's own directly-published per-year cost components for `tech`'s reference system:
        `pcs` (the duration-independent PCS/power component, EUR/MW) and `energy_other` (the
        duration-dependent energy+other component, EUR/MWh). `ctrl` estimates only. Components are
        asserted to reconstruct the datasheet's own published total at its own reference duration -- but
        deliberately NOT collapsed to a single fraction here, since the fixed-cost *share* of total cost
        depends on what duration you ask about (`ensdk_frac_fixed_at`): ENS.DK's own reference happens to
        be 0.33h-6h depending on technology, not this model's `D_ref`, so the share can't be precomputed
        once and reused."""
        sheet_name = ENSDK_DATASHEET_SHEETS.get(tech)
        if sheet_name is None:
            return None
        sheet = pd.read_excel(self.ensdk_datasheet_path, sheet_name=sheet_name, header=None)
        years_row, ests_row = sheet.iloc[1, 2:], sheet.iloc[2, 2:]
        ctrl_cols = [c for c, e in zip(years_row.index, ests_row) if e == "ctrl"]

        def row(label_substr):
            m = sheet[sheet[1].astype(str).str.contains(label_substr, na=False, regex=False)]
            return m.iloc[0][ctrl_cols].astype(float).to_numpy() if not m.empty else None

        capacity, power = row("Energy storage capacity for one unit"), row("Output capacity for one unit")
        energy_c, pcs_c, other_c = row("- energy component"), row("- capacity component"), row("- other project costs")
        total = row("Specific investment")
        if capacity is None or power is None or energy_c is None or pcs_c is None or total is None:
            return None
        duration_hr = capacity / power
        other_c = other_c if other_c is not None else np.zeros_like(capacity)
        recon = energy_c + pcs_c / duration_hr + other_c
        assert np.allclose(recon, total, rtol=0.03), (tech, "datasheet components no longer reproduce the published total")

        return {"pcs": pcs_c, "energy_other": energy_c + other_c, "n_years": len(pcs_c)}

    def ensdk_frac_fixed_at(self, tech, D_ref):
        """ENS.DK's own PCS/energy split, converted to a fixed-cost *share* of cost-per-MW at the given
        `D_ref` -- not at ENS.DK's own reference duration, which is what actually makes this evidence
        useful for extrapolation. Averaged across every `ctrl` year available.
        Returns (frac_fixed, n_years) or None."""
        c = self.ensdk_components.get(tech)
        if c is None:
            return None
        frac_per_year = c["pcs"] / (c["pcs"] + c["energy_other"] * D_ref)
        return float(np.mean(frac_per_year)), c["n_years"]

    def pooled_beta(self, variable, axis):
        cands = [r[axis] for (t, v), r in self.exponent_fits.items() if v == variable and not r[axis].get("insufficient")]
        if not cands:
            return None
        return float(np.average([c["beta"] for c in cands], weights=[c["n"] for c in cands]))

    def resolve_exponents(self, tech, variable):
        """{'P': (beta, ref, label), 'D': (beta, ref, label)} -- own fit, else borrowed, else flat 0."""
        out = {}
        for axis, default_ref in (("P", DEFAULT_P_REF), ("D", DEFAULT_D_REF)):
            f = self.exponent_fits[(tech, variable)][axis]
            if not f.get("insufficient"):
                kind = "cross-source" if f.get("cross_source") else "own"
                out[axis] = (f["beta"], f["ref"], f"{kind} (n={f['n']}, R2={f['r2']:.2f}, range {f['axis_min']:g}-{f['axis_max']:g})")
            else:
                p = self.pooled_beta(variable, axis)
                out[axis] = (p, default_ref, "borrowed") if p is not None else (0.0, default_ref, "flat (no evidence)")
        return out

    def resolve_duration_shape(self, tech, variable, D_ref):
        """Capital Cost only: the additive duration_factor(D) = frac_fixed + (1 - frac_fixed) * (D / D_ref).
        `frac_fixed` comes from whichever evidence exists, always evaluated at this call's own `D_ref` so the
        GNESTE and ENS.DK estimates are on the same footing before blending:

        - **GNESTE alone** (`fit_duration_shape`) if ENS.DK's datasheet doesn't cover this technology.
        - **ENS.DK alone** (`ensdk_frac_fixed_at`) if GNESTE has no own/cross-source duration evidence for
          this technology at all -- true for Lithium-ion NMC and Sodium-sulphur.
        - **A 50/50 average of the two** where both exist (Vanadium Redox-flow) -- treated as two independent
          estimates of the same fraction rather than pooled by raw point count, since ENS.DK's handful of
          directly-measured years and GNESTE's own noisier multi-source regression aren't comparable
          "evidence weight" in the same units.
        - Else the n-weighted pooled fraction borrowed across technologies with a GNESTE fit."""
        if variable != "Capital Cost":
            return None
        f = self.duration_shape_fits.get(tech)
        gneste_frac, gneste_label = None, None
        if f is not None and not f.get("insufficient"):
            gneste_frac = f["A"] / (f["A"] + f["B"] * D_ref)
            gneste_label = f"GNESTE {'own' if not f['cross_source'] else 'cross-source'} (n={f['n']}, R2={f['r2']:.2f})"

        ensdk = self.ensdk_frac_fixed_at(tech, D_ref)

        if gneste_frac is not None and ensdk is not None:
            ensdk_frac, ensdk_n = ensdk
            frac = 0.5 * gneste_frac + 0.5 * ensdk_frac
            return frac, f"linear (blend: {gneste_label} + ENS.DK datasheet, n={ensdk_n}yr)"
        if ensdk is not None:
            ensdk_frac, ensdk_n = ensdk
            return ensdk_frac, f"linear (ENS.DK datasheet only, n={ensdk_n}yr)"
        if gneste_frac is not None:
            return gneste_frac, f"linear ({gneste_label})"

        donors = []
        for t, g in self.duration_shape_fits.items():
            if g.get("insufficient"):
                continue
            _, d_ref_donor, _ = self.resolve_exponents(t, "Capital Cost")["D"]
            donors.append((g["A"] / (g["A"] + g["B"] * d_ref_donor), g["n"]))
        if not donors:
            return None
        frac = float(np.average([d[0] for d in donors], weights=[d[1] for d in donors]))
        return frac, "linear (borrowed)"

    def exponent_frame(self):
        """Resolved capacity exponents for every (variable, technology), for display."""
        rows = []
        for var in ALL_VARS:
            for tech in TECHS:
                r = self.resolve_exponents(tech, var)
                rows.append({"variable": var, "tech_name": tech,
                             "beta_P": r["P"][0], "P_ref": r["P"][1], "beta_P_source": r["P"][2],
                             "beta_D": r["D"][0], "D_ref": r["D"][1], "beta_D_source": r["D"][2]})
        return pd.DataFrame(rows)

    def evidence_table(self, variable, axis):
        """One row per technology: 'own' evidence range, a 'borrowed' range (the union of the donor
        technologies' own ranges pooled_beta actually drew from), or nothing if the axis is flat everywhere."""
        donor_fits = [self.exponent_fits[(t, variable)][axis] for t in TECHS
                      if not self.exponent_fits[(t, variable)][axis].get("insufficient")]
        pool_lo = min(d["axis_min"] for d in donor_fits) if donor_fits else None
        pool_hi = max(d["axis_max"] for d in donor_fits) if donor_fits else None
        rows = []
        for t in TECHS:
            f = self.exponent_fits[(t, variable)][axis]
            if not f.get("insufficient"):
                kind = "cross-source" if f.get("cross_source") else "own"
                rows.append({"tech_name": t, "kind": kind, "lo": f["axis_min"], "hi": f["axis_max"],
                             "n": f["n"], "r2": f["r2"], "beta": f["beta"]})
                continue
            pb = self.pooled_beta(variable, axis)
            if pb is not None:
                rows.append({"tech_name": t, "kind": "borrowed", "lo": pool_lo, "hi": pool_hi,
                             "n": None, "r2": None, "beta": pb})
            else:
                rows.append({"tech_name": t, "kind": "flat", "lo": None, "hi": None, "n": None, "r2": None, "beta": 0.0})
        return pd.DataFrame(rows)

    # -- Section 6: evaluating the surface -------------------------------------------
    def resolve_tech(self, tech_name):
        """Accept either a GNESTE name ('Vanadium Redox-flow') or the config/loader name
        ('Vanadium RFB')."""
        if tech_name in self.fit1d_lookup or tech_name in TECHS:
            return tech_name
        if tech_name in CONFIG_TO_GNESTE:
            return CONFIG_TO_GNESTE[tech_name]
        raise KeyError(f"unknown battery technology {tech_name!r}; known: "
                       f"{TECHS + list(TECH_NAME_MAP.values())}")

    def year_base(self, tech, variable, target_year):
        fit = self.fit1d_lookup[(self.resolve_tech(tech), variable)]
        if fit is None:
            return None
        raw = fit["slope"] * target_year + fit["intercept"]
        return np.exp(raw) if VARIABLE_SPECS[variable]["transform"] == "log" else raw

    def eval_surface(self, tech, variable, target_year, target_storage_mwh, duration_hr=DEFAULT_DURATION_HR):
        """Returns (value, floored, exponent_kind) or (None, False, None) if no data exists."""
        tech = self.resolve_tech(tech)
        spec = VARIABLE_SPECS[variable]
        base = self.year_base(tech, variable, target_year)
        if base is None:
            return None, False, None
        exps = self.resolve_exponents(tech, variable)
        (bP, P_ref, srcP), (bD, D_ref, srcD) = exps["P"], exps["D"]
        # bP's evidence varies power at a fixed duration; bD's evidence varies duration at a fixed power.
        # So P is evaluated at the reference duration, not the query's -- otherwise a short-duration query
        # double-counts the duration effect: once correctly through bD/duration_factor, once spuriously by
        # inflating P until it looks like a bigger *plant* to bP's economies-of-scale term.
        P = target_storage_mwh / D_ref
        if spec["transform"] == "log":
            shape = self.resolve_duration_shape(tech, variable, D_ref)
            if shape is not None:
                frac, srcD = shape
                duration_factor = frac + (1 - frac) * (duration_hr / D_ref)
            else:
                duration_factor = (duration_hr / D_ref) ** bD
            kind = f"bP {srcP.split(' ')[0]}, bD {srcD.split(' ')[0]}"
            raw = base * (P / P_ref) ** bP * duration_factor
            floor = self.cost_floor_fraction * self.fit1d_lookup[(tech, variable)]["value_min"]
            return float(max(raw, floor)), raw < floor, kind
        kind = f"bP {srcP.split(' ')[0]}, bD {srcD.split(' ')[0]}"
        raw = base + bP * np.log(P / P_ref) + bD * np.log(duration_hr / D_ref)
        lo, hi = spec["bounds"]
        return float(np.clip(raw, lo, hi)), False, kind

    def eval_leg_efficiency(self, tech, target_year, target_storage_mwh, duration_hr=DEFAULT_DURATION_HR):
        """One-way (charge or discharge) efficiency = sqrt(round-trip). GNESTE only reports round-trip,
        so the two legs are identical by construction."""
        rt, floored, kind = self.eval_surface(tech, "Efficiency", target_year, target_storage_mwh, duration_hr)
        return (None, False, None) if rt is None else (float(np.sqrt(rt)), floored, kind)

    # -- Keying ----------------------------------------------------------------------
    @staticmethod
    def _as_key(key, year=None, storage_capacity_mwh=None, duration_hr=None):
        if isinstance(key, SurfaceKey):
            return key
        if year is None or storage_capacity_mwh is None:
            raise TypeError("pass a SurfaceKey, or tech_name + year + storage_capacity_mwh")
        return SurfaceKey(key, float(year), float(storage_capacity_mwh),
                          DEFAULT_DURATION_HR if duration_hr is None else float(duration_hr))

    def params(self, key, year=None, storage_capacity_mwh=None, duration_hr=None):
        """Key the surface and return exactly the raw parameter shape `src/loader.py` produces for
        `tech_data['Battery'][tech_name]`. `duration_hr` sets both the symmetric charge_mw/discharge_mw
        split and the duration elasticity."""
        k = self._as_key(key, year, storage_capacity_mwh, duration_hr)
        tech = self.resolve_tech(k.tech_name)
        cap, dur, yr = k.storage_capacity_mwh, k.duration_hr, k.year
        power_mw = k.power_mw
        capex_per_mw = self.eval_surface(tech, "Capital Cost", yr, cap, dur)[0]
        roundtrip_eff = self.eval_surface(tech, "Efficiency", yr, cap, dur)[0]
        leg_eff = float(np.sqrt(roundtrip_eff)) if roundtrip_eff is not None else None
        return {
            "storage_capacity_mwh": cap,
            "charge_mw": power_mw,
            "discharge_mw": power_mw,
            "capex_meur": (capex_per_mw * power_mw / 1e6) if capex_per_mw is not None else None,
            "fixed_om_per_mw_annual": self.eval_surface(tech, "Fixed O&M", yr, cap, dur)[0],
            "var_om_per_mwh": self.eval_surface(tech, "Variable O&M", yr, cap, dur)[0],
            "charge_efficiency": leg_eff,
            "discharge_efficiency": leg_eff,
            "roundtrip_efficiency": roundtrip_eff,
            "lifetime_years": self.eval_surface(tech, "Lifetime", yr, cap, dur)[0],
        }

    def key(self, key, year=None, storage_capacity_mwh=None, duration_hr=None, normalize=True):
        """The keying entry point: a point in, a full parameter record out.

        Returns `params()` plus the key itself and -- when `normalize` -- the per-MWh quantities
        `src/model.py` consumes (`capex_per_mwh`, `c_rate_charge`, `c_rate_discharge`,
        `fixed_om_per_mwh`), computed with `src/loader.py`'s own normalisation so a keyed
        technology is interchangeable with a database-loaded one."""
        k = self._as_key(key, year, storage_capacity_mwh, duration_hr)
        gneste_tech = self.resolve_tech(k.tech_name)
        params = self.params(k)
        if normalize:
            params = normalize_battery_params(params, name=k.tech_name)
        params.update({
            "tech_name": TECH_NAME_MAP.get(gneste_tech, gneste_tech),
            "gneste_tech": gneste_tech,
            "year": k.year,
            "duration_hr": k.duration_hr,
            "key": k,
        })
        return params

    def key_frame(self, keys, normalize=True):
        """Key many points at once -> one row per key. Handy for tables, sweeps, and for sampling
        the surface without going through the plotting code."""
        rows = [self.key(k, normalize=normalize) for k in keys]
        df = pd.DataFrame(rows).drop(columns=["key"])
        return df.set_index(["tech_name", "year", "storage_capacity_mwh"]).sort_index()

    def tech_data(self, keys, component="Battery", normalize=True):
        """`{'Battery': {tech_name: params}}` -- the nested shape `src/model.py` expects, so a set of
        keys can be handed to the model in place of `load_technology_data_from_db`'s output."""
        out = {}
        for k in keys:
            rec = self.key(k, normalize=normalize)
            rec.pop("key", None)
            out[rec["tech_name"]] = rec
        return {component: out}


def normalize_battery_params(params, name="keyed"):
    """Add the per-MWh quantities `src/model.py` reads, using `src/loader.py`'s own formulas
    (imported rather than re-implemented, so the two can't drift apart)."""
    from src.loader import _normalize_battery_params  # local import: keeps this module importable standalone
    if params.get("capex_meur") is None or not params.get("storage_capacity_mwh"):
        return params
    return _normalize_battery_params({"Battery": {name: params}})["Battery"][name]


# ----------------------------------------------------------------------------------
# Where keys come from
# ----------------------------------------------------------------------------------
def key_from_config(config, tech_name, max_solar_mw=None, scenario_year=None,
                    storage_capacity_mwh=None, year=None, duration_hr=DEFAULT_DURATION_HR):
    """Build a key from `config.yaml`: year and capacity from its `keys: Battery:` entry --
    `year`, and either an explicit `storage_capacity_mwh` or `capacity_pct * max_solar_mw`
    (falling back to `capacity_bounds.battery_max_mwh`).

    Explicit `storage_capacity_mwh` / `year` / `duration_hr` arguments win over the config --
    that is the seam a dynamic caller (`key_iteratively`) uses to override the config's capacity
    with whatever the model actually chose.
    """
    model_params = (config or {}).get("model_params", {}) or {}
    keys = key_block(config)
    per_tech = keys.get(tech_name) or keys.get("Battery") or {}

    if year is None:
        year = per_tech.get("year", scenario_year)
    if year is None:
        raise ValueError("no year in config['keys']['Battery'] and no scenario_year given")

    if storage_capacity_mwh is None:
        storage_capacity_mwh = per_tech.get("storage_capacity_mwh")
    if storage_capacity_mwh is None and max_solar_mw is not None:
        storage_capacity_mwh = float(max_solar_mw) * capacity_percentage(config, "Battery")[0]
    if storage_capacity_mwh is None:
        storage_capacity_mwh = (model_params.get("capacity_bounds", {}) or {}).get("battery_max_mwh")
    if storage_capacity_mwh is None:
        raise ValueError("no battery capacity available from config (need max_solar_mw or "
                         "model_params.capacity_bounds.battery_max_mwh)")

    if duration_hr is None:
        duration_hr = per_tech.get("duration_hr", DEFAULT_DURATION_HR)
    return SurfaceKey(tech_name, float(year), float(storage_capacity_mwh), float(duration_hr))


def key_iteratively(surface, tech_name, year, solve_fn, initial_capacity_mwh,
                    duration_hr=DEFAULT_DURATION_HR, tol_rel=0.01, max_iter=12,
                    damping=0.0, verbose=True):
    """Dynamic keying: let the model choose the capacity the surface is keyed at.

    The surface's capacity elasticity (`beta_P < 0`) means the specific cost depends on how big
    the battery is -- but the optimiser only knows how big it wants the battery once it has been
    given a cost. So: key at a guess, solve, re-key at the capacity the solver picked, repeat
    until the capacity stops moving.

    Parameters
    ----------
    surface : BatterySurface
    tech_name : str            GNESTE or config naming, both accepted
    year, duration_hr : float  fixed across iterations -- only the capacity is re-keyed
    solve_fn : callable        `solve_fn(params, key) -> chosen_capacity_mwh`, or
                               `-> (chosen_capacity_mwh, anything)`. `params` is the keyed dict
                               from `BatterySurface.key`, ready for `src/model.py`.
    initial_capacity_mwh : float   the starting guess, e.g. `key_from_config(...)`'s capacity
    tol_rel : float            converged once |chosen - keyed| / keyed <= tol_rel
    damping : float            0 = jump straight to the chosen capacity; 0 < damping < 1 moves only
                               part of the way, which settles the oscillation you can get when the
                               cost curve and the optimiser's response are both steep
    max_iter : int             give up (converged=False) after this many solves

    Returns
    -------
    KeyingResult -- with `.history` recording every (keyed capacity, chosen capacity, cost) step.

    Notes
    -----
    A fixed point of this loop is self-consistent (the model's chosen size is priced at exactly
    that size), but it is not a proof of global optimality: the cost is concave in capacity, so in
    principle more than one self-consistent size can exist. Start from the config key, and check
    `.history` if the numbers look surprising.
    """
    key = SurfaceKey(tech_name, float(year), float(initial_capacity_mwh), float(duration_hr))
    return iterate_key(key, surface.key, solve_fn, "storage_capacity_mwh", unit="MWh",
                       tol_rel=tol_rel, max_iter=max_iter, damping=damping, verbose=verbose)


# ----------------------------------------------------------------------------------
# Heatmaps -- the same keying, one key per pixel
# ----------------------------------------------------------------------------------
def surface_grid(surface, display_name, underlying_variable=None, eval_fn=None, keys=None,
                 cap_range=None, year_range=(2020.0, 2050.0), duration_hr=None, techs=None,
                 n_year=60, n_cap=60, cmap="viridis", unit=None, annotate_at=None, show=True):
    """One (year, storage_capacity_mwh) heatmap per technology, each pixel a key into `surface`.

    `keys` -- a SurfaceKey or list of them -- is what makes the plot *keyed*: each key is marked on
    its technology's panel, and (unless overridden) sets the duration, the capacity range and the
    point whose exponent source the panel title reports. Pass nothing and you get the plain default
    view; pass `key_from_config(...)` and you see today's operating point; pass a
    `KeyingResult.key` and you see where the model actually landed.

    `underlying_variable` names the fitted variable driving data availability; `eval_fn(tech, year,
    cap, duration_hr) -> (value, floored, kind)` lets derived quantities (charge/discharge
    efficiency) reuse the Efficiency fit. A no-data panel renders as an explicit placeholder.
    """
    import matplotlib.pyplot as plt

    underlying_variable = underlying_variable or display_name
    eval_fn = eval_fn or (lambda tech, y, cap, dur: surface.eval_surface(tech, underlying_variable, y, cap, dur))
    unit = unit or VARIABLE_SPECS[underlying_variable]["unit"]
    techs = techs or TECHS

    if isinstance(keys, SurfaceKey):
        keys = [keys]
    keys = list(keys or [])
    keys_by_tech = {}
    for k in keys:
        keys_by_tech.setdefault(surface.resolve_tech(k.tech_name), []).append(k)

    if duration_hr is None:
        durations = {k.duration_hr for k in keys}
        duration_hr = durations.pop() if len(durations) == 1 else DEFAULT_DURATION_HR
    if cap_range is None:
        if keys:
            caps = [k.storage_capacity_mwh for k in keys]
            cap_range = (min(caps) / 20.0, max(caps) * 5.0)  # keep every key comfortably inside the frame
        else:
            cap_range = (1.0, 800.0)
    if annotate_at is None:
        annotate_at = float(np.exp(np.mean(np.log([k.storage_capacity_mwh for k in keys])))) if keys else DEFAULT_STORAGE_MWH

    n_cols = min(3, len(techs))
    n_rows = int(np.ceil(len(techs) / n_cols))
    fig, axes = plt.subplots(n_rows, n_cols, figsize=(5.4 * n_cols, 4.5 * n_rows), squeeze=False)
    years = np.linspace(year_range[0], year_range[1], n_year)
    caps = np.geomspace(cap_range[0], cap_range[1], n_cap)
    Y, C = np.meshgrid(years, caps)

    for ax, tech in zip(axes.flat, techs):
        gneste_tech = surface.resolve_tech(tech)
        fit = surface.fit1d_lookup[(gneste_tech, underlying_variable)]
        if fit is None:
            ax.text(0.5, 0.5, "no data\nin GNESTE", ha="center", va="center", fontsize=11, color="gray",
                    transform=ax.transAxes)
            ax.set_title(f"{tech}\n(no data)", fontsize=10)
            ax.set_xticks([]); ax.set_yticks([])
            continue

        Z = np.array([[eval_fn(gneste_tech, y, cap, duration_hr)[0] for y in years] for cap in caps])
        ax.set_yscale("log")

        if "proxy_from" in fit:
            kind = f"proxy: {fit['proxy_from']}"
        else:
            kind = eval_fn(gneste_tech, 2030.0, annotate_at, duration_hr)[2]

        if Z.max() - Z.min() <= 1e-9 * max(1.0, abs(Z.max())):
            const = float(Z[0, 0])
            ax.set_xlim(years[0], years[-1])
            ax.set_ylim(caps[0], caps[-1])
            ax.axhspan(caps[0], caps[-1], color=plt.get_cmap(cmap)(0.5))
            ax.text(0.5, 0.5, f"constant\n{const:.3g} {unit}", ha="center", va="center", fontsize=11,
                    transform=ax.transAxes, bbox=dict(facecolor="white", alpha=0.85, edgecolor="none"))
            sm = plt.cm.ScalarMappable(norm=plt.Normalize(vmin=const - 1, vmax=const + 1), cmap=cmap)
            cb = fig.colorbar(sm, ax=ax, label=f"{display_name} ({unit})")
            cb.set_ticks([const])
            cb.set_ticklabels([f"{const:.3g}"])
        else:
            hm = ax.contourf(Y, C, Z, levels=25, cmap=cmap)
            fig.colorbar(hm, ax=ax, label=f"{display_name} ({unit})")

        for k in keys_by_tech.get(gneste_tech, []):
            value = eval_fn(gneste_tech, k.year, k.storage_capacity_mwh, k.duration_hr)[0]
            ax.plot(k.year, k.storage_capacity_mwh, marker="x", markersize=11, markeredgewidth=2.5,
                    color="crimson", zorder=5)
            ax.annotate(f"{value:.3g}", (k.year, k.storage_capacity_mwh), xytext=(6, 6),
                        textcoords="offset points", fontsize=8, color="crimson", zorder=5,
                        bbox=dict(facecolor="white", alpha=0.75, edgecolor="none", pad=1))

        ax.set_title(f"{tech}\n({kind})", fontsize=10)
        ax.set_xlabel("Year")
        ax.set_ylabel("Storage capacity (MWh)")

    for ax in axes.flat[len(techs):]:
        ax.axis("off")

    subtitle = f"at {duration_hr:g}h duration" + (f", {len(keys)} key(s) marked" if keys else "")
    fig.suptitle(f"{display_name}: (year, storage_capacity_mwh) projection surface {subtitle}", fontsize=13)
    fig.tight_layout(rect=[0, 0, 1, 0.96])
    if show:
        plt.show()
    return fig


# ----------------------------------------------------------------------------------
# Script entry point
# ----------------------------------------------------------------------------------
def _main(argv=None):
    import argparse

    p = argparse.ArgumentParser(description="Key the GNESTE battery surfaces at a point.")
    p.add_argument("--tech", default="Lithium-ion", help="technology (GNESTE or config naming)")
    p.add_argument("--year", type=float, default=None)
    p.add_argument("--capacity", type=float, default=None, help="storage capacity [MWh]")
    p.add_argument("--duration", type=float, default=DEFAULT_DURATION_HR, help="duration [h]")
    p.add_argument("--config", default=None, help="key from a config.yaml instead of --year/--capacity")
    p.add_argument("--max-solar", type=float, default=None, help="max hourly solar [MW], for the config key")
    p.add_argument("--gneste", default=GNESTE_PATH)
    p.add_argument("--ensdk", default=ENSDK_DATASHEET_PATH)
    p.add_argument("--heatmap", default=None, help="also plot this variable's surface, keyed at the point")
    p.add_argument("--out", default=None, help="save the heatmap here instead of showing it")
    args = p.parse_args(argv)

    surface = BatterySurface.fit(gneste_path=args.gneste, ensdk_datasheet_path=args.ensdk, verbose=True)

    if args.config:
        import yaml
        with open(args.config, "r", encoding="utf-8") as f:
            config = yaml.safe_load(f)
        key = key_from_config(config, args.tech, max_solar_mw=args.max_solar,
                              storage_capacity_mwh=args.capacity, year=args.year, duration_hr=args.duration)
    else:
        if args.year is None or args.capacity is None:
            p.error("--year and --capacity are required unless --config is given")
        key = SurfaceKey(args.tech, args.year, args.capacity, args.duration)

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
