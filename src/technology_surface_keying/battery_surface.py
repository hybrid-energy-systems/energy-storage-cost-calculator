"""Keyable battery surfaces, fitted over (year, storage capacity, duration).

    key = SurfaceKey("Lithium-ion", year=2030, storage_capacity_mwh=240, duration_hr=4)
    params = surface.key(key)

The surface is
    cost:        ln(value) = a + b_year*year + beta_P*ln(P) + beta_D*ln(D)
                 (Capital Cost's duration term is additive: A + B*duration_hr)
    performance: the same form on a linear scale, clipped to physical bounds
with `P = storage_capacity_mwh / D_ref`. `P` is evaluated at the reference duration rather than
the query's, because beta_P's evidence varies power at a fixed duration: otherwise a
short-duration query counts the duration effect twice, once correctly through the duration term
and once by inflating `P` until it looks like a bigger plant.

Three datasheets, with different roles. **GNESTE** pools ~15 published studies and covers every
chemistry. The **Zenodo microgrid survey** adds lithium systems that state their chemistry, which
is what gives LFP and NMC a real size axis -- GNESTE's own lithium rows are 93% unlabelled. Each
publication in either is a `study` with its own intercept. **ENS.DK's energy-storage catalogue**
supplies one thing: the published split of specific investment into a PCS (per MW) and an energy
(per MWh) component, the structural form Capital Cost's duration axis takes.
"""

from __future__ import annotations

from dataclasses import dataclass, replace

import numpy as np
import pandas as pd

from src.technology_surface_keying.surface_keying import capacity_percentage, key_block
from src.technology_surface_keying.surface_sources import ENSDK_STORAGE, read_observations

COMPONENT = "Battery"

DEFAULT_DURATION_HR = 4.0
DEFAULT_STORAGE_MWH = 240.0   # = 60 MW x 4 h -- the reference system
COST_FLOOR_FRACTION = 0.20    # costs floor at 20% of the minimum ever observed
MIN_N_2D = 5                  # fewer points than this identifies no capacity slope
DEFAULT_P_REF, DEFAULT_D_REF = 10.0, 4.0  # reference points when an exponent is borrowed

TECHS = ["Lithium-ion", "Lithium-ion LFP", "Lithium-ion NMC", "Lead-acid", "Vanadium Redox-flow",
         "Sodium-sulphur"]

VARIABLE_SPECS = {
    "Capital Cost": {"transform": "log", "column": "capex_per_mw", "bounds": None,
                     "unit": "EUR/MW"},
    "Fixed O&M": {"transform": "log", "column": "fixed_om_per_mw_annual", "bounds": None,
                  "unit": "EUR/MW/yr"},
    "Variable O&M": {"transform": "log", "column": "var_om_per_mwh", "bounds": None,
                     "unit": "EUR/MWh"},
    "Efficiency": {"transform": "linear", "column": "roundtrip_efficiency", "bounds": (0.4, 0.99),
                   "unit": "fraction (round-trip)"},
    "Lifetime": {"transform": "linear", "column": "lifetime_years", "bounds": (1.0, 40.0),
                 "unit": "years"},
}
ALL_VARS = list(VARIABLE_SPECS)
COST_VARS = [v for v, s in VARIABLE_SPECS.items() if s["transform"] == "log"]

# A (chemistry, variable) with no observation anywhere inherits a sibling's whole fit.
PROXIES = {
    ("Lithium-ion NMC", "Variable O&M"): {
        "from": "Lithium-ion LFP",
        "reason": ("zero observations in any source; PNNL, the family's only Variable O&M "
                   "source, assigns the identical value to generic Lithium-ion and LFP"),
    },
}

# GNESTE technology name -> the name config.yaml uses
TECH_NAME_MAP = {"Vanadium Redox-flow": "Vanadium RFB", "Sodium-sulphur": "Na-S"}
CONFIG_TO_GNESTE = {v: k for k, v in TECH_NAME_MAP.items()}


# ----------------------------------------------------------------------------------
# The key
# ----------------------------------------------------------------------------------
@dataclass(frozen=True)
class SurfaceKey:
    """A point to evaluate the surface at: which chemistry, when, how big, for how long."""

    tech_name: str
    year: float
    storage_capacity_mwh: float
    duration_hr: float = DEFAULT_DURATION_HR

    @property
    def power_mw(self):
        """Symmetric charge/discharge rating implied by the key's energy and duration."""
        return self.storage_capacity_mwh / self.duration_hr

    def at(self, **changes):
        return replace(self, **changes)

    def label(self):
        return (f"{self.tech_name} | {self.year:g} | {self.storage_capacity_mwh:.4g} MWh "
                f"({self.power_mw:.4g} MW x {self.duration_hr:g} h)")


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
    """Every fit behind the (year, storage_capacity_mwh, duration_hr) surfaces, plus the methods
    that key them. Construct once and reuse -- a heatmap calls `eval_surface` thousands of times.

    >>> surface = BatterySurface.fit()
    >>> surface.key("Lithium-ion", 2030, 240)["capex_per_mwh"]
    """

    def __init__(self, obs, cost_floor_fraction=COST_FLOOR_FRACTION):
        # Every row is evidence for the year trends. ENS.DK's are held out of the capacity fits:
        # the catalogue publishes one reference system per year and resizes it between years, so
        # its size axis is collinear with time -- fitted on it, a lifetime rising with the year
        # reads as a lifetime rising with size (beta_P +7.9 for NMC, beta_D -27 for Na-S). It can
        # say when, not how big. Its published PCS/energy split feeds the duration shape separately.
        self.obs = obs.reset_index(drop=True)
        self.obs["duration_hr_filled"] = self.obs["duration_hr"].fillna(DEFAULT_DURATION_HR)
        self.sized = self.obs[self.obs["source"] != ENSDK_STORAGE]
        self.components = self.obs[self.obs["source"] == ENSDK_STORAGE]
        self.cost_floor_fraction = cost_floor_fraction
        self.techs = list(TECHS)

        self._fit_year_trends()
        self.duration_shape_fits = {t: self.fit_duration_shape(t, "Capital Cost") for t in TECHS}
        # Cached: resolve_duration_shape is called from eval_surface, which a heatmap invokes
        # thousands of times.
        self.ensdk_components = {t: self._load_ensdk_components(t) for t in TECHS}
        self._fit_exponents()

    @classmethod
    def fit(cls, cost_floor_fraction=COST_FLOOR_FRACTION):
        """Read the observation table and fit every surface."""
        return cls(read_observations(COMPONENT), cost_floor_fraction=cost_floor_fraction)

    # -- the year trend, per (technology, variable) ---------------------------------
    def fit_1d(self, tech, variable):
        """Year-only trend, on one point per (study, year). Returns None (no data) or a record. Trend-uninformative cost
        fits (single point / rising slope) are marked and get a borrowed peer slope in the
        post-processing step below; zero-data combinations are filled by PROXIES afterwards."""
        spec = VARIABLE_SPECS[variable]
        col = spec["column"]
        pts = (self.obs[(self.obs["technology"] == tech) & self.obs[col].notna()]
               .groupby(["study", "year"])[col].mean().reset_index())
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
            # One vote per chemistry, not per observation: what is being borrowed is "how fast does
            # a battery chemistry get cheaper", which is a claim about chemistries. Weighting by
            # point count would let whichever chemistry happens to be best studied set the trend
            # for one that is not.
            s = min(0.0, float(np.mean([g["slope"] for g in donors])))
            f["intercept"] = f["intercept"] + (f["slope"] - s) * f["x_mean"]  # re-anchor: same value at x_mean
            f["slope"] = s
            f["annual_rate_pct"] = (np.exp(s) - 1) * 100
            f["confidence"] = (f"borrowed year trend ({(np.exp(s) - 1) * 100:+.1f}%/yr, mean of {len(donors)} peer fit(s); "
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

    # -- capacity effects -----------------------------------------------------------
    def fit_exponent(self, tech, variable, axis_col, beta_d_correction=None, duration_shape=None):
        """Regress transformed value on year + ln(axis_col) over every row where axis_col is known, in
        whichever of two ways the evidence supports:

        - **Own (study fixed effects)**: if at least one study reports axis_col at 2+ distinct values,
          every study gets its own intercept so a study's characteristic price level (different scope,
          report vintage, whatever) can't leak into the shared slope -- a single-point study can only set
          its own intercept, it cannot inform the slope. This is what catches genuine confounds (e.g.
          Fixed O&M, where PNNL's own 1/10/100 MW series shows a real -0.03 slope while EIA's absolute
          level, 5-10x higher for scope reasons unrelated to size, would otherwise drag the pooled slope
          positive).
        - **Cross-source (no fixed effects)**: if no single study varies axis_col on its own, there is no
          way to separate a real size effect from cross-source disagreement using this data alone. The pooled
          fit serves as a fallback, trusted only if the sign matches what economics predicts (cost falls with
          power, rises with duration) -- otherwise it is exactly the confound pattern above and gets treated
          as noise, the same "a rising fit has no statistical support" rule the year trends already apply.

        For the power axis, the already-fitted duration effect is removed first -- via the additive
        duration_shape (below) where one exists for this technology, else the plain beta_d_correction."""
        spec = VARIABLE_SPECS[variable]
        col = spec["column"]
        sub = self.sized[(self.sized["technology"] == tech) & self.sized[col].notna()
                         & self.sized[axis_col].notna()]
        if sub.empty or sub[axis_col].nunique() < 2:
            return {"n": 0, "insufficient": True}
        pts = sub.groupby(["study", "year", axis_col]).agg(v=(col, "mean"), dur=("duration_hr_filled", "mean")).reset_index()
        n = len(pts)
        if n < MIN_N_2D:
            return {"n": n, "insufficient": True}
        y_raw = pts["v"].to_numpy(dtype=float)
        y = np.log(y_raw) if spec["transform"] == "log" else y_raw
        if axis_col == "charge_mw":
            if duration_shape is not None and not duration_shape.get("insufficient"):
                correction = np.log(duration_shape["A"] + duration_shape["B"] * pts["dur"].to_numpy(dtype=float))
                y = y - correction
            elif beta_d_correction is not None:
                correction = beta_d_correction * np.log(pts["dur"].to_numpy(dtype=float))
                y = y - correction

        n_sources = pts["study"].nunique()
        has_within_source_evidence = (pts.groupby("study")[axis_col].nunique() >= 2).any()
        use_fixed_effects = has_within_source_evidence and n >= n_sources + 2

        if use_fixed_effects:
            source_fx = pd.get_dummies(pts["study"]).to_numpy(dtype=float)
            X = np.column_stack([source_fx, pts["year"].to_numpy(dtype=float), np.log(pts[axis_col].to_numpy(dtype=float))])
        else:
            X = np.column_stack([np.ones(n), pts["year"].to_numpy(dtype=float), np.log(pts[axis_col].to_numpy(dtype=float))])
        coef, *_ = np.linalg.lstsq(X, y, rcond=None)
        beta = float(coef[-1])

        expected_sign_ok = (beta <= 0) if axis_col == "charge_mw" else (beta >= 0)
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
        This is the structural form ENS.DK's own datasheet uses, which extrapolates far better than a
        power law. Fitted from the studies' own duration-tagged rows; ENS.DK's datasheet evidence is
        combined in separately, at the fraction level, in `resolve_duration_shape` below."""
        spec = VARIABLE_SPECS[variable]
        col = spec["column"]
        sub = self.sized[(self.sized["technology"] == tech) & self.sized[col].notna()
                         & self.sized["duration_hr"].notna()]
        if sub.empty or sub["duration_hr"].nunique() < 2:
            return {"n": 0, "insufficient": True}
        pts = sub.groupby(["study", "year", "duration_hr"]).agg(v=(col, "mean")).reset_index()
        n = len(pts)
        if n < MIN_N_2D:
            return {"n": n, "insufficient": True}

        yf = self.fit1d_lookup[(tech, variable)]
        year_factor = np.exp(yf["slope"] * pts["year"].to_numpy(dtype=float) + yf["intercept"])
        y = pts["v"].to_numpy(dtype=float) / year_factor  # year-detrended, still raw EUR/MW (not log)
        D = pts["duration_hr"].to_numpy(dtype=float)

        n_sources = pts["study"].nunique()
        has_within_source_evidence = (pts.groupby("study")["duration_hr"].nunique() >= 2).any()
        use_fixed_effects = has_within_source_evidence and n >= n_sources + 2

        if use_fixed_effects:
            source_fx = pd.get_dummies(pts["study"]).to_numpy(dtype=float)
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
                fP = self.fit_exponent(t, v, "charge_mw", beta_d_correction=fD.get("beta"), duration_shape=dshape)
                self.exponent_fits[(t, v)] = {"D": fD, "P": fP}

    def _load_ensdk_components(self, tech):
        """ENS.DK's own per-year cost components for `tech`: `pcs` (duration-independent, EUR/MW)
        and `energy_other` (duration-dependent, EUR/MWh), or None where it does not cover it.

        Deliberately not collapsed to a single fraction here: the fixed-cost *share* of total cost
        depends on the duration asked about, and ENS.DK's own reference is 0.33-6 h depending on
        technology, not this model's `D_ref`.
        """
        sub = self.components[self.components["technology"] == tech].sort_values("year")
        if sub.empty:
            return None
        return {"pcs": sub["capex_pcs_per_mw"].to_numpy(dtype=float),
                "energy_other": sub["capex_energy_per_mwh"].to_numpy(dtype=float),
                "n_years": len(sub)}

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
        """The mean exponent across the technologies that have one -- what a technology without its
        own evidence borrows. One vote per chemistry; see `_fit_year_trends`."""
        cands = [r[axis] for (t, v), r in self.exponent_fits.items() if v == variable and not r[axis].get("insufficient")]
        if not cands:
            return None
        return float(np.mean([c["beta"] for c in cands]))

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
        fitted and ENS.DK estimates are on the same footing before blending:

        - **The fitted shape alone** (`fit_duration_shape`) if ENS.DK's datasheet doesn't cover this
          technology.
        - **ENS.DK alone** (`ensdk_frac_fixed_at`) if there is no own/cross-source duration evidence for
          this technology at all.
        - **A 50/50 average of the two** where both exist -- treated as two independent estimates of the
          same fraction rather than pooled by raw point count, since ENS.DK's handful of directly-measured
          years and a noisier multi-study regression aren't comparable "evidence weight".
        - Else the unweighted mean fraction across the technologies that do have a fit, each evaluated
          at its own D_ref. One vote per chemistry, for the same reason as `_fit_year_trends`."""
        if variable != "Capital Cost":
            return None
        f = self.duration_shape_fits.get(tech)
        fitted_frac, fitted_label = None, None
        if f is not None and not f.get("insufficient"):
            fitted_frac = f["A"] / (f["A"] + f["B"] * D_ref)
            fitted_label = f"{'own' if not f['cross_source'] else 'cross-source'} fit (n={f['n']}, R2={f['r2']:.2f})"

        ensdk = self.ensdk_frac_fixed_at(tech, D_ref)

        if fitted_frac is not None and ensdk is not None:
            ensdk_frac, ensdk_n = ensdk
            frac = 0.5 * fitted_frac + 0.5 * ensdk_frac
            return frac, f"linear (blend: {fitted_label} + ENS.DK datasheet, n={ensdk_n}yr)"
        if ensdk is not None:
            ensdk_frac, ensdk_n = ensdk
            return ensdk_frac, f"linear (ENS.DK datasheet only, n={ensdk_n}yr)"
        if fitted_frac is not None:
            return fitted_frac, f"linear ({fitted_label})"

        donors = []
        for t, g in self.duration_shape_fits.items():
            if g.get("insufficient"):
                continue
            _, d_ref_donor, _ = self.resolve_exponents(t, "Capital Cost")["D"]
            donors.append(g["A"] / (g["A"] + g["B"] * d_ref_donor))
        if not donors:
            return None
        return float(np.mean(donors)), "linear (borrowed)"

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

    # -- evaluating the surface ------------------------------------------------------
    def resolve_tech(self, tech_name):
        """Accept either a source name ('Vanadium Redox-flow') or the config name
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
        """One-way (charge or discharge) efficiency = sqrt(round-trip). The sources report round-trip
        only, so the two legs are identical by construction."""
        rt, floored, kind = self.eval_surface(tech, "Efficiency", target_year, target_storage_mwh, duration_hr)
        return (None, False, None) if rt is None else (float(np.sqrt(rt)), floored, kind)

    # -- keying ----------------------------------------------------------------------
    @staticmethod
    def _as_key(key, year=None, storage_capacity_mwh=None, duration_hr=None):
        if isinstance(key, SurfaceKey):
            return key
        if year is None or storage_capacity_mwh is None:
            raise TypeError("pass a SurfaceKey, or tech_name + year + storage_capacity_mwh")
        return SurfaceKey(key, float(year), float(storage_capacity_mwh),
                          DEFAULT_DURATION_HR if duration_hr is None else float(duration_hr))

    def params(self, key, year=None, storage_capacity_mwh=None, duration_hr=None):
        """The raw parameter shape `src/model.py` reads for `tech_data['Battery'][tech_name]`.
        `duration_hr` sets both the symmetric charge_mw/discharge_mw split and the duration term."""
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
        `src/model.py` consumes."""
        k = self._as_key(key, year, storage_capacity_mwh, duration_hr)
        gneste_tech = self.resolve_tech(k.tech_name)
        params = self.params(k)
        if normalize:
            params = normalize_battery_params(params)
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



def normalize_battery_params(params):
    """Add the per-MWh quantities `src/model.py` reads: `capex_per_mwh`, `c_rate_charge`,
    `c_rate_discharge` and `fixed_om_per_mwh`, all on the battery's storage capacity."""
    cap = params["storage_capacity_mwh"]
    c_rate_charge = params["charge_mw"] / cap
    c_rate_discharge = params["discharge_mw"] / cap
    return {**params,
            "capex_per_mwh": params["capex_meur"] * 1e6 / cap,
            "c_rate_charge": c_rate_charge,
            "c_rate_discharge": c_rate_discharge,
            "fixed_om_per_mwh": params["fixed_om_per_mw_annual"] * c_rate_discharge}


# ----------------------------------------------------------------------------------
# Where keys come from
# ----------------------------------------------------------------------------------
def key_from_config(config, tech_name, max_solar_mw=None, scenario_year=None,
                    storage_capacity_mwh=None, year=None, duration_hr=DEFAULT_DURATION_HR):
    """Build a key from `config.yaml`'s `keys:` block. Explicit `storage_capacity_mwh` / `year` /
    `duration_hr` win over it."""
    per_tech = key_block(config).get(COMPONENT) or {}
    year = year if year is not None else per_tech.get("year", scenario_year)
    if storage_capacity_mwh is None:
        storage_capacity_mwh = float(max_solar_mw) * capacity_percentage(config, COMPONENT)
    return SurfaceKey(tech_name, float(year), float(storage_capacity_mwh), float(duration_hr))


def surface_grid(surface, display_name, underlying_variable=None, eval_fn=None, keys=None,
                 cap_range=None, year_range=(2020.0, 2050.0), duration_hr=None, techs=None,
                 n_year=60, n_cap=60, cmap="viridis", unit=None, annotate_at=None, show=True):
    """One (year, storage_capacity_mwh) heatmap per technology, each pixel a key into `surface`.

    `keys` -- a SurfaceKey or list of them -- is what makes the plot *keyed*: each key is marked on
    its technology's panel, and (unless overridden) sets the duration, the capacity range and the
    point whose exponent source the panel title reports. Pass nothing and you get the plain default
    view; pass `key_from_config(...)` and you see today's operating point.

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
            ax.text(0.5, 0.5, "no data", ha="center", va="center", fontsize=11, color="gray",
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
