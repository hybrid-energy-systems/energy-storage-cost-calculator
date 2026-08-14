"""Pluggable source loaders shared by every technology surface.

Each surface in this project (`src/technology_surface_keying/battery_surface.py`, `src/technology_surface_keying/fuel_cell_surface.py`,
`src/technology_surface_keying/hydrogen_storage_surface.py`, `src/technology_surface_keying/electrolyzer_surface.py`) is fitted from one or more
*sources*. A source is a spreadsheet with its own layout, units and naming; a surface only ever
wants tidy observations. This module is the seam between the two:

    raw workbook --(reader)--> tidy long frame --(variable map)--> canonical observations

so **adding a source later means writing one reader and appending one `SourceSpec`**, never
touching the fitting code, the surface evaluation or the notebooks' plotting.

The tidy schema every reader emits (`TIDY_COLUMNS`):

===========  ================================================================================
column       meaning
===========  ================================================================================
component    'Battery' / 'Fuel Cell' / 'Hydrogen Storage' / 'Electrolyzer'
source       which publication the row came from -- the fixed effect in every pooled fit, so
             one source's characteristic price level cannot leak into a shared slope
tech_name    the technology, in this project's naming
variant      the size variant within a technology, where the source publishes several
             ('aec-10mw'); None otherwise
year         the year the value describes
est          always 'ctrl' -- the source's own central estimate, the only band read
label        the source's own row label, verbatim, units and all
variable      canonical variable name, filled in by `map_variables`; NaN for unmapped labels
value        numeric value, '-' and other placeholders read as NaN
unit         parsed out of `label`'s trailing [...] where the source puts it there
capacity_mw  the size of the system the row describes, where the source states one
notes        free text (a reader's own caveats)
===========  ================================================================================

Two readers cover all five workbooks in `data/technology_datasheets/`:

- `read_ensdk_sheet` -- the Danish Energy Agency technology-catalogue layout, which
  `technology_datasheet_for_energy_storage.xlsx`, `technology_data_for_el_and_dh.xlsx` and
  `data_sheets_for_renewable_fuels_14.xlsx` all share (row 1 = years, row 2 = est, column B =
  labels, values from column C).
- `read_microgrid_sheets` -- the Zenodo hydrogen-microgrid database's paired `<tech>_raw` /
  `<tech>_actualized` sheets, one row per surveyed system rather than per year.

GNESTE keeps its own reader in `src/technology_surface_keying/battery_surface.py` (`load_gneste_long`): it ships already
melted, so it never needed one of these.
"""

from __future__ import annotations

import re
from dataclasses import dataclass, field

import numpy as np
import pandas as pd

DATA_DIR = "data/technology_datasheets"

TIDY_COLUMNS = ["component", "source", "tech_name", "variant", "year", "est", "label",
                "variable", "value", "unit", "capacity_mw", "notes"]

# Placeholders the catalogues use for "not applicable" / "not published".
_MISSING_TOKENS = {"-", "--", "", "n/a", "na", "nan", "none"}


@dataclass(frozen=True)
class SourceSpec:
    """One source a surface is fitted from.

    `reader(spec) -> tidy frame`. Everything a reader needs beyond the path goes in `options`,
    so a surface can list its sources declaratively and stay ignorant of their layouts.

    >>> ENSDK_PEMFC = SourceSpec(
    ...     name="ENS.DK electricity & district heating",
    ...     path=f"{DATA_DIR}/technology_data_for_el_and_dh.xlsx",
    ...     component="Fuel Cell",
    ...     reader=read_ensdk_sheet,
    ...     options={"sheets": {"12 LT-PEMFC CHP": "pemfc"}},
    ... )
    """

    name: str
    path: str
    component: str
    reader: object
    options: dict = field(default_factory=dict)
    citation: str = ""

    def load(self):
        """Read this source into the tidy schema."""
        tidy = self.reader(self)
        missing = [c for c in TIDY_COLUMNS if c not in tidy.columns]
        if missing:
            raise ValueError(f"reader for source {self.name!r} did not emit {missing}")
        return tidy[TIDY_COLUMNS]


def load_sources(specs, verbose=False):
    """Read several sources and stack them into one tidy frame.

    This is the whole "merging" story: sources are stacked, never joined, because a fit wants
    every observation as its own row with its own `source` label. Adding a source therefore
    cannot change how the existing ones are read.
    """
    frames = []
    for spec in specs:
        tidy = spec.load()
        if verbose:
            n_tech = tidy["tech_name"].nunique()
            print(f"  {spec.name:<48} {len(tidy):5d} rows, {n_tech} technolog{'y' if n_tech == 1 else 'ies'}")
        frames.append(tidy)
    if not frames:
        raise ValueError("no sources given")
    return pd.concat(frames, ignore_index=True)


# ----------------------------------------------------------------------------------
# Value / label parsing
# ----------------------------------------------------------------------------------
def parse_value(raw):
    """A datasheet cell as a float. Placeholders ('-'), text and '<30'-style bounds read as NaN;
    'a-b' ranges read as their midpoint, matching `database_management.ipynb`'s `clean_value`."""
    if raw is None or (isinstance(raw, float) and np.isnan(raw)):
        return np.nan
    if isinstance(raw, (int, float, np.number)):
        return float(raw)
    text = str(raw).strip()
    if text.lower() in _MISSING_TOKENS:
        return np.nan
    try:
        return float(text.replace(",", ""))
    except ValueError:
        pass
    m = re.fullmatch(r"\s*(-?[\d.]+)\s*-\s*(-?[\d.]+)\s*", text)
    if m:  # a published range -- take its midpoint, and let the caller know via the label
        return (float(m.group(1)) + float(m.group(2))) / 2
    return np.nan


def parse_unit(label):
    """The unit out of a datasheet label: 'Fixed O&M [EUR/MW/year]' -> 'EUR/MW/year'."""
    m = re.search(r"\[([^\]]*)\]\s*$", str(label))
    return m.group(1).strip() if m else ""


def normalize_est(raw):
    """'Ctrl ' / 'crtl' (a typo in the AEC 100 MW sheet) / 'Upper ' -> 'ctrl' / 'upper'."""
    text = str(raw).strip().lower()
    return "ctrl" if text == "crtl" else text


def map_variables(tidy, variable_labels, strict=False):
    """Attach a canonical `variable` to each row by matching its `label`.

    `variable_labels` maps a canonical name to the label aliases the sources use for it --
    catalogues rename rows between editions and carry typos ('[MWh)' for '[MWh]'), so the alias
    list is where that churn is absorbed. Matching is on the label with whitespace collapsed, so
    a stray leading space cannot cause a silent miss.

    Rows whose label matches nothing keep `variable = NaN`: unmapped is visible, not dropped.
    `strict=True` additionally raises if a canonical variable matched nothing at all, which is
    what catches an alias going stale when a source is updated.
    """
    def key(text):
        return re.sub(r"\s+", " ", str(text)).strip().lower()

    lookup = {}
    for variable, aliases in variable_labels.items():
        for alias in ([aliases] if isinstance(aliases, str) else aliases):
            lookup[key(alias)] = variable

    tidy = tidy.copy()
    tidy["variable"] = tidy["label"].map(lambda lab: lookup.get(key(lab), np.nan))

    if strict:
        found = set(tidy["variable"].dropna())
        never = sorted(set(variable_labels) - found)
        if never:
            raise ValueError(f"no source row matched these variables: {never}; the labels in "
                             f"`variable_labels` are probably stale")
    return tidy


# ----------------------------------------------------------------------------------
# Reader 1: the Danish Energy Agency technology-catalogue layout
# ----------------------------------------------------------------------------------
def read_ensdk_sheet(spec):
    """Read ENS.DK catalogue sheets into the tidy schema.

    Every ENS.DK datasheet shares one layout, whichever catalogue it is published in:

        row 0   'Technology' | ... | <technology description>
        row 1   'year'       | ... | 2020 | 2025 | 2030 | ... | 'Note'
        row 2   'est'        | ... | ctrl | ctrl | ctrl | ... | Lower | Upper
        row 3   'cat'        | 'par'
        rows 4+ <section>    | <label [unit]>  | <value> | <value> | ...

    So the value columns are exactly those whose row-1 entry parses as a year -- detected rather
    than hard-coded, because the catalogues publish different numbers of years and estimate bands
    per sheet (batteries: 4-5 years; electrolysers: 5).

    `spec.options`:
        sheets   {sheet name: tech_name}, or {sheet name: (tech_name, variant)}   [required]
        capacity_label   a label whose value is the system size in MW, recorded per (year, est)
                         in `capacity_mw` -- how a source that publishes several size variants
                         gets placed on a capacity axis
    """
    sheets = spec.options["sheets"]
    # Only the control estimate is read. The catalogues publish Lower/Upper bands for two years
    # at most, so between them they interpolate across decades and are not a bound on ctrl.
    keep_ests = {"ctrl"}
    capacity_label = spec.options.get("capacity_label")

    rows = []
    for sheet_name, target in sheets.items():
        tech_name, variant = target if isinstance(target, tuple) else (target, None)
        sheet = pd.read_excel(spec.path, sheet_name=sheet_name, header=None)

        header = _ensdk_header(sheet, spec.path, sheet_name)
        for col, year, est in header:
            if est not in keep_ests:
                continue
            for idx in range(4, len(sheet)):
                label = sheet.iloc[idx, 1]
                if pd.isna(label) or not str(label).strip():
                    continue
                rows.append({
                    "component": spec.component, "source": spec.name, "tech_name": tech_name,
                    "variant": variant, "year": year, "est": est, "label": str(label).strip(),
                    "value": parse_value(sheet.iloc[idx, col]), "unit": parse_unit(label),
                    "capacity_mw": np.nan, "notes": "",
                })

    tidy = pd.DataFrame(rows)
    if tidy.empty:
        raise ValueError(f"source {spec.name!r} produced no rows -- check `sheets`")
    tidy["variable"] = np.nan

    if capacity_label:
        tidy = _attach_capacity(tidy, capacity_label, spec.name)
    return tidy


def _ensdk_header(sheet, path, sheet_name):
    """[(column index, year, est), ...] for the value columns of one ENS.DK sheet."""
    def find_row(name):
        for idx in range(6):
            if str(sheet.iloc[idx, 0]).strip().lower() == name:
                return idx
        raise ValueError(f"{path} / {sheet_name!r}: no {name!r} row in the first 6 rows -- this "
                         f"does not look like an ENS.DK datasheet")

    year_row, est_row = find_row("year"), find_row("est")
    header = []
    for col in range(2, sheet.shape[1]):
        year = parse_value(sheet.iloc[year_row, col])
        if np.isnan(year):  # the trailing 'Note' / 'Ref' columns
            continue
        header.append((col, int(year), normalize_est(sheet.iloc[est_row, col])))
    if not header:
        raise ValueError(f"{path} / {sheet_name!r}: found no year columns")
    return header


def _attach_capacity(tidy, capacity_label, source_name):
    """Broadcast one label's value across its (tech, variant, year, est) block as `capacity_mw`."""
    keys = ["tech_name", "_variant_key", "year", "est"]
    tidy = tidy.copy()
    # `variant` is None for sources that publish a single system per technology; pandas would
    # otherwise turn an all-None column into float NaN on the way through groupby and refuse the
    # merge on a dtype mismatch.
    tidy["_variant_key"] = tidy["variant"].astype(object).where(tidy["variant"].notna(), "")

    caps = tidy[tidy["label"].str.strip().str.lower() == capacity_label.strip().lower()]
    if caps.empty:
        raise ValueError(f"source {source_name!r}: capacity_label {capacity_label!r} matched no row")
    caps = caps.groupby(keys, dropna=False)["value"].mean().rename("_cap").reset_index()

    merged = tidy.merge(caps, on=keys, how="left")
    merged["capacity_mw"] = merged["_cap"]
    return merged.drop(columns=["_cap", "_variant_key"])


# ----------------------------------------------------------------------------------
# Reader 2: the Zenodo hydrogen-microgrid techno-economic database
# ----------------------------------------------------------------------------------
# https://zenodo.org/records/12784516 -- a survey of published systems, one row per system,
# so unlike ENS.DK it carries a genuine size axis and a `reference` column to use as the
# source fixed effect. `<tech>_raw` holds the figures as published; `<tech>_actualized` holds
# the same rows inflation-adjusted and converted to EUR. They align row-for-row.
MICROGRID_ROW_KEYS = ["reference", "estimation_year", "nominal_power"]


def read_microgrid_sheets(spec):
    """Read the Zenodo microgrid database's paired raw/actualized sheets into the tidy schema.

    `spec.options`:
        groups    {sheet base name: tech_name}; tech_name None takes the technology from the
                  sheet's own `technology` column (the `other_FC` / `other_EL` sheets)  [required]
        columns   {canonical variable: source column}, default `MICROGRID_COLUMNS` below
        year_col  which column dates the observation, default 'estimation_year' (the year the
                  cost estimate describes, which is what a year trend needs -- `report_year`
                  dates the publication instead, and the two differ by up to 9 years here)

    Emits one tidy row per (system, variable). `capacity_mw` is the system's own nominal power,
    converted from the sheet's kW; `source` is the publication `reference`, so a pooled fit can
    give each publication its own intercept.
    """
    groups = spec.options["groups"]
    columns = spec.options.get("columns", MICROGRID_COLUMNS)
    year_col = spec.options.get("year_col", "estimation_year")

    rows = []
    for base, tech_name in groups.items():
        wide = _read_microgrid_pair(spec.path, base)
        for _, r in wide.iterrows():
            year, power_kw = parse_value(r.get(year_col)), parse_value(r.get("nominal_power"))
            if np.isnan(year) or np.isnan(power_kw) or power_kw <= 0:
                continue  # undated or unsized: usable for neither axis of a surface
            name = tech_name or str(r.get("technology", "")).strip().lower()
            if not name or name == "nan":
                continue
            power_mw = power_kw / 1000.0
            for variable, col in columns.items():
                if col not in wide.columns:
                    continue
                rows.append({
                    "component": spec.component, "source": str(r.get("reference", "")).strip(),
                    "tech_name": name, "variant": None, "year": int(year), "est": "ctrl",
                    "label": col, "variable": variable, "value": parse_value(r[col]),
                    "unit": MICROGRID_UNITS.get(variable, ""), "capacity_mw": power_mw,
                    "notes": f"{spec.name} / {base}",
                })

    tidy = pd.DataFrame(rows)
    if tidy.empty:
        raise ValueError(f"source {spec.name!r} produced no rows -- check `groups`")
    return tidy


# The columns the surfaces read, in the units the sheets state in their own row 1.
MICROGRID_COLUMNS = {
    "capex_eur_per_kw": "CAPEX_EUR",          # inflation-adjusted, converted to EUR
    "efficiency": "efficiency",               # LHV, published as a fraction or a percent
    "opex_frac_of_capex": "OPEX",             # fixed O&M as a share of CAPEX per year
    "lifetime_years": "lifetime_years",
    "lifetime_hours": "lifetime_hours",
}

MICROGRID_UNITS = {
    "capex_eur_per_kw": "EUR/kW", "efficiency": "fraction",
    "opex_frac_of_capex": "fraction of CAPEX/yr", "lifetime_years": "years",
    "lifetime_hours": "hours",
}


def _read_microgrid_pair(path, base):
    """`<base>_actualized` and `<base>_raw` joined side by side, one row per surveyed system.

    The two sheets are row-aligned by construction (the actualized sheet is the raw sheet with
    costs restated), which is asserted on the columns they share rather than assumed.
    """
    act = _read_microgrid_sheet(path, f"{base}_actualized")
    raw = _read_microgrid_sheet(path, f"{base}_raw")
    if len(act) != len(raw):
        raise ValueError(f"{path}: {base}_actualized has {len(act)} rows but {base}_raw has "
                         f"{len(raw)} -- they are expected to align row-for-row")

    for col in ("reference", "estimation_year", "nominal_power"):
        if col not in act.columns or col not in raw.columns:
            continue
        # `nominal_power` is compared numerically, not textually: the raw sheet keeps a published
        # range verbatim ('400-30000') where the actualized sheet has already resolved it to the
        # midpoint (15200), which `parse_value` reproduces. The columns agree; their spelling
        # does not. `reference` is text and compares directly.
        left, right = act[col], raw[col]
        if col == "nominal_power":
            left, right = left.map(parse_value), right.map(parse_value)
            same = np.isclose(left, right, rtol=1e-6, equal_nan=True)
        else:
            same = (left.astype(str).str.strip() == right.astype(str).str.strip()).to_numpy()
        if not same.all():
            raise ValueError(f"{path}: {base}_actualized and {base}_raw disagree on {col!r} in "
                             f"{(~same).sum()} row(s) -- they are no longer row-aligned")

    # `act` comes first, so where both sheets carry a column the actualized (inflation-adjusted,
    # EUR-converted, ranges-resolved) version is the one kept.
    merged = pd.concat([act, raw], axis=1)
    return merged.loc[:, ~merged.columns.duplicated()]


def _read_microgrid_sheet(path, sheet_name):
    """One microgrid sheet: row 0 names the columns, row 1 states their units, data from row 2.

    Both sheet families carry unnamed trailing columns (a learning-curve index table parked to
    the right of the data); those are dropped.
    """
    sheet = pd.read_excel(path, sheet_name=sheet_name, header=None)
    names = [str(c).strip() for c in sheet.iloc[0]]
    keep = [i for i, name in enumerate(names) if name and name.lower() != "nan"]
    body = sheet.iloc[2:, keep].copy()
    body.columns = [names[i] for i in keep]
    return body.reset_index(drop=True)
