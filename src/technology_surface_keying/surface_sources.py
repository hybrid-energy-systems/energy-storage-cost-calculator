"""Published datasheets -> the one observation table every surface is built from.

`surface_notebooks/surface_data_management.ipynb` calls `build_observations()` and writes the result to
`data/technology_datasheets/surface_observations.csv`. The four surfaces read that CSV with
`read_observations(component)` and never open a workbook themselves, the same way `src/loader.py`
reads the scenario CSV rather than the spreadsheets behind it.

One row per (source, component, technology, study, year) system. `source` is the datasheet the
row was read from, `component` is Battery / Electrolyzer / Fuel Cell / Hydrogen Storage, and
`study` is the publication the row cites -- a GNESTE study, a surveyed publication, an ENS.DK
catalogue. It is the fixed effect in every pooled fit, so one publication's characteristic price
level cannot leak into a shared slope. The remaining columns
are the size axes and the canonical variables the surfaces interpolate, all in EUR, MW, MWh, hours
and fractions.

Adding a source means writing one builder here and re-running the notebook.
"""

from __future__ import annotations

import re

import numpy as np
import pandas as pd

DATA_DIR = "data/technology_datasheets"
OBSERVATIONS_PATH = f"{DATA_DIR}/surface_observations.csv"

# `source` is the datasheet's own file name, so every row says which workbook it came from.
GNESTE = "GNESTE_Battery_Storage.xlsx"
ENSDK_STORAGE = "technology_datasheet_for_energy_storage.xlsx"
ENSDK_ELDH = "technology_data_for_el_and_dh.xlsx"
ENSDK_FUELS = "data_sheets_for_renewable_fuels_14.xlsx"
MICROGRID = "techno_economic_data_mictogrids.xlsx"

KEY_COLUMNS = ["source", "component", "technology", "study", "year"]
SIZE_COLUMNS = ["charge_mw", "discharge_mw", "storage_capacity_mwh", "duration_hr"]
VALUE_COLUMNS = ["capex_per_mw", "capex_per_mwh", "capex_pcs_per_mw", "capex_energy_per_mwh",
                 "fixed_om_per_mw_annual", "fixed_om_per_mwh_annual", "var_om_per_mwh",
                 "var_om_per_mwh_annual", "charge_efficiency", "discharge_efficiency",
                 "roundtrip_efficiency", "lifetime_years"]
COLUMNS = KEY_COLUMNS + SIZE_COLUMNS + VALUE_COLUMNS

CITATIONS = {
    GNESTE: "Imperial College GNESTE meta-database, CC-BY-4.0",
    ENSDK_STORAGE:
        "https://ens.dk/en/analyses-and-statistics/technology-data-energy-storage",
    ENSDK_ELDH:
        "https://ens.dk/en/analyses-and-statistics/technology-data-generation-electricity-and-district-heating",
    ENSDK_FUELS:
        "https://ens.dk/en/analyses-and-statistics/technology-data-renewable-fuels",
    MICROGRID: "https://zenodo.org/records/12784516",
}


# The publication each ENS.DK datasheet is. Its sheet names are chapters, not studies -- they just
# repeat the technology -- and a catalogue is one publication, so every row of one cites the same
# work. Titles as the Danish Energy Agency publishes them (see CITATIONS).
ENSDK_STUDIES = {
    ENSDK_STORAGE: "Danish Energy Agency, Technology Data for Energy Storage",
    ENSDK_ELDH: ("Danish Energy Agency, Technology Data for Generation of Electricity and "
                 "District Heating"),
    ENSDK_FUELS: "Danish Energy Agency, Technology Data for Renewable Fuels",
}


def path(source):
    """Where a datasheet lives."""
    return f"{DATA_DIR}/{source}"


# ----------------------------------------------------------------------------------
# The table
# ----------------------------------------------------------------------------------
def build_observations():
    """Read every source and stack the results into one observation table."""
    obs = pd.concat([battery_observations(), electrolyzer_observations(),
                     fuel_cell_observations(), hydrogen_storage_observations()],
                    ignore_index=True)
    return obs.reindex(columns=COLUMNS).sort_values(KEY_COLUMNS).reset_index(drop=True)


def write_observations(csv_path=OBSERVATIONS_PATH):
    """Build the table and write it to `csv_path`. Returns what was written."""
    obs = build_observations()
    obs.to_csv(csv_path, index=False)
    return obs


def read_observations(component=None, csv_path=OBSERVATIONS_PATH):
    """The observation table, or one component's rows -- how every surface loads its data."""
    obs = pd.read_csv(csv_path)
    if component is None:
        return obs
    rows = obs[obs["component"] == component].reset_index(drop=True)
    if rows.empty:
        raise ValueError(f"{csv_path} has no {component!r} rows; "
                         f"rerun surface_notebooks/surface_data_management.ipynb")
    return rows


# ----------------------------------------------------------------------------------
# Cell and label parsing
# ----------------------------------------------------------------------------------
def _norm(text):
    """A label with its whitespace collapsed and its case dropped, for matching."""
    return re.sub(r"\s+", " ", str(text)).strip().lower()


def _value(raw):
    """A datasheet cell as a float. Placeholders and text read as NaN, 'a-b' as its midpoint."""
    if isinstance(raw, (int, float, np.number)):
        return float(raw)
    text = str(raw).strip().replace(",", "")
    try:
        return float(text)
    except ValueError:
        pass
    match = re.fullmatch(r"(-?[\d.]+)\s*-\s*(-?[\d.]+)", text)
    return (float(match.group(1)) + float(match.group(2))) / 2 if match else np.nan


def _mean(values):
    """The mean of the values that are not NaN, NaN if there are none."""
    present = [v for v in values if not np.isnan(v)]
    return float(np.mean(present)) if present else np.nan


# ----------------------------------------------------------------------------------
# Reader: the Danish Energy Agency catalogue layout
# ----------------------------------------------------------------------------------
def _ensdk_frame(source, sheets, labels):
    """ENS.DK datasheets -> one row per (sheet, year), one column per canonical variable.

    Every ENS.DK sheet shares one layout: row 1 holds the years, row 2 the estimate band, column B
    the row labels and column C onward the values. Only the control estimate is read -- the
    Lower/Upper bands cover two years at most and are no bound on the trajectory between them.

    `sheets` maps a sheet name to the technology it describes; `labels` maps a canonical variable
    to the label prefixes the catalogues write it under, since they append units and stray spaces
    differently from sheet to sheet.
    """
    rows = []
    for sheet_name, technology in sheets.items():
        sheet = pd.read_excel(path(source), sheet_name=sheet_name, header=None)
        years, ests = sheet.iloc[_ensdk_row(sheet, "year")], sheet.iloc[_ensdk_row(sheet, "est")]
        matched = _ensdk_label_rows(sheet, labels)
        for col in range(2, sheet.shape[1]):
            year = _value(years.iloc[col])
            if np.isnan(year) or _norm(ests.iloc[col]).replace("crtl", "ctrl") != "ctrl":
                continue
            rows.append({"study": ENSDK_STUDIES[source], "technology": technology,
                         "year": int(year),
                         **{name: _mean([_value(sheet.iloc[i, col]) for i in idx])
                            for name, idx in matched.items()}})

    frame = pd.DataFrame(rows)
    stale = [name for name in labels if name not in frame.columns or frame[name].isna().all()]
    if stale:
        raise ValueError(f"{source}: no row matched {stale}; the label prefixes are stale")
    return frame


def _ensdk_row(sheet, name):
    """The index of the 'year' / 'est' header row, which column A names."""
    for idx in range(6):
        if _norm(sheet.iloc[idx, 0]) == name:
            return idx
    raise ValueError(f"no {name!r} row in the first 6 rows; this is not an ENS.DK datasheet")


def _ensdk_label_rows(sheet, labels):
    """{canonical variable: [row indices whose label starts with one of its prefixes]}."""
    matched = {}
    for idx in range(4, len(sheet)):
        label = _norm(sheet.iloc[idx, 1])
        for name, prefixes in labels.items():
            if any(label.startswith(_norm(prefix)) for prefix in prefixes):
                matched.setdefault(name, []).append(idx)
    return matched


# ----------------------------------------------------------------------------------
# Battery: GNESTE's pooled studies + ENS.DK's published cost split
# ----------------------------------------------------------------------------------
GNESTE_YEARS = [2014, 2015, 2016, 2017, 2018, 2019, 2020, 2021, 2022, 2023, 2024, 2025,
                2030, 2040, 2050]
USD_TO_EUR = 0.925          # approx. 2023 average ECB rate -- GNESTE reports everything in USD
DEFAULT_DURATION_HR = 4.0   # the duration a per-energy cost is converted at when none is stated

GNESTE_VARIABLES = {"Capital Cost": "capex_per_mw", "Fixed O&M": "fixed_om_per_mw_annual",
                    "Variable O&M": "var_om_per_mwh", "Efficiency": "roundtrip_efficiency",
                    "Lifetime": "lifetime_years"}
# Unit -> factor onto the canonical basis. Per-energy units additionally multiply by the duration.
GNESTE_PER_POWER = {"USD/kW": 1000.0, "USD/kW/yr": 1000.0, "USD/MWh": 1.0}
GNESTE_PER_ENERGY = {"USD/kWh": 1000.0, "USD/kWh/yr": 1000.0}

# ENS.DK's three battery sheets. They supply the per-year split of specific investment into a
# duration-independent PCS component and a duration-dependent energy component -- the structural
# form the battery surface's duration axis takes -- plus their published lifetime and round-trip
# efficiency. GNESTE transcribes the same catalogue (as its "Danish Energy Agency, 2024" study),
# but files the lithium sheet under generic Lithium-ion when its own header names a Samsung SDI NMC
# product, and dates its 2020 lifetime column as 2025. Reading the catalogue here instead fixes
# both, so `battery_observations` drops GNESTE's copy rather than counting it twice.
ENSDK_BATTERY_SHEETS = {"180 Lithium Ion Battery": "Lithium-ion NMC",
                        "181 Vanadium Redox Flow Battery": "Vanadium Redox-flow",
                        "182 Na-S Battery": "Sodium-sulphur"}

ENSDK_BATTERY_LABELS = {
    "storage_capacity_mwh": ["Energy storage capacity for one unit"],
    "discharge_mw": ["Output capacity for one unit"],
    "capex_per_mwh": ["Specific investment"],
    "capex_energy_per_mwh": ["- energy component"],
    "capex_pcs_per_mw": ["- capacity component"],
    "capex_other_per_mwh": ["- other project costs"],
    "lifetime_years": ["Technical lifetime"],
    # AC includes the power electronics and is 2-4% below DC (the lithium sheet's note C). Only
    # that sheet publishes both; the other two publish DC alone. AC is taken where it exists, since
    # a grid-connected battery is what the model builds and what the other studies measure.
    "roundtrip_efficiency_ac": ["Round trip efficiency [%] AC"],
    "roundtrip_efficiency_dc": ["Round trip efficiency [%] DC", "Round trip efficiency - DC"],
}


def battery_observations():
    """GNESTE's pooled studies, the Zenodo survey's lithium systems, and ENS.DK's cost split.

    GNESTE reports every cost in USD, on its own inflation basis, and on either a per-power or a
    per-energy unit; all of them are converted to EUR per MW (per MWh for Variable O&M) using each
    row's own duration where it states one. Its `Source` -- the study a row was taken from -- is
    the `study` the fits give its own intercept to. Its transcription of the ENS.DK catalogue is
    dropped: that catalogue is read from the workbook itself, just below.
    """
    raw = pd.read_excel(path(GNESTE), sheet_name="Data", header=0)
    id_vars = [c for c in raw.columns if c not in GNESTE_YEARS]
    long = (raw.melt(id_vars=id_vars, value_vars=GNESTE_YEARS, var_name="year", value_name="value")
            .dropna(subset=["value"])
            .rename(columns={"Category": "technology", "Variable": "variable"}))
    long["year"] = long["year"].astype(int)

    # GNESTE transcribes the ENS.DK energy-storage catalogue, which `_ensdk_battery_components`
    # reads directly and correctly; its copy is dropped so the publication is counted once.
    long = long[~long["Source"].str.contains("Danish Energy Agency", na=False)]

    # A zero cost is a gap in the sheet, not a free battery.
    is_cost = long["variable"].isin(["Capital Cost", "Fixed O&M", "Variable O&M"])
    long = long[~(is_cost & (long["value"] == 0))].copy()
    is_cost = is_cost[long.index]
    # Efficiency is reported both as a percent and as a fraction.
    percent = (long["variable"] == "Efficiency") & (long["value"] > 1)
    long.loc[percent, "value"] = long.loc[percent, "value"] / 100.0

    long["duration_hr"] = long["Energy/Power Ratio"]
    duration = long["duration_hr"].fillna(DEFAULT_DURATION_HR)
    inflation = long["Currency"].map(_gneste_inflation)
    factor = long["Unit"].map(GNESTE_PER_POWER).fillna(long["Unit"].map(GNESTE_PER_ENERGY) * duration)

    long["charge_mw"] = long["Notes"].map(_gneste_power_mw)
    long["column"] = long["variable"].map(GNESTE_VARIABLES)
    long["converted"] = np.where(is_cost, long["value"] * inflation * USD_TO_EUR * factor,
                                 long["value"])
    long = long.dropna(subset=["column", "converted"])

    # One row per system a study measured: `Notes` and `Country` name it, and both are dropped
    # afterwards -- the size columns are what the fits actually read off a row.
    keys = ["Source", "technology", "Notes", "Country", "year", "charge_mw", "duration_hr"]
    wide = (long.groupby(keys + ["column"], dropna=False)["converted"].mean()
            .unstack("column").reset_index()
            .rename(columns={"Source": "study"}).drop(columns=["Notes", "Country"]))
    wide.columns.name = None
    wide["source"] = GNESTE
    wide["component"] = "Battery"
    wide["discharge_mw"] = wide["charge_mw"]
    wide["storage_capacity_mwh"] = wide["charge_mw"] * wide["duration_hr"]
    return pd.concat([wide, _ensdk_battery_components(), _microgrid_batteries()],
                     ignore_index=True)


def gneste_unit_check():
    """PNNL reports the same systems in both USD/kW and USD/kWh; converted to a per-MW basis the
    two must agree, or the unit handling above is broken. One row per dual-reported system."""
    raw = pd.read_excel(path(GNESTE), sheet_name="Data", header=0)
    rows = raw[raw["Variable"] == "Capital Cost"].copy()
    rows["factor"] = np.where(rows["Unit"] == "USD/kW", 1000.0,
                              1000.0 * rows["Energy/Power Ratio"].fillna(DEFAULT_DURATION_HR))
    out = []
    for (tech, source, notes), group in rows.groupby(["Category", "Source", "Notes"]):
        if group["Unit"].nunique() != 2:
            continue
        per_mw = {unit: (sub[GNESTE_YEARS].astype(float).mean(axis=1) * sub["factor"]).mean()
                  for unit, sub in group.groupby("Unit")}
        out.append({"technology": tech, "source": source, "system": notes,
                    "per_mw_from_usd_per_kw": per_mw["USD/kW"],
                    "per_mw_from_usd_per_kwh": per_mw["USD/kWh"],
                    "ratio": per_mw["USD/kWh"] / per_mw["USD/kW"]})
    return pd.DataFrame(out)


# The survey's lithium sheets state the chemistry of every system, which is what makes them worth
# reading: GNESTE's own lithium rows are 93% unlabelled, so LFP and NMC otherwise rest on two
# studies each. Like its fuel-cell sheets, the survey carries a real size axis but stops at 2023.
MICROGRID_BATTERY_CHEMISTRIES = {"LFP": "Lithium-ion LFP", "NMC": "Lithium-ion NMC"}


def _microgrid_batteries():
    """The Zenodo survey's Li_BESS sheets: one surveyed lithium system per row.

    `CAPEX_EUR` is the inflation-adjusted total, published per kWh of storage, so a stated duration
    is what puts it on the per-MW basis the battery fits use. Rows without one are dropped rather
    than converted at an assumed duration -- 92% of the survey states it, so there is nothing to
    gain by inventing the rest.

    Fixed O&M is taken only where a publication states it. Unlike the fuel-cell sheets there is no
    3%-of-capex default here: GNESTE already supplies real Fixed O&M evidence, and filling 200-odd
    rows with an assumed figure would swamp it.
    """
    wide = _microgrid_pair("Li_BESS")
    studies = _microgrid_studies()

    duration = wide["energy_to_power_ratio"].map(_value)
    power_kw = wide["nominal_power"].map(_value)
    capex_per_mwh = wide["CAPEX_EUR"].map(_value) * 1000.0        # EUR/kWh -> EUR/MWh
    opex = wide["OPEX"].map(_value).to_numpy(dtype=float)
    opex = np.where(opex > 1.0, opex / 100.0, opex)               # stated either way
    efficiency = wide["round_trip_efficiency"].map(_value)
    capex_per_mw = capex_per_mwh * duration

    frame = pd.DataFrame({
        "source": MICROGRID, "component": "Battery",
        "technology": wide["technology"].astype(str).str.strip().map(MICROGRID_BATTERY_CHEMISTRIES),
        "study": wide["reference"].astype(str).str.strip().map(studies),
        "year": wide["estimation_year"].map(_value),
        "charge_mw": power_kw / 1000.0, "discharge_mw": power_kw / 1000.0,
        "storage_capacity_mwh": wide["nominal_capacity"].map(_value) / 1000.0,
        "duration_hr": duration,
        "capex_per_mw": capex_per_mw, "capex_per_mwh": capex_per_mwh,
        "fixed_om_per_mw_annual": opex * capex_per_mw,
        "roundtrip_efficiency": np.where(efficiency > 1.0, efficiency / 100.0, efficiency),
        "lifetime_years": wide["lifetime_years"].map(_value),
    })
    if frame["study"].isna().any():
        raise ValueError(f"{MICROGRID}: reference numbers with no entry on the References sheet")
    frame = frame[frame["technology"].notna() & frame["year"].notna() & duration.notna()]
    frame["year"] = frame["year"].astype(int)
    return frame.reset_index(drop=True)


def _gneste_inflation(currency):
    """GNESTE carries each value's inflation factor inside its `Currency` string ('... = 1.09')."""
    match = re.search(r"=\s*([\d.]+)", str(currency))
    return float(match.group(1)) if match else 1.0


def _gneste_power_mw(notes):
    """The system size GNESTE states in free text ('100 MW / 400 MWh' -> 100.0)."""
    match = re.search(r"(\d+(?:\.\d+)?)\s*MW(?!h)", str(notes), re.IGNORECASE)
    return float(match.group(1)) if match else np.nan


def _ensdk_battery_components():
    """ENS.DK's specific investment, split into its PCS (per MW) and energy (per MWh) parts.

    The two are checked against the sheet's own published total at its own reference duration.
    `- other project costs` is duration-dependent, so it belongs with the energy component.
    """
    frame = _ensdk_frame(ENSDK_STORAGE, ENSDK_BATTERY_SHEETS, ENSDK_BATTERY_LABELS)
    frame["duration_hr"] = frame["storage_capacity_mwh"] / frame["discharge_mw"]
    frame["capex_energy_per_mwh"] += frame["capex_other_per_mwh"].fillna(0.0)
    frame["roundtrip_efficiency"] = (frame["roundtrip_efficiency_ac"]
                                     .fillna(frame["roundtrip_efficiency_dc"]) / 100.0)

    total = frame["capex_energy_per_mwh"] + frame["capex_pcs_per_mw"] / frame["duration_hr"]
    if not np.allclose(total, frame["capex_per_mwh"], rtol=0.03):
        raise ValueError("ENS.DK battery components no longer reproduce the published total")

    for column in ("capex_per_mwh", "capex_energy_per_mwh", "capex_pcs_per_mw"):
        frame[column] *= 1e6      # MEUR -> EUR
    frame["source"] = ENSDK_STORAGE
    frame["component"] = "Battery"
    frame["charge_mw"] = frame["discharge_mw"]
    return frame.drop(columns=["capex_other_per_mwh", "roundtrip_efficiency_ac",
                               "roundtrip_efficiency_dc"])


# ----------------------------------------------------------------------------------
# Electrolyzer: ENS.DK's renewable-fuels datasheets
# ----------------------------------------------------------------------------------
# Three families, three published sizes each -- a genuine (year, capacity) grid. Each sheet is one
# grid node; the node's capacity is the plant size the sheet itself publishes.
ENSDK_ELECTROLYSER_SHEETS = {
    "1.1 AEC 10 MW": "aec", "1.1 AEC 100 MW": "aec",
    "1.1 AEC 1 GW ": "aec",                  # the trailing space is the workbook's own
    "1.1 PEMEC 10 MW": "pemec", "1.1 PEMEC 100 MW": "pemec", "1.1 PEMEC 1 GW": "pemec",
    "1.1 SOEC 1 MW": "soec", "1.1 SOEC 10 MW": "soec", "1.1 SOEC 100 MW": "soec",
}

# The SOEC sheets write "total input" where the AEC/PEMEC sheets write "total input_e", and the
# AEC 10 MW sheet alone says "Technical lifetime of plant".
ENSDK_ELECTROLYSER_LABELS = {
    "charge_mw": ["Typical total plant size [MW input_e]", "Typical total plant size [MW input]"],
    "specific_investment_eur_per_kw": ["Specific investment [€/kW of total input_e]",
                                       "Specific investment [€/kW of total input]"],
    "hydrogen_output_pct": ["Hydrogen Output (% total input_e", "Hydrogen Output (% total input"],
    "fixed_om_pct_of_capex": ["Fixed O&M [% of specific investment/year]"],
    "lifetime_years": ["Technical lifetime [years]", "Technical lifetime of plant [years]"],
}


def electrolyzer_observations():
    """ENS.DK's electrolyser datasheets: one published plant per (grid node, year).

    Fixed O&M is published as a share of the specific investment per year, and the hydrogen output
    as a percent of the electricity in, which is the charge efficiency.
    """
    frame = _ensdk_frame(ENSDK_FUELS, ENSDK_ELECTROLYSER_SHEETS, ENSDK_ELECTROLYSER_LABELS)
    capex_per_mw = frame["specific_investment_eur_per_kw"] * 1000.0
    return pd.DataFrame({
        "source": ENSDK_FUELS, "component": "Electrolyzer",
        "technology": frame["technology"], "study": frame["study"], "year": frame["year"],
        "charge_mw": frame["charge_mw"], "capex_per_mw": capex_per_mw,
        "fixed_om_per_mw_annual": frame["fixed_om_pct_of_capex"] / 100.0 * capex_per_mw,
        "charge_efficiency": frame["hydrogen_output_pct"] / 100.0,
        "lifetime_years": frame["lifetime_years"],
    })


# ----------------------------------------------------------------------------------
# Fuel Cell: the Zenodo microgrid survey + ENS.DK's LT-PEMFC datasheet
# ----------------------------------------------------------------------------------
# The survey carries the size axis (1 kW to 100 MW, most publications reporting several sizes
# themselves) but stops at 2023; the ENS.DK sheet runs to 2050 but grows its own reference unit as
# it goes. Fitted together, each supplies exactly what the other cannot.
MICROGRID_FUEL_CELL_GROUPS = {"PEMFC": "pemfc", "SOFC": "sofc", "other_FC": None}
MICROGRID_CAPACITY_FACTOR = 0.25   # converts a stack life in operating hours to calendar years
MICROGRID_OPEX_FRACTION = 0.03     # fixed O&M as a share of capex where a system states none

# Only the LT-PEMFC sheet is read from the electricity & district-heating catalogue: its other
# fuel-cell sheet, "11 SOFC-CHP", is a biogas-fired plant, not the hydrogen fuel cell modelled here.
ENSDK_FUEL_CELL_SHEETS = {"12 LT-PEMFC CHP": "pemfc"}

ENSDK_FUEL_CELL_LABELS = {
    "capex_meur_per_mw": ["Nominal investment (*total) [MEUR/MW_e]"],
    "discharge_mw": ["Generating capacity for one unit [MW_e]"],
    "fixed_om_per_mw_annual": ["Fixed O&M (*total) [EUR/MW_e/y]"],
    "discharge_efficiency": ["Electrical efficiency (net, annual average)"],
    "lifetime_years": ["Technical lifetime [years]"],
}


def fuel_cell_observations():
    """Both fuel-cell sources on one schema."""
    return pd.concat([_microgrid_fuel_cells(), _ensdk_fuel_cells()], ignore_index=True)


def _microgrid_fuel_cells():
    """The Zenodo survey: one surveyed system per row, dated by the year its estimate describes.

    `study` is the publication a system was reported in, so a pooled fit can give each its own
    intercept. Two assumptions fill what a publication leaves out, both in the survey's own terms:
    fixed O&M at 3% of capex per year, and a stack life in operating hours read as calendar years
    at a 25% capacity factor.
    """
    studies = _microgrid_studies()
    frames = []
    for base, technology in MICROGRID_FUEL_CELL_GROUPS.items():
        wide = _microgrid_pair(base)
        capex_per_mw = wide["CAPEX_EUR"].map(_value) * 1000.0        # EUR/kW -> EUR/MW
        efficiency = wide["efficiency"].map(_value)
        opex = wide["OPEX"].map(_value).to_numpy(dtype=float)
        opex = np.where(opex > 1.0, opex / 100.0, opex)              # stated either way
        opex = np.where(np.isfinite(opex) & (opex > 0), opex, MICROGRID_OPEX_FRACTION)
        life_hours = wide["lifetime_hours"].map(_value)

        frame = pd.DataFrame({
            "source": MICROGRID, "component": "Fuel Cell",
            "technology": (technology if technology
                           else wide["technology"].astype(str).str.strip().str.lower()),
            "study": wide["reference"].astype(str).str.strip().map(studies),
            "year": wide["estimation_year"].map(_value),
            "discharge_mw": wide["nominal_power"].map(_value) / 1000.0,
            "capex_per_mw": capex_per_mw, "fixed_om_per_mw_annual": opex * capex_per_mw,
            "discharge_efficiency": np.where(efficiency > 1.0, efficiency / 100.0, efficiency),
            "lifetime_years": wide["lifetime_years"].map(_value).fillna(
                life_hours / 8760.0 / MICROGRID_CAPACITY_FACTOR),
        })
        # Undated or unsized rows sit on neither axis of a surface.
        frames.append(frame[frame["year"].notna() & (frame["discharge_mw"] > 0)])

    frame = pd.concat(frames, ignore_index=True)
    if frame["study"].isna().any():
        raise ValueError(f"{MICROGRID}: reference numbers with no entry on the References sheet")
    frame["year"] = frame["year"].astype(int)
    return frame[frame["technology"].str.len() > 0].reset_index(drop=True)


def _microgrid_studies():
    """{'[22]': 'IEA, 2015', ...} -- the survey's data sheets cite their sources by number only.

    The workbook's own `References` sheet holds the bibliography those numbers index, so the
    numbers are resolved to first author and year here. Two publications by the same author in the
    same year are suffixed a, b, c in reference order, the convention GNESTE uses -- `study` is a
    fixed effect, so two publications must never share a label.
    """
    sheet = pd.read_excel(path(MICROGRID), sheet_name="References", header=None)
    refs = sheet[sheet[0].astype(str).str.match(r"\[\d+\]", na=False)]

    by_author_year = {}
    for number, citation in sorted(zip(refs[0].astype(str).str.strip(), refs[2]),
                                   key=lambda r: int(r[0].strip("[]"))):
        text = re.sub(r"\s+", " ", str(citation)).strip()
        years = re.findall(r"(?:19|20)\d{2}", text)
        # "S.M. Saba, M. Müller, ..." -> Saba; "IRENA, ..." -> IRENA
        author = re.sub(r"^(?:[A-Z]\.\s*)+", "", text.split(",")[0]).strip()
        by_author_year.setdefault((author, years[-1] if years else ""), []).append(number)

    studies = {}
    for (author, year), numbers in by_author_year.items():
        for i, number in enumerate(numbers):
            suffix = chr(ord("a") + i) if len(numbers) > 1 else ""
            studies[number] = f"{author}, {year}{suffix}" if year else f"{author}{suffix}"
    return studies


def _microgrid_pair(base):
    """`<base>_actualized` and `<base>_raw` side by side, one row per surveyed system.

    The actualized sheet is the raw sheet with its costs inflation-adjusted, converted to EUR and
    its published ranges resolved, so the two align row for row -- asserted on `reference`, which
    both spell identically. It comes first, so its version of a shared column is the one kept.
    """
    act, raw = _microgrid_sheet(f"{base}_actualized"), _microgrid_sheet(f"{base}_raw")
    if len(act) != len(raw) or not (act["reference"].astype(str).str.strip()
                                    == raw["reference"].astype(str).str.strip()).all():
        raise ValueError(f"{base}_actualized and {base}_raw are no longer row-aligned")
    merged = pd.concat([act, raw], axis=1)
    return merged.loc[:, ~merged.columns.duplicated()]


def _microgrid_sheet(sheet_name):
    """One survey sheet: row 0 names the columns, row 1 states their units, data from row 2.

    Both sheet families carry unnamed trailing columns (a learning-curve table parked to the right
    of the data); those are dropped.
    """
    sheet = pd.read_excel(path(MICROGRID), sheet_name=sheet_name, header=None)
    names = [str(c).strip() for c in sheet.iloc[0]]
    keep = [i for i, name in enumerate(names) if name and name.lower() != "nan"]
    body = sheet.iloc[2:, keep].copy()
    body.columns = [names[i] for i in keep]
    return body.reset_index(drop=True)


def _ensdk_fuel_cells():
    """ENS.DK's LT-PEMFC datasheet: one published reference system per year."""
    frame = _ensdk_frame(ENSDK_ELDH, ENSDK_FUEL_CELL_SHEETS, ENSDK_FUEL_CELL_LABELS)
    out = pd.DataFrame({
        "source": ENSDK_ELDH, "component": "Fuel Cell",
        "technology": frame["technology"], "study": frame["study"], "year": frame["year"],
        "discharge_mw": frame["discharge_mw"],
        "capex_per_mw": frame["capex_meur_per_mw"] * 1e6,
        "fixed_om_per_mw_annual": frame["fixed_om_per_mw_annual"],
        "discharge_efficiency": frame["discharge_efficiency"],
        "lifetime_years": frame["lifetime_years"],
    })
    # The catalogue writes an unpublished cost as 0; a zero-cost fuel cell is a gap, not a free one.
    for column in ("capex_per_mw", "fixed_om_per_mw_annual"):
        out.loc[out[column] <= 0, column] = np.nan
    return out


# ----------------------------------------------------------------------------------
# Hydrogen Storage: ENS.DK's energy-storage catalogue
# ----------------------------------------------------------------------------------
ENSDK_H2_SHEETS = {"151a Hydrogen Storage - Tanks": "Compressed H2 tanks",
                   "151b Hydrogen Storage - LOHC": "LOHC",
                   "151c Hydrogen Storage - Caverns": "Caverns"}

ENSDK_H2_LABELS = {
    "capex_per_mwh_meur": ["Specific investment"],
    "storage_capacity_mwh": ["Energy storage capacity for one unit"],
    "charge_mw": ["Input capacity for one unit"],
    "discharge_mw": ["Output capacity for one unit"],
    "roundtrip_efficiency": ["Round trip efficiency"],
    "charge_efficiency": ["- Charge efficiency"],
    "discharge_efficiency": ["- Discharge efficiency"],
    "fixed_om_per_mwh_annual": ["Fixed O&M"],
    "var_om_per_mwh_annual": ["Variable O&M"],
    "lifetime_years": ["Technical lifetime"],
}

# ENS.DK states the O&M rows of its three hydrogen sheets on inconsistent units under one shared
# label. Two corrections are folded in here:
#   * the label's "/MW" is wrong on all three sheets -- the figure is per MWh of storage capacity.
#     Read per MW, the tanks sheet's 531.7 against its published 0.09 MW input would be 48 EUR/year
#     to run a whole 16.7 MWh system.
#   * the tanks sheet states it in EUR; LOHC and caverns state it in MEUR, a factor 1e6 apart.
# On a common EUR-per-MWh-of-storage basis all three reproduce their own sheet's stated intent
# (LOHC note G, 4% of investment -> 4.25%; caverns note G -> 2.13%; tanks -> 1.11%).
ENSDK_H2_OM_SCALE = {"Compressed H2 tanks": 1.0, "LOHC": 1e6, "Caverns": 1e6}


def hydrogen_storage_observations():
    """ENS.DK's three hydrogen stores: one published reference system per (technology, year).

    Variable O&M is an annual charge on the store's size rather than a rate on throughput (LOHC
    note H, "1% of CAPEX"), hence `var_om_per_mwh_annual`; where a sheet publishes none there is
    no variable cost, which is what its '-' means.
    """
    frame = _ensdk_frame(ENSDK_STORAGE, ENSDK_H2_SHEETS, ENSDK_H2_LABELS)
    scale = frame["technology"].map(ENSDK_H2_OM_SCALE)
    return pd.DataFrame({
        "source": ENSDK_STORAGE, "component": "Hydrogen Storage",
        "technology": frame["technology"], "study": frame["study"], "year": frame["year"],
        "charge_mw": frame["charge_mw"], "discharge_mw": frame["discharge_mw"],
        "storage_capacity_mwh": frame["storage_capacity_mwh"],
        "capex_per_mwh": frame["capex_per_mwh_meur"] * 1e6,
        "fixed_om_per_mwh_annual": frame["fixed_om_per_mwh_annual"] * scale,
        "var_om_per_mwh_annual": (frame["var_om_per_mwh_annual"] * scale).fillna(0.0),
        "charge_efficiency": frame["charge_efficiency"],
        "discharge_efficiency": frame["discharge_efficiency"],
        "roundtrip_efficiency": frame["roundtrip_efficiency"],
        "lifetime_years": frame["lifetime_years"],
    })
