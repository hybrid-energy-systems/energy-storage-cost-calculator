"""Keying: turn a scenario into the `tech_data` dict `src/model.py` consumes.

Every component is priced by its own keyed surface -- there is no database path:

| component | surface | keyed at |
|---|---|---|
| Battery | `battery_surface.py` | (year, storage_capacity_mwh, duration_hr) |
| Electrolyzer | `electrolyzer_surface.py` | (year, charge_mw) |
| Fuel Cell | `fuel_cell_surface.py` | (year, discharge_mw) |
| Hydrogen Storage | `hydrogen_storage_surface.py` | (year, storage_capacity_mwh) |

Each of those modules owns one technology: its fits, its heatmaps and its `key_from_config`. This
module owns what is not specific to a technology:

- `capacity_targets` -- the single place a component's size and year are decided, from
  `config.yaml`'s `keys:` block: one shared `year`, and `capacity_pct` x the scenario's max solar.
- `build_tech_data` -- key every configured technology and assemble `tech_data`, plus a `report`.
- `print_keying_summary` -- show the resolved keys and the parameters they returned.
- `surface_settings` -- validate the `surfaces:` block of `config.yaml`.
- `export_surface_tables` -- the surfaces as Excel tables, one sheet per (technology, year).

    tech_data, report = build_tech_data(config, technologies_to_optimize,
                                        scenario_year=2030, max_solar_mw=20.64)

All four surfaces read `data/technology_datasheets/surface_observations.csv`, which
`surface_notebooks/surface_data_management.ipynb` builds from the published datasheets.
"""

from __future__ import annotations

import importlib
import re
from dataclasses import dataclass, field

import numpy as np
import pandas as pd


# ----------------------------------------------------------------------------------
# The component registry
# ----------------------------------------------------------------------------------
@dataclass(frozen=True)
class ComponentSpec:
    """How one component reaches its surface. Adding a component means adding an entry to
    `COMPONENT_SPECS` -- nothing else in this module is component-aware."""

    component: str
    module_name: str          # under src/technology_surface_keying/
    surface_class: str
    capacity_field: str       # the key field carrying this component's size
    unit: str
    settings: dict = field(default_factory=dict)   # configurable via config.yaml surfaces:
    extra_key_args: tuple = ()                     # settings passed through into the key
    assembly_args: tuple = ()                      # settings used only when assembling tech_data

    @property
    def module(self):
        return importlib.import_module(f"src.technology_surface_keying.{self.module_name}")


COMPONENT_SPECS = {
    "Battery": ComponentSpec(
        component="Battery", module_name="battery_surface", surface_class="BatterySurface",
        capacity_field="storage_capacity_mwh", unit="MWh",
        settings={"duration_hr": 4.0}, extra_key_args=("duration_hr",),
    ),
    "Electrolyzer": ComponentSpec(
        component="Electrolyzer", module_name="electrolyzer_surface",
        surface_class="ElectrolyzerSurface", capacity_field="charge_mw", unit="MW",
    ),
    "Fuel Cell": ComponentSpec(
        component="Fuel Cell", module_name="fuel_cell_surface", surface_class="FuelCellSurface",
        capacity_field="discharge_mw", unit="MW",
    ),
    "Hydrogen Storage": ComponentSpec(
        component="Hydrogen Storage", module_name="hydrogen_storage_surface",
        surface_class="H2StorageSurface", capacity_field="storage_capacity_mwh", unit="MWh",
        # Neither a fit parameter nor part of the key: it corrects the keyed LOHC capex once the
        # plant's H2 throughput is known, which is only true during assembly.
        settings={"lohc_scale_exponent": 0.65}, assembly_args=("lohc_scale_exponent",),
    ),
}

SURFACE_COMPONENTS = tuple(COMPONENT_SPECS)


def surface_settings(config, component):
    """The `surfaces:` block for one component, defaults filled in and values validated."""
    spec = _spec(component)
    settings = dict(spec.settings)
    configured = ((config or {}).get("surfaces") or {}).get(component) or {}
    unknown = set(configured) - set(settings)
    if unknown:
        raise ValueError(f"config surfaces.{component}: unknown setting(s) {sorted(unknown)}; "
                         f"expected any of {sorted(settings) or '(none)'}")
    settings.update(configured)

    if component == "Battery" and not float(settings["duration_hr"]) > 0:
        raise ValueError(f"config surfaces.Battery.duration_hr = {settings['duration_hr']!r}; "
                         f"must be a positive number of hours")
    if component == "Hydrogen Storage" and not 0 < float(settings["lohc_scale_exponent"]) <= 1:
        raise ValueError(
            f"config surfaces.'Hydrogen Storage'.lohc_scale_exponent = "
            f"{settings['lohc_scale_exponent']!r}; must be in (0, 1]. Typical process-plant values "
            f"are 0.6-0.7; 1.0 disables the correction and takes ENS.DK's figure as published.")
    return settings


def _spec(component):
    spec = COMPONENT_SPECS.get(component)
    if spec is None:
        raise KeyError(f"{component!r} has no surface; expected one of {list(SURFACE_COMPONENTS)}")
    return spec


# ----------------------------------------------------------------------------------
# Surfaces (cached -- fitting reads the observation table, and a heatmap keys thousands of points)
# ----------------------------------------------------------------------------------
_SURFACE_CACHE = {}


def get_surface(component, **settings):
    """The fitted surface for one component, built once per distinct settings combination.

    Only settings the surface's *constructor* takes are passed on; a setting belonging to the key
    (the battery's `duration_hr`) is not part of the cache identity, since it does not change the
    fit.
    """
    spec = _spec(component)
    passthrough = set(spec.extra_key_args) | set(spec.assembly_args)
    build_kwargs = {k: v for k, v in settings.items() if k not in passthrough}
    cache_key = (component, tuple(sorted(build_kwargs.items())))
    if cache_key not in _SURFACE_CACHE:
        surface_type = getattr(spec.module, spec.surface_class)
        _SURFACE_CACHE[cache_key] = surface_type.fit(**build_kwargs)
    return _SURFACE_CACHE[cache_key]


def clear_surface_cache():
    """Drop every cached surface -- call after rebuilding the observation table mid-session."""
    _SURFACE_CACHE.clear()


# ----------------------------------------------------------------------------------
# Where each surface is keyed: the `keys:` block
# ----------------------------------------------------------------------------------
def key_block(config):
    """`config['keys']` -- the year every surface is keyed at, and the capacity percentages."""
    return dict((config or {}).get("keys") or {})


def keyed_year(config, scenario_year=None):
    """The single projection year every surface is keyed at. One year for all four components by
    design: pricing one technology at 2030 and another at 2050 in the same run compares nothing."""
    year = key_block(config).get("year", scenario_year)
    if year is None:
        raise ValueError("no `year` in config['keys'] and no scenario_year given")
    return int(year)


def capacity_percentage(config, component):
    """The multiplier on max solar for one component, from `keys: capacity_pct: <component>`.

    Raises if it is absent: a size that silently defaults is a size nobody chose.
    """
    _spec(component)
    pct = (key_block(config).get("capacity_pct") or {}).get(component)
    if pct is None:
        raise ValueError(f"config keys.capacity_pct has no entry for {component!r}; "
                         f"expected one per component: {list(SURFACE_COMPONENTS)}")
    return float(pct)


def capacity_targets(config, max_solar_mw=None):
    """The resolved key for every component: `{component: {year, <capacity field>, capacity_pct}}`.

    The only place a component's size and year are decided, so every surface is keyed the same way.
    Returns just the year per component if `max_solar_mw` is None.
    """
    year = key_block(config).get("year")
    targets = {component: ({} if year is None else {"year": int(year)})
               for component in COMPONENT_SPECS}
    if max_solar_mw is None:
        return targets

    for component, spec in COMPONENT_SPECS.items():
        pct = capacity_percentage(config, component)
        targets[component].update({spec.capacity_field: float(max_solar_mw) * pct,
                                   "capacity_pct": pct})
    return targets


# ----------------------------------------------------------------------------------
# Assembling tech_data
# ----------------------------------------------------------------------------------
def build_tech_data(config, tech_selections, scenario_year=None, max_solar_mw=None,
                    interpolation_targets=None, verbose=True):
    """Key every configured technology on its component's surface and assemble `tech_data`.

    `tech_selections` is `config['experiment']['technologies_to_optimize']`: a mapping of component
    to a list of technology names. Every surface is keyed at `keys: year:` (else the scenario year)
    and at the capacity `capacity_targets` resolved.

    A configured technology with no surface coverage raises: there is no database fallback, so a
    technology that cannot be keyed cannot be part of the experiment.

    Returns `(tech_data, report)`; `report` has one row per technology with its surface and key.
    """
    targets = interpolation_targets if interpolation_targets is not None else capacity_targets(config, max_solar_mw)

    rows, tech_data = [], {}
    for component, selections in tech_selections.items():
        spec = _spec(component)
        settings = surface_settings(config, component)
        surface = get_surface(component, **settings)
        tech_data[component] = {}

        for tech_name in selections:
            _require_coverage(surface, tech_name, spec)
            key = _key_for(spec, surface, config, tech_name, settings, targets, scenario_year,
                           max_solar_mw)
            params = {k: v for k, v in surface.key(key).items() if k != "key"}
            tech_data[component][params.get("tech_name", tech_name)] = params
            rows.append({"component": component, "tech_name": tech_name,
                         "source": f"{spec.module_name}", "key": key.label(),
                         "note": _note(spec, settings, params)})

    _resolve_h2_store_power(tech_data)
    _scale_lohc_capex(tech_data, surface_settings(config, "Hydrogen Storage")
                      if "Hydrogen Storage" in tech_selections else None)

    report = pd.DataFrame(rows, columns=["component", "tech_name", "source", "key", "note"])
    if verbose:
        for component in tech_selections:
            n = len(tech_data.get(component, {}))
            print(f"  {component:<18} {n} technolog{'y' if n == 1 else 'ies'} keyed on "
                  f"'{COMPONENT_SPECS[component].module_name}'")
    return tech_data, report


def _resolve_h2_store_power(tech_data):
    """Give the hydrogen store the charge/discharge power its converters allow.

    The store is charged only through the electrolyzer and discharged only through the fuel cell,
    so those two define its power. That is a fact about the plant, not about the storage catalogue,
    which is why it is settled here: the first point where all four components are in hand.

    Rescaling ENS.DK's own ratio instead runs away (LOHC at 743 MWh would ask for a 3609 MW
    hydrogenation line), and tanks and caverns publish no output capacity at all. The maximum
    across each converter's technologies keeps the store's limit at or above the device's for every
    selection the optimizer could make, so the store-side constraint is inert rather than binding.

    Modifies `tech_data` in place; a no-op unless all three components are keyed.
    """
    store = tech_data.get("Hydrogen Storage")
    electrolyzers = tech_data.get("Electrolyzer")
    fuel_cells = tech_data.get("Fuel Cell")
    if not store or not electrolyzers or not fuel_cells:
        return

    # The electrolyzer limit is hydrogen out, not electricity in, so efficiency belongs in it.
    charge_mw = max(p["charge_efficiency"] * p["charge_mw"] for p in electrolyzers.values())
    discharge_mw = max(p["discharge_mw"] for p in fuel_cells.values())
    for params in store.values():
        params["charge_mw"], params["discharge_mw"] = charge_mw, discharge_mw


def _scale_lohc_capex(tech_data, settings):
    """Correct LOHC's capex for the scale ENS.DK costed it at.

    The datasheet takes its technical data from a 12 tpd plant but costs the investment at 5500 tpd
    (see LOHC_INVESTMENT_BASIS_MW), so the published figure carries economies of scale a plant this
    size cannot have. The usual process-plant rule corrects it: specific cost scales as
    (S_ref / S_plant) ** (1 - n), with the plant's size taken as its hydrogen throughput.

    `n = 1` leaves the published figure untouched. Modifies `tech_data` in place and records the
    factor as `lohc_scale_factor`.
    """
    store = tech_data.get("Hydrogen Storage") or {}
    lohc = store.get("LOHC")
    electrolyzers = tech_data.get("Electrolyzer")
    if lohc is None or not electrolyzers or not settings:
        return

    n = float(settings["lohc_scale_exponent"])
    basis_mw = COMPONENT_SPECS["Hydrogen Storage"].module.LOHC_INVESTMENT_BASIS_MW
    plant_mw = max(p["charge_efficiency"] * p["charge_mw"] for p in electrolyzers.values())
    factor = (basis_mw / plant_mw) ** (1 - n) if plant_mw > 0 else 1.0

    lohc["capex_per_mwh"] *= factor
    lohc["capex_meur"] *= factor
    lohc["lohc_scale_factor"] = factor
    lohc["lohc_scale_exponent"] = n


def _key_for(spec, surface, config, tech_name, settings, targets, scenario_year, max_solar_mw):
    """Build one key, with the capacity and year `capacity_targets` resolved taking precedence."""
    info = dict(targets.get(spec.component) or {})
    kwargs = {"max_solar_mw": max_solar_mw, "scenario_year": scenario_year,
              "year": info.get("year", scenario_year),
              spec.capacity_field: info.get(spec.capacity_field)}
    kwargs.update({name: settings[name] for name in spec.extra_key_args})
    return spec.module.key_from_config(config, tech_name, **kwargs)


def _require_coverage(surface, tech_name, spec):
    """A technology the surface does not cover cannot be part of an experiment."""
    try:
        surface.resolve_tech(tech_name)
    except KeyError as exc:
        raise ValueError(
            f"{spec.component} technology {tech_name!r} is not covered by "
            f"{spec.module_name}.py. Either drop it from experiment.technologies_to_optimize in "
            f"config.yaml, or add it to the observation table."
        ) from exc


# ----------------------------------------------------------------------------------
# Showing what was keyed
# ----------------------------------------------------------------------------------
def key_settings_frame(config, max_solar_mw=None, scenario_year=None, interpolation_targets=None):
    """One row per component: the year and size every surface will be keyed at, and where each
    number came from. This is the config's `keys:` block after resolution -- read it to check that
    a run is asking the question you meant to ask."""
    targets = interpolation_targets if interpolation_targets is not None else capacity_targets(config, max_solar_mw)

    rows = []
    for component, spec in COMPONENT_SPECS.items():
        info = dict(targets.get(component) or {})
        capacity = info.get(spec.capacity_field)
        rows.append({
            "component": component,
            "year": info.get("year", scenario_year),
            "year_source": "keys.year" if info.get("year") is not None else "scenario filename",
            "capacity": capacity,
            "unit": spec.unit,
            "capacity_pct": info.get("capacity_pct"),
            "max_solar_mw": max_solar_mw,
            "capacity_source": (f"keys.capacity_pct.{component}"
                                if info.get("capacity_pct") is not None else None),
            "surface_settings": surface_settings(config, component) or None,
        })
    return pd.DataFrame(rows)


def keyed_parameters_frame(tech_data, component=None):
    """Every parameter the surfaces returned: one row per (component, technology), one column per
    parameter. This is exactly what the model will be given.

    Pass `component` to get just that one, with the columns the other components would otherwise
    pad out with NaN dropped -- the four components have genuinely different parameter sets (a
    fuel cell has no `storage_capacity_mwh`, an electrolyzer no `discharge_mw`), so a single
    combined table is mostly holes.
    """
    rows = []
    for name, techs in (tech_data or {}).items():
        if component is not None and name != component:
            continue
        for tech_name, params in techs.items():
            row = {"component": name, "tech_name": tech_name,
                   **{k: v for k, v in params.items() if k != "key"}}
            if isinstance(row.get("year"), float):
                row["year"] = int(row["year"])   # a year is not a measurement; don't format it as one
            rows.append(row)

    frame = pd.DataFrame(rows)
    if frame.empty:
        return frame
    if component is not None:
        frame = frame.drop(columns=["component"]).dropna(axis=1, how="all")
        return frame.set_index("tech_name").sort_index()
    return frame.set_index(["component", "tech_name"]).sort_index()


def print_keying_summary(config, tech_data, report, max_solar_mw=None, scenario_year=None,
                         interpolation_targets=None, scenario_path=None, float_fmt="{:,.4g}"):
    """Print what `config.yaml` asked for, and what the surfaces returned for it.

    Four blocks: the scenario the run is built on, where each surface was keyed and why, one line
    per keyed technology with its key and caveats, and the full parameter table handed to the
    model. This is the whole input side of a run in one place.
    """
    settings = key_settings_frame(config, max_solar_mw=max_solar_mw, scenario_year=scenario_year,
                                  interpolation_targets=interpolation_targets)

    width = 100
    if scenario_path is not None or max_solar_mw is not None:
        print("=" * width)
        print("SCENARIO")
        print("=" * width)
        if scenario_path is not None:
            print(f"  {'file':<14} {scenario_path}")
        if scenario_year is not None:
            print(f"  {'year':<14} {scenario_year}   (config keys.year -- every surface is keyed here)")
        if max_solar_mw is not None:
            print(f"  {'max solar':<14} {max_solar_mw:,.3f} MW   (peak hourly generation; every "
                  f"capacity below is a multiple of it)")
        print()

    print("=" * width)
    print("KEYS RESOLVED FROM config.yaml")
    print("=" * width)
    for _, r in settings.iterrows():
        if r["component"] not in (tech_data or {}):
            continue
        pct = f"{r['capacity_pct']:g} x max solar" if r["capacity_pct"] is not None else "absolute"
        extra = f"   {r['surface_settings']}" if r["surface_settings"] else ""
        print(f"  {r['component']:<18} year {int(r['year']):<6} "
              f"{r['capacity']:>12,.4g} {r['unit']:<4}  ({pct})")
        print(f"  {'':<18} from {r['year_source']} / {r['capacity_source']}{extra}")

    print("\n" + "=" * width)
    print("TECHNOLOGIES KEYED")
    print("=" * width)
    for _, r in report.iterrows():
        note = f"   [{r['note']}]" if r["note"] else ""
        print(f"  {r['component']:<18} {r['tech_name']:<22} {r['key']}{note}")

    print("\n" + "=" * width)
    print("PARAMETERS RETURNED BY THE SURFACES  (this is what the model is given)")
    print("=" * width)
    with pd.option_context("display.max_columns", None, "display.width", 220,
                           "display.float_format", float_fmt.format):
        for component in tech_data or {}:
            print(f"\n-- {component} --")
            print(keyed_parameters_frame(tech_data, component=component).to_string())

    return keyed_parameters_frame(tech_data)


# ----------------------------------------------------------------------------------
# Exporting the surfaces as tables
# ----------------------------------------------------------------------------------
# The heatmaps evaluate one key per pixel; these evaluate one key per row, on a regular size grid,
# so the same surface can be read as numbers instead of colour. (start, stop, step) per component,
# in that component's own unit.
#
# Each range covers the sizes the plant itself can ask for -- `keys.capacity_pct` x peak solar,
# which across the scenario files and the sizes `surface_testing` sweeps spans 20-200 MWh of
# battery, 6-60 MW of electrolyzer, 5-50 MW of fuel cell and 360-3600 MWh of hydrogen storage --
# and stops at the evidence where that is the tighter bound. The converters end at 100 MW because
# that is where their sources end: past it every row would be extrapolation.
EXPORT_SIZE_GRIDS = {
    "Battery": (1.0, 350.0, 1.0),             # MWh of storage
    "Hydrogen Storage": (10.0, 5000.0, 10.0), # MWh of storage -- a coarser step over a wider range
    "Electrolyzer": (1.0, 100.0, 1.0),        # MW of charge power
    "Fuel Cell": (1.0, 100.0, 1.0),           # MW of discharge power
}
EXPORT_YEARS = (2030, 2040, 2050)


def surface_table(component, tech_name, year, sizes, config=None):
    """One technology at one year, keyed at every size in `sizes`.

    One row per size step, one column per parameter the surface returns -- the same numbers the
    heatmaps draw. `config` only supplies the `surfaces:` settings (the battery's duration); the
    year and size are passed explicitly.
    """
    spec = _spec(component)
    settings = surface_settings(config, component)
    surface = get_surface(component, **settings)

    rows = []
    for size in sizes:
        kwargs = {spec.capacity_field: float(size), "year": year}
        kwargs.update({name: settings[name] for name in spec.extra_key_args})
        key = spec.module.key_from_config(config, tech_name, **kwargs)
        params = {k: v for k, v in surface.key(key).items() if k != "key"}
        rows.append({spec.capacity_field: float(size), **params})

    # `tech_name` and `year` are the sheet's identity, and `gneste_tech` is an internal alias.
    table = pd.DataFrame(rows)
    return table.drop(columns=[c for c in ("tech_name", "year", "gneste_tech")
                               if c in table.columns])


def export_surface_tables(path, tech_selections, years=EXPORT_YEARS, grids=None, config=None):
    """Write one sheet per (technology, year) to an Excel workbook.

    `tech_selections` is `config['experiment']['technologies_to_optimize']`. Returns one row per
    sheet written, so the notebook can show what landed where.

    The values are the surfaces' own, exactly as the heatmaps draw them -- not the two plant-level
    adjustments `build_tech_data` makes once all four components are known (the hydrogen store's
    power, and LOHC's scale correction). See `_resolve_h2_store_power` and `_scale_lohc_capex`.
    """
    grids = {**EXPORT_SIZE_GRIDS, **(grids or {})}
    written = []
    with pd.ExcelWriter(path, engine="openpyxl") as writer:
        for component, techs in tech_selections.items():
            start, stop, step = grids[component]
            sizes = np.arange(start, stop + step / 2, step)
            for tech_name in techs:
                for year in years:
                    table = surface_table(component, tech_name, year, sizes, config=config)
                    sheet = _sheet_name(tech_name, year)
                    table.to_excel(writer, sheet_name=sheet, index=False)
                    written.append({"component": component, "tech_name": tech_name, "year": year,
                                    "sheet": sheet, "rows": len(table),
                                    "size_field": _spec(component).capacity_field,
                                    "size_from": start, "size_to": stop, "step": step})
        _write_index_sheet(writer.book, written)
    return pd.DataFrame(written)


def _write_index_sheet(workbook, written):
    """A table of contents in front of the data sheets, one clickable row per sheet."""
    from openpyxl.styles import Font

    columns = ["sheet", "component", "tech_name", "year", "size_field",
               "size_from", "size_to", "step", "rows"]
    index = workbook.create_sheet("Index", 0)
    index.append(["Sheet", "Component", "Technology", "Year", "Size column",
                  "From", "To", "Step", "Rows"])
    for cell in index[1]:
        cell.font = Font(bold=True)

    for record in written:
        index.append([record[c] for c in columns])
        link = index.cell(row=index.max_row, column=1)
        # An internal hyperlink: the sheet name is quoted, since several contain spaces.
        link.value = f"""=HYPERLINK("#'{record['sheet']}'!A1", "{record['sheet']}")"""
        link.font = Font(color="0563C1", underline="single")

    for column, width in zip("ABCDEFGHI", (26, 18, 22, 8, 22, 10, 10, 8, 8)):
        index.column_dimensions[column].width = width
    index.freeze_panes = "A2"


def _sheet_name(tech_name, year):
    """`Lithium-ion LFP` + 2030 -> `Lithium-ion LFP_2030`, within Excel's 31-character limit."""
    clean = re.sub(r"[\\/*?:\[\]]", "-", str(tech_name)).strip()
    suffix = f"_{year}"
    return clean[:31 - len(suffix)] + suffix


def _note(spec, settings, params):
    """The one-line caveat that belongs next to a keyed technology in the report."""
    notes = []
    if spec.component == "Battery":
        notes.append(f"duration {float(settings['duration_hr']):g} h")
    elif spec.component == "Hydrogen Storage":
        notes.append("flat capacity axis -- no size evidence in ENS.DK")
    if params.get("extrapolated"):
        notes.append("EXTRAPOLATED beyond the source's own grid")
    return "; ".join(notes)
