"""Keying: turn a scenario into the `tech_data` dict `src/model.py` consumes.

This is the one module `experiment_runner.ipynb` needs in order to price a scenario. Every
component is priced by its own keyed surface -- there is no database path any more:

| component | surface | keyed at |
|---|---|---|
| Battery | `src/technology_surface_keying/battery_surface.py` | (year, storage_capacity_mwh, duration_hr) |
| Electrolyzer | `src/technology_surface_keying/electrolyzer_surface.py` | (year, charge_mw) |
| Fuel Cell | `src/technology_surface_keying/fuel_cell_surface.py` | (year, discharge_mw) |
| Hydrogen Storage | `src/technology_surface_keying/hydrogen_storage_surface.py` | (year, storage_capacity_mwh) |

Each of those modules owns one technology: its sources, its fits, its heatmaps, and a
`key_from_config`. This module owns everything that is *not* specific to a technology:

- `capacity_targets` -- the single place a component's size and year are decided, from
  `config.yaml`'s `keys:` block: one shared `year`, and `capacity_pct` x the scenario's max solar
  per component.
- `build_tech_data` -- key every configured technology on its surface and assemble `tech_data`,
  plus a `report` recording which surface answered and at what key.
- `print_keying_summary` -- show the resolved keys and the parameters they returned.
- `surface_settings` -- validate the `surfaces:` block of `config.yaml`.
- `iterate_key` / `KeyingResult` -- the re-keying loop, for when the size a surface is keyed at
  should be the size the optimizer actually chose rather than a config guess.

Typical use:

    targets = capacity_targets(config, max_solar_mw=20.64)
    tech_data, report = build_tech_data(config, technologies_to_optimize,
                                        scenario_year=2030, max_solar_mw=20.64)

Keying happens **once**, before the model is built. Re-keying at the size the optimizer chooses is
the extension `iterate_key` exists for; each surface module wraps it as `key_iteratively`.
"""

from __future__ import annotations

import importlib
from dataclasses import dataclass, field

import numpy as np
import pandas as pd

# ----------------------------------------------------------------------------------
# The re-keying loop
# ----------------------------------------------------------------------------------
# Cost fields worth recording per iteration, if the keyed parameters happen to carry them.
_TRACKED_FIELDS = ("capex_per_mwh", "capex_per_mw", "capex_meur", "fixed_om_per_mwh",
                   "fixed_om_per_mw_annual", "fixed_om_per_mwh_annual")


@dataclass
class KeyingResult:
    """Outcome of `iterate_key`."""
    key: object                # the key the last solve actually ran on
    params: dict               # the keyed parameters at that key
    capacity: float            # the size the model chose at the last iteration
    unit: str                  # unit of `capacity`, for display only
    converged: bool
    iterations: int
    history: pd.DataFrame      # one row per iteration
    solve_result: object       # whatever solve_fn returned last

    def __repr__(self):
        return (f"KeyingResult(converged={self.converged}, iterations={self.iterations}, "
                f"key={self.key.label()}, chosen={self.capacity:.4g} {self.unit})")


def iterate_key(key, params_fn, solve_fn, capacity_field, unit="MWh", tol_rel=0.01, max_iter=12,
                damping=0.0, verbose=True):
    """Re-key a surface until the size stops moving.

    Sizing and pricing are circular: a surface prices a technology at the size it is keyed at, but
    the optimizer only knows what size it wants once it has been given a price. Iterating to a
    fixed point makes the two self-consistent.

    Parameters
    ----------
    key : a frozen key (`SurfaceKey`, `ElectrolyzerKey`, `FuelCellKey`, `H2StorageKey`) exposing
        `.at(**changes)` and `.label()`. Only `capacity_field` is varied -- year, technology and
        everything else stay put.
    params_fn : `params_fn(key) -> dict` -- keys the surface.
    solve_fn : `solve_fn(params, key) -> chosen_size`, or `-> (chosen_size, anything)`. In
        production this builds and solves the Pyomo model and reads a capacity back out of it.
    capacity_field : name of the key field the solver's answer replaces.
    tol_rel : converged once `|chosen - keyed| / keyed <= tol_rel`.
    damping : 0 jumps straight to the chosen size; `0 < damping < 1` moves only part of the way,
        which settles the oscillation you get when cost and the optimizer's response are both steep.
    max_iter : give up (`converged=False`) after this many solves.

    Returns
    -------
    KeyingResult -- `.history` records every (keyed size, chosen size, cost) step.

    Notes
    -----
    A fixed point is self-consistent (the chosen size is priced at exactly that size); it is not a
    proof of global optimality, since a cost curve that falls with size can admit more than one
    self-consistent point. Start from the config key and check `.history` if a number surprises you.

    A surface with a flat capacity axis (Hydrogen Storage) converges in one step by construction:
    its price does not depend on the size, so there is nothing to iterate.
    """
    if not 0.0 <= damping < 1.0:
        raise ValueError("damping must be in [0, 1)")
    if not hasattr(key, capacity_field):
        raise AttributeError(f"key {type(key).__name__} has no field {capacity_field!r}")

    history, converged, result = [], False, None
    chosen = float(getattr(key, capacity_field))

    for i in range(1, max_iter + 1):
        params = params_fn(key)
        result = solve_fn(params, key)
        chosen = float(result[0]) if isinstance(result, tuple) else float(result)
        if not np.isfinite(chosen) or chosen <= 0:
            raise ValueError(f"solve_fn returned a non-positive/non-finite size ({chosen}) at iteration {i}")

        keyed = float(getattr(key, capacity_field))
        rel_change = abs(chosen - keyed) / keyed
        row = {"iteration": i, f"keyed_{capacity_field}": keyed, f"chosen_{capacity_field}": chosen,
               "rel_change": rel_change}
        row.update({f: params[f] for f in _TRACKED_FIELDS if params.get(f) is not None})
        history.append(row)
        if verbose:
            print(f"  iter {i}: keyed at {keyed:9.3f} {unit} -> model chose {chosen:9.3f} {unit}"
                  f"  (rel. change {rel_change:6.2%})")
        if rel_change <= tol_rel:
            converged = True
            break
        key = key.at(**{capacity_field: (1 - damping) * chosen + damping * keyed})

    if verbose and not converged:
        hint = "a looser tol_rel or more iterations" if damping else "damping>0, a looser tol_rel, or more iterations"
        print(f"  did not converge within {max_iter} iterations (last rel. change "
              f"{history[-1]['rel_change']:.2%}); consider {hint}")

    return KeyingResult(key=key, params=params_fn(key), capacity=chosen, unit=unit, converged=converged,
                        iterations=len(history), history=pd.DataFrame(history), solve_result=result)


# ----------------------------------------------------------------------------------
# The component registry
# ----------------------------------------------------------------------------------
@dataclass(frozen=True)
class ComponentSpec:
    """How one component reaches its surface: which module, which size field, which settings.

    Adding a component means adding an entry to `COMPONENT_SPECS` -- nothing else in this module
    is component-aware.
    """

    component: str
    module_name: str          # under src/technology_surface_keying/
    build: str                # the classmethod that constructs the surface
    capacity_field: str       # the key field carrying this component's size
    unit: str
    settings: dict = field(default_factory=dict)   # configurable via config.yaml surfaces:
    extra_key_args: tuple = ()                     # settings passed through into the key
    assembly_args: tuple = ()                      # settings used only when assembling tech_data,
                                                   # so neither the fit nor the key sees them

    @property
    def module(self):
        return importlib.import_module(f"src.technology_surface_keying.{self.module_name}")


COMPONENT_SPECS = {
    "Battery": ComponentSpec(
        component="Battery", module_name="battery_surface", build="fit",
        capacity_field="storage_capacity_mwh", unit="MWh",
        settings={"duration_hr": 4.0}, extra_key_args=("duration_hr",),
    ),
    "Electrolyzer": ComponentSpec(
        component="Electrolyzer", module_name="electrolyzer_surface", build="from_datasheets",
        capacity_field="charge_mw", unit="MW",
    ),
    "Fuel Cell": ComponentSpec(
        component="Fuel Cell", module_name="fuel_cell_surface", build="fit",
        capacity_field="discharge_mw", unit="MW",
    ),
    "Hydrogen Storage": ComponentSpec(
        component="Hydrogen Storage", module_name="hydrogen_storage_surface", build="fit",
        capacity_field="storage_capacity_mwh", unit="MWh",
        # Neither a fit parameter nor part of the key: it corrects the keyed LOHC capex once the
        # plant's H2 throughput is known, which is only true during assembly.
        settings={"lohc_scale_exponent": 0.65},
        assembly_args=("lohc_scale_exponent",),
    ),
}

SURFACE_COMPONENTS = tuple(COMPONENT_SPECS)


def surface_settings(config, component):
    """The `surfaces:` block for one component, defaults filled in and values validated."""
    spec = COMPONENT_SPECS.get(component)
    if spec is None:
        raise KeyError(f"{component!r} has no surface; expected one of {list(SURFACE_COMPONENTS)}")

    settings = dict(spec.settings)
    configured = ((config or {}).get("surfaces") or {}).get(component) or {}
    unknown = set(configured) - set(settings)
    if unknown:
        raise ValueError(f"config surfaces.{component}: unknown setting(s) {sorted(unknown)}; "
                         f"expected any of {sorted(settings) or '(none -- this surface has no settings)'}")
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


# ----------------------------------------------------------------------------------
# Surfaces (cached -- fitting reads spreadsheets, and a heatmap keys thousands of points)
# ----------------------------------------------------------------------------------
_SURFACE_CACHE = {}


def get_surface(component, **settings):
    """The fitted surface for one component, built once per distinct settings combination.

    Only the settings the surface's *constructor* takes are passed on; a setting that belongs to
    the key rather than to the fit (the battery's `duration_hr`) is not part of the cache identity,
    because it does not change the fit.
    """
    spec = COMPONENT_SPECS.get(component)
    if spec is None:
        raise KeyError(f"{component!r} has no surface; expected one of {list(SURFACE_COMPONENTS)}")

    passthrough = set(spec.extra_key_args) | set(spec.assembly_args)
    build_kwargs = {k: v for k, v in settings.items() if k not in passthrough}
    cache_key = (component, tuple(sorted(build_kwargs.items())))
    if cache_key not in _SURFACE_CACHE:
        _SURFACE_CACHE[cache_key] = getattr(_surface_type(spec), spec.build)(**build_kwargs)
    return _SURFACE_CACHE[cache_key]


def clear_surface_cache():
    """Drop every cached surface -- call after editing a source workbook mid-session."""
    _SURFACE_CACHE.clear()


def _surface_class(spec):
    return {"Battery": "BatterySurface", "Electrolyzer": "ElectrolyzerSurface",
            "Fuel Cell": "FuelCellSurface", "Hydrogen Storage": "H2StorageSurface"}[spec.component]


def _surface_type(spec):
    return getattr(spec.module, _surface_class(spec))


# ----------------------------------------------------------------------------------
# Where each surface is keyed: the `keys:` block
# ----------------------------------------------------------------------------------
def key_block(config):
    """`config['keys']` -- the year every surface is keyed at, and the capacity percentages."""
    return dict((config or {}).get("keys") or {})


def keyed_year(config, scenario_year=None):
    """The single projection year every surface is keyed at: `keys: year:`, else the year parsed
    out of the scenario filename. One year for all four components, by design -- pricing one
    technology at 2030 and another at 2050 in the same run compares nothing meaningful."""
    year = key_block(config).get("year", scenario_year)
    if year is None:
        raise ValueError("no `year` in config['keys'] and no scenario_year given")
    return int(year)


def capacity_percentage(config, component):
    """The multiplier on max solar for one component, from `keys: capacity_pct: <component>`.

    Raises if it is absent: a size that silently defaults is a size nobody chose.
    """
    if component not in COMPONENT_SPECS:
        raise KeyError(f"{component!r} has no surface; expected one of {list(SURFACE_COMPONENTS)}")

    pct = (key_block(config).get("capacity_pct") or {}).get(component)
    if pct is None:
        raise ValueError(f"config keys.capacity_pct has no entry for {component!r}; "
                         f"expected one per component: {list(SURFACE_COMPONENTS)}")
    return float(pct)


def capacity_targets(config, max_solar_mw=None):
    """The resolved key for every component: `{component: {year, <capacity field>, ...}}`.

    This is the only place a component's size and year are decided, so every surface is keyed the
    same way: one shared `year`, and a capacity of `capacity_pct` x `max_solar_mw` per component.

    Each entry also carries `capacity_pct`, so the run report can show how the size was derived.
    Returns just the year per component if `max_solar_mw` is None, since no percentage can be
    resolved without it.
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
    to `[(tech_name, year, est), ...]`. The `year` and `est` fields are ignored -- surfaces are
    keyed at `interpolation:`'s year (else the scenario year) and at the capacity
    `capacity_targets` resolved.

    Raises ValueError if a configured technology has no surface coverage. There is no database
    fallback for any component, so a technology that cannot be keyed cannot be part of the
    experiment.

    Returns `(tech_data, report)`; `report` has one row per technology with its source and key.
    """
    targets = interpolation_targets if interpolation_targets is not None else capacity_targets(config, max_solar_mw)

    rows, tech_data = [], {}
    for component, selections in tech_selections.items():
        spec = COMPONENT_SPECS.get(component)
        if spec is None:
            raise ValueError(f"config experiment.technologies_to_optimize has component "
                             f"{component!r}, which has no surface. Expected one of "
                             f"{list(SURFACE_COMPONENTS)}.")

        settings = surface_settings(config, component)
        surface = get_surface(component, **settings)
        tech_data[component] = {}

        for tech_name in _tech_names(component, selections):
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

    The store is charged only through the electrolyzer and discharged only through the fuel cell --
    it has no independent path in or out -- so those two components define its power. That is a
    fact about the plant, not about the storage catalogue, which is why it is settled here rather
    than in `hydrogen_storage_surface.py`: this is the first point where all four components are in
    hand at once.

    Without it, two things go wrong. ENS.DK publishes power ratings for a small reference system
    (LOHC 7 MWh, tanks 16.7 MWh), and rescaling that ratio to a plant-sized key runs away: LOHC at
    743 MWh asks for a 3609 MW hydrogenation line, ~400x anything else in the plant and costed
    nowhere. And tanks and caverns publish no output capacity at all, so their discharge rate
    arrives as NaN -- previously 0, which read as "cannot discharge" and silently dropped both from
    the choice set, leaving LOHC to win by default.

    Using the maximum across each converter's technologies keeps the store's limit at or above the
    device's for *every* selection the optimizer could make, so the store-side constraint is inert
    rather than binding, and any Big-M derived from it stays tight.

    Modifies `tech_data` in place; a no-op unless Hydrogen Storage is being keyed alongside both
    converters.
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

    The LOHC datasheet takes its technical data from a 12 tpd plant but costs the investment at a
    5500 tpd scenario, so the published specific investment carries economies of scale a plant this
    size cannot have -- see LOHC_INVESTMENT_BASIS_MW in hydrogen_storage_surface.py. Applying the
    usual process-plant rule, specific cost scales as (S_ref / S_plant) ** (1 - n), with the plant's
    size taken as its hydrogen throughput (the electrolyzer's output, which is what a hydrogenation
    line would be built for) rather than its storage capacity.

    `n = 1` leaves the published figure untouched. Modifies `tech_data` in place and records the
    factor as `lohc_scale_factor` so the run report can show what was applied.
    """
    store = tech_data.get("Hydrogen Storage") or {}
    lohc = store.get("LOHC")
    electrolyzers = tech_data.get("Electrolyzer")
    if lohc is None or not electrolyzers or not settings:
        return

    n = float(settings["lohc_scale_exponent"])
    basis_mw = _surface_module(COMPONENT_SPECS["Hydrogen Storage"]).LOHC_INVESTMENT_BASIS_MW
    plant_mw = max(p["charge_efficiency"] * p["charge_mw"] for p in electrolyzers.values())
    factor = (basis_mw / plant_mw) ** (1 - n) if plant_mw > 0 else 1.0

    lohc["capex_per_mwh"] *= factor
    lohc["capex_meur"] *= factor
    lohc["lohc_scale_factor"] = factor
    lohc["lohc_scale_exponent"] = n


def _surface_module(spec):
    return importlib.import_module(f"src.technology_surface_keying.{spec.module_name}")


def _tech_names(component, selections):
    """The technology names for one component. `technologies_to_optimize` lists plain names."""
    names = []
    for entry in selections:
        if not isinstance(entry, str):
            raise ValueError(
                f"config experiment.technologies_to_optimize[{component!r}] contains {entry!r}. "
                f"List plain technology names, e.g. - 'Lithium-ion'."
            )
        names.append(entry)
    return names


def _key_for(spec, surface, config, tech_name, settings, targets, scenario_year, max_solar_mw):
    """Build one key, with the capacity and year `capacity_targets` resolved taking precedence."""
    info = dict(targets.get(spec.component) or {})
    kwargs = {"max_solar_mw": max_solar_mw, "scenario_year": scenario_year,
              "year": info.get("year", scenario_year),
              spec.capacity_field: info.get(spec.capacity_field)}
    kwargs.update({name: settings[name] for name in spec.extra_key_args})
    return spec.module.key_from_config(config, tech_name, **kwargs)


def _require_coverage(surface, tech_name, spec):
    try:
        surface.resolve_tech(tech_name)
    except KeyError as exc:
        available = getattr(surface, "techs", None)
        if available is None:   # the battery surface names its technologies at module level
            available = list(spec.module.TECHS) + list(spec.module.TECH_NAME_MAP.values())
        raise ValueError(
            f"{spec.component} technology {tech_name!r} is not covered by "
            f"src/{spec.module_name}.py, and {spec.component} has no database fallback. Either "
            f"drop it from experiment.technologies_to_optimize in config.yaml, or add it to the "
            f"surface's source data. Available: {sorted(available)}"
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
