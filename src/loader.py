import os
import re
import pandas as pd
import numpy as np
from scipy.interpolate import RegularGridInterpolator
from src.cleaner import *


def extract_year_from_path(path):
    """
    Extracts a 4-digit year from a file path (e.g. '50Hertz_2030.csv' -> 2030).
    Returns None if no year is found.
    """
    match = re.search(r'(\d{4})', os.path.basename(path))
    return int(match.group(1)) if match else None


def find_nearest_year(available_years, target_year):
    """
    Returns the year in available_years closest to target_year.
    Prefers exact match; otherwise returns the nearest value.
    """
    return min(available_years, key=lambda y: abs(y - target_year))

def load_trim_based_sheet(filepath, sheet, col_end, row_end):
    """
    Loads and cleans an energy storage sheet from the Excel file of the Danish Energy Database, then converts it to a long format DataFrame.

    Parameters:
    - path_to_excel (str): The file path to the Excel file.
    - sheet (str): The name of the sheet to be loaded from the Excel file.
    - col_end (int): The last column index to be included in the trimmed DataFrame.
    - row_end (int): The last row index to be included in the trimmed DataFrame.

    Returns:
    - pd.DataFrame: A long format DataFrame with the cleaned data.
    """
    df = pd.read_excel(filepath, sheet_name = sheet)
    
    years = get_var_to_flatten(df, 3, col_end, 2) # Column C=3 to K=11 in row 2
    ests = get_var_to_flatten(df, 3, col_end, 3) # Column C=3 to K=11 in row 3
    vars_to_flatten = [years, ests]
    var_names = ["Year", "est"]
    
    df_trimmed = trim_vertically(df, 6, row_end) # trim all rows before end row
    df_trimmed = trim_horizontally(df_trimmed, 2, col_end) # trim all columns before column B=2 and after column K=11 -> df with column B=2 to K=11
    df_trimmed = df_trimmed.dropna(how = "all")
    df_trimmed = df_trimmed.fillna(0)
    long_df = wide_to_long(df_trimmed, vars_to_flatten, var_names)
    return long_df

def load_trim_based_sheet_micregrid(filepath, sheet, col_end, row_end):
    """
    Loads and cleans an energy storage sheet from the Excel file of the Tehno-Economic Database for Hydrogen Storage Microgrids,
    then converts it to a long format DataFrame.

    Parameters:
    - path_to_excel (str): The file path to the Excel file.
    - sheet (str): The name of the sheet to be loaded from the Excel file.
    - col_end (int): The last column index to be included in the trimmed DataFrame.
    - row_end (int): The last row index to be included in the trimmed DataFrame.

    Returns:
    - pd.DataFrame: A long format DataFrame with the cleaned data.
    """
    df = pd.read_excel(filepath, sheet_name = sheet)
    
    df_trimmed = trim_vertically(df, 3, row_end) # trim all rows before end row
    df_trimmed = trim_horizontally(df_trimmed, 2, col_end) # trim all columns before column B=2 and after column K=11 -> df with column B=2 to K=11
    df_trimmed = df_trimmed.dropna(how = "all")
    df_trimmed = df_trimmed.fillna(0)
    return df_trimmed


def load_and_process_scenario_data(scenario_csv_path):
    """
    Loads scenario data from a CSV file and processes it into the format 
    required by the Pyomo model.

    This function reads a CSV containing seasonal, clustered, and hourly
    scenario data, normalizes probabilities, and flattens the data into
    dictionaries for energy and probability values.

    Parameters:
        scenario_csv_path (str): The full path to the scenario data CSV file.

    Returns:
        tuple: A tuple containing three items:
            - e_data (dict): Dictionary mapping (t_flat, scenario) to energy values.
            - pi_data (dict): Dictionary mapping (t_flat, scenario) to probability values.
            - scenarios (list): A list of the scenario names (e.g., ['w1', 'w2', ...]).
    """
    
    # --- 1. DATA LOADING AND PRE-PROCESSING ---
    try:
        scenario_df = pd.read_csv(scenario_csv_path)
    except FileNotFoundError:
        print(f"Error: The file '{scenario_csv_path}' was not found.")
        return None, None, None

    # ASSUMPTIONS about the input CSV structure are handled here.
    # The probability is normalized across all seasons and scenarios.
    # Original logic: Divide by 5 scenarios and 4 representative days (seasons).
    scenario_df["Cluster_Prob"] = scenario_df["Cluster_Prob"] / (5 * 4)

    # --- 2. DEFINE MODEL SETS (dimensions) ---
    seasons = ['Spring', 'Summer', 'Fall', 'Winter']
    scenario_ids = sorted(scenario_df['Scenario_ID'].unique())  # e.g., [1, 2, 3, 4, 5]
    scenarios = ['w' + str(i) for i in scenario_ids]          # Creates ['w1', 'w2', ...]
    
    clusters_by_season = {
        s: sorted(scenario_df.loc[scenario_df['Season'] == s, 'Cluster'].unique())
        for s in seasons
    }
    
    # Constants for clarity
    HOURS_PER_DAY = 24
    CLUSTERS_PER_SEASON = 3

    # --- 3. FLATTEN DATA INTO DICTIONARIES ---
    # The model expects dictionaries mapping keys to values. We build them here.
    e_data = {}  # To store energy values for each hour and scenario
    pi_data = {} # To store probability values for each hour and scenario

    for season_idx, season in enumerate(seasons):
        clusters = clusters_by_season[season]
        for cluster_idx, cluster in enumerate(clusters):
            # Filter the dataframe for the current season and cluster
            df_c = scenario_df[
                (scenario_df['Season'] == season) &
                (scenario_df['Cluster'] == cluster)
            ]
            
            # Get the probability for this representative day (cluster)
            p_cluster = df_c['Cluster_Prob'].iloc[0]

            for h in range(HOURS_PER_DAY):
                # Flatten the time index: (season, cluster, hour) -> single integer 't'
                # This makes it easier to define Pyomo sets.
                t_flat = (season_idx * CLUSTERS_PER_SEASON * HOURS_PER_DAY) + \
                         (cluster_idx * HOURS_PER_DAY) + h

                for sid in scenario_ids:
                    scen = 'w' + str(sid)
                    # Get the specific row for this scenario
                    row = df_c[df_c['Scenario_ID'] == sid].iloc[0]

                    # Populate the dictionaries for the model
                    e_data[(t_flat, scen)] = row[f'Hour_{h}']
                    pi_data[(t_flat, scen)] = p_cluster
    
    print("✅ Scenario data loaded and processed successfully.")
    return e_data, pi_data, scenarios



def load_technology_data_from_db(db_path, tech_selections, scenario_year=None, interpolation_targets=None):
    """
    Loads and processes technology data from a structured database.

    This function reads a comprehensive technology datasheet, filters it based on
    user selections for technology, year, and scenario, and structures the
    data into a nested dictionary for use in the Pyomo model.

    Parameters:
        db_path (str): The file path to the technology database CSV file.
        tech_selections (dict): A dictionary specifying which technologies to load.
            The year field for each entry can be an integer for an explicit year,
            or the string 'auto' to resolve automatically from scenario_year.
            Example:
            {
                'Battery': [('Lithium-ion', 'auto', 'ctrl')],
                'Hydrogen Storage': [('LOHC', 'auto', 'ctrl')],
                'Fuel Cell': [('sofc', 2022, 'ctrl')],
                'Electrolyzer': [('ael', 2022, 'ctrl')]
            }
        scenario_year (int, optional): The year extracted from the scenario file name
            (e.g. 2030). Used to resolve 'auto' years to the nearest available year
            in the database for each technology.

    Returns:
        dict: A nested dictionary containing all parameters for the selected
              technologies, organized by component type. Returns None on error.
    """
    try:
        db_df = pd.read_csv(db_path)
    except FileNotFoundError:
        print(f"Error: The technology database file was not found at '{db_path}'")
        return None

    all_tech_data = {}

    for component, selections in tech_selections.items():
        all_tech_data[component] = {}

        for tech_name, year, est in selections:
            # Resolve year (support 'auto')
            if year == 'auto':
                resolved = _resolve_auto_year(db_df, tech_name, component, scenario_year, interpolation_targets)
                if resolved is None:
                    continue
                year = resolved
            else:
                print(f"  {component:<20} / {tech_name:<25}: year {year} (explicit)")

            # Compute interpolation target (prefers per-tech then per-component)
            target_year, target_cap = _get_interpolation_target(interpolation_targets, component, tech_name, year)

            # Interpolation path for Battery / Hydrogen Storage: unlike
            # Electrolyzer there is no independent capacity axis in either
            # dataset (each tech/year has exactly one reference capacity —
            # see interpolation_battery.ipynb for why a 2D grid doesn't apply
            # here; Hydrogen Storage has the identical shape), so this
            # interpolates cost/performance parameters linearly over year,
            # rescales storage_capacity_mwh to the caller-supplied target, and
            # derives charge_mw/discharge_mw from each technology's own
            # interpolated power-to-energy ratio (not a caller-supplied MW
            # target) so per-technology duration differences survive.
            if component.lower() in ('battery', 'hydrogen storage') and interpolation_targets:
                cap_target = interpolation_targets.get(tech_name) or interpolation_targets.get(component) or interpolation_targets.get('Battery') or interpolation_targets.get('Hydrogen Storage')
                if isinstance(cap_target, dict) and 'storage_capacity_mwh' in cap_target:
                    params = _interpolate_capacity_scaled_params(db_df, tech_name, target_year, cap_target, est)
                    if params is None:
                        print(f"Warning: No data available for interpolation for {tech_name} ({est}). Falling back to exact-year lookup.")
                    else:
                        all_tech_data[component][tech_name] = params
                        continue

            # Interpolation path for Fuel Cell: same one-reference-size-per-year
            # shape as Battery/Hydrogen Storage, but fuel cells only have a
            # discharge side (no charge_mw/storage_capacity_mwh), so this
            # interpolates capex per MW, fixed O&M per MW, discharge efficiency,
            # and lifetime linearly over year, then rescales to the caller-
            # supplied target discharge_mw. See interpolation_fc.ipynb.
            if component.lower() == 'fuel cell' and interpolation_targets:
                fc_target = interpolation_targets.get(tech_name) or interpolation_targets.get(component) or interpolation_targets.get('Fuel Cell')
                if isinstance(fc_target, dict) and 'discharge_mw' in fc_target:
                    params = _interpolate_fuel_cell_params(db_df, tech_name, target_year, fc_target, est)
                    if params is None:
                        print(f"Warning: No data available for interpolation for {tech_name} ({est}). Falling back to exact-year lookup.")
                    else:
                        all_tech_data[component][tech_name] = params
                        continue

            # Interpolation path for Electrolyzer: a real 2D grid over (year, log
            # capacity), since electrolyzers have multiple genuine capacity
            # variants (-10mw/-100mw/-1gw) available at every year.
            if component.lower() == 'electrolyzer' and interpolation_targets:
                pattern = rf'{re.escape(tech_name)}'
                tech_all = db_df[db_df['tech_name'].str.contains(pattern, case=False, regex=True, na=False) & (db_df['est'] == est)].copy()
                if tech_all.empty:
                    print(f"Warning: No data available for interpolation for {tech_name} ({est}). Falling back to exact-year lookup.")
                else:
                    vars_available = tech_all['variable'].unique()
                    tech_variants = sorted(tech_all['tech_name'].unique())
                    charge_mw_by_variant = tech_all[tech_all['variable'] == 'charge_mw'].groupby('tech_name')['value'].mean()
                    cap_map = {tv: float(charge_mw_by_variant.get(tv, np.nan)) for tv in tech_variants}

                    capacities = np.array(sorted({v for v in cap_map.values() if not np.isnan(v)}))
                    if capacities.size == 0:
                        print(f"Warning: No capacity variants found for {tech_name}. Falling back to exact lookup.")
                    else:
                        if target_cap is None:
                            # Capacities span orders of magnitude (10/100/1000 MW),
                            # so the geometric mean is the "central" choice on the
                            # log scale the grid itself is built on.
                            target_cap = float(np.exp(np.mean(np.log(capacities))))

                        params = {}
                        for var in vars_available:
                            values, years_arr, log_caps, ordered_cols, grid_df = _build_variant_grid(tech_all, var, cap_map)
                            if values is None or years_arr.size == 0 or log_caps.size == 0 or np.isnan(values).any():
                                print(f"[loader] Incomplete data for {tech_name} / {var} — using nearest-variant fallback")
                                params[var] = _nearest_variant_fallback(tech_all, var, target_year, target_cap)
                                continue

                            interp = RegularGridInterpolator((years_arr, log_caps), values, bounds_error=False, fill_value=None)
                            params[var] = float(interp([[float(target_year), np.log(float(target_cap))]])[0])

                        params['charge_mw'] = float(target_cap)
                        all_tech_data[component][tech_name] = params
                        continue

            # Non-interpolation lookup
            params = _non_interpolation_lookup(db_df, tech_name, year, est)
            if params is None:
                print(f"Warning: No data found for {tech_name} ({year}, {est}). Skipping.")
                continue
            all_tech_data[component][tech_name] = params
    print("✅ Technology database loaded and processed successfully.")
    return _normalize_battery_params(all_tech_data)


def _normalize_battery_params(all_tech_data):
    """
    Converts raw Battery parameters to a per-MWh-of-storage-capacity basis
    so the model can size the battery continuously via Cap_batt [MWh].

    Adds the following keys to each Battery technology dict:
      capex_per_mwh       [M€/MWh]
      c_rate_charge       [1/h]
      c_rate_discharge    [1/h]
      fixed_om_per_mwh    [€/MWh/yr]

    All other component types (Hydrogen Storage, Fuel Cell, Electrolyzer)
    are left unchanged with their raw parameters.
    """
    for tech_name, params in all_tech_data.get('Battery', {}).items():
        cap = params.get('storage_capacity_mwh', 0)
        if cap <= 0:
            print(f"  Warning: {tech_name} has zero/missing storage_capacity_mwh — skipping normalization.")
            continue
        c_rate_ch  = params['charge_mw'] / cap
        c_rate_dis = params.get('discharge_mw', 0) / cap
        params['capex_per_mwh']    = params['capex_meur'] * 1e6 / cap
        params['c_rate_charge']    = c_rate_ch
        params['c_rate_discharge'] = c_rate_dis
        ref_c_rate = c_rate_dis if c_rate_dis > 0 else c_rate_ch
        params['fixed_om_per_mwh'] = params.get('fixed_om_per_mw_annual', 0) * ref_c_rate

    return all_tech_data

def _interpolate_capacity_scaled_params(db_df, tech_name, target_year, capacity_targets, est):
    """Interpolate Battery / Hydrogen Storage cost/performance parameters
    linearly over year for a single technology, then rescale to the
    caller-supplied target energy capacity.

    There is no independent capacity axis in either dataset — every
    (tech, year) combination has exactly one reference capacity, which is
    just whatever example system size the source datasheet used that year,
    not a genuine design choice like electrolyzer's -10mw/-100mw/-1gw
    variants. So instead of a 2D (year, capacity) grid, this interpolates the
    *specific-cost* quantities (capex per MWh, O&M rates, efficiencies,
    lifetime) over year only, and reconstitutes absolute values using the
    target capacity. See interpolation_battery.ipynb for the derivation.

    charge_mw/discharge_mw are rescaled from each technology's own
    interpolated power-to-energy ratio (charge_mw/discharge_mw ÷
    storage_capacity_mwh in the source data), not from a caller-supplied MW
    target — this preserves real per-technology duration differences instead
    of forcing every technology in the component to the same duration.

    Returns a dict in the same raw shape produced by _non_interpolation_lookup
    (so _normalize_battery_params can consume it unchanged for Battery), or
    None if no usable data exists for this technology/est.
    """
    pattern = rf'{re.escape(tech_name)}'
    tech_rows = db_df[
        db_df['tech_name'].str.contains(pattern, case=False, regex=True, na=False)
        & (db_df['est'] == est)
    ]
    if tech_rows.empty:
        return None

    pivot = tech_rows.pivot_table(index='year', columns='variable', values='value').sort_index()
    required = ['capex_meur', 'storage_capacity_mwh', 'charge_mw', 'discharge_mw',
                'fixed_om_per_mw_annual', 'var_om_per_mwh', 'charge_efficiency',
                'discharge_efficiency', 'lifetime_years']
    missing = [c for c in required if c not in pivot.columns]
    if missing:
        return None
    pivot = pivot.dropna(subset=required)
    if pivot.empty:
        return None

    years = pivot.index.to_numpy(dtype=float)
    capex_per_mwh = (pivot['capex_meur'] / pivot['storage_capacity_mwh']).to_numpy(dtype=float)
    c_rate_charge = (pivot['charge_mw'] / pivot['storage_capacity_mwh']).to_numpy(dtype=float)
    c_rate_discharge = (pivot['discharge_mw'] / pivot['storage_capacity_mwh']).to_numpy(dtype=float)

    def interp(col):
        return float(np.interp(target_year, years, pivot[col].to_numpy(dtype=float)))

    target_storage = capacity_targets['storage_capacity_mwh']
    return {
        'capex_meur': float(np.interp(target_year, years, capex_per_mwh)) * target_storage,
        'fixed_om_per_mw_annual': interp('fixed_om_per_mw_annual'),
        'var_om_per_mwh': interp('var_om_per_mwh'),
        'charge_efficiency': interp('charge_efficiency'),
        'discharge_efficiency': interp('discharge_efficiency'),
        'lifetime_years': interp('lifetime_years'),
        'storage_capacity_mwh': target_storage,
        'charge_mw': target_storage * float(np.interp(target_year, years, c_rate_charge)),
        'discharge_mw': target_storage * float(np.interp(target_year, years, c_rate_discharge)),
    }


def _interpolate_fuel_cell_params(db_df, tech_name, target_year, capacity_targets, est):
    """Interpolate fuel-cell cost/performance parameters linearly over year
    for a single technology, then rescale to the caller-supplied target
    discharge_mw.

    Same one-reference-size-per-year shape as
    _interpolate_capacity_scaled_params, but fuel cells only have a discharge
    side — no charge_mw or storage_capacity_mwh — so only capex per MW, fixed
    O&M per MW, discharge efficiency, and lifetime are interpolated. See
    interpolation_fc.ipynb for the derivation.

    Returns a dict with the same keys _non_interpolation_lookup would produce
    for Fuel Cell, or None if no usable data exists for this technology/est.
    """
    pattern = rf'{re.escape(tech_name)}'
    tech_rows = db_df[
        db_df['tech_name'].str.contains(pattern, case=False, regex=True, na=False)
        & (db_df['est'] == est)
    ]
    if tech_rows.empty:
        return None

    pivot = tech_rows.pivot_table(index='year', columns='variable', values='value').sort_index()
    required = ['capex_meur', 'discharge_mw', 'fixed_om_per_mw_annual', 'discharge_efficiency', 'lifetime_years']
    missing = [c for c in required if c not in pivot.columns]
    if missing:
        return None
    pivot = pivot.dropna(subset=required)
    if pivot.empty:
        return None

    years = pivot.index.to_numpy(dtype=float)
    capex_per_mw = (pivot['capex_meur'] / pivot['discharge_mw']).to_numpy(dtype=float)

    def interp(col):
        return float(np.interp(target_year, years, pivot[col].to_numpy(dtype=float)))

    target_discharge = capacity_targets['discharge_mw']
    return {
        'capex_meur': float(np.interp(target_year, years, capex_per_mw)) * target_discharge,
        'fixed_om_per_mw_annual': interp('fixed_om_per_mw_annual'),
        'discharge_efficiency': interp('discharge_efficiency'),
        'lifetime_years': interp('lifetime_years'),
        'discharge_mw': target_discharge,
    }


def _resolve_auto_year(db_df, tech_name, component, scenario_year, interpolation_targets):
    """Resolve 'auto' year for a technology. For interpolated components
    (Electrolyzer, Battery, Hydrogen Storage, Fuel Cell) prefer an explicit
    year provided in interpolation_targets; otherwise fall back to
    scenario_year nearest available or the latest if scenario_year is None.

    Returns the resolved year or None if no data available.
    Also prints the same informative messages as the previous implementation.
    """
    pattern_year = rf'{re.escape(tech_name)}'
    available_years = sorted(
        db_df[db_df['tech_name'].str.contains(pattern_year, case=False, regex=True, na=False)]['year'].unique()
    )
    if not available_years:
        print(f"Warning: No data at all found for {tech_name}. Skipping.")
        return None

    # If an interpolation target explicitly provides a year for this tech/component,
    # prefer that and ignore scenario_year (all interpolated components below do)
    resolved_year = None
    if interpolation_targets and component.lower() in ('electrolyzer', 'battery', 'hydrogen storage', 'fuel cell'):
        tinfo = None
        if isinstance(interpolation_targets, dict):
            tinfo = interpolation_targets.get(tech_name) or interpolation_targets.get(component) or interpolation_targets.get('Electrolyzer') or interpolation_targets
        if tinfo and isinstance(tinfo, dict) and 'year' in tinfo and tinfo['year'] is not None:
            resolved_year = tinfo['year']
            print(f"  {component:<20} / {tech_name:<25}: year 'auto' -> {resolved_year} (scenario year, interpolated)")
        elif scenario_year is not None:
            # No explicit year override configured. These components all
            # interpolate continuously, so use the scenario year directly
            # instead of snapping to the nearest available database year —
            # snapping would silently defeat the point of interpolating.
            resolved_year = scenario_year
            print(f"  {component:<20} / {tech_name:<25}: year 'auto' -> {resolved_year} (scenario year, interpolated)")

    if resolved_year is None:
        if scenario_year is not None:
            resolved_year = find_nearest_year(available_years, scenario_year)
            print(f"  {component:<20} / {tech_name:<25}: year 'auto' -> {resolved_year} (scenario year: {scenario_year}, available: {available_years})")
        else:
            resolved_year = max(available_years)
            print(f"  {component:<20} / {tech_name:<25}: year 'auto' -> {resolved_year} (no scenario year provided, using latest)")

    return resolved_year


def _get_interpolation_target(interpolation_targets, component, tech_name, resolved_year):
    """Return (target_year, target_cap) for interpolation. Prefers per-tech target,
    then per-component target, then falls back to resolved_year.
    """
    if not interpolation_targets:
        return resolved_year, None
    tinfo = None
    if isinstance(interpolation_targets, dict):
        tinfo = interpolation_targets.get(tech_name) or interpolation_targets.get(component) or interpolation_targets.get('Electrolyzer') or interpolation_targets
    if isinstance(tinfo, dict):
        return tinfo.get('year', resolved_year), tinfo.get('charge_mw', None)
    return resolved_year, None


def _build_variant_grid(tech_all, var, cap_map):
    """Build ordered grid (years x variants) for variable `var` and return
    (values, years, log_caps, ordered_cols, grid_df).
    """
    var_df = tech_all[tech_all['variable'] == var][['year', 'tech_name', 'value']].copy()
    if var_df.empty:
        return None, None, None, None, None
    var_df = var_df.groupby(['year', 'tech_name'], as_index=False)['value'].mean()
    pivot = var_df.pivot(index='year', columns='tech_name', values='value')
    cols = [c for c in pivot.columns if c in cap_map]
    col_caps = np.array([cap_map[c] for c in cols])
    order = np.argsort(col_caps)
    ordered_cols = [cols[i] for i in order]
    grid = pivot.reindex(columns=ordered_cols).astype(float)

    # Fill small gaps by interpolating/extending along both axes. The real
    # electrolyzer database is fully dense (every variant has every year), so
    # this is a single, simple safety net for future edits rather than
    # something exercised today — if a whole row/column is missing outright
    # (nothing to interpolate from), NaNs remain and the caller falls back to
    # _nearest_variant_fallback instead of silently guessing further.
    try:
        grid = grid.interpolate(axis=0, limit_direction='both').interpolate(axis=1, limit_direction='both')
        grid = grid.fillna(method='ffill', axis=0).fillna(method='bfill', axis=0)
        grid = grid.fillna(method='ffill', axis=1).fillna(method='bfill', axis=1)
    except Exception:
        pass

    values = grid.values
    years = np.array(grid.index.tolist(), dtype=float)
    log_caps = np.log(col_caps[order]) if col_caps.size > 0 else np.array([])
    return values, years, log_caps, ordered_cols, grid


def _nearest_variant_fallback(tech_all, var, target_year, target_cap):
    """Fallback: pick nearest year then nearest variant by capacity and return value or np.nan."""
    nearest_year = find_nearest_year(tech_all['year'].unique(), target_year)
    cand = tech_all[(tech_all['year'] == nearest_year) & (tech_all['variable'] == var)].copy()
    if cand.empty:
        return np.nan
    var_caps = {r['tech_name']: float(r['value']) for idx, r in tech_all[tech_all['variable'] == 'charge_mw'].iterrows()}
    nearest_variant = min(var_caps.keys(), key=lambda k: abs(var_caps[k] - target_cap))
    valrows = cand[cand['tech_name'] == nearest_variant]
    return float(valrows['value'].iloc[0]) if not valrows.empty else np.nan


def _non_interpolation_lookup(db_df, tech_name, year, est):
    """Lookup parameters for non-interpolated components: exact match, then substring variants aggregated by mean."""
    pattern_exact = rf'^{re.escape(tech_name)}$'
    tech_df = db_df[(db_df['tech_name'].str.match(pattern_exact, case=False, na=False)) &
                    (db_df['year'] == year) & (db_df['est'] == est)].copy()
    if tech_df.empty:
        pattern = rf'{re.escape(tech_name)}'
        tech_df = db_df[(db_df['tech_name'].str.contains(pattern, case=False, regex=True, na=False)) &
                        (db_df['year'] == year) & (db_df['est'] == est)].copy()
    if tech_df.empty:
        return None
    params = tech_df.groupby('variable', as_index=False)['value'].mean().set_index('variable')['value'].to_dict()
    return params