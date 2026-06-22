import os
import re
import pandas as pd
import numpy as np
from scipy.interpolate import RegularGridInterpolator, griddata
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

            # Interpolation path for Electrolyzer
            if component.lower() == 'electrolyzer' and interpolation_targets:
                pattern = rf'{re.escape(tech_name)}'
                tech_all = db_df[db_df['tech_name'].str.contains(pattern, case=False, regex=True, na=False) & (db_df['est'] == est)].copy()
                if tech_all.empty:
                    print(f"Warning: No data available for interpolation for {tech_name} ({est}). Falling back to exact-year lookup.")
                else:
                    vars_available = tech_all['variable'].unique()
                    tech_variants = sorted(tech_all['tech_name'].unique())
                    cap_map = {tv: (float(tech_all[(tech_all['tech_name'] == tv) & (tech_all['variable'] == 'charge_mw')]['value'].unique()[0])
                                    if len(tech_all[(tech_all['tech_name'] == tv) & (tech_all['variable'] == 'charge_mw')]['value'].unique()) > 0 else np.nan)
                               for tv in tech_variants}

                    capacities = np.array(sorted({v for v in cap_map.values() if not np.isnan(v)}))
                    if capacities.size == 0:
                        print(f"Warning: No capacity variants found for {tech_name}. Falling back to exact lookup.")
                    else:
                        if target_cap is None:
                            target_cap = float(capacities.mean())

                        params = {}
                        for var in vars_available:
                            values, years_arr, log_caps, ordered_cols, grid_df = _build_variant_grid(tech_all, var, cap_map)
                            if values is None or years_arr.size == 0 or log_caps.size == 0:
                                params[var] = _nearest_variant_fallback(tech_all, var, target_year, target_cap)
                                continue

                            values_filled, used_fill = _fill_grid_with_griddata(values, years_arr, log_caps)
                            try:
                                interp = RegularGridInterpolator((years_arr, log_caps), values_filled, bounds_error=False, fill_value=None)
                                pt = np.array([[float(target_year), np.log(float(target_cap))]])
                                final_val = interp(pt)[0]
                                if np.isnan(final_val):
                                    raise ValueError('interpolator returned NaN')
                                params[var] = float(final_val)
                                if used_fill:
                                    print(f"[loader] griddata fill used for {tech_name} / {var} at year={target_year}, cap={target_cap}")
                            except Exception:
                                print(f"[loader] 2D interpolation failed for {tech_name} / {var} at year={target_year}, cap={target_cap} — using nearest-variant fallback")
                                params[var] = _nearest_variant_fallback(tech_all, var, target_year, target_cap)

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

def _resolve_auto_year(db_df, tech_name, component, scenario_year, interpolation_targets):
    """Resolve 'auto' year for a technology. For electrolyzers prefer an explicit
    year provided in interpolation_targets; otherwise fall back to scenario_year
    nearest available or the latest if scenario_year is None.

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
    # prefer that and ignore scenario_year (only for Electrolyzer behavior is required)
    resolved_year = None
    if interpolation_targets and component.lower() == 'electrolyzer':
        tinfo = None
        if isinstance(interpolation_targets, dict):
            tinfo = interpolation_targets.get(tech_name) or interpolation_targets.get(component) or interpolation_targets.get('Electrolyzer') or interpolation_targets
        if tinfo and isinstance(tinfo, dict) and 'year' in tinfo and tinfo['year'] is not None:
            resolved_year = tinfo['year']
            print(f"  {component:<20} / {tech_name:<25}: year 'auto' -> {resolved_year} (from interpolation config")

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

    # Interpolate & forward/backfill along axes to reduce NaNs before griddata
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


def _fill_grid_with_griddata(values, years, log_caps):
    """Attempt to fill NaNs in the grid using scipy.griddata. Returns (values_filled, used_fill).
    """
    used_fill = False
    if not np.isnan(values).any():
        return values, False
    yy, cc = np.meshgrid(years, log_caps, indexing='xy')
    pts_known = np.column_stack([yy.flatten(), cc.flatten()])
    vals_known = values.flatten()
    mask = ~np.isnan(vals_known)
    if mask.sum() >= 3:
        filled = griddata(pts_known[mask], vals_known[mask], pts_known, method='linear')
        if np.isnan(filled).any():
            filled = griddata(pts_known[mask], vals_known[mask], pts_known, method='nearest')
        values_filled = filled.reshape(values.shape)
        used_fill = True
    else:
        values_filled = values.copy()
    return values_filled, used_fill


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