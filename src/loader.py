import os
import re
import pandas as pd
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



def load_technology_data_from_db(db_path, tech_selections, scenario_year=None):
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
            # Resolve 'auto' year to the nearest available year for this technology
            if year == 'auto':
                available_years = sorted(
                    db_df[db_df['tech_name'] == tech_name]['year'].unique()
                )
                if not available_years:
                    print(f"Warning: No data at all found for {tech_name}. Skipping.")
                    continue
                if scenario_year is not None:
                    resolved_year = find_nearest_year(available_years, scenario_year)
                    print(f"  {component:<20} / {tech_name:<25}: year 'auto' -> {resolved_year} (scenario year: {scenario_year}, available: {available_years})")
                else:
                    resolved_year = max(available_years)
                    print(f"  {component:<20} / {tech_name:<25}: year 'auto' -> {resolved_year} (no scenario year provided, using latest)")
                year = resolved_year
            else:
                print(f"  {component:<20} / {tech_name:<25}: year {year} (explicit)")

            tech_df = db_df[
                (db_df['tech_name'] == tech_name) &
                (db_df['year'] == year) &
                (db_df['est'] == est)
            ]

            if tech_df.empty:
                print(f"Warning: No data found for {tech_name} ({year}, {est}). Skipping.")
                continue

            params = tech_df.set_index('variable')['value'].to_dict()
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
