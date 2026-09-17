import pandas as pd
from src.cleaner import *


def normalize_capacity_parameters(tech_dict, capacity_key='storage_capacity_mwh'):
    """
    Computes per-MWh normalised charge/discharge rates and specific CAPEX
    from raw reference-unit database values, enabling continuous capacity
    scaling (analogous to the battery C-rate normalisation).
 
    Parameters:
        tech_dict (dict): {tech_name: {param_name: value}} for one component (e.g. all_tech_data['Battery']).
        capacity_key (str): key holding the reference-unit energy capacity (MWh) used as the normalisation basis.
 
    Returns:
        dict: the same tech_dict, with 'gamma_ch', 'gamma_dis', and 'c_cap_normalized' added to each technology's parameter dict.
    """
    for tech, params in tech_dict.items():
        ref_capacity = params.get(capacity_key, 0)
        if ref_capacity > 0:
            params['gamma_ch'] = params.get('charge_mw', 0) / ref_capacity
            params['gamma_dis'] = params.get('discharge_mw', 0) / ref_capacity
            params['c_cap_normalized'] = params.get('capex_meur', 0) / ref_capacity
            params['c_fom_normalized'] = params.get('fixed_om_per_mw_annual', 0) * max(params['gamma_ch'], params['gamma_dis'])
        else:
            print(f"Warning: '{tech}' has zero or missing '{capacity_key}'; "
                  f"gamma_ch, gamma_dis, c_cap_normalized set to 0.")
            params['gamma_ch'] = params['gamma_dis'] = params['c_cap_normalized'] = params['c_fom_normalized'] = 0
    return tech_dict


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


def load_price_data(price_csv_path):
    """
    Loads time-varying market prices (day-ahead, upward-balancing,
    downward-balancing) and flattens them to the same t_flat index
    used for the renewable scenario data.
    """
    try:
        price_df = pd.read_csv(price_csv_path)
    except FileNotFoundError:
        print(f"Error: The file '{price_csv_path}' was not found.")
        return None, None, None

    seasons = ['Spring', 'Summer', 'Fall', 'Winter']
    HOURS_PER_DAY = 24
    CLUSTERS_PER_SEASON = 3

    lambda_d_data = {}
    lambda_up_data = {}
    lambda_dw_data = {}

    for season_idx, season in enumerate(seasons):
        clusters = sorted(price_df.loc[price_df['Season'] == season, 'Cluster'].unique())
        for cluster_idx, cluster in enumerate(clusters):
            for price_type, target_dict in [('D', lambda_d_data), ('UP', lambda_up_data), ('DW', lambda_dw_data)]:
                row = price_df[
                    (price_df['Season'] == season) &
                    (price_df['Cluster'] == cluster) &
                    (price_df['Price_Type'] == price_type)
                ].iloc[0]

                for h in range(HOURS_PER_DAY):
                    t_flat = (season_idx * CLUSTERS_PER_SEASON * HOURS_PER_DAY) + \
                             (cluster_idx * HOURS_PER_DAY) + h
                    target_dict[t_flat] = row[f'Hour_{h}']

    print("✅ Market price data loaded and processed successfully.")
    return lambda_d_data, lambda_up_data, lambda_dw_data



def load_day_to_cluster_mapping(mapping_csv_path):
    """
    Loads the real-calendar-day -> representative-day mapping produced by
    scenario_generation.ipynb, and converts it into the representative-day
    index k (0-11) convention used throughout the rest of the model
    (k = season_idx*3 + cluster_idx, matching t_flat = k*24 + hour in
    load_and_process_scenario_data / load_price_data).

    Parameters:
        mapping_csv_path (str): path to day_to_cluster_mapping.csv
            (columns: Date, Season, Cluster).

    Returns:
        tuple:
            - sequence (list[int]): length-M list, sequence[m] = k for the
              m-th real calendar day (in ascending date order).
            - recurrence_count (dict[int, int]): {k: number of real days
              mapping to representative day k}.
    """
    try:
        mapping_df = pd.read_csv(mapping_csv_path)
    except FileNotFoundError:
        print(f"Error: The file '{mapping_csv_path}' was not found.")
        return None, None

    mapping_df = mapping_df.sort_values('Date').reset_index(drop=True)

    seasons = ['Spring', 'Summer', 'Fall', 'Winter']
    CLUSTERS_PER_SEASON = 3

    clusters_by_season = {
        s: sorted(mapping_df.loc[mapping_df['Season'] == s, 'Cluster'].unique())
        for s in seasons
    }

    def to_k(season, cluster):
        season_idx = seasons.index(season)
        cluster_idx = clusters_by_season[season].index(cluster)
        return season_idx * CLUSTERS_PER_SEASON + cluster_idx

    sequence = [to_k(row['Season'], row['Cluster']) for _, row in mapping_df.iterrows()]

    recurrence_count = {}
    for k in sequence:
        recurrence_count[k] = recurrence_count.get(k, 0) + 1

    print(f"✅ Day-to-cluster mapping loaded: {len(sequence)} real days -> "
          f"{len(recurrence_count)} representative days.")
    return sequence, recurrence_count


def load_technology_data_from_db(db_path, tech_selections):
    """
    Loads and processes technology data from a structured database.

    This function reads a comprehensive technology datasheet, filters it based on
    user selections for technology, year, and scenario, and structures the
    data into a nested dictionary for use in the Pyomo model.

    Parameters:
        db_path (str): The file path to the technology database Excel file.
        tech_selections (dict): A dictionary specifying which technologies to load.
            Example:
            {
                'Battery': [('lithium', 2015, 'ctrl'), ('na-s', 2015, 'ctrl')],
                'Hydrogen Storage': [('tanks', 2019, 'ctrl')],
                'Fuel Cell': [('sofc', 2022, 'ctrl'), ('pemfc', 2022, 'ctrl')],
                'Electrolyzer': [('ael', 2022, 'ctrl'), ('pem', 2022, 'ctrl')]
            }

    Returns:
        dict: A nested dictionary containing all parameters for the selected
              technologies, organized by component type. Returns None on error.
    """
    try:
        # Load the entire database sheet into one DataFrame
        db_df = pd.read_csv(db_path) 
    except FileNotFoundError:
        print(f"Error: The technology database file was not found at '{db_path}'")
        return None

    # This will be the main dictionary that holds all our structured data
    all_tech_data = {}

    # Components whose raw database values are per-reference-unit and
    # therefore require normalisation to a per-MWh basis.
    COMPONENTS_REQUIRING_NORMALISATION = ('Battery', 'Hydrogen Storage')

    # Iterate over each component type (e.g., 'Battery', 'Fuel Cell')
    for component, selections in tech_selections.items():
        all_tech_data[component] = {}
        
        # Iterate over each specific technology selected for that component
        for tech_name, year, est in selections:
            # Filter the database for the specific technology combination
            tech_df = db_df[
                (db_df['tech_name'] == tech_name) &
                (db_df['year'] == year) &
                (db_df['est'] == est)
            ]

            if tech_df.empty:
                print(f"Warning: No data found for {tech_name} ({year}, {est}). Skipping.")
                continue

            # Pivot the filtered data to get a dictionary of {variable: value}
            # This is the most crucial step for creating a structured output
            params = tech_df.set_index('variable')['value'].to_dict()

            # Convert CAPEX from million euros (as stored in the database)
            # to euros, so all cost parameters are consistently in real €
            # matching the market price parameters (lambda_d, lambda_up, lambda_dw).
            if 'capex_meur' in params:
                params['capex_meur'] = params['capex_meur'] * 1e6

            # Add this technology's parameters to our main dictionary
            all_tech_data[component][tech_name] = params

        # Normalise Battery and Hydrogen Storage parameters to a per-MWh
        # basis, so that continuous capacity scaling can be applied.
        if component in COMPONENTS_REQUIRING_NORMALISATION and all_tech_data[component]:
            all_tech_data[component] = normalize_capacity_parameters(all_tech_data[component])

    print("✅ Technology database loaded and processed successfully.")
    return all_tech_data