import pandas as pd
from src.cleaner import *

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
            
            # Add this technology's parameters to our main dictionary
            all_tech_data[component][tech_name] = params

    print("✅ Technology database loaded and processed successfully.")
    return all_tech_data