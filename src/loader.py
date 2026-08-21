"""Scenario data for `src/model.py`.

Technology parameters do not come from here: every component is priced by a keyed surface in
`src/technology_surface_keying/`.
"""

import pandas as pd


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
