import pandas as pd


SEASONS = ['Spring', 'Summer', 'Fall', 'Winter']


def clusters_per_season(df, source=''):
    """Number of representative days (price regimes) per season, n, in a scenario dataset or a
    day-to-cluster mapping (rows with 'Season' and 'Cluster'). Representative day
    k = season_idx * n + cluster covers hours t = 24 k .. 24 k + 23, so every season must have
    the same n and its clusters must be labelled 0 .. n-1. The paper's dataset has n = 3; the
    tier-2 variants have 5 or 6."""
    labels = {s: sorted(int(c) for c in df.loc[df['Season'] == s, 'Cluster'].unique())
              for s in SEASONS}
    sizes = {len(v) for v in labels.values()}
    if len(sizes) != 1 or 0 in sizes or any(v != list(range(len(v))) for v in labels.values()):
        raise ValueError(f"{source or 'data'}: every season needs clusters 0..n-1 with the same n; "
                         f"found {labels}")
    return sizes.pop()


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
            # Fixed O&M basis is taken from whichever column the database
            # carries, so old and new databases keep their own meaning:
            #   fixed_om_per_mwh_annual -- per MWh of energy capacity, as the
            #     surface_parameter_tables workbooks define it (2.0-2.5% of the
            #     per-MWh capex). Used directly: it is already the per-MWh rate
            #     that model.py multiplies by z_cap.
            #   fixed_om_per_mw_annual  -- legacy DEA-schema databases, where the
            #     figure really is per MW and must be converted with gamma.
            if 'fixed_om_per_mwh_annual' in params:
                params['c_fom_normalized'] = params['fixed_om_per_mwh_annual']
            else:
                params['c_fom_normalized'] = params.get('fixed_om_per_mw_annual', 0) * max(params['gamma_ch'], params['gamma_dis'])
        else:
            print(f"Warning: '{tech}' has zero or missing '{capacity_key}'; "
                  f"gamma_ch, gamma_dis, c_cap_normalized set to 0.")
            params['gamma_ch'] = params['gamma_dis'] = params['c_cap_normalized'] = params['c_fom_normalized'] = 0
    return tech_dict


def load_combined_scenario_price_data(csv_path, year, area=None):
    """
    Loads the combined PV generation + price scenario dataset (e.g.
    dataset_3_generation_price_scenarios.csv), filters it to a single
    year (and, for datasets covering multiple regions, a single area),
    and flattens it into the dictionaries required by the Pyomo model --
    replacing both load_and_process_scenario_data and load_price_data,
    since day-ahead/balancing prices are now genuinely scenario-dependent
    (unlike the old synthetic price data).

    Parameters:
        csv_path (str): path to the combined dataset CSV. Columns vary
            slightly by source: the German dataset uses 'TSO'/'Plant_MW'
            (single region, area filtering not required); the US dataset
            uses 'Area'/'Farm'/'Farm_MW' (multiple regions -- 'area' MUST
            be given, or rows from different regions will collide).
        year (int): the single year to filter to (must match the year
            used in config.yaml's technologies_to_optimize).
        area (str, optional): the region/TSO to filter to (e.g.
            'PJM_East', 'CAISO', 'TenneT'). Required whenever the source
            file covers more than one region.

    Returns:
        tuple: (e_data, pi_data, scenarios, lambda_d_data, lambda_up_data, lambda_dw_data)
    """
    try:
        df = pd.read_csv(csv_path)
    except FileNotFoundError:
        print(f"Error: The file '{csv_path}' was not found.")
        return None, None, None, None, None, None, None

    df = df[df['Year'] == year]

    area_col = 'Area' if 'Area' in df.columns else ('TSO' if 'TSO' in df.columns else None)
    if area_col is not None:
        n_regions = df[area_col].nunique()
        if n_regions > 1 and area is None:
            print(f"Error: '{csv_path}' contains {n_regions} regions ({sorted(df[area_col].unique())}) "
                  f"for Year={year}, but no 'area' was specified. Pass area=... to disambiguate.")
            return None, None, None, None, None, None, None
        if area is not None:
            df = df[df[area_col] == area]

    df = df.reset_index(drop=True)
    if df.empty:
        print(f"Error: No rows found for Year={year}"
              f"{f', {area_col}={area}' if area else ''} in '{csv_path}'.")
        return None, None, None, None, None, None, None

    capacity_col = 'Farm_MW' if 'Farm_MW' in df.columns else ('Plant_MW' if 'Plant_MW' in df.columns else None)
    plant_capacity_mw = float(df[capacity_col].iloc[0]) if capacity_col is not None else None

    seasons = SEASONS
    HOURS_PER_DAY = 24
    CLUSTERS_PER_SEASON = clusters_per_season(df, csv_path)

    scenario_ids = sorted(df['Scenario_ID'].unique())
    scenarios = ['w' + str(i) for i in scenario_ids]

    e_data, pi_data = {}, {}
    lambda_d_data, lambda_up_data, lambda_dw_data = {}, {}, {}

    for _, row in df.iterrows():
        season_idx = seasons.index(row['Season'])
        cluster_idx = int(row['Cluster'])
        scen = 'w' + str(int(row['Scenario_ID']))
        joint_prob = row['Season_Prob'] * row['Cluster_Prob'] * row['Scenario_Prob']

        for h in range(HOURS_PER_DAY):
            t_flat = (season_idx * CLUSTERS_PER_SEASON * HOURS_PER_DAY) + \
                     (cluster_idx * HOURS_PER_DAY) + h
            e_data[(t_flat, scen)] = row[f'PV_Hour_{h}']
            pi_data[(t_flat, scen)] = joint_prob
            lambda_d_data[(t_flat, scen)] = row[f'Price_Hour_{h}']
            lambda_up_data[(t_flat, scen)] = row[f'Price_Up_Hour_{h}']
            lambda_dw_data[(t_flat, scen)] = row[f'Price_Down_Hour_{h}']

    print(f"✅ Combined scenario/price data loaded for year {year}: "
          f"{len(scenarios)} scenarios, {len(df)} rows, "
          f"plant capacity = {plant_capacity_mw} MW.")
    return e_data, pi_data, scenarios, lambda_d_data, lambda_up_data, lambda_dw_data, plant_capacity_mw


def load_day_to_cluster_mapping(mapping_csv_path, year=None, area=None):
    """
    Loads the real-calendar-day -> representative-day mapping produced by
    the scenario-generation notebooks, optionally filtering to a single
    year (and, for multi-region files, a single area), and converts it
    into the representative-day index k (0 .. 4n-1 for n regimes per
    season; 0-11 in the paper's dataset) convention used throughout
    the rest of the model (k = season_idx*n + cluster_idx, matching
    t_flat = k*24 + hour in load_combined_scenario_price_data).

    Parameters:
        mapping_csv_path (str): path to the (possibly multi-year/region)
            day_to_cluster_mapping.csv (columns: Date, Season, Cluster,
            and optionally Year, Area/TSO).
        year (int, optional): filter to this year; required if the file
            covers multiple years.
        area (str, optional): filter to this region; required if the
            file covers multiple regions.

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

    if year is not None and 'Year' in mapping_df.columns:
        mapping_df = mapping_df[mapping_df['Year'] == year]
    area_col = 'Area' if 'Area' in mapping_df.columns else ('TSO' if 'TSO' in mapping_df.columns else None)
    if area is not None and area_col is not None:
        mapping_df = mapping_df[mapping_df[area_col] == area]

    mapping_df = mapping_df.sort_values('Date').reset_index(drop=True)

    seasons = SEASONS
    CLUSTERS_PER_SEASON = clusters_per_season(mapping_df, mapping_csv_path)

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