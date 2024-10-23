import pandas as pd

# variable mappings in Excel are not fully standardized - charge efficiency has slight alterations in phrasing among different technologies for example
variable_mappings = {
    "151a Hydrogen Storage - Tanks": {
        "specific_investment": "Specific investment [MEUR/MWh]",
        "energy_storage_capacity": "Energy storage capacity for one unit [MWh]",
        "fixed_o_m": "Fixed O&M [EUR/MW/year]",
        "variable_o_m": "Variable O&M [EUR/MWh]",
        "lifetime_years": "Technical lifetime [years]",
        "construction_years": "Construction time [years]",
        "charge_efficiency": "Round trip efficiency [%]",
    },
    "151b Hydrogen Storage - LOHC": {
        "specific_investment": "Specific investment [MEUR/MWh]",
        "energy_storage_capacity": "Energy storage capacity for one unit [MWh]",
        "fixed_o_m": "Fixed O&M [EUR/MW/year]",
        "variable_o_m": "Variable O&M [EUR/MWh]",
        "lifetime_years": "Technical lifetime [years]",
        "construction_years": "Construction time [years]",
        "charge_efficiency": "Round trip efficiency [%]",
    },
    "151c Hydrogen Storage - Caverns": {
        "specific_investment": "Specific investment [MEUR/MWh]",
        "energy_storage_capacity": "Energy storage capacity for one unit [MWh]",
        "fixed_o_m": "Fixed O&M [EUR/MW/year]",
        "variable_o_m": "Variable O&M [EUR/MWh]",
        "lifetime_years": "Technical lifetime [years]",
        "construction_years": "Construction time [years]",
        "charge_efficiency": "Round trip efficiency [%]",
    },
    "180 Lithium Ion Battery": {
        "specific_investment": "Specific investment [MEUR/MWh]",
        "energy_storage_capacity": "Energy storage capacity for one unit [MWh]",
        "fixed_o_m": "Fixed O&M [kEUR/MW/year]",
        "variable_o_m": "Variable O&M [EUR/MWh]",
        "lifetime_cycles": "Lifetime in total number of cycles",
        "lifetime_years": "Technical lifetime [years]",
        "construction_years": "Construction time [years]",
        "charge_efficiency": "Round trip efficiency [%] DC",
    },
    "181 Vanadium Redox Flow Battery": {
        "specific_investment": "Specific investment [MEUR/MWh]",
        "energy_storage_capacity": "Energy storage capacity for one unit [MWh]",
        "fixed_o_m": "Fixed O&M [% total investment]",
        "variable_o_m": "Variable O&M [EUR/MWh]",
        "lifetime_cycles": "Lifetime in total number of cycles",
        "lifetime_years": "Technical lifetime [years]",
        "construction_years": "Construction time [years]",
        "charge_efficiency": "Round trip efficiency - DC [%]",
    },
    "182 Na-S Battery": {
        "specific_investment": "Specific investment [MEUR/MWh]",
        "energy_storage_capacity": "Energy storage capacity for one unit [MWh)",
        "fixed_o_m": "Fixed O&M [% total investment]",
        "variable_o_m": "Variable O&M [EUR/MWh]",
        "lifetime_cycles": "Lifetime in total number of cycles",
        "lifetime_years": "Technical lifetime [years]",
        "construction_years": "Construction time [years]",
        "charge_efficiency": "Round trip efficiency - DC [%]",
    },
    "183 Na-NiCl2 Battery": {
        "specific_investment": "Specific investment [MEUR/MWh]",
        "energy_storage_capacity": "Energy storage capacity for one unit [MWh]",
        "fixed_o_m": "Fixed O&M [% total investment]",
        "variable_o_m": "Variable O&M [EUR/MWh]",
        "lifetime_cycles": "Lifetime in total number of cycles",
        "lifetime_years": "Technical lifetime [years]",
        "construction_years": "Construction time [years]",
        "charge_efficiency": "Round trip efficiency  DC[%]",
    }
    # add more db mappings here as needed
}

def sum_discounted_years(value, lifetime_years, construction_years, discount_rate):
    discounted_sum = 0  
    for year in range(1, int(lifetime_years)+1):  # Handle complete years, first year is discounted right away
        discounted_value = value / ((1 + discount_rate) ** (year + construction_years))
        discounted_sum += discounted_value
    
    return discounted_sum

def calculate_LCOS(
    df=None, 
    year=None, 
    est=None, 
    db_name=None, 
    electricity_price=46.18, 
    discount_rate=0.05,
    specific_investment=None,
    energy_storage_capacity=None,
    fixed_o_m=None,
    variable_o_m=None,
    lifetime_cycles=None,
    lifetime_years=None,
    construction_years=None,
    charge_efficiency=None
):
    
    # Check if any of the customizable parameters are not provided
    if (specific_investment is None or 
        energy_storage_capacity is None or 
        fixed_o_m is None or 
        variable_o_m is None or 
        lifetime_cycles is None or 
        lifetime_years is None or 
        construction_years is None or 
        charge_efficiency is None):
        
        if df is None or year is None or est is None or db_name is None:
            raise ValueError("DataFrame, year, est and db_name must be provided to look up default values when parameters are not fully specified.")
    
    if db_name is not None:
        # Get the variable names for the specific db
        var_map = variable_mappings.get(db_name)
        if not var_map:
            raise ValueError(f"No variable mappings found for database '{db_name}'")
    else:
        var_map = None
    
    # Use custom or dataframe-based specific investment
    if specific_investment is None:
        specific_investment = df.loc[
            (df["Variable"] == var_map["specific_investment"]) & (df["Year"] == year) & (df["est"] == est)
        ]["Value"].values[0]

    # Use custom or dataframe-based energy storage capacity
    if energy_storage_capacity is None:
        energy_storage_capacity = df.loc[
            (df["Variable"] == var_map["energy_storage_capacity"]) & (df["Year"] == year) & (df["est"] == est)
        ]["Value"].values[0]

    # Use custom or dataframe-based fixed O&M
    if fixed_o_m is None:
        fixed_o_m = df.loc[
            (df["Variable"] == var_map["fixed_o_m"]) & (df["Year"] == year) & (df["est"] == est)
        ]["Value"].values[0]
        
        # Adjust fixed O&M to standard kEUR unit
        if var_map["fixed_o_m"] == "Fixed O&M [EUR/MW/year]":
            fixed_o_m = fixed_o_m / 1000
    
        # Adjust fixed O&M if it's a percentage of total investment
        if var_map["fixed_o_m"] == "Fixed O&M [% total investment]":
            fixed_o_m = fixed_o_m * specific_investment * energy_storage_capacity * 1000000
        

    # Use custom or dataframe-based variable O&M
    if variable_o_m is None:
        variable_o_m = df.loc[
            (df["Variable"] == var_map["variable_o_m"]) & (df["Year"] == year) & (df["est"] == est)
        ]["Value"].values[0]

    # Use custom or dataframe-based lifetime cycles
    if lifetime_cycles is None:
        try:
            lifetime_cycles = float(df.loc[
                (df["Variable"] == var_map["lifetime_cycles"]) & (df["Year"] == year) & (df["est"] == est)
            ]["Value"].values[0])
        except (KeyError, IndexError):
            # Handle specific default cases based on the db_name
            if db_name == "151a Hydrogen Storage - Tanks": 
                lifetime_cycles = 11250
            elif db_name == "151b Hydrogen Storage - LOHC": 
                lifetime_cycles = 1000
            elif db_name == "151c Hydrogen Storage - Caverns":
                lifetime_cycles = 200
                
    if(lifetime_cycles == 0 and db_name == "181 Vanadium Redox Flow Battery"):
        lifetime_cycles = 13000 # https://www.irena.org/-/media/Files/IRENA/Agency/Publication/2017/Oct/IRENA_Electricity_Storage_Costs_2017.pdf#page=124
    
    # Use custom or dataframe-based lifetime years
    if lifetime_years is None:
        lifetime_years = df.loc[
            (df["Variable"] == var_map["lifetime_years"]) & (df["Year"] == year) & (df["est"] == est)
        ]["Value"].values[0]

    # Use custom or dataframe-based construction years
    if construction_years is None:
        construction_years = df.loc[
            (df["Variable"] == var_map["construction_years"]) & (df["Year"] == year) & (df["est"] == est)
        ]["Value"].values[0]

    # Use custom or dataframe-based charge efficiency
    if charge_efficiency is None:
        charge_efficiency = float(df.loc[
            (df["Variable"] == var_map["charge_efficiency"]) & (df["Year"] == year) & (df["est"] == est)
        ]["Value"].values[0])
    
    # Handle missing charge efficiency
    if charge_efficiency == 0:
        charge_efficiency = 1
        print("Charge efficiency missing: assumed 100%")

    # Perform calculations
    annual_energy_output = lifetime_cycles / lifetime_years * energy_storage_capacity
    total_capex = specific_investment * energy_storage_capacity * 1000000  # Convert MEUR to EUR

    # Calculate annual OPEX and charging costs
    annual_opex = fixed_o_m * energy_storage_capacity * 1000 + variable_o_m * annual_energy_output
    annual_charging = electricity_price * annual_energy_output / charge_efficiency

    # LCOS calculation
    LCOS = (
        (total_capex 
            + sum_discounted_years(annual_opex, lifetime_years, construction_years, discount_rate) 
            + sum_discounted_years(annual_charging, lifetime_years, construction_years, discount_rate))
        / sum_discounted_years(annual_energy_output, lifetime_years, construction_years, discount_rate)
    )

    return LCOS  # Return the calculated LCOS (EUR/MWh)

def calculate_LCOE(
    df=None, 
    year=None, 
    est=None, 
    discount_rate=0.05,
    capex_investment=None,
    generating_capacity=None,
    fixed_o_m=None,
    variable_o_m=None,
    lifetime_loads=None,
    lifetime_years=None,
    construction_years=None,
    load_degradation=None
):
    # Check if any of the customizable parameters are not provided
    if (capex_investment is None or 
        generating_capacity is None or 
        fixed_o_m is None or 
        variable_o_m is None or 
        lifetime_loads is None or 
        lifetime_years is None or 
        construction_years is None or 
        load_degradation is None):
        
        if df is None or year is None or est is None:
            raise ValueError("DataFrame, year and est must be provided to look up default values when parameters are not fully specified.")
    
    # Use custom or dataframe-based CAPEX investment
    if capex_investment is None:
        capex_investment = df.loc[(df["Variable"] == "Nominal investment (*total) [MEUR/MW_e]") 
            & (df["Year"] == year ) 
            & (df["est"] == est)]["Value"].values[0]

    # Use custom or dataframe-based generating capacity
    if generating_capacity is None:
        generating_capacity = df.loc[(df["Variable"] == "Generating capacity for one unit [MW_e]") 
            & (df["Year"] == year ) 
            & (df["est"] == est)]["Value"].values[0]

    # Use custom or dataframe-based fixed O&M
    if fixed_o_m is None:
        fixed_o_m = df.loc[(df["Variable"] == "Fixed O&M (*total) [EUR/MW_e/y]") 
            & (df["Year"] == year ) 
            & (df["est"] == est)]["Value"].values[0]

    # Use custom or dataframe-based variable O&M
    if variable_o_m is None:
        try:
            variable_o_m = df.loc[(df["Variable"] == "Variable O&M [EUR/MWh]") 
                                & (df["Year"] == year ) 
                                & (df["est"] == est)]["Value"].values[0]
        except (IndexError, KeyError):
            variable_o_m = 0

    # Use custom or dataframe-based lifetime loads
    if lifetime_loads is None:
        lifetime_loads = df.loc[(df["Variable"] == "Average annual full-load hours [MWh_e/MW_e]") 
            & (df["Year"] == year ) 
            & (df["est"] == est)]["Value"].values[0]

    # Use custom or dataframe-based lifetime years
    if lifetime_years is None:
        lifetime_years = df.loc[(df["Variable"] == "Technical lifetime [years]") 
            & (df["Year"] == year ) 
            & (df["est"] == est)]["Value"].values[0]

    # Use custom or dataframe-based construction years
    if construction_years is None:
        construction_years = df.loc[(df["Variable"] == "Construction time [years]") 
            & (df["Year"] == year ) 
            & (df["est"] == est)]["Value"].values[0]

    # Use custom or dataframe-based load degradation
    if load_degradation is None:
        load_degradation = df.loc[(df["Variable"] == "Average annual degradation of full-load hours []") 
            & (df["Year"] == year ) 
            & (df["est"] == est)]["Value"].values[0]

    # Energy and cost calculations
    annual_energy_output = lifetime_loads * generating_capacity
    total_capex = capex_investment * generating_capacity * 1000000 # conversion MEUR to EUR
    annual_opex = fixed_o_m * generating_capacity + variable_o_m * annual_energy_output
    
    # LCOE calculation
    LCOE = (
        (total_capex 
            + sum_discounted_years(annual_opex, lifetime_years, construction_years, discount_rate))
        / sum_discounted_years(annual_energy_output, lifetime_years, construction_years, discount_rate + load_degradation)
    )

    return LCOE # EUR/MWh