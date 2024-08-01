import pandas as pd

def sum_discounted_years(value, lifetime_years, construction_years, discount_rate):
    discounted_sum = 0  
    for year in range(1, int(lifetime_years)+1):  # Handle complete years, first year is discounted right away
        discounted_value = value / ((1 + discount_rate) ** (year + construction_years))
        discounted_sum += discounted_value
    
    return discounted_sum


def calculate_LCOS(df, year, est, electricity_price, discount_rate):

    specific_investment = df.loc[(df["Variable"] == "Specific investment [MEUR/MWh]") 
       & (df["Year"] == year ) 
       & (df["est"] == est)]["Value"].values[0]

    energy_storage_capacity = df.loc[(df["Variable"] == "Energy storage capacity for one unit [MWh]") 
       & (df["Year"] == year ) 
       & (df["est"] == est)]["Value"].values[0]

    output_capacity = df.loc[(df["Variable"] == "Output capacity for one unit [MW]") 
       & (df["Year"] == year ) 
       & (df["est"] == est)]["Value"].values[0]

    fixed_o_m = df.loc[(df["Variable"] == "Fixed O&M [kEUR/MW/year]") 
       & (df["Year"] == year ) 
       & (df["est"] == est)]["Value"].values[0]

    variable_o_m = df.loc[(df["Variable"] == "Variable O&M [EUR/MWh]") 
       & (df["Year"] == year ) 
       & (df["est"] == est)]["Value"].values[0] 

    lifetime_cycles = df.loc[(df["Variable"] == "Lifetime in total number of cycles") 
       & (df["Year"] == year ) 
       & (df["est"] == est)]["Value"].values[0] 

    lifetime_years = df.loc[(df["Variable"] == "Technical lifetime [years]") 
       & (df["Year"] == year ) 
       & (df["est"] == est)]["Value"].values[0]  

    construction_years = df.loc[(df["Variable"] == "Construction time [years]") 
       & (df["Year"] == year ) 
       & (df["est"] == est)]["Value"].values[0]  

    charge_efficiency = int(df.loc[(df["Variable"] == "- Charge efficiency [%]") 
       & (df["Year"] == year ) 
       & (df["est"] == est)]["Value"].values[0]) 


    annual_energy_output = lifetime_cycles / lifetime_years * energy_storage_capacity
    total_capex = specific_investment * energy_storage_capacity * 1000000
    annual_opex = fixed_o_m * energy_storage_capacity * 1000 + variable_o_m * annual_energy_output
    annual_charging = electricity_price * annual_energy_output / charge_efficiency

    LCOS = (
    (total_capex 
        + sum_discounted_years(annual_opex, lifetime_years, construction_years, discount_rate) 
        + sum_discounted_years(annual_charging, lifetime_years, construction_years, discount_rate))
    / sum_discounted_years(annual_energy_output, lifetime_years, construction_years, discount_rate)
        )

    return LCOS # EUR/MWh