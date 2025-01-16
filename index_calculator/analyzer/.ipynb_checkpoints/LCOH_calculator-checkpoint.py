import math
import numpy as np

# Stack Replacement during economic lifetime of the electrolysis unit
def calculate_stack_replacements(economic_lifetime, operating_hours, stack_durability):
    return math.floor((economic_lifetime*operating_hours)/stack_durability)

# Energy Consumption per kg
def calculate_energy_consumption_per_kg(energy_consumption, stack_degradation, stack_durability, stack_replacements, operating_hours, economic_lifetime):
    return (energy_consumption * (1+(stack_degradation*stack_durability/1000))+energy_consumption)/2*(stack_replacements*stack_durability)/(operating_hours*economic_lifetime)+(energy_consumption*(1+(stack_degradation*((operating_hours*economic_lifetime)-(stack_replacements*stack_durability))/1000))+energy_consumption)/2*((operating_hours*economic_lifetime)-(stack_replacements*stack_durability))/(operating_hours*economic_lifetime)

def calculate_capex(electrolyser_capex, cost_of_capital, economic_lifetime, hydrogen_output):
    return electrolyser_capex/ npv(hydrogen_output/economic_lifetime, economic_lifetime, cost_of_capital)

def npv(hydrogen_output_per_year, lifetime_years, cost_of_capital):
    npv = 0  
    for year in range(1, int(lifetime_years)+1):  # Handle complete years, first year is discounted right away
        discounted_value = hydrogen_output_per_year / ((1 + cost_of_capital) ** (year ))
        npv += discounted_value
    return npv

# Components of Total LCOH:

def calculate_capex_euro_per_kg(electrolyser_capex, cost_of_capital, economic_lifetime, hyrodgen_output):
    capex_euro_per_kg = electrolyser_capex / hyrodgen_output
    capex_euro_per_kg = calculate_capex(electrolyser_capex, cost_of_capital, economic_lifetime, hyrodgen_output)
    return capex_euro_per_kg

def calculate_electricity_cost(energy_consumption_MWh, average_electricity_costs, hyrodgen_output):
    cost_of_energy = energy_consumption_MWh * average_electricity_costs
    electricity_cost = cost_of_energy / hyrodgen_output
    return electricity_cost

def calculate_other_opex_costs(economic_lifetime, operating_hours, stack_durability, stack_replacement_costs, electrolyser_capex, other_opex, hyrodgen_output):
    stack_replacements = calculate_stack_replacements(economic_lifetime, operating_hours, stack_durability)
    stack_replacement_costs_eur = stack_replacement_costs * electrolyser_capex * stack_replacements
    other_opex_eur = electrolyser_capex * other_opex * economic_lifetime
    other_opex_costs = (other_opex_eur + stack_replacement_costs_eur)/hyrodgen_output
    return other_opex_costs

def calculate_grid_fees_euro_per_kg(energy_consumption_MWh, grid_fees, hyrodgen_output):
    grid_fees_euro = energy_consumption_MWh * grid_fees
    grid_fees_euro_per_kg = grid_fees_euro / hyrodgen_output
    return grid_fees_euro_per_kg

def calculate_electricity_taxes_euro_per_kg(energy_consumption_MWh, electricity_taxes, hydrogen_output):
    electricity_taxes_euro = energy_consumption_MWh * electricity_taxes
    electricity_taxes_euro_per_kg = electricity_taxes_euro / hydrogen_output
    return electricity_taxes_euro_per_kg

def calculate_subsidies_euro_per_kg(electroylser_capex_subsidy, electrolyser_installed_power, hydrogen_feed_in_tariff_or_green_premium, economic_lifetime, hydrogen_output, reduction_of_grid_fees_or_electricity_taxes, energy_consumption, cost_of_capital):
    subsidies = -1*(((electroylser_capex_subsidy*electrolyser_installed_power)/ npv(hydrogen_output/economic_lifetime, economic_lifetime, cost_of_capital)) + ((hydrogen_feed_in_tariff_or_green_premium*hydrogen_output+reduction_of_grid_fees_or_electricity_taxes*energy_consumption)/ hydrogen_output))
    return subsidies
    
def calculate_oxygen_revenues_euro_per_kg(hydrodgen_output, oxygen_sale_price): 
    """
    Calculates the oxygen revenues in Euro per Kg, using the user specified input parameters "hydrogen ouptut" and "oxygen sale price"
    """
    oxygen_output = hydrodgen_output * 8
    oxygen_revenues_euro = oxygen_output * (oxygen_sale_price)/1000
    oxygen_revenues_euro_per_kg = -1*(oxygen_revenues_euro/hydrodgen_output)
    return oxygen_revenues_euro_per_kg


#------------------------------------------------

def LCOH_calculation(installed_power, capex, energy_consumption, stack_durability, stack_degradation, stack_replacement_costs, other_opex, operating_hours, average_electricity_costs, grid_fees, electricity_taxes, electrolyser_capex_subsidy, hydrogen_feed_in_tariff_or_green_premium, reduction_of_grid_fees_or_electricity, oxygen_sale_price):
    """
    An entire LCOH calculation based on the users input values / default-input values.

    Default Values not specified by the user:
     - cost of capital at 0.06
     - economic lifetime at 25 (years)

    """

    # Generall Calculations
    cost_of_capital = 0.06 # default value
    economic_lifetime = 25 # default value
    stack_replacement = calculate_stack_replacements(economic_lifetime, operating_hours, stack_durability)
    energy_consumption_per_kg = calculate_energy_consumption_per_kg(energy_consumption, stack_degradation, stack_durability, stack_replacement, operating_hours, economic_lifetime)
    capacity = installed_power / energy_consumption_per_kg
    hydrodgen_output = operating_hours * capacity * economic_lifetime
    energy_consumption_MWh = (hydrodgen_output * energy_consumption_per_kg)/1000
    
    electrolyser_capex = installed_power * capex
    # Problem here
    capex_euro_per_kg = calculate_capex_euro_per_kg(electrolyser_capex, cost_of_capital, economic_lifetime, hydrodgen_output)
    # Electricity_Costs Calculation:
    electricity_cost = calculate_electricity_cost(energy_consumption_MWh, average_electricity_costs, hydrodgen_output)
    # Other OPEX Costs
    other_opex_costs = calculate_other_opex_costs(economic_lifetime, operating_hours, stack_durability, stack_replacement_costs, electrolyser_capex, other_opex, hydrodgen_output)
    # Grid Fees
    grid_fees_euro_per_kg = calculate_grid_fees_euro_per_kg(energy_consumption_MWh, grid_fees, hydrodgen_output)
    # Electricity Taxes
    electricity_taxes_euro_per_kg = calculate_electricity_taxes_euro_per_kg(energy_consumption_MWh, electricity_taxes, hydrodgen_output)
    # Subsidies
    subsidies_euro_per_kg = calculate_subsidies_euro_per_kg(electrolyser_capex_subsidy, installed_power, hydrogen_feed_in_tariff_or_green_premium, economic_lifetime, hydrodgen_output, reduction_of_grid_fees_or_electricity, energy_consumption, cost_of_capital)
    # Oxygen
    oxygen_revenues_euro_per_kg = calculate_oxygen_revenues_euro_per_kg(hydrodgen_output, oxygen_sale_price)
    # Final / Total LCOH:
    total_LCOH = capex_euro_per_kg + electricity_cost + other_opex_costs + grid_fees_euro_per_kg + electricity_taxes_euro_per_kg + subsidies_euro_per_kg + oxygen_revenues_euro_per_kg
    return total_LCOH



#---------------------------------------- Waterfall plot for LCOH and its components --------------------------------

import plotly.graph_objects as go
import numpy as np

def waterfall(installed_power, capex, energy_consumption, stack_durability, stack_degradation, stack_replacement_costs, other_opex, operating_hours, average_electricity_costs, grid_fees, electricity_taxes, electrolyser_capex_subsidy, hydrogen_feed_in_tariff_or_green_premium, reduction_of_grid_fees_or_electricity, oxygen_sale_price):
    """
    Returns a waterfall plot of the LCOH and its components.

    The parameters are input values given by the user or using the default values.
    """
    cost_of_capital = 0.06 # default value
    economic_lifetime = 25 # default value
    stack_replacement = calculate_stack_replacements(economic_lifetime, operating_hours, stack_durability)
    energy_consumption_per_kg = calculate_energy_consumption_per_kg(energy_consumption, stack_degradation, stack_durability, stack_replacement, operating_hours, economic_lifetime)
    capacity = installed_power / energy_consumption_per_kg
    hydrogen_output = operating_hours * capacity * economic_lifetime
    energy_consumption_MWh = (hydrogen_output * energy_consumption_per_kg)/1000
    electrolyser_capex = installed_power * capex

    capex_euro_per_kg = calculate_capex_euro_per_kg(electrolyser_capex, cost_of_capital, economic_lifetime, hydrogen_output)
    electricity_cost = calculate_electricity_cost(energy_consumption_MWh, average_electricity_costs, hydrogen_output)
    other_opex_costs = calculate_other_opex_costs(economic_lifetime, operating_hours, stack_durability, stack_replacement_costs, electrolyser_capex, other_opex, hydrogen_output)
    grid_fees_euro_per_kg = calculate_grid_fees_euro_per_kg(energy_consumption_MWh, grid_fees, hydrogen_output)
    electricity_taxes_euro_per_kg = calculate_electricity_taxes_euro_per_kg(energy_consumption_MWh, electricity_taxes, hydrogen_output)
    subsidies_euro_per_kg = calculate_subsidies_euro_per_kg(electrolyser_capex_subsidy, installed_power, hydrogen_feed_in_tariff_or_green_premium, economic_lifetime, hydrogen_output, reduction_of_grid_fees_or_electricity, energy_consumption, cost_of_capital)
    oxygen_revenues_euro_per_kg = calculate_oxygen_revenues_euro_per_kg(hydrogen_output, oxygen_sale_price)
    
    total_LCOH = (
    capex_euro_per_kg +
    electricity_cost +
    other_opex_costs +
    grid_fees_euro_per_kg +
    electricity_taxes_euro_per_kg +
    subsidies_euro_per_kg +
    oxygen_revenues_euro_per_kg)  

    # Data dictionary
    df = {
        "Capex": capex_euro_per_kg,
        "Electricity Cost": electricity_cost,
        "Other Opex": other_opex_costs,
        "Grid Fees": grid_fees_euro_per_kg,
        "Electricity Taxes": electricity_taxes_euro_per_kg,
        "Subsidies": subsidies_euro_per_kg,
        "Oxygen": oxygen_revenues_euro_per_kg,
        "Total LCOH": total_LCOH
    }

    # Stacking data
    bottom = np.array([0, capex_euro_per_kg, electricity_cost, other_opex_costs,
                    grid_fees_euro_per_kg, electricity_taxes_euro_per_kg,
                    subsidies_euro_per_kg, 0])
    bottom = np.cumsum(bottom)
    bottom[7] = 0  # Set the last bottom to 0 for the total LCOH

    # Bar colors
    color = ["blue", "yellow", "cyan", "green", "brown", "pink", "pink", "grey"]

    # Create figure
    fig = go.Figure()

    # Add bars for each component
    for i, (label, value) in enumerate(df.items()):
        if i == 0:
            # For the first bar, there's no bottom
            fig.add_trace(go.Bar(x=[label], y=[value], name=label, 
                                marker_color=color[i],
                                text=value, textposition='inside'))
        else:
            # For other bars, stack them on top of the previous ones
            fig.add_trace(go.Bar(x=[label], y=[value], name=label, 
                                marker_color=color[i], 
                                text=value, textposition='inside',
                                base=bottom[i]))  # Use bottom for stacking

    # Update layout
    fig.update_layout(
        title="LCOH Cost Breakdown",
        xaxis_title="Cost Components",
        yaxis_title="LCOH cost (Euro/Kg)",
        barmode='stack',
        height=600
    )

    # Show figure
    return fig