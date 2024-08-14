import math
import numpy as np

# Stack Replacement during economic lifetime of the electrolysis unit
def calculate_stack_replacements(economic_lifetime, operating_hours, stack_durability):
    return math.floor((economic_lifetime*operating_hours)/stack_durability)

# Energy Consumption per kg
def calculate_energy_consumption_per_kg(energy_consumption, stack_degradation, stack_durability, stack_replacements, operating_hours, economic_lifetime):
    return (energy_consumption * (1+(stack_degradation*stack_durability/1000))+energy_consumption)/2*(stack_replacements*stack_durability)/(operating_hours*economic_lifetime)+(energy_consumption*(1+(stack_degradation*((operating_hours*economic_lifetime)-(stack_replacements*stack_durability))/1000))+energy_consumption)/2*((operating_hours*economic_lifetime)-(stack_replacements*stack_durability))/(operating_hours*economic_lifetime)

def calculate_capex(electrolyser_capex, cost_of_capital, hydrogen_output):
    return electrolyser_capex/ np.npv(cost_of_capital, hydrogen_output)

def calculate_subsidies_euro_per_kg(electroylser_capex_subsidy, electrolyser_installed_power, hydrogen_feed_in_tariff_or_green_premium, hydrogen_output, reduction_of_grid_fees_or_electricity_taxes, energy_consumption, cost_of_capital):
    subsidies = -1*(((electroylser_capex_subsidy*electrolyser_installed_power)/ np.npv(cost_of_capital, hydrogen_output)) + ((hydrogen_feed_in_tariff_or_green_premium*hydrogen_output+reduction_of_grid_fees_or_electricity_taxes*energy_consumption)/ hydrogen_output))
    return subsidies

#------------------------------------------------

def LCOH_calculation(installed_power, capex, energy_consumption, stack_durability, stack_degradation, stack_replacement_costs, other_opex, operating_hours, average_electricity_costs, grid_fees, electricity_taxes, electrolyser_capex_subsidy, hydrogen_feed_in_tariff_or_green_premium, reduction_of_grid_fees_or_electricity, oxygen_sale_price):
    
    # Generall Calculations
    cost_of_capital = 0.06
    economic_lifetime = 25
    stack_replacement = calculate_stack_replacements(economic_lifetime, operating_hours, stack_durability)
    energy_consumption_per_kg = calculate_energy_consumption_per_kg(energy_consumption, stack_degradation, stack_durability, stack_replacement, operating_hours, economic_lifetime)
    capacity = installed_power / energy_consumption_per_kg
    hyrodgen_output = operating_hours * capacity * economic_lifetime
    energy_consumption_MWh = (hyrodgen_output * energy_consumption_per_kg)/1000

    # Capex Calculation:

    electrolyser_capex = installed_power * capex
    
    # Is this the right capex for final LCOH calculation?
    capex_euro_per_kg = calculate_capex(electrolyser_capex, cost_of_capital, hyrodgen_output)


    # Electricity_Costs Calculation:

    cost_of_energy = energy_consumption_MWh * average_electricity_costs
    electricity_cost = cost_of_energy / hyrodgen_output

    # Other OPEX Costs
    
    stack_replacements = calculate_stack_replacements(economic_lifetime, operating_hours, stack_durability)
    stack_replacement_costs_eur = stack_replacement_costs * electrolyser_capex * stack_replacements
    other_opex_eur = electrolyser_capex * other_opex * economic_lifetime
    other_opex_costs = (other_opex_eur + stack_replacement_costs_eur)/hyrodgen_output

    # Grid Fees
    grid_fees_euro = energy_consumption * grid_fees
    grid_fees_euro_per_kg = grid_fees_euro / hyrodgen_output

    # Electricity Taxes
    electricity_taxes_euro = energy_consumption * electricity_taxes
    electricity_taxes_euro_per_kg = electricity_taxes_euro / hyrodgen_output

    # Subsidies
    subsidies_euro_per_kg = calculate_subsidies_euro_per_kg(electrolyser_capex_subsidy, installed_power, hydrogen_feed_in_tariff_or_green_premium, hyrodgen_output, reduction_of_grid_fees_or_electricity, energy_consumption, cost_of_capital)

    # Oxygen
    oxygen_output = hyrodgen_output * 8
    oxygen_revenues_euro = oxygen_output * (oxygen_sale_price)/1000
    oxygen_revenues_euro_per_kg = -1*(oxygen_revenues_euro/hyrodgen_output)

    # Final / Total LCOH:
    total_LCOH = capex_euro_per_kg + electricity_cost + other_opex_costs + grid_fees_euro_per_kg + electricity_taxes_euro_per_kg + subsidies_euro_per_kg + oxygen_revenues_euro_per_kg