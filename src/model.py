from pyomo.environ import *

def build_model(e_data, pi_data, scenarios, tech_data, config):
    """
    Builds the core Pyomo ConcreteModel for the energy system optimization.

    This function initializes the model and defines its fundamental sets and
    parameters based on the processed input data.

    Parameters:
        e_data (dict): Dictionary of energy values for each time step and scenario.
        pi_data (dict): Dictionary of probability values for each time step and scenario.
        scenarios (list): A list of scenario names (e.g., ['w1', 'w2', ...]).
        
    Returns:
        pyomo.environ.ConcreteModel: The partially constructed Pyomo model object
                                     with sets and parameters defined.
    """
    
    # ==============================================================================
    # --- 1. MODEL INITIALIZATION ---
    # ==============================================================================
    model = ConcreteModel("HybridEnergySystemOptimization")

    # ==============================================================================
    # --- 2. SETS ---
    # ==============================================================================
    # The dimensions or indices over which your variables and constraints will be defined.
    # Time set (t): A flattened index representing 288 hours (4 seasons * 3 clusters * 24 hours)
    num_time_steps = len(list(e_data.keys())) // len(scenarios)
    model.t = RangeSet(0, num_time_steps - 1, doc="Flattened time steps (0...287)")
    model.w = Set(initialize=scenarios, doc="Scenarios for uncertainty")
    
    # Dynamically create technology sets from the keys of the loaded data
    model.battery_options = Set(initialize=tech_data.get('Battery', {}).keys())
    model.hydrogen_options = Set(initialize=tech_data.get('Hydrogen Storage', {}).keys())
    model.fuel_cell_options = Set(initialize=tech_data.get('Fuel Cell', {}).keys())
    model.electrolyzer_options = Set(initialize=tech_data.get('Electrolyzer', {}).keys())

    # ==============================================================================
    # --- 3. PARAMETERS ---
    # ==============================================================================

    # -- Market and General Parameters --
    model.lambdaD = Param(initialize=config['model_params']['market']['lambda_d'])
    model.lambdaUP = Param(initialize=config['model_params']['market']['lambda_up'])
    model.lambdaDW = Param(initialize=config['model_params']['market']['lambda_dw'])
    model.Emax = Param(initialize=config['model_params']['general']['producer_capacity'])

    # -- Scenario Parameters --
    model.e = Param(model.t, model.w, initialize=e_data, doc="Energy from RES [MW]")
    model.pi = Param(model.t, model.w, initialize=pi_data, doc="Probability of scenario")

    # -- DYNAMIC TECHNOLOGY PARAMETERS --

    # Battery Parameters
    model.battery_capex = Param(model.battery_options, initialize={t: p['capex_meur'] for t, p in tech_data['Battery'].items()})
    model.battery_fixed_om = Param(model.battery_options, initialize={t: p['fixed_om_per_mw_annual'] for t, p in tech_data['Battery'].items()})
    model.battery_variable_om = Param(model.battery_options, initialize={t: p['var_om_per_mwh'] for t, p in tech_data['Battery'].items()})
    model.battery_charge_efficiency = Param(model.battery_options, initialize={t: p['charge_efficiency'] for t, p in tech_data['Battery'].items()})
    model.battery_discharge_efficiency = Param(model.battery_options, initialize={t: p['discharge_efficiency'] for t, p in tech_data['Battery'].items()})
    model.battery_lifetime = Param(model.battery_options, initialize={t: p['lifetime_years'] for t, p in tech_data['Battery'].items()})
    model.battery_storage_capacity = Param(model.battery_options, initialize={t: p['storage_capacity_mwh'] for t, p in tech_data['Battery'].items()})
    model.battery_charge_power = Param(model.battery_options, initialize={t: p['charge_mw'] for t, p in tech_data['Battery'].items()})
    model.battery_discharge_power = Param(model.battery_options, initialize={t: p['discharge_mw'] for t, p in tech_data['Battery'].items()})

    # Hydrogen Storage Parameters
    model.h2_capex = Param(model.hydrogen_options, initialize={t: p['capex_meur'] for t, p in tech_data['Hydrogen Storage'].items()})
    model.h2_fixed_om = Param(model.hydrogen_options, initialize={t: p['fixed_om_per_mw_annual'] for t, p in tech_data['Hydrogen Storage'].items()})
    model.h2_variable_om = Param(model.hydrogen_options, initialize={t: p['var_om_per_mwh'] for t, p in tech_data['Hydrogen Storage'].items()})
    model.h2_charge_efficiency = Param(model.hydrogen_options, initialize={t: p['charge_efficiency'] for t, p in tech_data['Hydrogen Storage'].items()})
    model.h2_discharge_efficiency = Param(model.hydrogen_options, initialize={t: p['discharge_efficiency'] for t, p in tech_data['Hydrogen Storage'].items()})
    model.h2_lifetime = Param(model.hydrogen_options, initialize={t: p['lifetime_years'] for t, p in tech_data['Hydrogen Storage'].items()})
    model.h2_storage_capacity = Param(model.hydrogen_options, initialize={t: p['storage_capacity_mwh'] for t, p in tech_data['Hydrogen Storage'].items()})
    model.h2_charge_power = Param(model.hydrogen_options, initialize={t: p['charge_mw'] for t, p in tech_data['Hydrogen Storage'].items()})
    model.h2_discharge_power = Param(model.hydrogen_options, initialize={t: p['discharge_mw'] for t, p in tech_data['Hydrogen Storage'].items()})

    # Fuel Cell Parameters
    model.fc_capex = Param(model.fuel_cell_options, initialize={t: p['capex_meur'] for t, p in tech_data['Fuel Cell'].items()})
    model.fc_fixed_om = Param(model.fuel_cell_options, initialize={t: p['fixed_om_per_mw_annual'] for t, p in tech_data['Fuel Cell'].items()})
    model.fc_efficiency = Param(model.fuel_cell_options, initialize={t: p['discharge_efficiency'] for t, p in tech_data['Fuel Cell'].items()})
    model.fc_power = Param(model.fuel_cell_options, initialize={t: p['discharge_mw'] for t, p in tech_data['Fuel Cell'].items()})
    model.fc_lifetime = Param(model.fuel_cell_options, initialize={t: p['lifetime_years'] for t, p in tech_data['Fuel Cell'].items()})

    # Electrolyzer Parameters
    model.el_capex = Param(model.electrolyzer_options, initialize={t: p['capex_meur'] for t, p in tech_data['Electrolyzer'].items()})
    model.el_fixed_om = Param(model.electrolyzer_options, initialize={t: p['fixed_om_per_mw_annual'] for t, p in tech_data['Electrolyzer'].items()})
    model.el_efficiency = Param(model.electrolyzer_options, initialize={t: p['charge_efficiency'] for t, p in tech_data['Electrolyzer'].items()})
    model.el_power = Param(model.electrolyzer_options, initialize={t: p['charge_mw'] for t, p in tech_data['Electrolyzer'].items()})
    model.el_lifetime = Param(model.electrolyzer_options, initialize={t: p['lifetime_years'] for t, p in tech_data['Electrolyzer'].items()})

    # -- Capital Recovery Factor (CRF) Parameters --
    # These are calculated based on the discount rate and technology lifetimes.
    
    # 1) Discount rate
    model.r = Param(initialize=config['model_params']['general']['discount_rate'])

    # 2) Helper function to calculate CRF
    def crf_rule(r, n):
        return (r * (1 + r)**n) / ((1 + r)**n - 1)

    # 3) CRF parameter for each technology type
    model.CRF_batt = Param(
        model.battery_options,
        initialize={b: crf_rule(model.r, model.battery_lifetime[b]) for b in model.battery_options},
        doc="Capital Recovery Factor for battery"
    )

    model.CRF_h2 = Param(
        model.hydrogen_options,
        initialize={h: crf_rule(model.r, model.h2_lifetime[h]) for h in model.hydrogen_options},
        doc="CRF for H₂ storage"
    )

    model.CRF_el = Param(
        model.electrolyzer_options,
        initialize={e: crf_rule(model.r, model.el_lifetime[e]) for e in model.electrolyzer_options},
        doc="CRF for electrolyzer"
    )

    model.CRF_fc = Param(
        model.fuel_cell_options,
        initialize={fc: crf_rule(model.r, model.fc_lifetime[fc]) for fc in model.fuel_cell_options},
        doc="CRF for fuel cell"
    )

    # ==============================================================================
    # --- 4. DECISION VARIABLES ---
    # ==============================================================================

    # -- Technology Selection Variables --
    model.select_battery = Var(model.battery_options, domain=Binary, doc="1 if battery type is selected, 0 otherwise")
    model.select_hydrogen = Var(model.hydrogen_options, domain=Binary, doc="1 if H2 storage type is selected, 0 otherwise")
    model.select_electrolyzer = Var(model.electrolyzer_options, domain=Binary, doc="1 if electrolyzer type is selected, 0 otherwise")
    model.select_fuel_cell = Var(model.fuel_cell_options, domain=Binary, doc="1 if fuel cell type is selected, 0 otherwise")

    # -- Operational Variables --
    model.EP = Var(initialize=0, doc="Expected profit over all scenarios")
    # Optimal offer in day-ahead market per hour (positive) - Day-Ahead Market Constraint
    model.eD = Var(model.t, domain=NonNegativeReals, bounds=(0, model.Emax), doc="Day-ahead market bid [MW]") 
    model.eUP = Var(model.t, model.w, bounds=lambda m, t, w: (-m.Emax, 0), doc="Upward balancing energy [MW]") # can only go down (negative) up to –Emax
    model.eDW = Var(model.t, model.w, bounds=lambda m, t, w: (0, m.Emax), doc="Downward balancing energy [MW]") # can only go up (positive) up to +Emax

    # -- Battery Operation Variables --
    max_batt_storage = max(model.battery_storage_capacity.values())
    max_batt_charge = max(model.battery_charge_power.values())
    max_batt_discharge = max(model.battery_discharge_power.values())

    model.SOC = Var(model.t, model.w, bounds=(0, max_batt_storage), doc="Battery State of Charge [MWh]")
    model.Echarge = Var(model.t, model.w, bounds=(0, max_batt_charge), doc="Battery Energy Charged [MW]")
    model.Edischarge = Var(model.t, model.w, bounds=(0, max_batt_discharge), doc="Battery Energy Discharged [MW]")

    # -- Hydrogen Operation Variables --
    max_h2_storage = max(model.h2_storage_capacity.values())
    
    # The maximum rate of H2 production is the greater of the electrolyzer's
    # output and the storage's max charge rate.
    max_h2_produce = max(
        max(model.el_efficiency[e] * model.el_power[e] for e in model.electrolyzer_options),
        max(model.h2_charge_power[h] for h in model.hydrogen_options)
    )
    
    # The maximum rate of H2 use is the greater of the fuel cell's
    # required input and the storage's max discharge rate.
    max_h2_use = max(
        max((1 / model.fc_efficiency[f]) * model.fc_power[f] for f in model.fuel_cell_options),
        max(model.h2_discharge_power[h] for h in model.hydrogen_options)
    )

    model.Hstored = Var(model.t, model.w, bounds=(0, max_h2_storage), doc="H₂ Stored [MWh]")
    model.Hproduced = Var(model.t, model.w, bounds=(0, max_h2_produce), doc="H₂ Produced by Electrolyzer [MW]")
    model.Hused = Var(model.t, model.w, bounds=(0, max_h2_use), doc="H₂ Used by Fuel Cell [MW]")

    # -- Auxiliary Variables for Linearization --
    # These variables help reformulate products of binary and continuous variables.
    
    # For Battery charge/discharge
    model.z_charge = Var(model.battery_options, model.t, model.w, domain=NonNegativeReals)
    model.z_discharge = Var(model.battery_options, model.t, model.w, domain=NonNegativeReals)

    # For Hydrogen production/use
    model.z_produced = Var(model.hydrogen_options, model.t, model.w, domain=NonNegativeReals)
    model.z_used = Var(model.hydrogen_options, model.t, model.w, domain=NonNegativeReals)

    # For electricity conversion to/from hydrogen
    model.z_el_in = Var(model.electrolyzer_options, model.t, model.w, domain=NonNegativeReals)
    model.z_fc_out = Var(model.fuel_cell_options, model.t, model.w, domain=NonNegativeReals)

    # For enforcing mutual exclusivity
    model.y_bat_ch = Var(model.t, model.w, domain=Binary)
    model.y_h2_ch  = Var(model.t, model.w, domain=Binary)

    # ==============================================================================
    # --- 5. EXPRESSIONS (Derived values) ---
    # ==============================================================================
    # Expressions help simplify complex calculations that are used in multiple constraints.
    # These expressions “pick” the value corresponding to the chosen technology.

    # -- Effective Battery Parameters based on selection --
    def effective_battery_capacity_rule(model):
        return sum(model.battery_storage_capacity[b] * model.select_battery[b] for b in model.battery_options)
    model.effective_battery_capacity = Expression(rule=effective_battery_capacity_rule)

    model.SOC_initial = Expression(expr=0.1 * model.effective_battery_capacity)
    model.SOC_min = Expression(expr=0.10 * model.effective_battery_capacity)
    model.SOC_max = Expression(expr=0.90 * model.effective_battery_capacity)

    # -- Effective Hydrogen Parameters based on selection --
    def effective_hydrogen_capacity_rule(model):
        return sum(model.h2_storage_capacity[h] * model.select_hydrogen[h] for h in model.hydrogen_options)
    model.effective_hydrogen_capacity = Expression(rule=effective_hydrogen_capacity_rule)

    model.Hstored_initial = Expression(expr=0.5 * model.effective_hydrogen_capacity)
    model.Hstored_min = Expression(expr=0.10 * model.effective_hydrogen_capacity)
    model.Hstored_max = Expression(expr=0.90 * model.effective_hydrogen_capacity)

    # -- Effective Battery Parameters --
    def effective_Pcharge_max_rule(model):
        return sum(model.battery_charge_power[b] * model.select_battery[b] for b in model.battery_options)
    model.effective_Pcharge_max = Expression(rule=effective_Pcharge_max_rule)

    def effective_Pdischarge_max_rule(model):
        return sum(model.battery_discharge_power[b] * model.select_battery[b] for b in model.battery_options)
    model.effective_Pdischarge_max = Expression(rule=effective_Pdischarge_max_rule)

    def effective_eta_charge_rule(model):
        return sum(model.battery_charge_efficiency[b] * model.select_battery[b] for b in model.battery_options)
    model.effective_eta_charge = Expression(rule=effective_eta_charge_rule)

    def effective_eta_discharge_rule(model):
        return sum(model.battery_discharge_efficiency[b] * model.select_battery[b] for b in model.battery_options)
    model.effective_eta_discharge = Expression(rule=effective_eta_discharge_rule)

    # -- Effective Hydrogen Storage Parameters --
    def effective_storage_in_max_rule(model):
        return sum(model.h2_charge_power[h] * model.select_hydrogen[h] for h in model.hydrogen_options)
    model.effective_storage_in_max = Expression(rule=effective_storage_in_max_rule)

    def effective_storage_out_max_rule(model):
        return sum(model.h2_discharge_power[h] * model.select_hydrogen[h] for h in model.hydrogen_options)
    model.effective_storage_out_max = Expression(rule=effective_storage_out_max_rule)

    def effective_eta_storage_in_rule(model):
        return sum(model.h2_charge_efficiency[h] * model.select_hydrogen[h] for h in model.hydrogen_options)
    model.effective_eta_storage_in = Expression(rule=effective_eta_storage_in_rule)

    def effective_eta_storage_out_rule(model):
        return sum(model.h2_discharge_efficiency[h] * model.select_hydrogen[h] for h in model.hydrogen_options)
    model.effective_eta_storage_out = Expression(rule=effective_eta_storage_out_rule)

    # -- Effective Electrolyzer Parameters --
    def effective_Pelectrolyzer_max_rule(model):
        return sum(model.el_power[e] * model.select_electrolyzer[e] for e in model.electrolyzer_options)
    model.effective_Pelectrolyzer_max = Expression(rule=effective_Pelectrolyzer_max_rule)

    def effective_eta_electrolyzer_rule(model):
        return sum(model.el_efficiency[e] * model.select_electrolyzer[e] for e in model.electrolyzer_options)
    model.effective_eta_electrolyzer = Expression(rule=effective_eta_electrolyzer_rule)

    # -- Effective Fuel Cell Parameters --
    def effective_Pfuel_cell_max_rule(model):
        return sum(model.fc_power[fc] * model.select_fuel_cell[fc] for fc in model.fuel_cell_options)
    model.effective_Pfuel_cell_max = Expression(rule=effective_Pfuel_cell_max_rule)

    def effective_eta_fuel_cell_rule(model):
        return sum(model.fc_efficiency[fc] * model.select_fuel_cell[fc] for fc in model.fuel_cell_options)
    model.effective_eta_fuel_cell = Expression(rule=effective_eta_fuel_cell_rule)
    
    # -- Effective Lifetime Parameters --
    def effective_lifetime_battery_rule(m):
        return sum(m.battery_lifetime[b] * m.select_battery[b] for b in m.battery_options)
    model.effective_lifetime_battery = Expression(rule=effective_lifetime_battery_rule)

    def effective_lifetime_hydrogen_rule(m):
        return sum(m.h2_lifetime[h] * m.select_hydrogen[h] for h in m.hydrogen_options)
    model.effective_lifetime_hydrogen = Expression(rule=effective_lifetime_hydrogen_rule)

    def effective_lifetime_electrolyzer_rule(m):
        return sum(m.el_lifetime[e] * m.select_electrolyzer[e] for e in m.electrolyzer_options)
    model.effective_lifetime_electrolyzer = Expression(rule=effective_lifetime_electrolyzer_rule)

    def effective_lifetime_fuel_cell_rule(m):
        return sum(m.fc_lifetime[fc] * m.select_fuel_cell[fc] for fc in m.fuel_cell_options)
    model.effective_lifetime_fuel_cell = Expression(rule=effective_lifetime_fuel_cell_rule)

    # -- Effective COST Parameters --
    def effective_capex_battery_rule(model):
        return sum(model.battery_capex[b] * model.select_battery[b] for b in model.battery_options)
    model.effective_capex_battery = Expression(rule=effective_capex_battery_rule)

    def effective_fixed_om_battery_rule(model):
        return sum(model.battery_fixed_om[b] * model.select_battery[b] for b in model.battery_options)
    model.effective_fixed_om_battery = Expression(rule=effective_fixed_om_battery_rule)

    def effective_variable_om_battery_rule(model):
        return sum(model.battery_variable_om[b] * model.select_battery[b] for b in model.battery_options)
    model.effective_variable_om_battery = Expression(rule=effective_variable_om_battery_rule)

    def effective_capex_hydrogen_rule(model):
        return sum(model.h2_capex[h] * model.select_hydrogen[h] for h in model.hydrogen_options)
    model.effective_capex_hydrogen = Expression(rule=effective_capex_hydrogen_rule)

    def effective_fixed_om_hydrogen_rule(model):
        return sum(model.h2_fixed_om[h] * model.select_hydrogen[h] for h in model.hydrogen_options)
    model.effective_fixed_om_hydrogen = Expression(rule=effective_fixed_om_hydrogen_rule)

    def effective_variable_om_hydrogen_rule(model):
        return sum(model.h2_variable_om[h] * model.select_hydrogen[h] for h in model.hydrogen_options)
    model.effective_variable_om_hydrogen = Expression(rule=effective_variable_om_hydrogen_rule)
    
    def effective_capex_electrolyzer_rule(model):
        return sum(model.el_capex[e] * model.select_electrolyzer[e] for e in model.electrolyzer_options)
    model.effective_capex_electrolyzer = Expression(rule=effective_capex_electrolyzer_rule)

    def effective_fixed_om_electrolyzer_rule(model):
        return sum(model.el_fixed_om[e] * model.select_electrolyzer[e] for e in model.electrolyzer_options)
    model.effective_fixed_om_electrolyzer = Expression(rule=effective_fixed_om_electrolyzer_rule)

    def effective_capex_fuel_cell_rule(model):
        return sum(model.fc_capex[fc] * model.select_fuel_cell[fc] for fc in model.fuel_cell_options)
    model.effective_capex_fuel_cell = Expression(rule=effective_capex_fuel_cell_rule)

    def effective_fixed_om_fuel_cell_rule(model):
        return sum(model.fc_fixed_om[fc] * model.select_fuel_cell[fc] for fc in model.fuel_cell_options)
    model.effective_fixed_om_fuel_cell = Expression(rule=effective_fixed_om_fuel_cell_rule)

    # -- Effective COST Expressions --
    def Cbattery_rule(m):
        # Annualized capital cost
        annualized_capex = sum(m.select_battery[b] * (m.battery_capex[b] * m.CRF_batt[b]) for b in m.battery_options)
        # Fixed O&M
        fixed_om = sum(m.select_battery[b] * (m.battery_fixed_om[b] * m.battery_discharge_power[b]) for b in m.battery_options)
        # Variable O&M (annualized)
        variable_om = sum(m.pi[t, w] * sum(m.battery_variable_om[b] * m.z_discharge[b, t, w] for b in m.battery_options) for t in m.t for w in m.w) * 365
        return annualized_capex + fixed_om + variable_om
    model.Cbattery = Expression(rule=Cbattery_rule)
    
    def Chydrogen_rule(m):
        # Annualized capital cost for H2 storage
        annualized_capex = sum(m.select_hydrogen[h] * (m.h2_capex[h] * m.CRF_h2[h]) for h in m.hydrogen_options)
        # Fixed O&M for H2 storage
        fixed_om = sum(m.select_hydrogen[h] * (m.h2_fixed_om[h] * m.h2_discharge_power[h]) for h in m.hydrogen_options)
        # Variable O&M for H2 storage (annualized)
        variable_om = sum(m.pi[t, w] * sum(m.h2_variable_om[h] * m.z_used[h, t, w] for h in m.hydrogen_options) for t in m.t for w in m.w) * 365
        return annualized_capex + fixed_om + variable_om
    model.Chydrogen = Expression(rule=Chydrogen_rule)
    
    def Celectrolyzer_rule(m):
        # Annualized electrolyzer capex
        annualized_capex = sum(m.select_electrolyzer[e] * (m.el_capex[e] * m.CRF_el[e]) for e in m.electrolyzer_options)
        # Fixed O&M for electrolyzer
        fixed_om = sum(m.select_electrolyzer[e] * (m.el_fixed_om[e] * m.el_power[e]) for e in m.electrolyzer_options)
        return annualized_capex + fixed_om
    model.Celectrolyzer = Expression(rule=Celectrolyzer_rule)
    
    def Cfuel_cell_rule(m):
        # Annualized fuel cell capex
        annualized_capex = sum(m.select_fuel_cell[fc] * (m.fc_capex[fc] * m.CRF_fc[fc]) for fc in m.fuel_cell_options)
        # Fixed O&M for fuel cell
        fixed_om = sum(m.select_fuel_cell[fc] * (m.fc_fixed_om[fc] * m.fc_power[fc]) for fc in m.fuel_cell_options)
        return annualized_capex + fixed_om
    model.Cfuel_cell = Expression(rule=Cfuel_cell_rule)
    
    # -- Total Delivered Energy Expression --
    def Etotal_rule(m):
        battery_discharge = sum(m.pi[t, w] * m.Edischarge[t, w] for t in m.t for w in m.w)
        fuel_cell_output = sum(m.pi[t, w] * sum(m.z_fc_out[fc, t, w] for fc in m.fuel_cell_options) for t in m.t for w in m.w)
        return (battery_discharge + fuel_cell_output) * 365
    model.Etotal = Expression(rule=Etotal_rule)
    
    # ==============================================================================
    # --- 6. CONSTRAINTS ---
    # ==============================================================================

    # -- Technology Selection Constraints (Choose exactly one of each type) --
    def one_battery_rule(model):
        return sum(model.select_battery[b] for b in model.battery_options) == 1
    model.one_battery_constraint = Constraint(rule=one_battery_rule)

    def one_hydrogen_rule(model):
        return sum(model.select_hydrogen[h] for h in model.hydrogen_options) == 1
    model.one_hydrogen_constraint = Constraint(rule=one_hydrogen_rule)

    def one_electrolyzer_rule(model):
        return sum(model.select_electrolyzer[e] for e in model.electrolyzer_options) == 1
    model.one_electrolyzer_constraint = Constraint(rule=one_electrolyzer_rule)

    def one_fuel_cell_rule(model):
        return sum(model.select_fuel_cell[fc] for fc in model.fuel_cell_options) == 1
    model.one_fuel_cell_constraint = Constraint(rule=one_fuel_cell_rule)

    # -- Big-M Linearization Constraints --
    # These constraints link the operational variables (e.g., Echarge) to the
    # technology selection variables (e.g., select_battery).
    
    # 1. Battery Linearization
    # Re-use the max values calculated for the variable bounds as our Big-M values
    U_charge = max_batt_charge
    U_discharge = max_batt_discharge

    def z_charge_upper_bound_rule(m, b, t, w):
        return m.z_charge[b, t, w] <= U_charge * m.select_battery[b]
    model.z_charge_upper = Constraint(model.battery_options, model.t, model.w, rule=z_charge_upper_bound_rule)

    def z_charge_less_than_x_rule(m, b, t, w):
        return m.z_charge[b, t, w] <= m.Echarge[t, w]
    model.z_charge_less_than_x = Constraint(model.battery_options, model.t, model.w, rule=z_charge_less_than_x_rule)

    def z_charge_lower_bound_rule(m, b, t, w):
        return m.z_charge[b, t, w] >= m.Echarge[t, w] - U_charge * (1 - m.select_battery[b])
    model.z_charge_lower = Constraint(model.battery_options, model.t, model.w, rule=z_charge_lower_bound_rule)

    def z_discharge_upper_bound_rule(m, b, t, w):
        return m.z_discharge[b, t, w] <= U_discharge * m.select_battery[b]
    model.z_discharge_upper = Constraint(model.battery_options, model.t, model.w, rule=z_discharge_upper_bound_rule)

    def z_discharge_less_than_x_rule(m, b, t, w):
        return m.z_discharge[b, t, w] <= m.Edischarge[t, w]
    model.z_discharge_less_than_x = Constraint(model.battery_options, model.t, model.w, rule=z_discharge_less_than_x_rule)

    def z_discharge_lower_bound_rule(m, b, t, w):
        return m.z_discharge[b, t, w] >= m.Edischarge[t, w] - U_discharge * (1 - m.select_battery[b])
    model.z_discharge_lower = Constraint(model.battery_options, model.t, model.w, rule=z_discharge_lower_bound_rule)

    # 2. Hydrogen Linearization
    U_prod = max_h2_produce 
    U_used = max_h2_use     

    def z_produced_upper_bound_rule(m, h, t, w):
        return m.z_produced[h, t, w] <= U_prod * m.select_hydrogen[h]
    model.z_produced_upper = Constraint(model.hydrogen_options, model.t, model.w, rule=z_produced_upper_bound_rule)

    def z_produced_less_than_x_rule(m, h, t, w):
        return m.z_produced[h, t, w] <= m.Hproduced[t, w]
    model.z_produced_less_than_x = Constraint(model.hydrogen_options, model.t, model.w, rule=z_produced_less_than_x_rule)

    def z_produced_lower_bound_rule(m, h, t, w):
        return m.z_produced[h, t, w] >= m.Hproduced[t, w] - U_prod * (1 - m.select_hydrogen[h])
    model.z_produced_lower = Constraint(model.hydrogen_options, model.t, model.w, rule=z_produced_lower_bound_rule)

    def z_used_upper_bound_rule(m, h, t, w):
        return m.z_used[h, t, w] <= U_used * m.select_hydrogen[h]
    model.z_used_upper = Constraint(model.hydrogen_options, model.t, model.w, rule=z_used_upper_bound_rule)

    def z_used_less_than_x_rule(m, h, t, w):
        return m.z_used[h, t, w] <= m.Hused[t, w]
    model.z_used_less_than_x = Constraint(model.hydrogen_options, model.t, model.w, rule=z_used_less_than_x_rule)

    def z_used_lower_bound_rule(m, h, t, w):
        return m.z_used[h, t, w] >= m.Hused[t, w] - U_used * (1 - m.select_hydrogen[h])
    model.z_used_lower = Constraint(model.hydrogen_options, model.t, model.w, rule=z_used_lower_bound_rule)

    # 3. H2 <-> Electricity Conversion Linearization
    def z_el_in_ub_rule(m, e, t, w):
        return m.z_el_in[e, t, w] <= m.el_power[e] * m.select_electrolyzer[e]
    model.z_el_in_ub = Constraint(model.electrolyzer_options, model.t, model.w, rule=z_el_in_ub_rule)

    def z_el_in_lb_rule(m, e, t, w):
        return m.z_el_in[e, t, w] >= m.Hproduced[t, w] / m.el_efficiency[e] \
               - m.el_power[e] * (1 - m.select_electrolyzer[e])
    model.z_el_in_lb = Constraint(model.electrolyzer_options, model.t, model.w, rule=z_el_in_lb_rule)

    def z_el_in_ub2_rule(m, e, t, w):
        return m.z_el_in[e, t, w] <= m.Hproduced[t, w] / m.el_efficiency[e] \
               + m.el_power[e] * (1 - m.select_electrolyzer[e])
    model.z_el_in_ub2 = Constraint(model.electrolyzer_options, model.t, model.w, rule=z_el_in_ub2_rule)

    def z_fc_out_ub_rule(m, fc, t, w):
        return m.z_fc_out[fc, t, w] <= m.fc_power[fc] * m.select_fuel_cell[fc]
    model.z_fc_out_ub = Constraint(model.fuel_cell_options, model.t, model.w, rule=z_fc_out_ub_rule)

    def z_fc_out_lb_rule(m, fc, t, w):
        return m.z_fc_out[fc, t, w] >= m.Hused[t, w] * m.fc_efficiency[fc] \
               - m.fc_power[fc] * (1 - m.select_fuel_cell[fc])
    model.z_fc_out_lb = Constraint(model.fuel_cell_options, model.t, model.w, rule=z_fc_out_lb_rule)

    def z_fc_out_ub2_rule(m, fc, t, w):
        return m.z_fc_out[fc, t, w] <= m.Hused[t, w] * m.fc_efficiency[fc] \
               + m.fc_power[fc] * (1 - m.select_fuel_cell[fc])
    model.z_fc_out_ub2 = Constraint(model.fuel_cell_options, model.t, model.w, rule=z_fc_out_ub2_rule)

    # -- Operational Constraints --

    # Main Energy Balance (Balancing Energy Deviation)
    def regulation_rule(m, t, w):
        return (
            m.eUP[t, w] + m.eDW[t, w]
            == m.e[t, w]
               - m.eD[t]
               - m.Echarge[t, w]
               + m.Edischarge[t, w]
               - sum(m.z_el_in[e, t, w] for e in m.electrolyzer_options)
               + sum(m.z_fc_out[fc, t, w] for fc in m.fuel_cell_options)
        )
    model.energy_balance = Constraint(model.t, model.w, rule=regulation_rule)

    # Battery Storage Constraints
    def soc_dynamics_rule(m, t, w):
        charge_term = sum(m.battery_charge_efficiency[b] * m.z_charge[b, t, w] for b in m.battery_options)
        discharge_term = sum((1 / m.battery_discharge_efficiency[b]) * m.z_discharge[b, t, w] for b in m.battery_options)

        if t == m.t.first():
            return m.SOC[t, w] == m.SOC_initial + charge_term - discharge_term
        else:
            return m.SOC[t, w] == m.SOC[t - 1, w] + charge_term - discharge_term
    model.soc_dynamics = Constraint(model.t, model.w, rule=soc_dynamics_rule)

    def soc_lower_bound_rule(m, t, w):
        return m.SOC[t, w] >= m.SOC_min
    model.soc_lower_bound = Constraint(model.t, model.w, rule=soc_lower_bound_rule)

    def soc_upper_bound_rule(m, t, w):
        return m.SOC[t, w] <= m.SOC_max
    model.soc_upper_bound = Constraint(model.t, model.w, rule=soc_upper_bound_rule)

    def charge_power_limit_rule(m, t, w):
        return m.Echarge[t, w] <= m.effective_Pcharge_max
    model.charge_power_limit = Constraint(model.t, model.w, rule=charge_power_limit_rule)

    def discharge_power_limit_rule(m, t, w):
        return m.Edischarge[t, w] <= m.effective_Pdischarge_max
    model.discharge_power_limit = Constraint(model.t, model.w, rule=discharge_power_limit_rule)

    # Hydrogen Storage Constraints
    def hydrogen_dynamics_rule(m, t, w):
        produced_term = sum(m.h2_charge_efficiency[h] * m.z_produced[h, t, w] for h in m.hydrogen_options)
        used_term = sum((1 / m.h2_discharge_efficiency[h]) * m.z_used[h, t, w] for h in m.hydrogen_options)
      
        if t == m.t.first():
            return m.Hstored[t, w] == m.Hstored_initial + produced_term - used_term
        else:
            return m.Hstored[t, w] == m.Hstored[t - 1, w] + produced_term - used_term
    model.hydrogen_dynamics = Constraint(model.t, model.w, rule=hydrogen_dynamics_rule)

    def hydrogen_lower_bound_rule(m, t, w):
        return m.Hstored[t, w] >= m.Hstored_min
    model.hydrogen_lower_bound = Constraint(model.t, model.w, rule=hydrogen_lower_bound_rule)

    def hydrogen_upper_bound_rule(m, t, w):
        return m.Hstored[t, w] <= m.Hstored_max
    model.hydrogen_upper_bound = Constraint(model.t, model.w, rule=hydrogen_upper_bound_rule)

    # Conversion & Storage Power Limits
    def electrolyzer_power_limit_device_rule(m, t, w):
        return m.Hproduced[t, w] <= m.effective_eta_electrolyzer * m.effective_Pelectrolyzer_max
    model.electrolyzer_power_limit_device = Constraint(model.t, model.w, rule=electrolyzer_power_limit_device_rule)

    def electrolyzer_power_limit_storage_rule(m, t, w):
        return m.Hproduced[t, w] <= m.effective_storage_in_max
    model.electrolyzer_power_limit_storage = Constraint(model.t, model.w, rule=electrolyzer_power_limit_storage_rule)

    def fuel_cell_power_limit_device_rule(m, t, w):
        return m.Hused[t, w] <= m.effective_Pfuel_cell_max
    model.fuel_cell_power_limit_device = Constraint(model.t, model.w, rule=fuel_cell_power_limit_device_rule)

    def fuel_cell_power_limit_storage_rule(m, t, w):
        return m.Hused[t, w] <= m.effective_storage_out_max
    model.fuel_cell_power_limit_storage = Constraint(model.t, model.w, rule=fuel_cell_power_limit_storage_rule)

    # Mutual Exclusivity Constraints

    def bat_charge_only_when_ch_rule(m, t, w):
        return m.Echarge[t, w] <= U_charge * m.y_bat_ch[t, w]
    model.bat_charge_only_when_ch = Constraint(model.t, model.w, rule=bat_charge_only_when_ch_rule)

    def bat_discharge_only_when_dis_rule(m, t, w):
        return m.Edischarge[t, w] <= U_discharge * (1 - m.y_bat_ch[t, w])
    model.bat_discharge_only_when_dis = Constraint(model.t, model.w, rule=bat_discharge_only_when_dis_rule)

    def h2_prod_only_when_ch_rule(m, t, w):
        return m.Hproduced[t, w] <= U_prod * m.y_h2_ch[t, w]
    model.h2_prod_only_when_ch = Constraint(model.t, model.w, rule=h2_prod_only_when_ch_rule)

    def h2_used_only_when_dis_rule(m, t, w):
        return m.Hused[t, w] <= U_used * (1 - m.y_h2_ch[t, w])
    model.h2_used_only_when_dis = Constraint(model.t, model.w, rule=h2_used_only_when_dis_rule)

    # -- LCOS Constraint --
    model.epsilon_LCOS = Param(initialize=1e6, mutable=True, doc="LCOS threshold")
    def LCOS_linear_constraint_rule(m):
        total_cost = m.Cbattery + m.Chydrogen + m.Celectrolyzer + m.Cfuel_cell
        return total_cost <= m.epsilon_LCOS * m.Etotal
    model.LCOS_linear_constraint = Constraint(rule=LCOS_linear_constraint_rule)

    
    # ==============================================================================
    # --- 7. OBJECTIVE FUNCTION ---
    # ==============================================================================
    def revenue_rule(m):
        """
        Calculates the total expected annual revenue from all market activities.
        This is the objective to be maximized when using an epsilon-constraint
        on the Levelized Cost of Storage (LCOS).
        """
        # Total expected revenue (annualized) from day-ahead and balancing markets
        total_revenue = sum(
            m.pi[t, w] * (
                m.lambdaD * m.eD[t] +
                m.lambdaUP * m.eUP[t, w] +
                m.lambdaDW * m.eDW[t, w]
            ) for t in m.t for w in m.w
        ) * 365

        return total_revenue

    model.objective = Objective(rule=revenue_rule, sense=maximize, doc="Maximize Total Expected Revenue")
    
    print("✅ Full model structure with parameters, variables, and constraints has been built.")
    return model