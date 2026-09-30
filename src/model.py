from pyomo.environ import *

def build_model(e_data, pi_data, scenarios, tech_data, config, lambda_d_data, lambda_up_data, lambda_dw_data, h2_day_sequence):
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

    # -- Real-calendar-day sets for H2 inter-period linking --
    model.real_days = RangeSet(0, len(h2_day_sequence) - 1, doc="Real calendar days (366)")
    model.hours_in_day = RangeSet(0, 23, doc="Hour-of-day index (0-23)")

    # ==============================================================================
    # --- 3. PARAMETERS ---
    # ==============================================================================

    # -- Market and General Parameters --
    model.lambdaD = Param(model.t, model.w, initialize=lambda_d_data, doc="Day-ahead price, now scenario-dependent since it comes from the joint PV+price scenario dataset")
    model.lambdaUP = Param(model.t, model.w, initialize=lambda_up_data)
    model.lambdaDW = Param(model.t, model.w, initialize=lambda_dw_data)
    model.Emax = Param(initialize=config['model_params']['general']['producer_capacity'])

    # -- Day-to-representative-day mapping for H2 inter-period linking --
    model.day_to_repday = Param(model.real_days, initialize={m: h2_day_sequence[m] for m in range(len(h2_day_sequence))})

    # -- Scenario Parameters --
    model.e = Param(model.t, model.w, initialize=e_data, doc="Energy from RES [MW]")
    model.pi = Param(model.t, model.w, initialize=pi_data, doc="Probability of scenario")

    # -- DYNAMIC TECHNOLOGY PARAMETERS --

    # Battery Parameters
    model.battery_fixed_om = Param(model.battery_options, initialize={t: p['c_fom_normalized'] for t, p in tech_data['Battery'].items()})
    model.battery_variable_om = Param(model.battery_options, initialize={t: p['var_om_per_mwh'] for t, p in tech_data['Battery'].items()})
    model.battery_charge_efficiency = Param(model.battery_options, initialize={t: p['charge_efficiency'] for t, p in tech_data['Battery'].items()})
    model.battery_discharge_efficiency = Param(model.battery_options, initialize={t: p['discharge_efficiency'] for t, p in tech_data['Battery'].items()})
    model.battery_lifetime = Param(model.battery_options, initialize={t: p['lifetime_years'] for t, p in tech_data['Battery'].items()})
    model.battery_gamma_ch = Param(model.battery_options, initialize={t: p['gamma_ch'] for t, p in tech_data['Battery'].items()})
    model.battery_gamma_dis = Param(model.battery_options, initialize={t: p['gamma_dis'] for t, p in tech_data['Battery'].items()})
    model.battery_capex_normalized = Param(model.battery_options, initialize={t: p['c_cap_normalized'] for t, p in tech_data['Battery'].items()})

    # Hydrogen Storage Parameters
    model.h2_fixed_om = Param(model.hydrogen_options, initialize={t: p['c_fom_normalized'] for t, p in tech_data['Hydrogen Storage'].items()})
    model.h2_variable_om = Param(model.hydrogen_options, initialize={t: p['var_om_per_mwh'] for t, p in tech_data['Hydrogen Storage'].items()})
    model.h2_charge_efficiency = Param(model.hydrogen_options, initialize={t: p['charge_efficiency'] for t, p in tech_data['Hydrogen Storage'].items()})
    model.h2_discharge_efficiency = Param(model.hydrogen_options, initialize={t: p['discharge_efficiency'] for t, p in tech_data['Hydrogen Storage'].items()})
    model.h2_lifetime = Param(model.hydrogen_options, initialize={t: p['lifetime_years'] for t, p in tech_data['Hydrogen Storage'].items()})
    model.h2_gamma_ch = Param(model.hydrogen_options, initialize={t: p['gamma_ch'] for t, p in tech_data['Hydrogen Storage'].items()})
    model.h2_gamma_dis = Param(model.hydrogen_options, initialize={t: p['gamma_dis'] for t, p in tech_data['Hydrogen Storage'].items()})
    model.h2_capex_normalized = Param(model.hydrogen_options, initialize={t: p['c_cap_normalized'] for t, p in tech_data['Hydrogen Storage'].items()})

    # Fuel Cell Parameters
    model.fc_capex = Param(model.fuel_cell_options, initialize={t: p['capex_meur'] for t, p in tech_data['Fuel Cell'].items()})
    model.fc_fixed_om = Param(model.fuel_cell_options, initialize={t: p['fixed_om_per_mw_annual'] for t, p in tech_data['Fuel Cell'].items()})
    model.fc_variable_om = Param(model.fuel_cell_options, initialize={t: p.get('var_om_per_mwh', 0) for t, p in tech_data['Fuel Cell'].items()})
    model.fc_efficiency = Param(model.fuel_cell_options, initialize={t: p['discharge_efficiency'] for t, p in tech_data['Fuel Cell'].items()})
    model.fc_lifetime = Param(model.fuel_cell_options, initialize={t: p['lifetime_years'] for t, p in tech_data['Fuel Cell'].items()})

    # Electrolyzer Parameters
    model.el_capex = Param(model.electrolyzer_options, initialize={t: p['capex_meur'] for t, p in tech_data['Electrolyzer'].items()})
    model.el_fixed_om = Param(model.electrolyzer_options, initialize={t: p['fixed_om_per_mw_annual'] for t, p in tech_data['Electrolyzer'].items()})
    model.el_variable_om = Param(model.electrolyzer_options, initialize={t: p.get('var_om_per_mwh', 0) for t, p in tech_data['Electrolyzer'].items()})
    model.el_efficiency = Param(model.electrolyzer_options, initialize={t: p['charge_efficiency'] for t, p in tech_data['Electrolyzer'].items()})
    model.el_lifetime = Param(model.electrolyzer_options, initialize={t: p['lifetime_years'] for t, p in tech_data['Electrolyzer'].items()})

    # -- Capital Recovery Factor (CRF) Parameters --
    # These are calculated based on the discount rate and technology lifetimes.
    
    # 1) Discount rate
    model.r = Param(initialize=config['model_params']['general']['discount_rate'])
    model.augmentation_weight = Param(initialize=config['model_params']['general']['augmentation_weight'], doc="delta for augmented epsilon-constraint")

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
    # Day-Ahead Market Constraint
    model.eD = Var(model.t, domain=Reals, doc="Day-ahead market bid [MW]")
    model.eUP = Var(model.t, model.w, bounds=(None, 0), doc="Upward balancing energy [MW]")
    model.eDW = Var(model.t, model.w, bounds=(0, None), doc="Downward balancing energy [MW]")

    # -- Battery Operation Variables --
    M_batt = config['model_params']['general']['battery_capacity_max']
    M_batt_min = config['model_params']['general']['battery_capacity_min']
    model.E_batt_bar = Var(bounds=(0, M_batt), doc="Continuous battery energy capacity [MWh]")

    model.SOC = Var(model.t, model.w, bounds=(0, M_batt), doc="Battery State of Charge [MWh]")
    model.Echarge = Var(model.t, model.w, domain=NonNegativeReals, doc="Battery Energy Charged [MW]")
    model.Edischarge = Var(model.t, model.w, domain=NonNegativeReals, doc="Battery Energy Discharged [MW]")

    # -- Hydrogen / Electrolyser / Fuel Cell Operation Variables --
    M_H2 = config['model_params']['general']['hydrogen_capacity_max']
    M_H2_min = config['model_params']['general']['hydrogen_capacity_min']
    M_el = config['model_params']['general']['electrolyzer_capacity_max']
    M_el_min = config['model_params']['general']['electrolyzer_capacity_min']
    M_fc = config['model_params']['general']['fuel_cell_capacity_max']
    M_fc_min = config['model_params']['general']['fuel_cell_capacity_min']

    model.H_bar = Var(bounds=(0, M_H2), doc="Continuous hydrogen storage capacity [MWh]")
    model.P_el_bar = Var(bounds=(0, M_el), doc="Continuous electrolyser capacity [MW]")
    model.P_fc_bar = Var(bounds=(0, M_fc), doc="Continuous fuel-cell capacity [MW]")

    # H_inter: inter-period baseline at the START of each real calendar day
    model.H_inter = Var(model.real_days, model.w, domain=Reals, doc="H2 inter-period baseline [MWh]")

    # Hstored is now the INTRA-day net accumulation only (relative to that
    # representative day's own start, reset every 24h) -- can be negative.
    model.Hstored = Var(model.t, model.w, domain=Reals, doc="H2 intra-day net accumulation [MWh]")
    model.Hproduced = Var(model.t, model.w, domain=NonNegativeReals, doc="H2 Produced by Electrolyzer [MW]")
    model.Hused = Var(model.t, model.w, domain=NonNegativeReals, doc="H2 Used by Fuel Cell [MW]")

    # -- Per-technology capacity limits --
    # Absolute overrides from config['model_params']['general']
    # ['technology_capacity_bounds'][component][tech] = {'min': .., 'max': ..},
    # for technologies whose cost data is only valid over a restricted size
    # range (e.g. a salt cavern, tabulated from 30,000 MWh upwards). Anything
    # not listed keeps the category-wide bound, so behaviour is unchanged for
    # every other technology. If a technology's own minimum exceeds the
    # category maximum, its selection binary is forced to 0 by the pair of
    # z_cap constraints below -- i.e. the technology is simply unavailable at
    # that plant size.
    _tech_bounds = config['model_params']['general'].get('technology_capacity_bounds', {}) or {}

    def tech_bound(component, tech, kind, default):
        entry = _tech_bounds.get(component, {}).get(tech, {})
        value = entry.get(kind)
        if value is None:
            return default
        return min(value, default) if kind == 'max' else max(value, default)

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

    # For continuous capacity linearization (z_cap = select_tech * capacity_bar)
    model.z_cap_battery = Var(model.battery_options, domain=NonNegativeReals)
    model.z_cap_h2 = Var(model.hydrogen_options, domain=NonNegativeReals)
    model.z_cap_el = Var(model.electrolyzer_options, domain=NonNegativeReals)
    model.z_cap_fc = Var(model.fuel_cell_options, domain=NonNegativeReals)

    # For enforcing mutual exclusivity
    model.y_bat_ch = Var(model.t, model.w, domain=Binary)
    model.y_h2_ch  = Var(model.t, model.w, domain=Binary)

    # ==============================================================================
    # --- 5. EXPRESSIONS (Derived values) ---
    # ==============================================================================
    # Expressions help simplify complex calculations that are used in multiple constraints.
    # These expressions “pick” the value corresponding to the chosen technology.

    # -- Battery SOC Bounds (based on continuous capacity) --
    model.SOC_initial = Expression(expr=0.1 * model.E_batt_bar)
    model.SOC_min = Expression(expr=0.10 * model.E_batt_bar)
    model.SOC_max = Expression(expr=0.90 * model.E_batt_bar)

    # -- Hydrogen Storage Bounds (based on continuous capacity) --
    model.Hstored_initial = Expression(expr=0.5 * model.H_bar)
    model.Hstored_min = Expression(expr=0.10 * model.H_bar)
    model.Hstored_max = Expression(expr=0.90 * model.H_bar)

    # -- Effective COST Expressions --
    def Cbattery_rule(m):
        # Annualized capital cost (normalized CAPEX × CRF × continuous capacity)
        annualized_capex = sum(m.battery_capex_normalized[b] * m.CRF_batt[b] * m.z_cap_battery[b] for b in m.battery_options)
        # Fixed O&M (scales with continuous capacity, not fixed discharge power)
        fixed_om = sum(m.battery_fixed_om[b] * m.z_cap_battery[b] for b in m.battery_options)
        # Variable O&M (annualized)
        variable_om = sum(m.pi[t, w] * sum(m.battery_variable_om[b] * m.z_discharge[b, t, w] for b in m.battery_options) for t in m.t for w in m.w) * 365
        return annualized_capex + fixed_om + variable_om
    model.Cbattery = Expression(rule=Cbattery_rule)
    
    def Chydrogen_rule(m):
        annualized_capex = sum(m.h2_capex_normalized[h] * m.CRF_h2[h] * m.z_cap_h2[h] for h in m.hydrogen_options)
        fixed_om = sum(m.h2_fixed_om[h] * m.z_cap_h2[h] for h in m.hydrogen_options)
        variable_om = sum(m.pi[t, w] * sum(m.h2_variable_om[h] * m.z_used[h, t, w] for h in m.hydrogen_options) for t in m.t for w in m.w) * 365
        return annualized_capex + fixed_om + variable_om
    model.Chydrogen = Expression(rule=Chydrogen_rule)
    
    def Celectrolyzer_rule(m):
        annualized_capex = sum(m.el_capex[e] * m.CRF_el[e] * m.z_cap_el[e] for e in m.electrolyzer_options)
        fixed_om = sum(m.el_fixed_om[e] * m.z_cap_el[e] for e in m.electrolyzer_options)
        variable_om = sum(m.pi[t, w] * sum(m.el_variable_om[e] * m.z_el_in[e, t, w] for e in m.electrolyzer_options) for t in m.t for w in m.w) * 365
        return annualized_capex + fixed_om + variable_om
    model.Celectrolyzer = Expression(rule=Celectrolyzer_rule)
    
    def Cfuel_cell_rule(m):
        annualized_capex = sum(m.fc_capex[fc] * m.CRF_fc[fc] * m.z_cap_fc[fc] for fc in m.fuel_cell_options)
        fixed_om = sum(m.fc_fixed_om[fc] * m.z_cap_fc[fc] for fc in m.fuel_cell_options)
        variable_om = sum(m.pi[t, w] * sum(m.fc_variable_om[fc] * m.z_fc_out[fc, t, w] for fc in m.fuel_cell_options) for t in m.t for w in m.w) * 365
        return annualized_capex + fixed_om + variable_om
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

    # -- Capacity Linearization (z_cap_tech = select_tech * capacity_bar) --
    def z_cap_battery_ub_rule(m, b):
        return m.z_cap_battery[b] <= tech_bound('Battery', b, 'max', M_batt) * m.select_battery[b]
    model.z_cap_battery_ub = Constraint(model.battery_options, rule=z_cap_battery_ub_rule)

    def z_cap_battery_lt_rule(m, b):
        return m.z_cap_battery[b] <= m.E_batt_bar
    model.z_cap_battery_lt = Constraint(model.battery_options, rule=z_cap_battery_lt_rule)

    def z_cap_battery_lb_rule(m, b):
        return m.z_cap_battery[b] >= m.E_batt_bar - M_batt * (1 - m.select_battery[b])
    model.z_cap_battery_lb = Constraint(model.battery_options, rule=z_cap_battery_lb_rule)

    def z_cap_battery_min_rule(m, b):
        return m.z_cap_battery[b] >= tech_bound('Battery', b, 'min', M_batt_min) * m.select_battery[b]
    model.z_cap_battery_min = Constraint(model.battery_options, rule=z_cap_battery_min_rule)

    def z_cap_h2_ub_rule(m, h):
        return m.z_cap_h2[h] <= tech_bound('Hydrogen Storage', h, 'max', M_H2) * m.select_hydrogen[h]
    model.z_cap_h2_ub = Constraint(model.hydrogen_options, rule=z_cap_h2_ub_rule)

    def z_cap_h2_lt_rule(m, h):
        return m.z_cap_h2[h] <= m.H_bar
    model.z_cap_h2_lt = Constraint(model.hydrogen_options, rule=z_cap_h2_lt_rule)

    def z_cap_h2_lb_rule(m, h):
        return m.z_cap_h2[h] >= m.H_bar - M_H2 * (1 - m.select_hydrogen[h])
    model.z_cap_h2_lb = Constraint(model.hydrogen_options, rule=z_cap_h2_lb_rule)

    def z_cap_h2_min_rule(m, h):
        return m.z_cap_h2[h] >= tech_bound('Hydrogen Storage', h, 'min', M_H2_min) * m.select_hydrogen[h]
    model.z_cap_h2_min = Constraint(model.hydrogen_options, rule=z_cap_h2_min_rule)

    def z_cap_el_ub_rule(m, e):
        return m.z_cap_el[e] <= tech_bound('Electrolyzer', e, 'max', M_el) * m.select_electrolyzer[e]
    model.z_cap_el_ub = Constraint(model.electrolyzer_options, rule=z_cap_el_ub_rule)

    def z_cap_el_lt_rule(m, e):
        return m.z_cap_el[e] <= m.P_el_bar
    model.z_cap_el_lt = Constraint(model.electrolyzer_options, rule=z_cap_el_lt_rule)

    def z_cap_el_lb_rule(m, e):
        return m.z_cap_el[e] >= m.P_el_bar - M_el * (1 - m.select_electrolyzer[e])
    model.z_cap_el_lb = Constraint(model.electrolyzer_options, rule=z_cap_el_lb_rule)

    def z_cap_el_min_rule(m, e):
        return m.z_cap_el[e] >= tech_bound('Electrolyzer', e, 'min', M_el_min) * m.select_electrolyzer[e]
    model.z_cap_el_min = Constraint(model.electrolyzer_options, rule=z_cap_el_min_rule)

    def z_cap_fc_ub_rule(m, fc):
        return m.z_cap_fc[fc] <= tech_bound('Fuel Cell', fc, 'max', M_fc) * m.select_fuel_cell[fc]
    model.z_cap_fc_ub = Constraint(model.fuel_cell_options, rule=z_cap_fc_ub_rule)

    def z_cap_fc_lt_rule(m, fc):
        return m.z_cap_fc[fc] <= m.P_fc_bar
    model.z_cap_fc_lt = Constraint(model.fuel_cell_options, rule=z_cap_fc_lt_rule)

    def z_cap_fc_lb_rule(m, fc):
        return m.z_cap_fc[fc] >= m.P_fc_bar - M_fc * (1 - m.select_fuel_cell[fc])
    model.z_cap_fc_lb = Constraint(model.fuel_cell_options, rule=z_cap_fc_lb_rule)

    def z_cap_fc_min_rule(m, fc):
        return m.z_cap_fc[fc] >= tech_bound('Fuel Cell', fc, 'min', M_fc_min) * m.select_fuel_cell[fc]
    model.z_cap_fc_min = Constraint(model.fuel_cell_options, rule=z_cap_fc_min_rule)

    # -- Technology Selection Constraints (At most one of each type) --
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
    # Tightest valid Big-M: worst-case C-rate across all battery technologies,
    # scaled by the capacity upper bound (avoids under-sizing for high-C-rate batteries).
    U_charge = max(model.battery_gamma_ch[b] for b in model.battery_options) * M_batt
    U_discharge = max(model.battery_gamma_dis[b] for b in model.battery_options) * M_batt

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
    # Big-M on the hourly hydrogen flow. Using M_H2 (the store's capacity
    # bound) is valid but around 200x looser than anything reachable: flow into
    # the store cannot exceed the electrolyser's output, and flow out cannot
    # exceed what the fuel cell can consume. The loose bound leaves the LP
    # relaxation very weak, which is what makes proving optimality expensive on
    # the harder instances. These tighter constants are exact -- they cut off
    # nothing the conversion constraints do not already forbid.
    U_prod = max(tech_data['Electrolyzer'][e]['charge_efficiency']
                 for e in tech_data['Electrolyzer']) * M_el
    U_used = M_fc / min(tech_data['Fuel Cell'][fc]['discharge_efficiency']
                        for fc in tech_data['Fuel Cell'])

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

    # 3. H2 <-> Electricity Conversion (direct capacity bound + conversion equality)
    def el_capacity_limit_rule(m, e, t, w):
        return m.z_el_in[e, t, w] <= m.z_cap_el[e]
    model.el_capacity_limit = Constraint(model.electrolyzer_options, model.t, model.w, rule=el_capacity_limit_rule)

    def fc_capacity_limit_rule(m, fc, t, w):
        return m.z_fc_out[fc, t, w] <= m.z_cap_fc[fc]
    model.fc_capacity_limit = Constraint(model.fuel_cell_options, model.t, model.w, rule=fc_capacity_limit_rule)

    def h2_conversion_prod_rule(m, t, w):
        return (sum(m.z_produced[h, t, w] for h in m.hydrogen_options) ==
                sum(m.el_efficiency[e] * m.z_el_in[e, t, w] for e in m.electrolyzer_options))
    model.h2_conversion_prod = Constraint(model.t, model.w, rule=h2_conversion_prod_rule)

    def h2_conversion_used_rule(m, t, w):
        return (sum(m.z_used[h, t, w] for h in m.hydrogen_options) ==
                sum(m.z_fc_out[fc, t, w] / m.fc_efficiency[fc] for fc in m.fuel_cell_options))
    model.h2_conversion_used = Constraint(model.t, model.w, rule=h2_conversion_used_rule)

    KINETIC_LIMITED_H2 = config['model_params']['general']['kinetic_limited_h2_techs']

    def h2_kinetic_prod_rule(m, h, t, w):
        if h in KINETIC_LIMITED_H2:
            return m.z_produced[h, t, w] <= m.h2_gamma_ch[h] * m.z_cap_h2[h]
        return Constraint.Skip
    model.h2_kinetic_prod = Constraint(model.hydrogen_options, model.t, model.w, rule=h2_kinetic_prod_rule)

    def h2_kinetic_used_rule(m, h, t, w):
        if h in KINETIC_LIMITED_H2:
            return m.z_used[h, t, w] <= m.h2_gamma_dis[h] * m.z_cap_h2[h]
        return Constraint.Skip
    model.h2_kinetic_used = Constraint(model.hydrogen_options, model.t, model.w, rule=h2_kinetic_used_rule)

    # -- Operational Constraints --

    # Main Energy Balance (Balancing Energy Deviation)
    def regulation_rule(m, t, w):
        return (
            m.eUP[t, w] + m.eDW[t, w]
            == m.e[t, w]
               - m.eD[t]
               - sum(m.z_charge[b, t, w] for b in m.battery_options)
               + sum(m.z_discharge[b, t, w] for b in m.battery_options)
               - sum(m.z_el_in[e, t, w] for e in m.electrolyzer_options)
               + sum(m.z_fc_out[fc, t, w] for fc in m.fuel_cell_options)
        )
    model.energy_balance = Constraint(model.t, model.w, rule=regulation_rule)

    # -- Grid Interconnection Capacity Constraint --
    # Limits the actual physical power flow at the point of common coupling
    # (day-ahead schedule + real-time balancing corrections) to a multiple
    # of the PV plant's nominal capacity (model.Emax), in both directions
    # (import/export).
    M_grid = 1.5 * model.Emax

    def grid_interconnection_upper_rule(m, t, w):
        return m.eD[t] + m.eUP[t, w] + m.eDW[t, w] <= M_grid
    model.grid_interconnection_upper = Constraint(model.t, model.w, rule=grid_interconnection_upper_rule)

    def grid_interconnection_lower_rule(m, t, w):
        return m.eD[t] + m.eUP[t, w] + m.eDW[t, w] >= -M_grid
    model.grid_interconnection_lower = Constraint(model.t, model.w, rule=grid_interconnection_lower_rule)

    def eD_bound_upper_rule(m, t):
        return m.eD[t] <= M_grid
    model.eD_bound_upper = Constraint(model.t, rule=eD_bound_upper_rule)

    def eD_bound_lower_rule(m, t):
        return m.eD[t] >= -M_grid
    model.eD_bound_lower = Constraint(model.t, rule=eD_bound_lower_rule)

     # Battery Storage Constraints — each 24h representative day is closed
    # independently (no artificial inter-day continuity across the 12
    # representative days, since they are not chronologically adjacent).
    def soc_dynamics_rule(m, t, w):
        charge_term = sum(m.battery_charge_efficiency[b] * m.z_charge[b, t, w] for b in m.battery_options)
        discharge_term = sum((1 / m.battery_discharge_efficiency[b]) * m.z_discharge[b, t, w] for b in m.battery_options)

        if t % 24 == 0:
            return m.SOC[t, w] == m.SOC_initial + charge_term - discharge_term
        else:
            return m.SOC[t, w] == m.SOC[t - 1, w] + charge_term - discharge_term
    model.soc_dynamics = Constraint(model.t, model.w, rule=soc_dynamics_rule)

    def soc_periodicity_rule(m, t, w):
        if t % 24 == 23:
            return m.SOC[t, w] == m.SOC_initial
        return Constraint.Skip
    model.soc_periodicity = Constraint(model.t, model.w, rule=soc_periodicity_rule)

    def soc_lower_bound_rule(m, t, w):
        return m.SOC[t, w] >= m.SOC_min
    model.soc_lower_bound = Constraint(model.t, model.w, rule=soc_lower_bound_rule)

    def soc_upper_bound_rule(m, t, w):
        return m.SOC[t, w] <= m.SOC_max
    model.soc_upper_bound = Constraint(model.t, model.w, rule=soc_upper_bound_rule)

    def crate_charge_rule(m, b, t, w):
        return m.z_charge[b, t, w] <= m.battery_gamma_ch[b] * m.z_cap_battery[b]
    model.crate_charge = Constraint(model.battery_options, model.t, model.w, rule=crate_charge_rule)

    def crate_discharge_rule(m, b, t, w):
        return m.z_discharge[b, t, w] <= m.battery_gamma_dis[b] * m.z_cap_battery[b]
    model.crate_discharge = Constraint(model.battery_options, model.t, model.w, rule=crate_discharge_rule)

    # Hydrogen Storage Constraints — two-layer inter/intra formulation
    # (Kotzur et al. 2018), so that H2 storage can genuinely accumulate
    # across the real 366-day year, not just within the 12 representative
    # days flattened into a single 288h block.

    # -- Intra-day layer: net accumulation within each representative day,
    #    resets to 0 at the start of every 24h block (same as battery). --
    def hydrogen_dynamics_rule(m, t, w):
        produced_term = sum(m.h2_charge_efficiency[h] * m.z_produced[h, t, w] for h in m.hydrogen_options)
        used_term = sum((1 / m.h2_discharge_efficiency[h]) * m.z_used[h, t, w] for h in m.hydrogen_options)

        if t % 24 == 0:
            return m.Hstored[t, w] == produced_term - used_term
        else:
            return m.Hstored[t, w] == m.Hstored[t - 1, w] + produced_term - used_term
    model.hydrogen_dynamics = Constraint(model.t, model.w, rule=hydrogen_dynamics_rule)

    # -- Inter-day layer: baseline carried across the real calendar year,
    #    weighted by how many times each representative day actually
    #    recurs (via h2_day_sequence). Day 0 starts from the fixed
    #    Hstored_initial (same convention as the battery's SOC_initial). --
    def h2_inter_rule(m, day, w):
        if day == 0:
            return m.H_inter[day, w] == m.Hstored_initial
        else:
            prev_k = m.day_to_repday[day - 1]
            prev_end = m.Hstored[prev_k * 24 + 23, w]
            return m.H_inter[day, w] == m.H_inter[day - 1, w] + prev_end
    model.h2_inter = Constraint(model.real_days, model.w, rule=h2_inter_rule)

    # -- Annual periodicity: the level at the END of the last real day
    #    must return to the same fixed starting point. --
    def h2_periodicity_rule(m, w):
        last_day = m.real_days.last()
        last_k = m.day_to_repday[last_day]
        last_end = m.Hstored[last_k * 24 + 23, w]
        return m.H_inter[last_day, w] + last_end == m.Hstored_initial
    model.h2_periodicity = Constraint(model.w, rule=h2_periodicity_rule)

    # -- Capacity bounds: checked for EVERY real day and hour (not just
    #    the 12 representative days), since inter-period accumulation can
    #    push the true level outside the representative day's own range. --
    def hydrogen_lower_bound_rule(m, day, g, w):
        k = m.day_to_repday[day]
        t = k * 24 + g
        return m.H_inter[day, w] + m.Hstored[t, w] >= m.Hstored_min
    model.hydrogen_lower_bound = Constraint(model.real_days, model.hours_in_day, model.w, rule=hydrogen_lower_bound_rule)

    def hydrogen_upper_bound_rule(m, day, g, w):
        k = m.day_to_repday[day]
        t = k * 24 + g
        return m.H_inter[day, w] + m.Hstored[t, w] <= m.Hstored_max
    model.hydrogen_upper_bound = Constraint(model.real_days, model.hours_in_day, model.w, rule=hydrogen_upper_bound_rule)

    # Mutual Exclusivity Constraints
    def bat_charge_only_when_ch_rule(m, b, t, w):
        M_ch_b = m.battery_gamma_ch[b] * M_batt
        return m.z_charge[b, t, w] <= M_ch_b * m.y_bat_ch[t, w]
    model.bat_charge_only_when_ch = Constraint(model.battery_options, model.t, model.w, rule=bat_charge_only_when_ch_rule)

    def bat_discharge_only_when_dis_rule(m, b, t, w):
        M_dis_b = m.battery_gamma_dis[b] * M_batt
        return m.z_discharge[b, t, w] <= M_dis_b * (1 - m.y_bat_ch[t, w])
    model.bat_discharge_only_when_dis = Constraint(model.battery_options, model.t, model.w, rule=bat_discharge_only_when_dis_rule)

    def h2_prod_only_when_ch_rule(m, t, w):
        return m.Hproduced[t, w] <= U_prod * m.y_h2_ch[t, w]
    model.h2_prod_only_when_ch = Constraint(model.t, model.w, rule=h2_prod_only_when_ch_rule)

    def h2_used_only_when_dis_rule(m, t, w):
        return m.Hused[t, w] <= U_used * (1 - m.y_h2_ch[t, w])
    model.h2_used_only_when_dis = Constraint(model.t, model.w, rule=h2_used_only_when_dis_rule)

    # -- Augmented Epsilon-Constraint on Annualised CAPEX --
    model.s_slack = Var(domain=NonNegativeReals)
    model.epsilon_capex = Param(mutable=True, initialize=1e9, doc="Annualised CAPEX threshold")

    def Ccapex_rule(m):
        return (sum(m.battery_capex_normalized[b] * m.CRF_batt[b] * m.z_cap_battery[b] for b in m.battery_options)
              + sum(m.h2_capex_normalized[h] * m.CRF_h2[h] * m.z_cap_h2[h] for h in m.hydrogen_options)
              + sum(m.el_capex[e] * m.CRF_el[e] * m.z_cap_el[e] for e in m.electrolyzer_options)
              + sum(m.fc_capex[fc] * m.CRF_fc[fc] * m.z_cap_fc[fc] for fc in m.fuel_cell_options))
    model.Ccapex = Expression(rule=Ccapex_rule)

    def capex_constraint_rule(m):
        return m.Ccapex + m.s_slack == m.epsilon_capex
    model.capex_constraint = Constraint(rule=capex_constraint_rule)
    
    # ==============================================================================
    # --- 7. OBJECTIVE FUNCTION ---
    # ==============================================================================
    def net_profit_rule(m):
        """
        Calculates expected annual net profit (market revenue minus total
        annualised system cost), augmented with a small weighted slack term
        to exclude weakly Pareto-optimal solutions under the epsilon-constraint
        on annualised CAPEX.
        """
        # Total expected revenue (annualized) from day-ahead and balancing markets
        revenue = sum(
            m.pi[t, w] * (
                m.lambdaD[t, w] * m.eD[t] +
                m.lambdaUP[t, w] * m.eUP[t, w] +
                m.lambdaDW[t, w] * m.eDW[t, w]
            ) for t in m.t for w in m.w
        ) * 365

        total_cost = m.Cbattery + m.Chydrogen + m.Celectrolyzer + m.Cfuel_cell
        delta = m.augmentation_weight

        return revenue - total_cost + delta * m.s_slack

    model.objective = Objective(rule=net_profit_rule, sense=maximize, doc="Maximize Expected Net Profit (augmented)")
    
    print("✅ Full model structure with parameters, variables, and constraints has been built.")
    return model